"""Bind spoken words to footage on one continuous pre-speed narration clock."""
from __future__ import annotations

import logging
import math
import re
import unicodedata
import wave
from difflib import SequenceMatcher
from pathlib import Path

from core.voice_engine import VoiceEngine, rank_capcut_voices_for_ai, sanitize_text_for_tts
from core.cancel_manager import check_cancelled
from review_engine.action_story_feedback import Feedback, join_feedback
from review_engine.beat_locked_editor import ACTION_SYNC_TOLERANCE_SEC

log = logging.getLogger(__name__)


def choose_voice(llm, settings: dict, parts: list[dict], folder: Path) -> str:
    import json

    voice = str(settings.get('voice_id') or '').strip()
    provider = settings.get('voice_provider') or 'capcut'
    if provider != 'capcut' or settings.get('auto_voice_by_ai') is False:
        if not voice or (provider == 'gptsovits' and not voice.startswith('gsv:')):
            raise ValueError('Hãy chọn giọng đọc cho Action Story AI trong Motip.')
        return voice
    locale = settings.get('country_locale') or 'en-US'
    choices = rank_capcut_voices_for_ai(locale)[:20]
    if not choices:
        raise ValueError(f'Không có giọng CapCut cho {locale}. Hãy chọn giọng trong Motip.')
    if len(choices) > 1:
        result = llm.ask_json(
            system_prompt='Choose one clear, natural voice for continuous action narration across all parts. '
                          'Return only JSON {"voice_id":"an exact id from choices"}.',
            user_prompt=json.dumps(dict(stage='voice', choices=choices, titles=[p['title'] for p in parts]),
                                   ensure_ascii=False), job_dir=str(folder))
        if isinstance(result, dict) and result.get('voice_id') in {v['id'] for v in choices}:
            return result['voice_id']
    return choices[0]['id']


def _normalized(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFC', text).casefold() if c.isalnum())


def _audio_words(cues):
    for cue in cues:
        base = float(cue['start'])
        words = cue.get('words') or {}
        if isinstance(words, dict):
            for text, t0, t1 in zip(words.get('text', []), words.get('start_time', []), words.get('end_time', [])):
                if _normalized(text):
                    yield text, base + t0 / 1000, base + t1 / 1000
        else:
            for w in words:
                text = w.get('word') or w.get('text') or ''
                if _normalized(text):
                    yield text, float(w['start']), float(w['end'])


# These are tolerances on the recorded WAV, before final speed. A short pause at a
# sentence boundary is normal. A missing stretch of ASR is retried on the separate WAV.
_MAX_UNRECOGNIZED_SEC = 2.0
_MIN_SCRIPT_COVERAGE = 0.70
_MIN_TRANSCRIPT_COVERAGE = 0.60
_MAX_QUIET_FRAMES = 57_600  # 1.20 s at 48 kHz
_QUIET_PEAK = 104  # about -50 dBFS for signed 16-bit PCM


def _align_beat(beat: dict, spoken: list, speed: float) -> dict:
    start, end = beat['timeline_start'], beat['timeline_end']
    label = f"Đoạn {beat['beat_id']}"
    beat_label = f"Beat {beat['beat_id']}"
    observed = [(text, max(start, a), min(end, z)) for text, a, z in spoken
                if start <= (a + z) / 2 < end and a < z]
    if not observed:
        raise ValueError(Feedback(f'{label} không nhận ra tiếng đọc.',
                                  f'{beat_label} has no recognizable speech.'))
    text = beat['narration']
    script = _normalized(text)
    transcript = ''.join(_normalized(w) for w, _, _ in observed)
    timing = [(a, z) for w, a, z in observed for _ in _normalized(w)]
    # Compare normalized characters, not whitespace tokens. Whisper may split a name
    # or phrase differently, especially in Vietnamese, Chinese and Japanese.
    blocks = SequenceMatcher(None, script, transcript, autojunk=False).get_matching_blocks()
    mapping = {m.a + i: timing[m.b + i] for m in blocks for i in range(m.size)}
    anchors = []
    for anchor in beat.get('action_anchors', []):
        key = _normalized(anchor['keyword'])
        pos = script.find(key)
        # Prefer the isolated occurrence to a substring inside an unrelated word.
        hit = re.search(r'(?<!\w)' + re.escape(anchor['keyword']) + r'(?!\w)', text, re.I)
        if hit:
            pos = len(_normalized(text[:hit.start()]))
        if not key or not any(m.a <= pos and pos + len(key) <= m.a + m.size for m in blocks):
            raise ValueError(Feedback(
                f"{label} cần kiểm tra từ khóa ‘{anchor['keyword']}’ trên giọng thực.",
                f"{beat_label} could not verify the keyword ‘{anchor['keyword']}’ in the recorded narration."))
        anchors.append((anchor, mapping[pos][0]))
    if (not mapping or len(mapping) < _MIN_SCRIPT_COVERAGE * len(script)
            or len(mapping) < _MIN_TRANSCRIPT_COVERAGE * len(transcript)):
        raise ValueError(Feedback(
            f'{label} không khớp đủ lời đã viết với giọng đọc. Kiểm tra câu bị thiếu hoặc thừa.',
            f'{beat_label} does not match the recorded narration closely enough. Check for missing or extra words.'))
    # Use only matched words to decide if the beginning, middle or ending was lost.
    last = start
    longest = 0.0
    for a, z in mapping.values():
        longest = max(longest, a - last)
        last = max(last, z)
    longest = max(longest, end - last)
    if longest > _MAX_UNRECOGNIZED_SEC:
        raise ValueError(Feedback(f'{label} có {longest:.2f}s không xác nhận được lời đọc.',
                                  f'{beat_label} has {longest:.2f}s of unverified speech.'))
    for anchor, at in anchors:
        anchor['audio_sec'] = round(at - start, 4)
        anchor['final_sec'] = round(at / speed, 4)
    tokens = re.findall(r'\S+', text)
    if len(tokens) == 1 and len(text) > 12:
        tokens = re.findall(r'.{1,4}', text)
    marks, offset = [], 0
    for word in tokens:
        size = len(_normalized(word))
        matches = [mapping[j] for j in range(offset, offset + size) if j in mapping]
        marks.append(matches[0][0] if matches else None)
        offset += size
    # Interpolate only small ASR omissions in subtitles. Never interpolate an action.
    points = [(-1, start)] + [(i, m) for i, m in enumerate(marks) if m is not None] + [(len(marks), end)]
    for (i, a), (j, z) in zip(points, points[1:]):
        for k in range(i + 1, j):
            marks[k] = a + (z - a) * (k - i) / (j - i)
    marks.append(end)
    words = [dict(text=w, start=marks[i] / speed, end=marks[i+1] / speed) for i, w in enumerate(tokens)]
    return dict(text=text, start=start / speed, end=end / speed, words=words)


def bind_words(beats, cues, speed: float, *, retry_beat=None) -> list[dict]:
    """Keep approved narration. A second read of a failed WAV starts at local time zero."""
    spoken = list(_audio_words(cues))
    if not spoken:
        raise RuntimeError('Không đọc được mốc từ trên giọng AI. Kiểm tra Whisper trước khi ghép hình.')
    captions, errors = [], []
    for b in beats:
        try:
            captions.append(_align_beat(b, spoken, speed))
        except ValueError as exc:
            if retry_beat is None:
                errors.append(exc)
                continue
            local = retry_beat(b)
            base = b['timeline_start']
            shifted = [(word, a + base, z + base) for word, a, z in _audio_words(local)]
            try:
                captions.append(_align_beat(b, shifted, speed))
            except ValueError as retry_error:
                errors.append(retry_error)
    if errors:
        raise ValueError(join_feedback(errors))
    return captions


def _join_voice(timed: list[dict], voice: Path) -> None:
    """Catch real pauses even when the recognizer filled silence with a word."""
    quiet_frames = 0
    with wave.open(str(voice), 'wb') as dest:
        dest.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
        for beat in timed:
            check_cancelled()
            with wave.open(str(beat['audio_path']), 'rb') as src:
                if src.getparams()[:3] != (2, 2, 48000) or not src.getnframes():
                    raise RuntimeError(f"Tệp giọng không hợp lệ tại đoạn {beat['beat_id']}.")
                while block := src.readframes(2400):  # 50 ms of stereo PCM
                    samples = memoryview(block).cast('h')
                    if max(samples) <= _QUIET_PEAK and min(samples) >= -_QUIET_PEAK:
                        quiet_frames += len(samples) // 2
                    else:
                        quiet_frames = 0
                    if quiet_frames > _MAX_QUIET_FRAMES:
                        raise ValueError(Feedback(
                            f"Đoạn {beat['beat_id']} bị ngắt tiếng hơn 1,2 giây. Cần tạo lại lời.",
                            f"Beat {beat['beat_id']} has over 1.2s of silence. Regenerate the narration."))
                    dest.writeframesraw(block)


def _shorten_pause(beat, caption, spoken, folder, speed, slack):
    """Fit a late word in the first approved shot using only confirmed inter-word silence."""
    anchors = beat.get('action_anchors', [])
    first = beat['evidence'][0]
    if (len(anchors) != 1 or not first.get('intervals') or first['shot_id'] != anchors[0]['shot_id']
            or beat.get('role') == 'hook'):
        return None
    anchor = anchors[0]
    start, end = first['intervals'][0]
    if not start <= anchor['source_sec'] < end:
        return None
    late = anchor['audio_sec'] - (anchor['source_sec'] - start)
    tolerance = ACTION_SYNC_TOLERANCE_SEC * speed
    if late <= tolerance or late - tolerance > min(.30, slack):
        return None

    # Work in 10 ms blocks of the 48 kHz stereo PCM checked by _join_voice.
    # A gap in Whisper alone is not evidence of a pause. Keep 120 ms on each side.
    base = beat['timeline_start']
    before = [(a - base, z - base) for _, a, z in spoken if base <= a < base + anchor['audio_sec'] + .001]
    with wave.open(str(beat['audio_path']), 'rb') as src:
        params = src.getparams()
        audio = src.readframes(src.getnframes())
    block = 480 * 4
    longest = stop = 0
    for (_, prev_end), (next_start, _) in zip(before, before[1:]):
        run = 0
        for i in range(math.ceil(prev_end * 100), min(int(next_start * 100), len(audio) // block)):
            samples = memoryview(audio)[i * block:(i + 1) * block].cast('h')
            run = run + 1 if max(samples) <= _QUIET_PEAK and min(samples) >= -_QUIET_PEAK else 0
            if run > longest:
                longest, stop = run, i + 1
    remove = min(longest - 24, 30, int(slack * 100), round(late * 100))
    if remove <= 0 or late - remove / 100 > tolerance:
        return None
    cut = stop - (longest + remove) // 2
    # A separate ASR retry or interpolation may have placed a caption inside this gap.
    # Only trim when all caption boundaries also agree it is safe to remove.
    cut_time = (base + cut / 100) / speed
    duration = remove / 100
    if any(cut_time <= word['start'] <= cut_time + duration / speed for word in caption['words']):
        return None
    # Leave the TTS cache untouched, including for retries with a different script.
    path = folder / f"aligned_{beat['beat_id']:03d}.wav"
    with wave.open(str(path), 'wb') as dest:
        dest.setparams(params)
        dest.writeframes(audio[:cut * block] + audio[(cut + remove) * block:])
    beat['audio_path'] = str(path)
    return cut_time, duration


def _fit_pauses(timed, captions, cues, speed, folder):
    """Shift word and action times by exactly the samples removed from this and earlier WAVs."""
    slack = sum(b['audio_duration_sec'] for b in timed) - 90 * speed
    if slack <= 0:
        return False
    spoken = list(_audio_words(cues))
    shift = 0.0
    for beat, caption in zip(timed, captions):
        check_cancelled()
        # Reserve a frame above the strict 90-second floor. The hook stays unmodified.
        edit = _shorten_pause(beat, caption, spoken, folder, speed, slack - shift - .04 * speed)
        if not (edit or shift):
            continue
        cut, removed = edit or (math.inf, 0.0)
        if removed:
            beat['audio_duration_sec'] = round(beat['audio_duration_sec'] - removed, 3)
            anchor = beat['action_anchors'][0]
            anchor['audio_sec'] = round(anchor['audio_sec'] - removed, 4)
            log.info('Action Story AI · Đoạn %s rút %.2fs khoảng lặng trước “%s”.',
                     beat['beat_id'], removed, anchor['keyword'])
        for item in [caption, *caption['words']]:
            for key in ('start', 'end'):
                offset = shift + (removed if item[key] >= cut else 0)
                item[key] -= offset / speed
        beat['timeline_start'] = round(beat['timeline_start'] - shift, 3)
        shift += removed
        beat['timeline_end'] = round(beat['timeline_end'] - shift, 3)
        for anchor in beat.get('action_anchors', []):
            anchor['final_sec'] = round((beat['timeline_start'] + anchor['audio_sec']) / speed, 4)
    return shift > 0


def _timing_errors(timed: list[dict], locale: str, speed: float) -> list[Feedback]:
    """Check measured playback times. Text lengths only guide the next rewrite."""
    by_char = locale.lower()[:2] in ('ja', 'zh')
    unit = 'ký tự' if by_char else 'từ'
    unit_en = 'character' if by_char else 'word'

    def amount(n):
        return f"{n} {unit_en}{'' if n == 1 else 's'}"

    lines = [sanitize_text_for_tts(b['narration']) for b in timed]
    counts = [len(_normalized(t)) if by_char else len(re.findall(r'[^\W_]+', t)) for t in lines]
    errors = []
    duration = sum(b['audio_duration_sec'] for b in timed) / speed
    if duration <= 90:
        extra = math.floor((90 - duration) * sum(counts) / duration) + 1 if duration > 0 else 1
        errors.append(Feedback(
            f'Chỉ có {duration:.3f}s sau tốc độ {speed}×. Cần hơn 90s. Theo nhịp đọc thực, '
            f'thêm khoảng {extra} {unit} trở lên vào đoạn còn dư hình, chỉ dùng chi tiết có căn cứ.',
            f'Playback lasts only {duration:.3f}s at {speed}× and must exceed 90s. At the measured speaking rate, '
            f'add about {amount(extra)} or more to beats with spare footage. Use only supported details.'))
    for i, (b, count) in enumerate(zip(timed, counts)):
        length = b['audio_duration_sec'] / speed
        available = sum(s['screen_sec'] for s in b['evidence'])
        bad_hook = i == 0 and not 3 <= length <= 5
        overrun = length > available + .001
        if not (bad_hook or overrun):
            continue
        if bad_hook:
            errors.append(Feedback(f'Mở đầu {length:.3f}s. Chỉnh lời về 3–5s sau tốc độ.',
                                   f'The hook lasts {length:.3f}s. Revise it to last 3–5s at final speed.'))
        if overrun:
            errors.append(Feedback(f'Đoạn {i+1} có {length:.3f}s giọng nhưng chỉ {available:.3f}s hình.',
                                   f'Beat {i+1} has {length:.3f}s of narration but only {available:.3f}s of footage.'))
        # A whole word can make the opener fall below 3s. In that case adjust the shot or wording.
        limit = min(5, available) if i == 0 else available
        if not length or not count:
            continue
        if i == 0 and available - 3 < length / count:
            errors.append(Feedback(
                f'Cảnh mở chỉ đủ {available:.3f}s sau tốc độ, khoảng chỉnh dưới một {unit}. '
                'Ưu tiên thay góc hoặc bổ sung góc cùng pha có bằng chứng cho đoạn 1, '
                'để cả câu mở dài 3–5s và có hình ở hai phía từ khóa. Không ép giọng khớp sát giới hạn hình.',
                f'The opening footage lasts only {available:.3f}s at final speed, leaving less than one {unit_en} '
                'of flexibility. Prefer replacing or adding a verified angle of the same event for beat 1. '
                'Keep the hook at 3–5s with footage on both sides of the keyword. Leave some timing margin.'))
            continue
        low = math.ceil(3 * count / length) if i == 0 else 1
        high = math.floor(limit * count / length)
        if low > high:
            errors.append(Feedback('Đổi cách diễn đạt hoặc bổ sung góc cùng pha để đủ hình.',
                                   'Rephrase the line or add another angle of the same event for enough footage.'))
        elif count < low:
            errors.append(Feedback(f'Thử thêm khoảng {low - count} {unit} vào câu mở theo nhịp đọc thực.',
                                   f'At the measured speaking rate, try adding about {amount(low - count)} to the hook.'))
        else:
            errors.append(Feedback(
                f'Theo nhịp đọc thực, thử rút khoảng {count - high} {unit}, còn {high} {unit}.',
                f'At the measured speaking rate, try removing about {amount(count - high)}, leaving {amount(high)}.'))
            if overrun and not bad_hook:
                errors.append(Feedback('Có thể giữ lời nếu bổ sung được góc cùng pha.',
                                       'You may keep the line if another angle of the same event is available.'))
    return errors


def record_part(engine, beats, folder: Path, locale: str, speed: float, cfg: dict) -> tuple[list, list]:
    for beat in beats:
        if not _normalized(sanitize_text_for_tts(beat['narration'])):
            raise ValueError(Feedback(f"Đoạn {beat['beat_id']} thiếu lời đọc sau khi làm sạch.",
                                      f"Beat {beat['beat_id']} has no speakable text after cleanup."))
    check_cancelled()
    timed = engine.synthesize_beats(beats, folder / 'beats_audio')
    check_cancelled()
    # Use the same cumulative WAV boundaries as ASR. Rounding every clip in
    # isolation can otherwise move later cuts past the 300 ms sync limit.
    for beat in timed:
        beat['audio_duration_sec'] = round(beat['timeline_end'] - beat['timeline_start'], 3)
    # VoiceEngine always produces 48 kHz stereo PCM. Decode once per Part, even with captions disabled.
    voice = folder / 'narration.wav'
    _join_voice(timed, voice)

    def transcribe(path, *, retry=False):
        check_cancelled()
        return VoiceEngine.extract_word_aligned_cues(
            path, language=locale, model_size=cfg.get('whisper_model', 'small'),
            device=cfg.get('whisper_device', 'auto'),
            vad_parameters={'threshold': 0.35, 'speech_pad_ms': 400} if retry else None,
        )

    cues = transcribe(voice)
    if next(_audio_words(cues), None) is None:
        # Complete ASR failure is an infrastructure error. Do not rewrite every line.
        cues = transcribe(voice, retry=True)
        retry_beat = None
    else:
        def retry_beat(beat):
            return transcribe(beat['audio_path'], retry=True)

    errors = []
    try:
        captions = bind_words(timed, cues, speed, retry_beat=retry_beat)
    except ValueError as exc:
        errors.append(exc)
    else:
        if _fit_pauses(timed, captions, cues, speed, folder):
            _join_voice(timed, voice)
    errors.extend(_timing_errors(timed, locale, speed))
    if errors:
        raise ValueError(join_feedback(errors))
    return timed, captions
