"""Narration soundtrack on the final playback clock. Leave the ASR master dry."""
from __future__ import annotations

from contextlib import ExitStack
import logging
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import wave

import numpy as np

from core import cancel_manager
from core.config_manager import atomic_write_json

log = logging.getLogger('ReviewAudio')
RATE = 44100
SCORES = Path(__file__).resolve().parents[1] / 'assets' / 'review_audio'
STYLES = ('auto', 'story', 'calm', 'drive', 'off')


def settings(config, prefix='review'):
    """Existing channel profiles get the same gentle bed as the listening sample."""
    style = config.get(f'{prefix}_music', 'auto')
    try:
        trim = int(config.get(f'{prefix}_music_trim_db', -2))
    except (TypeError, ValueError, OverflowError):
        trim = -2
    return dict(style=style if style in STYLES else 'auto', trim_db=max(-16, min(4, trim)),
                effects=bool(config.get(f'{prefix}_effects', True)))


def story_original_pct(config):
    try:
        return max(0, min(100, int(config.get('action_original_audio_volume_pct', 15))))
    except (TypeError, ValueError, OverflowError):
        return 15


def story_settings(config):
    """Only audible options participate in Action Story output reuse."""
    opts = settings(config, 'action')
    # The channel still stores 'auto'. Distinguish old fixed mixes in both
    # output caches without invalidating scripts, anchors or recorded speech.
    if opts['style'] == 'auto':
        opts['style'] = 'adaptive'
    if opts['style'] == 'off':
        opts['trim_db'] = 0
    opts['original_pct'] = story_original_pct(config) if config.get('action_keep_original_audio') else 0
    return opts


def narration_volume(requested_pct, target_lufs, options, original_pct):
    """Avoid driving the limiter continuously after loudness normalization."""
    if options['style'] == 'off' and not options['effects'] and original_pct <= 0:
        return requested_pct
    # Legacy profiles may request +20 dB on a voice already normalized to -14 LUFS.
    # Use at most 2 dB of additional gain and keep the original channel setting.
    headroom_db = min(2., max(0., -12. - target_lufs))
    return min(requested_pct, 100. * _db(headroom_db))


def choose_score(style, profile):
    if style in STYLES and style != 'auto':
        return style
    tone = ' '.join(str(profile.get(k) or '') for k in ('detected_genre', 'sub_genre', 'recommended_tone')).lower()
    if re.search(r'\b(?:somber|solemn|grief|sensitive|peaceful|tragedy|calm|meditative|nature|asmr|thư giãn|trầm lắng)\b', tone):
        return 'calm'
    if re.search(r'\b(?:racing|sports?|action|energetic|fast.paced|upbeat|comedy|hài hước|sôi động|thể thao)\b', tone):
        return 'drive'
    return 'story'


def clip_timeline(beats, catalog, source, analysis, captions, speed):
    """Project each visible portion onto the cut, including hook/quote gaps and multi-source edits."""
    shots = {s['shot_id']: s for s in catalog.get('shots', [])}
    groups = {sid: group.get('visual_summary', '') for group in analysis.get('shot_groups') or []
              for sid in group.get('shot_ids') or []}
    detail = analysis.get('visual_evidence') or {}
    clips = []
    for beat in beats:
        cursor = float(beat['timeline_start'])
        end = float(beat['timeline_end'])
        anchor = beat.get('action_anchor') or {}
        for cut in beat.get('planned_shots') or []:
            cancel_manager.check_cancelled()
            rate = float(cut.get('speed') or 1.)
            start = float(cut['src_start'])
            stop = min(float(cut['src_end']), start + rate * min(float(cut['out_duration']), end - cursor))
            src = str(cut.get('source_video') or source)
            ids = cut.get('covered_shot_ids') or [cut.get('shot_id')]
            seen_end = start
            for sid in sorted(dict.fromkeys(ids), key=lambda k: shots.get(k, {}).get('start', start)):
                shot = shots.get(sid, {})
                if shot.get('source_video') and str(shot['source_video']) != src:
                    continue
                a = max(seen_end, float(shot.get('start', start)))
                b = min(stop, float(shot.get('end', stop)))
                if b - a < .001:
                    continue
                seen_end = b
                offset = (cursor + (a - start) / rate) / speed
                item = detail.get(sid) or {}
                verified = bool(item.get('verified') and item.get('action'))
                point = anchor.get('source_sec') if anchor.get('shot_id') == sid else None
                when = offset + (point - a) / (speed * rate) if point is not None and a <= point < b else None
                speech = [(x, y) for x, y in captions.get(src, ()) if x < b + .4 and y > a - .4]
                clips.append(dict(start=offset, duration=(b - a) / (speed * rate), source=src,
                                  src_start=a, src_end=b, speech=speech, shot_id=sid, beat_id=beat['beat_id'],
                                  role=beat.get('role', ''), visual_focus=beat.get('visual_focus', ''),
                                  narration=beat.get('narration', ''), verified=verified,
                                  visual=item['action'] if verified else groups.get(sid, ''),
                                  anchor_time=when, anchor_phrase=anchor.get('phrase', '') if when is not None else ''))
            cursor += float(cut['out_duration'])
    return clips


def story_timeline(beats, source, captions, speed):
    """Use the same locked source peaks and final playback clock as check_final_frames."""
    src = str(source)
    clips = []
    for beat in beats:
        evidence = {item['shot_id']: item for item in beat.get('evidence') or []}
        anchors = {item['shot_id']: item for item in beat.get('action_anchors') or []}
        for cut in beat['planned_shots']:
            cancel_manager.check_cancelled()
            start, stop = float(cut['src_start']), float(cut['src_end'])
            when = float(cut['final_start_sec'])
            ids = cut.get('covered_shot_ids') or [cut['shot_id']]
            # A continuous take can contain several tagged shots. Keep the visible
            # intervals distinct for literal effects, without adding a transition.
            spans = []
            for sid in ids:
                for lo, hi in evidence.get(sid, {}).get('intervals') or ():
                    a, b = max(start, float(lo)), min(stop, float(hi))
                    if b - a > .001:
                        spans.append((a, b, sid))
            if not spans:
                sid = next((k for k in ids if start <= anchors.get(k, {}).get('source_sec', -1) < stop), ids[0])
                spans.append((start, stop, sid))
            cursor = start
            for a, b, sid in sorted(spans):
                a = max(a, cursor)
                if b <= a:
                    continue
                row, anchor = evidence.get(sid, {}), anchors.get(sid, {})
                point = anchor.get('source_sec')
                hit = point is not None and a <= point < b
                visual = ' '.join(str(row.get(k) or '') for k in ('subject', 'action', 'visual_summary')).strip()
                clips.append(dict(
                    start=when + (a - start) / speed, duration=(b - a) / speed,
                    src_start=a, src_end=b, source=src, shot_id=sid, beat_id=beat['beat_id'],
                    speech=[(x, y) for x, y in captions.get(src, ()) if x < b + .4 and y > a - .4],
                    action_story=True, continues_previous=bool(cut.get('continues_previous')) or cursor > start,
                    role=beat.get('role', ''), visual=visual, action=row.get('action') or '',
                    verified=bool(hit and (row.get('action') or row.get('visual_summary'))),
                    anchor_time=when + (point - start) / speed if hit else None,
                    anchor_phrase=anchor.get('keyword', '') if hit else ''))
                cursor = b
    return clips


def _read(track, count):
    return np.frombuffer(track.readframes(count), dtype='<i2').reshape(-1, 2).astype('f') / 32768.


def _open(stack, path):
    track = stack.enter_context(wave.open(str(path), 'rb'))
    if (track.getnchannels(), track.getframerate(), track.getsampwidth()) != (2, RATE, 2) or track.getnframes() == 0:
        raise ValueError('Lớp âm thanh Review AI không đúng định dạng.')
    return track


def _speech_curve(track):
    """10 ms look-ahead detector, with a short hold and slow release across syllables."""
    windows = []
    while True:
        cancel_manager.check_cancelled()
        block = _read(track, RATE * 8)
        if not len(block):
            break
        mono = np.mean(block ** 2, axis=1)
        windows.append(np.pad(mono, (0, -len(mono) % 441)).reshape(-1, 441).mean(1))
    energy = np.concatenate(windows)
    ref = 10 * math.log10(float(energy.mean()) + 1e-12)
    # Match the reference mix at normal narration volume, including quieter draft stems.
    adjust = float(np.clip(ref + 17.4, -60., 6.))
    detector = np.clip((10 * np.log10(energy + 1e-12) - adjust + 48) / 21, 0, 1)
    held = np.lib.stride_tricks.sliding_window_view(np.pad(detector, (10, 15)), 26).max(1)
    state, curve = 0., np.empty_like(held)
    for i, target in enumerate(held):
        state += (target - state) * (.22 if target > state else .047)
        curve[i] = state
    return np.convolve(np.pad(curve, (5, 5), mode='edge'), np.hanning(11) / 5, 'valid'), adjust


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _loop(score, indices):
    """Equal-power overlap for multi-minute reviews. The opening plays once at full length."""
    overlap = min(len(score) // 4, round(1.5 * RATE))
    stride = len(score) - overlap
    pos = indices % stride
    chunk = score[pos].copy()
    mask = (indices >= stride) & (pos < overlap)
    if np.any(mask):
        angle = pos[mask, None] / overlap * (np.pi / 2)
        chunk[mask] = score[pos[mask] + stride] * np.cos(angle) + chunk[mask] * np.sin(angle)
    return chunk


def _db(value):
    return 10. ** (value / 20.)


# Five arrangements of the same 32 bars at 120 BPM. Each asset has 0.5 s
# of real music wrapped around both edges to keep codec padding out of the loop.
_ACTION_LEVEL = {'mystery': .9, 'tension': 2.65, 'action': 3.5, 'climax': 4.1, 'release': -.8}
_PERIOD = 64 * RATE
_HANDLE = RATE // 2


def _arrangement(track, frame, count):
    """Read a common sample clock, blending across the encoder seam for 25 ms."""
    pos = frame % _PERIOD
    n = min(_PERIOD - pos, count)
    track.setpos(_HANDLE + pos)
    block = _read(track, n)
    overlap = RATE // 40
    first = max(0, _PERIOD - overlap - pos)
    if first < n:
        step = np.arange(pos + first, pos + n) - (_PERIOD - overlap)
        track.setpos(_HANDLE - overlap + int(step[0]))
        block[first:] += (_read(track, n - first) - block[first:]) * _smooth(step / overlap)[:, None]
    if n < count:
        track.setpos(_HANDLE)
        block = np.concatenate((block, _read(track, count - n)))
    return block


def _adaptive_score(stack, tmp, decode, cues):
    """Decode just the needed arrangements. Stream them on one clock across all edits."""
    tracks = {}
    for mood in dict.fromkeys(c['mood'] for c in cues):
        cancel_manager.check_cancelled()
        if mood not in _ACTION_LEVEL:
            raise ValueError('Nhịp nhạc Action Story không hợp lệ.')
        path = tmp / f'action_{mood}.wav'
        decode(SCORES / f'action_{mood}.ogg', path)
        track = _open(stack, path)
        if track.getnframes() < _HANDLE + _PERIOD or not np.any(_read(track, RATE)):
            raise ValueError(f'Nhạc Action Story bị thiếu hoặc trống ({mood}).')
        tracks[mood] = track
    # Place a downbeat at the first big turn. Keep every later layer in phase,
    # including across changes of mood, 4 s mixer blocks and the end of a loop.
    origin = round(RATE * next((c['start'] for c in cues if c['mood'] in ('action', 'climax')), 0.))
    edges = [round(c['start'] * RATE) for c in cues] + [round(cues[-1]['end'] * RATE)]
    widths = [0] + [min(round(.65 * RATE), (b-a)//2, (c-b)//2)
                    for a, b, c in zip(edges, edges[1:], edges[2:])] + [0]
    spans = [(edges[i], edges[i+1], widths[i], widths[i+1], c['mood']) for i, c in enumerate(cues)]

    def render(start, count):
        result = np.zeros((count, 2), dtype='f')
        for begin, end, fade_in, fade_out, mood in spans:
            lo, hi = max(start, begin - fade_in), min(start + count, end + fade_out)
            if hi <= lo:
                continue
            block = _arrangement(tracks[mood], lo - origin, hi - lo)
            # Matched stems share some instruments. Use a softer overlap than
            # equal-power and preserve the baked -20 dBFS RMS calibration.
            if fade_in and lo < begin + fade_in:
                n = min(hi, begin + fade_in) - lo
                block[:n] *= _smooth((np.arange(lo, lo+n) - begin + fade_in) / (2 * fade_in))[:, None] ** .68
            if fade_out and hi > end - fade_out:
                n = hi - max(lo, end - fade_out)
                block[-n:] *= _smooth((end + fade_out - np.arange(hi-n, hi)) / (2 * fade_out))[:, None] ** .68
            result[lo-start:hi-start] += block * _db(20. + _ACTION_LEVEL[mood])
        return result
    return render


def _compose(path, total, curve, adjust, score, trim, layers):
    # All layers share the exact same sample clock. Memory is bounded independently of video length.
    squares = dict.fromkeys([*layers, 'music', 'bed'], 0.)
    clock = np.arange(len(curve)) * 441
    with wave.open(str(path), 'wb') as out:
        out.setparams((2, 2, RATE, 0, 'NONE', 'not compressed'))
        for start in range(0, total, 4 * RATE):
            cancel_manager.check_cancelled()
            ix = np.arange(start, min(total, start + 4 * RATE))
            duck = np.interp(ix, clock, curve).astype('f')
            fade = _smooth(ix / (.07 * RATE)) * _smooth((total - ix - 1) / (.95 * RATE))
            gain = _db(adjust) * fade.astype('f')
            bed = np.zeros((len(ix), 2), dtype='f')
            if score is not None:
                if callable(score):
                    music = score(start, len(ix))
                else:
                    music = score[ix] if total <= len(score) else _loop(score, ix)
                music = music * (gain * _db(-27. + trim - 4.4 * duck))[:, None]
                squares['music'] += float((music ** 2).sum())
                bed += music
            for key, stream in layers.items():
                signal = _read(stream, len(ix))
                if len(signal) != len(ix):
                    raise ValueError('Lớp âm thanh Review AI bị thiếu mẫu.')
                db = 2.65 - 2.5 * duck if key == 'effects' else -6. * duck
                signal *= (gain * _db(db))[:, None]
                squares[key] += float((signal ** 2).sum())
                bed += signal
            np.clip(bed, -.94, .94, out=bed)
            squares['bed'] += float((bed ** 2).sum())
            out.writeframesraw(np.rint(bed * 32767).astype('<i2').tobytes())
    return {k: round(10 * math.log10(s / (total * 2)), 2) if s > 0 else None for k, s in squares.items()}


def mix_review(*, folder, voice, beats, catalog, source, analysis, captions, speed, options,
               original_pct, draft_only, run_ffmpeg, action_story=False):
    """Produce a ducked CapCut stem and/or a final AAC master. Never modify the ASR input."""
    folder, voice = Path(folder), Path(voice)
    mode = 'Action Story AI' if action_story else 'Review AI'
    profile = analysis.get('content_profile') or {}
    adaptive = action_story and options['style'] in ('auto', 'adaptive')
    style = 'adaptive' if adaptive else choose_score(options['style'], profile)
    report = dict(style=style, trim_db=options['trim_db'], effects_enabled=options['effects'],
                  original_pct=original_pct, source='local_synthesis', mixed=False)
    if style == 'off' and not options['effects'] and original_pct <= 0:
        atomic_write_json(folder / 'review_audio.json', report)
        return voice, '', report
    clips = (story_timeline(beats, source, captions, speed) if action_story else
             clip_timeline(beats, catalog, source, analysis, captions, speed))
    log.info(f'🎧 [{mode}] Phối nhạc %s, hiệu ứng %s, âm môi trường tối đa %g%%.',
             style, 'theo cảnh' if options['effects'] else 'tắt', original_pct)
    with TemporaryDirectory(prefix='mix_', dir=folder) as work:
        tmp = Path(work)

        def decode(src, dest):
            run_ffmpeg(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-i', str(src), '-map', '0:a:0',
                        '-ar', str(RATE), '-ac', '2', '-c:a', 'pcm_s16le', str(dest)], label='review_audio_decode')

        # AAC decoders can emit a final padded frame beyond the container duration.
        # Keep the published mix on the same timeline as the original ASR track.
        from core.voice_engine import probe_audio_duration
        dry_seconds = probe_audio_duration(voice)
        decode(voice, tmp / 'dry.wav')
        with ExitStack() as stack:
            dry = _open(stack, tmp / 'dry.wav')
            total = dry.getnframes()
            if dry_seconds > 0:
                total = min(total, max(1, round(dry_seconds * RATE)))
            duration = total / RATE
            curve, adjust = _speech_curve(dry)
            report.update(seconds=round(duration, 4), voice_adjust_db=round(adjust, 2), clip_count=len(clips))
            layers = {}
            score = None
            if adaptive:
                from core.action_music_plan import plan_music
                cues = plan_music(beats, clips, duration, profile)
                try:
                    score = _adaptive_score(stack, tmp, decode, cues)
                except InterruptedError:
                    raise
                except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
                    cancel_manager.check_cancelled()
                    style = choose_score('auto', profile)
                    report.update(style=style, fallback_from='adaptive')
                    log.warning('Action Story AI · Không đọc được nhạc theo cảnh (%s). Dùng bản %s.', exc, style)
                else:
                    report['cues'] = cues
                    log.info('🎼 Action Story AI · %d đoạn nhạc theo cảnh, %d bản phối.',
                             len(cues), len({c['mood'] for c in cues}))
            if score is None and style != 'off':
                decode(SCORES / (style + '.ogg'), tmp / 'score.wav')
                stream = _open(stack, tmp / 'score.wav')
                score = _read(stream, stream.getnframes())
                rms = float(np.sqrt(np.mean(score ** 2)))
                if rms < 1e-5:
                    raise ValueError('Bản nhạc nền bị trống.')
                score /= rms
            if options['effects']:
                from core.review_scene_fx import build_effects
                report['effects'] = build_effects(tmp / 'fx.wav', clips, duration)
                layers['effects'] = _open(stack, tmp / 'fx.wav')
            if original_pct > 0:
                from core.review_ambience import build_ambience
                report['ambience'] = build_ambience(tmp / 'room.wav', clips, duration, original_pct)
                layers['ambience'] = _open(stack, tmp / 'room.wav')
            levels = _compose(tmp / 'bed.wav', total, curve, adjust, score, options['trim_db'], layers)
            report['rms_dbfs'] = levels
        if levels['bed'] is None:
            log.info('Không có âm thanh phụ phù hợp. Giữ nguyên giọng đọc.')
            atomic_write_json(folder / 'review_audio.json', report)
            return voice, '', report
        bed = folder / 'review_bed.wav'
        (tmp / 'bed.wav').replace(bed)
        final = voice
        if not draft_only:
            final = folder / 'review_mix.m4a'
            run_ffmpeg(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-i', str(voice), '-i', str(bed),
                        '-filter_complex', '[0:a]aresample=48000[vox];[1:a]aresample=48000[bg];'
                        '[vox][bg]amix=inputs=2:duration=first:normalize=0,volume=-0.55dB,'
                        'alimiter=limit=0.824:attack=5:release=85:level=0:latency=1[out]',
                        '-map', '[out]', '-t', f'{duration:.7f}', '-ar', '48000', '-ac', '2', '-c:a', 'aac', '-b:a', '256k',
                        str(tmp / 'mix.m4a')], label='review_audio_mix')
            (tmp / 'mix.m4a').replace(final)
        report['mixed'] = True
        atomic_write_json(folder / 'review_audio.json', report)
        log.info(f'🎧 [{mode}] Đã phối nền %s, %d hiệu ứng, %.1fs âm môi trường đã lọc giọng.',
                 style, (report.get('effects') or {}).get('event_count', 0),
                 (report.get('ambience') or {}).get('active_sec', 0.))
        return final, str(bed), report
