"""Build a quiet source-ambience stem for narrated Review AI shots only.

Both captions and local voice detection can veto audio. Never fall back to the
unfiltered source track when the detector or a source file is unavailable.
"""
from __future__ import annotations

from functools import partial
import logging
import math
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from core import cancel_manager

log = logging.getLogger('ReviewAmbience')
_RATE = 44_100
_DECODE = 48_000
_VAD = 16_000
_MAX_SECONDS = 16
_MIN_ROOM = .32


def _load_detector():
    # faster-whisper ships its ONNX model and explicitly selects CPUExecutionProvider.
    from faster_whisper.vad import VadOptions, get_speech_timestamps, get_vad_model
    get_vad_model()
    options = VadOptions(threshold=.21, min_speech_duration_ms=0,
                         min_silence_duration_ms=440, speech_pad_ms=390)
    return partial(get_speech_timestamps, vad_options=options)


def _decode(path, start, length):
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror', '-ss', f'{start:.7f}',
           '-i', str(path), '-t', f'{length:.7f}', '-map', '0:a:0', '-vn', '-ac', '2',
           '-ar', str(_DECODE), '-af', 'highpass=f=43,lowpass=f=7800', '-f', 'f32le', 'pipe:1']
    cancel_manager.check_cancelled()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
        cancel_manager.register_proc(proc)
        try:
            try:
                data, _ = proc.communicate(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
        finally:
            cancel_manager.unregister_proc(proc)
    cancel_manager.check_cancelled()
    if proc.returncode or not data:
        raise ValueError('No source audio')
    pcm = np.frombuffer(data, dtype='<f4').reshape(-1, 2)
    if not np.isfinite(pcm).all():
        raise ValueError('Invalid source audio')
    return pcm


def _voices(pcm, offset, detect):
    # Detect before retiming. Check the channels separately so panned and
    # phase-inverted dialogue cannot disappear in a stereo-to-mono downmix.
    samples = pcm[:len(pcm) // 3 * 3].reshape(-1, 3, 2).mean(axis=1)
    channels = 1 if np.array_equal(samples[:, 0], samples[:, 1]) else 2
    spans = []
    for c in range(channels):
        cancel_manager.check_cancelled()
        audio = samples[:, c]
        # Give quiet voices the same opportunity to trigger the veto as loud ones.
        # The recovered gain is applied to the detector only, never to the mix.
        block = _VAD // 2
        energy = np.pad(audio, (0, -len(audio) % block)).reshape(-1, block)
        level = np.sqrt(np.mean(energy ** 2, axis=1))
        gain = np.clip(.105 / np.maximum(level, 1e-6), .25, 128.)
        normalized = np.clip(audio * np.repeat(gain, block)[:len(audio)], -.98, .98)
        for item in detect(normalized):
            a, b = int(item['start']), int(item['end'])
            if not 0 <= a < b <= len(audio):
                raise ValueError('Invalid speech timestamps')
            spans.append((offset + a / _VAD, offset + b / _VAD))
    return spans


def _available(start, end, veto):
    cursor = start
    for a, b in sorted(veto):
        if a >= end:
            break
        if a - cursor >= _MIN_ROOM:
            yield cursor, a
        cursor = max(cursor, b)
    if end - cursor >= _MIN_ROOM:
        yield cursor, end


def _captions(clip):
    intervals = []
    for item in clip.get('speech') or ():
        a, b = map(float, item)
        if not math.isfinite(a) or not math.isfinite(b) or b <= a:
            raise ValueError('Invalid caption timestamps')
        intervals.append((a - .28, b + .40))
    return intervals


def _room(pcm, offset, start, step, count, windows, level):
    """Resample only allowed source intervals. Never interpolate across a veto."""
    result = np.zeros((count, 2), dtype='<i2')
    used = 0
    for a, b in windows:
        left = max(0, math.ceil((a - start) / step))
        right = min(count, math.floor((b - start) / step))
        if right - left < 2:
            continue
        pos = (start - offset + np.arange(left, right) * step) * _DECODE
        idx = np.clip(pos.astype(np.intp), 0, len(pcm) - 2)
        frac = np.clip(pos - idx, 0, 1).astype(np.float32)[:, None]
        block = pcm[idx] * (1. - frac) + pcm[idx + 1] * frac
        rms = float(np.sqrt(np.mean(block ** 2)))
        if rms < .0003:
            continue
        # 15% nominal gives at most -32 dBFS RMS. Cap peaks and boosts, even at 100%.
        gain = min(2. * level, min(.17 * level, .056) / rms, .17 / float(np.max(np.abs(block))))
        if gain * rms < .00018:
            continue
        edge = min(round(.08 * _RATE), len(block) // 2)
        fade = np.linspace(0., 1., edge, dtype=np.float32)[:, None]
        block[:edge] *= fade
        block[-edge:] *= fade[::-1]
        result[left:right] = np.rint(block * (gain * 32767))
        used += len(block)
    return result, used


def _silence(out, count):
    while count > 0:
        cancel_manager.check_cancelled()
        frames = min(_RATE, count)
        out.writeframesraw(bytes(frames * 4))
        count -= frames


def build_ambience(dest: Path, clips: list[dict], duration: float, volume_pct: float) -> dict:
    """Write a stereo signed-16-bit WAV in final output time and return mix statistics.

    Each shot gives final start/duration, source path, src_start/src_end and a
    list of (start, end) subtitle times in seconds on that source's clock.
    Unlisted regions (including dedicated dialogue inserts) stay silent.
    """
    cancel_manager.check_cancelled()
    dest = Path(dest)
    total = round(float(duration) * _RATE)
    if not 0 < total <= (2**32 - 64) // 4:
        raise ValueError('Invalid ambience duration')
    level = max(0., min(float(volume_pct) / 100., 1.))
    report = dict(vad='not_needed', clips_used=0, clips_failed=0, active_sec=0.,
                  caption_muted=0, voice_muted=0)
    cursor = active = 0
    detect = None
    failed_sources = set()
    ordered = sorted(clips, key=lambda c: float(c['start'])) if level else []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='ambience_') as temp:
        stage = Path(temp) / 'bed.wav'
        with wave.open(str(stage), 'wb') as out:
            out.setparams((2, 2, _RATE, total, 'NONE', 'not compressed'))
            for clip in ordered:
                cancel_manager.check_cancelled()
                origin = round(float(clip['start']) * _RATE)
                stop = round((float(clip['start']) + float(clip['duration'])) * _RATE)
                lo, hi = max(cursor, origin), min(stop, total)
                if lo >= hi:
                    continue
                path = Path(clip['source'])
                if path in failed_sources or not path.is_file():
                    report['clips_failed'] += 1
                    continue
                try:
                    t0, t1 = float(clip['src_start']), float(clip['src_end'])
                    if not 0 <= t0 < t1 or not math.isfinite(t1):
                        raise ValueError('Invalid source window')
                    captions = _captions(clip)
                except (TypeError, ValueError, KeyError):
                    report['clips_failed'] += 1
                    continue
                if not any(_available(t0, t1, captions)):
                    report['caption_muted'] += 1
                    continue
                if detect is None:
                    try:
                        detect = _load_detector()
                        report['vad'] = 'silero_cpu'
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        report['vad'] = 'unavailable'
                        log.warning('Không kiểm tra được giọng gốc. Tắt âm môi trường (%s).', type(exc).__name__)
                        break
                step = (t1 - t0) / (stop - origin)
                size = max(1, int(_MAX_SECONDS / max(step, 1. / _RATE)))
                previous = active
                for first in range(lo, hi, size):
                    cancel_manager.check_cancelled()
                    count = min(size, hi - first)
                    a = t0 + (first - origin) * step
                    b = a + count * step
                    if not any(_available(a, b, captions)):
                        continue
                    # Include context around cuts to catch syllables spanning the boundary.
                    offset = max(0., a - .8)
                    try:
                        pcm = _decode(path, offset, b - offset + .8)
                        if len(pcm) < 3 or np.max(np.abs(pcm)) < .0003:
                            continue
                        speech = _voices(pcm, offset, detect)
                        end = min(b, offset + (len(pcm) - 1) / _DECODE)
                        windows = list(_available(a, end, captions + speech))
                        if speech and not windows:
                            report['voice_muted'] += 1
                        block, used = _room(pcm, offset, a, step, count, windows, level)
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        log.warning('Bỏ qua âm gốc chưa xác minh được (%s).', type(exc).__name__)
                        report['clips_failed'] += 1
                        failed_sources.add(path)
                        break
                    if used:
                        _silence(out, first - cursor)
                        out.writeframesraw(block.tobytes())
                        cursor = first + count
                        active += used
                if active > previous:
                    report['clips_used'] += 1
            _silence(out, total - cursor)
        cancel_manager.check_cancelled()
        stage.replace(dest)
    report['active_sec'] = round(active / _RATE, 3)
    return report
