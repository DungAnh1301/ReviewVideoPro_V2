"""Quiet, synthetic sound effects keyed to the final edit. No samples or network."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import wave

import numpy as np

from core import cancel_manager

_SR = 44100
_TAU = 2 * np.pi


def _motion(visual: str) -> str:
    """Use only visible evidence for literal sounds, never the topic of the narration."""
    if not visual or re.search(r'\b(?:no|without|absent|neither|not|wreckage|silent|không)\b', visual):
        return ''
    flat = re.search(r'\b(?:illustrat\w*|map|screens?|logos?|diagram|posters?|photo\w*|icons?|'
                     r'models?|toys?|paintings?|drawings?|graphics?|animation|animated|đồ họa|tranh)\b', visual)
    if flat:
        # A motion can follow a graphic within a single overview description.
        parts = re.split(r'\b(?:followed by|then|sau đó)\b', visual)
        if len(parts) > 1:
            return _motion(parts[-1].strip())
        if not re.search(r'\b(?:footage shows|intercut with|fades into)\b', visual):
            return ''
        visual = re.split(r'\b(?:intercut with|fades into|while an animation)\b', visual)[0]
    if re.search(r'\b(?:aircraft|airplanes?|aeroplanes?|jets?|planes?|airliners?|máy bay)\b', visual):
        if re.search(r'\b(?:parked|stored|grounded|stationary|crash\w*|đỗ)\b', visual):
            return ''
        if re.search(r'\b(?:tak(?:e|es|ing)[ -]?off|lift\w* off|nose[ -](?:raised|up)|climb\w*|cất cánh)\b', visual):
            return 'aircraft_takeoff'
        if re.search(r'\b(?:flies|flying|in flight|passes|flyby|airborne|upward angle|bay qua)\b', visual):
            return 'aircraft_pass'
        if re.search(r'\b(?:taxi\w*|runway|landing gear|approach\w*|roll\w*|đường băng|lăn bánh)\b', visual):
            return 'aircraft_taxi'
    if re.search(r'\b(?:cars?|truck|motorcycle|motorbike|train|xe máy|ô tô|tàu hỏa)\b', visual) and re.search(
            r'\b(?:driv\w+|passes|racing|accelerat\w+|speeding|in motion|chạy qua|tăng tốc)\b', visual):
        return 'vehicle'
    if re.search(r'\b(?:raining|heavy rain|rain falls|raindrops|mưa rơi|mưa lớn)\b', visual):
        return 'rain'
    if re.search(r'\b(?:breaking waves|waves (?:break\w*|crash\w*|wash\w*|roll\w*)|waterfall|sóng biển|thác nước)\b', visual):
        return 'water'
    return ''


def _story_motion(description: str) -> str:
    """Only action evidence can trigger literal foley. A closed door or actor by it is silent."""
    text = description.lower().replace('’', "'")
    if re.search(r"\b(?:no|not|never|without|doesn't|isn't|don't|can't|almost|tries to|about to|"
                 r"stops? (?:walking|moving)|không|chưa|sắp|định|chuẩn bị|ngừng|dừng bước|"
                 r"(?:stone|concrete|wooden|on|the) steps|photo|illustration|poster|diagram|tranh|ảnh chụp)\b", text):
        return ''
    if re.search(r'\b(?:(?:closes?|closing|shuts?|shutting|slams?|slamming) (?:\w+ ){0,4}door|'
                 r'door (?:swings shut|slams|closes|shuts)|(?:pulls?|pushes?) (?:\w+ ){0,4}door (?:closed|shut)|'
                 r'đóng (?:sầm |lại )?cửa|(?:đẩy|kéo) (?:cánh )?cửa (?:xe )?đóng|cửa (?:xe )?khép lại)\b', text):
        return 'door_close'
    if re.search(r'\b(?:walks?|walking(?! (?:stick|cane|boots|shoes|path|trail))|marche[sd]|marching|strides|striding|'
                 r'backs away|(?:steps?|stepping) (?:in|up|back|out|forward|closer?|toward|away|aside)|'
                 r'takes? (?:a |two |three )?steps?|bước (?:ra|vào|đến|tới|lên|đi|lùi|sát|qua|lại)|'
                 r'đi (?:bộ|ngang|về phía|tới|lại gần|theo sau)|tiến (?:sát|gần|lại)|lùi (?:lại|xa|về sau))\b', text):
        return 'footsteps'
    return ''


def _plan(clips, duration):
    rows = []
    for clip in clips:
        cancel_manager.check_cancelled()
        start = float(clip['start'])
        end = min(duration, start + float(clip['duration']))
        start = max(0., start)
        if end - start >= .08:
            rows.append((start, end, str(clip.get('visual') or '').lower().strip(), clip))
    rows.sort(key=lambda row: row[0])
    events = []
    last_cut = last_accent = last_foley = -10.
    for i, (start, end, visual, clip) in enumerate(rows):
        cancel_manager.check_cancelled()
        length = end - start
        sid = str(clip.get('shot_id') or '')
        beat = clip.get('beat_id')
        anchor = clip.get('anchor_time')
        anchored = anchor is not None and start <= float(anchor) < end - .025
        role = clip.get('role')

        def add(kind, when, seconds, level):
            seconds = min(seconds, end - when)
            if seconds >= .055:
                events.append(dict(kind=kind, time=round(when, 5), duration=round(seconds, 5),
                                   level_db=level, shot_id=sid, beat_id=beat))

        # Final timing anchors refer to a spoken action. Do not sync a step to
        # an unrelated gesture or turn a door opening into a door closing.
        story = bool(clip.get('action_story'))
        if story and length >= .55 and start - last_foley >= 3.5:
            action = str(clip.get('action') or '')
            kind = _story_motion(visual if action.lower() in visual else f'{action} {visual}')
            if kind:
                matched = anchored and _story_motion(str(clip.get('anchor_phrase') or '')) == kind
                width = min(.92 if kind == 'footsteps' else .52, length)
                # A closing latch usually falls near the end of a shot. Steps
                # leading up to a non-movement anchor belong near its start.
                if matched:
                    onset = float(anchor) - (.08 if kind == 'footsteps' else .18)
                elif kind == 'door_close':
                    onset = start + .76*length - .18
                else:
                    onset = start + min(.4, .10*length)
                onset = max(start, min(end - (.30 if matched else width), onset))
                add(kind, onset, width, -33 if matched else -35)
                last_foley = last_accent = onset
                continue  # Never layer a swish or a generic impact over the action.

        # No transition over a gap reserved for a quote, a cold open, or silence.
        if i and not clip.get('continues_previous') and length > .45 and start - last_cut >= 2.35:
            prev_start, prev_end, _, prev = rows[i-1]
            if (abs(start - prev_end) < .045 and start - prev_start > .4 and
                    (sid != prev.get('shot_id') or beat != prev.get('beat_id'))):
                half = min(.41, length * .4, (start - prev_start) * .4)
                add('swish', start - half, 2 * half, -35 if beat != prev.get('beat_id') else -38)
                last_cut = start

        # A group description can span multiple shots. Trigger the motion only once.
        if 'fades into' in visual:
            repeated = i > 0 and visual == rows[i-1][2] and abs(start - rows[i-1][1]) < .05
        else:
            repeated = i+1 < len(rows) and visual == rows[i+1][2] and abs(end - rows[i+1][0]) < .05
        motion = _motion(visual) if not repeated and length >= .75 and start - last_foley >= 2.7 else ''
        if story and motion == 'vehicle' and not re.search(
                r'\b(?:drives?|driving|racing|accelerat\w+|speeding|in motion|chạy qua|tăng tốc)\b', visual):
            # A person walking past a car or standing at the driver door is not a moving vehicle.
            motion = ''
        if motion:
            width = min(4.4, length)
            onset = min(end - width, max(start, float(anchor) - width * .55)) if anchored else start + (length-width)/2
            level = {'aircraft_takeoff': -30, 'aircraft_pass': -29, 'aircraft_taxi': -34,
                     'vehicle': -34, 'water': -36, 'rain': -37}[motion]
            add(motion, onset, width, level if clip.get('verified', True) else min(level, -35))
            last_foley = onset

        if anchored and float(anchor) - last_accent > 1.35:
            add('impact', float(anchor), 1.55, -30 if role in ('hook', 'payoff', 'climax') else -32)
            last_accent = float(anchor)
        elif length > .5 and start - last_accent > 1.9 and re.search(
                r'\b(?:numbers?|count|labels?|counter|timeline|press release|browser|screen|appears?|'
                r'typing|taps?|clicks?|graphics?|icons?|chữ|màn hình|đồ họa)\b', visual):
            when = start + min(.31, .17 * length)
            add('tick', when, .35, -36)
            last_accent = when
        elif role in ('hook', 'payoff', 'climax') and start - last_accent > 4. and length > .8:
            when = start + min(.5, .2 * length)
            add('impact', when, 1.5, -33)
            last_accent = when
    return sorted(events, key=lambda e: e['time'])


def _smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def _render(event, rng):
    n = round(event['duration'] * _SR)
    t = np.arange(n) / _SR
    u = t / t[-1]
    kind = event['kind']
    pan = rng.choice((-.42, .42))

    def noise(lo, hi, tilt=0.):
        cancel_manager.check_cancelled()
        size = 1 << (n-1).bit_length()
        f = np.fft.rfftfreq(size, 1/_SR)
        f[0] = .1
        shape = (f/1000)**tilt / np.sqrt((1+(lo/f)**6)*(1+(f/hi)**8))
        shape[0] = 0.
        wavelet = np.fft.irfft((rng.normal(size=f.size)+1j*rng.normal(size=f.size))*shape)[:n]
        return wavelet / np.sqrt(np.mean(wavelet**2) + 1e-14)

    attack, release = .008, .055
    if kind == 'swish':
        signal = (.77*noise(80, 460, -.32) + (.15+.43*u)*noise(460, 3050, -.67)) * np.sin(np.pi*u)**2
        pan = pan * (2*u-1)
    elif kind == 'footsteps':
        # Broad heel pressure, then the quieter textured roll of the sole.
        # A soft attack and low-passed noise avoid sharp, gun-like impulses.
        def step(offset):
            heel = np.exp(-((t-offset-.075)/.043)**2)
            toe = np.exp(-((t-offset-.162)/.068)**2)
            return (.78*heel+.30*toe)*noise(72, 235, -.18) + .29*toe*noise(290, 1750, -.45)

        signal = step(0.)
        if t[-1] >= .65:
            signal += .81*step(min(.49, t[-1]-.24))
        pan *= .26
    elif kind == 'door_close':
        # Soft panel movement, muted latch and a short resonant finish.
        travel = np.exp(-((t-.10)/.075)**2)
        contact = np.exp(-((t-.18)/.032)**2)
        tail = np.exp(-((t-.218)/.083)**2)
        signal = .28*travel*noise(135, 670, -.3) + .30*contact*noise(320, 1540, -.5)
        signal += (.69*contact+.39*tail)*noise(53, 197) + .28*tail*np.sin(_TAU*102*t)
        pan *= .35
    elif kind == 'impact':
        attack = .0022
        signal = (.38*noise(43, 165) + np.sin(_TAU*55*t))*np.exp(-t*2.75)
        pan = 0.
    elif kind == 'tick':
        attack = .0012
        signal = noise(260, 4300, -.41)*np.exp(-90*t)
        signal += .66*np.sin(_TAU*(183*t+.94*(1-np.exp(-116*t))))*np.exp(-21*t)
    elif kind in ('water', 'rain'):
        attack, release = .36, .51
        signal = (.7*noise(110, 1150, -.45) + .45*noise(1300, 6700, -.54))
        signal *= (.59 + .41*np.sin(np.pi*u)**2) if kind == 'water' else 1. + .14*noise(3, 38)
        pan = .16 * np.sin(2*np.pi*u)
    else:
        # A passing engine drops in pitch. A climbing engine rises under load.
        fly = kind == 'aircraft_pass'
        attack, release = (.18 if fly else .31), .32
        up, down = _smooth(u/.59), _smooth((u-.59)/.41)
        if fly:
            freq = 106+5*up-25*_smooth(((u-.59)*t[-1]+.42)/.81)
        elif kind == 'aircraft_takeoff':
            freq = 85+17*up-3*down
        elif kind == 'vehicle':
            freq = 54+26*up-11*down
        else:
            freq = 76+5*up-6*down
        phase = _TAU/_SR*np.cumsum(freq+.32*np.sin(t*_TAU*1.9)+.23*np.sin(t*_TAU*4.84))
        fan = .167*np.sin(phase)+.137*np.sin(phase*2.032)+.092*np.sin(phase*3.002)
        if kind != 'vehicle':
            fan += .065*np.sin(phase*6.08)+.057*np.sin(phase*10.12)+.029*np.sin(phase*14.97)
        rumble = .7*noise(40, 205, -.24)+.56*noise(140, 1230 if fly else 850, -.64)+.172*noise(850, 5700, -.63)
        signal = rumble*np.clip(1+noise(1.2, 14)*.081, .74, 1.28) + fan*(.8+.24*up)
        signal *= .25+.75*up-.68*down
        pan = pan*(2*_smooth((u-.08)/.86)-1)
    signal *= 10**(event['level_db']/20) * _smooth(t/attack) * _smooth((t[-1]-t)/release)
    return np.column_stack((signal*np.sqrt(1-pan), signal*np.sqrt(1+pan))).astype('f')


def build_effects(dest: Path, clips: list[dict], duration: float) -> dict:
    """Stream stereo PCM in one-second blocks. All times are on the final video clock."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Thời lượng hiệu ứng âm thanh không hợp lệ.')
    cancel_manager.check_cancelled()
    events = _plan(clips, duration)
    frames = round(duration * _SR)
    rng = np.random.default_rng(401971)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='review_fx_', dir=dest.parent) as tmp:
        pending = Path(tmp) / 'effects.wav'
        with wave.open(str(pending), 'wb') as f:
            f.setparams((2, 2, _SR, frames, 'NONE', 'not compressed'))
            index = 0
            active = []
            for start in range(0, frames, _SR):
                cancel_manager.check_cancelled()
                end = min(frames, start + _SR)
                block = np.zeros((end-start, 2), 'f')
                while index < len(events) and round(events[index]['time']*_SR) < end:
                    event = events[index]
                    active.append((round(event['time']*_SR), _render(event, rng)))
                    index += 1
                for pos, audio in active:
                    a, z = max(start, pos), min(end, pos+len(audio))
                    block[a-start:z-start] += audio[a-pos:z-pos]
                active = [(pos, audio) for pos, audio in active if pos + len(audio) > end]
                f.writeframesraw(np.rint(np.clip(block, -1., 1.)*32767).astype('<i2').tobytes())
        cancel_manager.check_cancelled()
        pending.replace(dest)
    return {'events': events, 'counts': dict(Counter(e['kind'] for e in events)), 'event_count': len(events)}
