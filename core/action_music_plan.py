"""Plan one continuous instrumental arc on the locked Action Story playback clock."""
from __future__ import annotations

import math
import re


# Use the visible action field, never dialogue, anchor keywords or a predicted event.
_HYPOTHETICAL = re.compile(
    r"\b(?:no|not|never|neither|without|\w+n['’]t|would|might|threat\w*|"
    r"talk\w*|speak\w*|discuss\w*|say\w*|mentions?|suggest\w*|asks?|pretend\w*|about|"
    r"ready to|avoid\w*|prepar\w* to|dares?|wants? to|refus\w*|không|chưa|chẳng|dọa|nói|kể về|nhắc đến|định|sắp)\b")
_MOTION = re.compile(
    r'\b(?:chas(?:es?|ing)|pursu(?:es?|ing)|sprints?|sprinting|runs? after|runs? away|speeds? away|'
    r'racing past|accelerat(?:es?|ing)|fights?|fighting|punch(?:es|ing)|kicks?|kicking|'
    r'brawl(?:s|ing)?|tackl(?:es?|ing)|swings? (?:a |his |her )?fist|crash(?:es|ing)|'
    r'rượt đuổi|đuổi theo|truy đuổi|chạy trốn|chạy nước rút|tăng tốc|lao vào|đánh nhau|'
    r'ẩu đả|tung (?:cú )?(?:đấm|đá)|đấm vào|vật ngã|va chạm)\b')
_SHOWDOWN = re.compile(
    r'\b(?:standoff|nose to nose|chest to chest|squares? up|guard stance|rais\w* (?:both )?fists?|'
    r'lean\w* in aggressively|fac(?:e|ing) off|đối đầu|giáp mặt|giơ (?:hai )?nắm tay|thủ thế)\b')
_TENSION = re.compile(
    r'\b(?:argu\w*|confront\w*|yell\w*|shout\w*|threaten\w*|struggl\w*|blocked|'
    r'tense|cãi (?:nhau|vã)|tranh cãi|quát|hét|căng thẳng|đe dọa|giằng co|chặn đường)\b')
_RESULT = re.compile(
    r'\b(?:rips? .{0,30}in half|tears? .{0,30}(?:in half|apart)|bursts? open|cross\w* (?:the )?finish line|'
    r'scores? (?:a |the )?goal|xé (?:đôi|rách)|về đích|ghi bàn)\b')
_EASE = re.compile(
    r'\b(?:walks? away|backs? away|drives? (?:away|off)|calms? down|shakes? hands|hugs?|'
    r'bước đi|lùi xa|rời (?:đi|khỏi)|lái xe đi|bắt tay|bình tĩnh lại)\b')


def _mood(role, shots, previous, calm):
    visible = [str(s.get('action') or s.get('visual') or '').lower().replace('-', ' ') for s in shots]
    # Separate clauses so "talks about a fight" cannot trigger percussion.
    seen = [c for text in visible for c in re.split(r'[.;,!?]', text) if not _HYPOTHETICAL.search(c)]
    if any(_MOTION.search(c) for c in seen):
        return 'climax' if role in ('climax', 'payoff') else 'action'
    if role == 'hook':
        return 'mystery'
    if any(_RESULT.search(c) for c in seen):
        return 'climax'
    if any(_SHOWDOWN.search(c) for c in seen):
        return 'climax' if previous in ('tension', 'action', 'climax') else 'tension'
    if role in ('payoff', 'ending', 'resolution') or any(_EASE.search(c) for c in seen):
        return 'release'
    if any(_TENSION.search(c) for c in seen) or (role == 'obstacle' and not calm):
        return 'tension'
    return 'mystery'


def plan_music(beats, clips, duration, profile=None):
    """Coalesce adjacent beats. Do not divide by speed again or score unused evidence."""
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        return []
    tone = ' '.join(str((profile or {}).get(k, '')) for k in ('detected_genre', 'recommended_tone'))
    calm = bool(re.search(r'\b(?:calm|peaceful|nature|somber|meditative|asmr|thư giãn|trầm lắng)\b', tone, re.I))
    by_id = {b['beat_id']: b for b in beats if 'beat_id' in b}
    groups = {}
    for shot in clips:
        start = shot.get('start')
        if start is not None and 0 <= start < duration:
            groups.setdefault(shot.get('beat_id', ('shot', start)), []).append(shot)
    rows = []
    for bid in dict.fromkeys([*by_id, *groups]):
        beat, shots = by_id.get(bid, {}), groups.get(bid, [])
        start = beat.get('final_start_sec')
        if start is None:
            start = min((s['start'] for s in shots), default=duration)
        if 0 <= start < duration:
            role = beat.get('role') or (shots and shots[0].get('role')) or ''
            rows.append((float(start), role, shots))
    cues = []
    rows.sort(key=lambda row: row[0])
    active = ('tension', 'action', 'climax')
    for i, (start, role, shots) in enumerate(rows):
        previous = cues[-1]['mood'] if cues else None
        mood = _mood(role, shots, previous, calm)
        # Carry the pulse over a short cutaway in an ongoing confrontation.
        if (previous in active and mood == 'mystery'
                and i + 1 < len(rows) and rows[i + 1][0] - start < 5
                and _mood(*rows[i + 1][1:], previous, calm) in active):
            continue
        if previous == mood:
            continue
        if cues:
            if start <= cues[-1]['start']:
                continue
            cues[-1]['end'] = start
        cues.append(dict(start=start if cues else 0., end=duration, mood=mood))
    if not cues:
        return [dict(start=0., end=duration, mood='mystery')]
    return cues
