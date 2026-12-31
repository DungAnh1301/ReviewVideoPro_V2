"""Choose one brief original-audio opening on source-safe boundaries."""
from __future__ import annotations

import math


def choose_opening_hook(candidates, body, atoms, duration, speed, shots=(), blocked_indices=()):
    """Return (resolved segment, used_fallback), without modifying the body.

    AI candidates take precedence. If a response omits its hook, reuse a later
    scene selected by the director. Speech is never truncated to meet a length.
    """
    if not body or not atoms:
        return None, False
    limit = float(duration)
    rate = max(.5, min(2., float(speed)))
    first = min(float(s['src_start']) for s in body)
    earliest = first + min(3. * rate, max(1., (limit - first) * .08))
    blocked = set(blocked_indices)
    minimum, preferred, maximum = 3. * rate, 7. * rate, 14. * rate

    def window(segment):
        try:
            lo, hi = float(segment['src_start']), float(segment['src_end'])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(lo) or not math.isfinite(hi):
            return None
        lo, hi = max(0., lo, earliest), min(limit, hi)
        if hi - lo < minimum:
            return None
        source = segment.get('source_id', 'V1')
        rows = [a for a in atoms if a.get('source_id', 'V1') == source
                and a['safe_out'] > lo and a['safe_in'] < hi]
        if not rows:
            return None
        speech = [a for a in rows if a.get('kind') == 'speech']

        def clean(start, end):
            # Padding may overlap a nearby cue. Its actual spoken interval is
            # protected even when an AI proposal has raw timestamp boundaries.
            for a in rows:
                if a['index'] in blocked and a['safe_in'] < end and a['safe_out'] > start:
                    return False
            return not any(a['start'] + .02 < start < a['end'] - .02
                           or a['start'] + .02 < end < a['end'] - .02 for a in speech)

        # Retain a valid AI-selected excerpt exactly.
        choices = []
        if minimum <= hi - lo <= maximum and clean(lo, hi):
            choices.append((0., lo, hi))
        starts = sorted({float(a['safe_in']) for a in rows if lo <= a['safe_in'] < hi})
        ends = sorted({float(a['safe_out']) for a in rows if lo < a['safe_out'] <= hi})
        # Visual-only atoms can be much longer than a hook. Prefer scene cuts,
        # and allow an excerpt inside a continuous silent take.
        if not speech:
            starts = sorted({lo, *[float(s['start']) for s in shots
                                  if lo <= float(s.get('start', -1)) < hi]})
            ends = sorted({hi, *[float(s['end']) for s in shots
                                 if lo < float(s.get('end', -1)) <= hi]})
            ends = sorted({*ends, *[min(hi, start + preferred) for start in starts]})
        for start in starts:
            for end in ends:
                if end - start > maximum:
                    break
                if end - start < minimum or not clean(start, end):
                    continue
                seconds = (end - start) / rate
                cost = 1. + abs(end - start - preferred) + (0. if 5. <= seconds <= 10. else preferred)
                choices.append((cost, start, end))
        if not choices:
            return None
        _, start, end = min(choices)
        covered = [a for a in rows if a['safe_in'] < end and a['safe_out'] > start]
        return dict(source_id=source, start_idx=covered[0]['index'], end_idx=covered[-1]['index'],
                    src_start=round(start, 3), src_end=round(end, 3), role='hook_flash',
                    summary=str(segment.get('summary') or 'Opening preview from a selected story scene'))

    for candidate in candidates:
        hook = window(candidate)
        if hook:
            return hook, False

    ranked = sorted(body, key=lambda s: (s.get('role') == 'climax_scene',
                    s.get('role') != 'resolution', float(s['src_start']) >= limit * .25), reverse=True)
    for segment in ranked:
        if segment.get('role') == 'resolution':
            continue
        hook = window(segment)
        if hook:
            return hook, True
    return None, False
