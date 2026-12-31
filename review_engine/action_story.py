"""Plan the entire series, measure each line, then render independent Action Story masters."""
from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path

from core.action_story_output import ActionStoryRevisionRequired, action_settings, settings_key, verify_action_mp4
from core.cancel_manager import check_cancelled
from core.config_manager import atomic_write_json
from core.source_language import allow_subtitles, language_code, source_language
from core.voice_engine import VoiceEngine
from core.review_soundtrack import story_settings
from review_engine.action_story_feedback import Feedback, join_feedback, prompt_text
from review_engine.action_story_planner import ActionStoryPlanner, StoryTimingError, rejected_visual_beats, timing_key
from review_engine.action_story_source import (
    EVIDENCE_VERSION, StoryAnchorError, analyze_source, refine_anchors, verify_alternate_angles,
)
from review_engine.action_story_voice import choose_voice, record_part
from review_engine.beat_locked_editor import (
    ActionStoryTimelineError, BeatLockedEditor, plan_action_story_timeline, story_anchor_issues,
)
from review_engine.form_manager import load_form
from review_engine.title_hook_ai import generate_viral_post_pack

log = logging.getLogger(__name__)
_MAX_REPAIR_ROUNDS = 6  # Per stage, even if each rewrite introduces a different failing beat.


def _intervals(part):
    return [(s['src_start'], s['src_end']) for beat in part['beats'] for s in beat['planned_shots']]


def _master_ready(part, path: Path, audio_mix: dict) -> bool:
    return (part.get('audio_mix') == audio_mix and part.get('output_mp4') == str(path) and path.is_file()
            and part.get('master_stamp') == [path.stat().st_size, path.stat().st_mtime_ns])


def _prepare_post(pipe, part, media, folder, *, refresh=False) -> bool:
    language = source_language(media)
    title = str(media.get('title') or '').strip() or Path(media.get('source_video') or 'Video').stem
    if not refresh and part.get('source_language') == language and part.get('title') == title and 'hashtags' in part:
        return False
    beats = part['beats']
    pack = generate_viral_post_pack(
        llm=pipe.llm, job_dir=folder, source_title=title, source_language=language,
        hook_context=beats[0].get('narration', ''),
        body_context=' '.join(b.get('narration', '') for b in beats[1:]))
    part.update(title=title, hashtags=pack['hashtags'], source_language=language)
    return True


def _display_part(part, cfg, locale):
    # The master SRT and word alignment are for narration timing. Only verified
    # karaoke words may reach the frame renderer, including on a resumed master.
    language = part['source_language']
    cues = part.get('word_cues') or []
    enabled = (str(cfg.get('subtitle_mode') or '').strip().lower() != 'off'
               and (cfg.get('frame_sub') or {}).get('sub_enabled', True))
    if enabled and language and language_code(locale) != language:
        log.info('Action Story AI · Bỏ phụ đề vì giọng kể %s khác tiếng gốc %s.', locale, language)
        enabled = False
    show = enabled and allow_subtitles(cues, language)
    return dict(part, word_cues=cues if show else [], subtitle_language=language if show else '', srt_path='')


def _render_revisions(part):
    # Older plans used a single counter, including for rejected masters and final frames.
    return part.get('render_revisions', part.get('revisions', 0))


def request_revision(output_dir: Path, index: int, reason: str | ActionStoryRevisionRequired) -> None:
    """Invalidate one rejected cut, retaining the other Parts and their event reservations."""
    plan_file = output_dir / 'action_plan.json'
    saved = json.loads(plan_file.read_text(encoding='utf-8'))
    part = saved['parts'][index - 1]
    if part['part_index'] != index or _render_revisions(part) >= 2:
        raise ValueError(f'Part {index} chưa đạt sau hai lần sửa. {reason}')
    part['revision_request'] = prompt_text(reason)
    if str(reason) != part['revision_request']:
        part['revision_display'] = str(reason)
    else:
        part.pop('revision_display', None)
    atomic_write_json(plan_file, saved)


def _try_alternate_angle(beats, index, catalog, speed, used, observations, verify):
    """Try one batch of same-event angles without changing speech or guessing a new peak."""
    beat = beats[index]
    anchors = beat.get('action_anchors', [])
    if len(anchors) != 1 or anchors[0].get('audio_sec') is None or beat.get('role') == 'hook':
        return None
    anchor = anchors[0]
    original = anchor['shot_id']
    evidence = {s['shot_id']: s for s in beat.get('evidence', [])}
    event = evidence.get(original, {}).get('event_id')
    if not event:
        return None

    def fit(sid, when):
        trial = list(beats)
        trial[index] = dict(beat, action_anchors=[dict(anchor, shot_id=sid, source_sec=when)])
        return plan_action_story_timeline(trial, catalog, final_speed=speed, used_intervals=used)

    alternatives = [evidence[sid] for sid in beat['shot_ids'] if sid != original
                    and evidence.get(sid, {}).get('event_id') == event and evidence[sid].get('peak_sec') is not None]
    choices = []
    for shot in alternatives[:3]:
        sid = shot['shot_id']
        trial = dict(beat, action_anchors=[dict(anchor, shot_id=sid)])
        if rejected_visual_beats([trial], observations):
            continue
        # The default peak can be too close to the end of a long take. Only show
        # Vision frames that yield a valid cut for the entire measured Part.
        span = next(((a, b) for a, b in shot['intervals'] if a <= shot['peak_sec'] < b), None)
        if not span:
            continue
        lo, hi = span
        feasible = []
        for n in range(1, 16):
            check_cancelled()
            when = round(lo + (hi - lo) * n / 16, 3)
            try:
                fit(sid, when)
            except ActionStoryTimelineError:
                continue
            feasible.append(when)
        if len(feasible) >= 7:
            choices.append((shot, [feasible[round(i * (len(feasible) - 1) / 6)] for i in range(7)]))
    if not choices:
        return None
    confirmed = verify(beat, choices)
    if not confirmed:
        return None
    sid, when = confirmed
    timeline = fit(sid, when)
    log.info('Action Story AI · Đoạn %s đổi góc %s sang %s ở %.3fs sau khi xác nhận hình, giữ nguyên giọng.',
             beat['beat_id'], original, sid, when)
    return timeline


def _fit_part(beats, catalog, speed, used, verify=None, observations=()):
    try:
        return plan_action_story_timeline(beats, catalog, final_speed=speed, used_intervals=used)
    except ActionStoryTimelineError as first:
        # Report independent failures together so one repair can adjust multiple phrases.
        issues = [first]
        beat_ids = [first.beat_id]
        for beat in beats[first.beat_index:]:
            check_cancelled()
            try:
                plan_action_story_timeline([beat], catalog, final_speed=speed, used_intervals=used)
            except ActionStoryTimelineError as exc:
                issues.append(exc)
                beat_ids.append(exc.beat_id)
        if first.timing_conflict and len(issues) == 1 and verify:
            result = _try_alternate_angle(beats, first.beat_index - 1, catalog, speed, used, observations, verify)
            if result:
                return result
        raise StoryTimingError(join_feedback(issues), tuple(beat_ids)) from first


def _lock_part(pipe, planner, engine, parts, i, media, catalog, story, settings, folder, used, *, checkpoint=None):
    speed, locale = settings['final_speed'], settings.get('country_locale') or 'en-US'
    cache = {}
    label = f"Part {i+1}/{len(parts)}"
    attempts = {'hình': 0, 'giọng': 0, 'ghép cảnh': 0, 'MP4': _render_revisions(parts[i])}
    beat_attempts = {}
    seen = {tuple(timing_key(b) for b in parts[i]['beats'])}

    def repair(stage, error, *, beat_ids=()):
        current = parts[i]
        reason = error if isinstance(error, StoryTimingError) else Feedback(str(error), prompt_text(error))
        if stage == 'ghép cảnh' and isinstance(error, StoryTimingError):
            beat_ids = error.beat_ids
        while True:
            check_cancelled()
            if beat_ids:
                exhausted = [bid for bid in beat_ids if beat_attempts.get((stage, bid), 0) >= 2]
                if exhausted:
                    raise ValueError(f'{label} chưa đạt sau hai lần sửa {stage} ở đoạn {exhausted}. {error}')
                if attempts[stage] >= _MAX_REPAIR_ROUNDS:
                    raise ValueError(f'{label} đã hết {_MAX_REPAIR_ROUNDS} lượt sửa {stage}. {error}')
                for bid in beat_ids:
                    beat_attempts[stage, bid] = beat_attempts.get((stage, bid), 0) + 1
            elif attempts[stage] >= 2:
                raise ValueError(f'{label} chưa đạt sau hai lần sửa {stage}. {error}')
            attempts[stage] += 1
            log.warning('Action Story AI · %s cần sửa %s lần %d. %s', label, stage, attempts[stage], reason)
            candidate = planner.repair(current, reason, catalog, story, parts[:i] + parts[i+1:])
            key = tuple(timing_key(b) for b in candidate['beats'])
            if key in seen:
                log.warning('Action Story AI · %s bỏ qua bản sửa trùng lời, cảnh và mốc hành động.', label)
                continue
            seen.add(key)
            candidate.update(revisions=current.get('revisions', 0) + 1, render_revisions=attempts['MP4'])
            parts[i] = candidate
            # Save the reviewed script before refinement mutates its peaks or TTS can be interrupted.
            if checkpoint:
                checkpoint()
            return

    if parts[i].get('revision_request'):
        request = parts[i]['revision_request']
        repair('MP4', Feedback(parts[i].get('revision_display', request), request))
    while True:
        check_cancelled()
        part = parts[i]
        # Refinement moves peaks in place. Keep the checkpoint at the original
        # sampling times so successful rows still hit the cache after a restart.
        beats = deepcopy(part['beats'])
        short = story_anchor_issues(beats, catalog, speed, used)
        rejected = rejected_visual_beats(beats, part.get('visual_feedback', []))
        skip = short.keys() | rejected.keys()
        viable = [b for n, b in enumerate(beats, 1) if (b.get('beat_id') or n) not in skip]
        try:
            refine_anchors(pipe.llm, media, catalog, viable, folder, cache)
        except StoryAnchorError as exc:
            # Persist the evidence before the repair request, which may itself fail.
            part.setdefault('visual_feedback', []).extend(exc.findings)
            if checkpoint:
                checkpoint()
            rejected.update((f['beat_id'], f) for f in exc.findings)
        except ValueError as exc:
            repair('hình', exc)
            continue
        confirmed = [b for b in viable if b.get('beat_id') not in rejected]
        short.update(story_anchor_issues(confirmed, catalog, speed, used, verified=True))
        if short or rejected:
            ids = sorted(short.keys() | rejected.keys())
            messages = list(short.values())
            if rejected:
                messages.append(StoryAnchorError(list(rejected.values())))
            reason = join_feedback(messages)
            if short:
                reason = StoryTimingError(reason, tuple(short))
            repair('hình', reason, beat_ids=ids)
            continue
        try:
            stage = 'giọng'
            timed, captions = record_part(engine, beats, folder, locale, speed, pipe.cfg)
            stage = 'ghép cảnh'
            timeline = _fit_part(timed, catalog, speed, used,
                                 lambda b, choices: verify_alternate_angles(pipe.llm, media, b, choices, folder),
                                 part.get('visual_feedback', []))
        except ValueError as exc:
            repair(stage, exc)
            continue
        for beat in timeline:
            beat['final_start_sec'] = beat['timeline_start'] / speed
            beat['final_end_sec'] = beat['timeline_end'] / speed
            if beat.get('relaxed_pacing'):
                log.info('Action Story AI · %s, đoạn %s giữ cảnh ngắn để khớp lời, không cần sửa giọng.',
                         label, beat['beat_id'])
        expected = timeline[-1]['final_end_sec']
        part.update(beats=timeline, word_cues=captions, expected_sec=expected,
                    revisions=part.get('revisions', 0), render_revisions=attempts['MP4'])
        _prepare_post(pipe, part, media, folder, refresh=True)
        log.info('Action Story AI · %s đã khớp lời với hình, %.3fs sau %.2f×.', label, expected, speed)
        return


def run_series(pipe, source: str, cfg: dict, output_dir: Path, resume_count: int = 0) -> list[dict]:
    settings = action_settings(source, cfg)
    audio_mix = story_settings(cfg)
    count, speed = settings['split_parts'], settings['final_speed']
    locale = settings.get('country_locale') or 'en-US'
    source_dir = pipe.make_job_dir(source, 'action_story')
    output_dir = Path(output_dir).resolve()
    plan_file = output_dir / 'action_plan.json'
    work = source_dir / 'runs' / settings_key(dict(settings, output=str(output_dir)))
    work.mkdir(parents=True, exist_ok=True)
    check_cancelled()
    media = pipe.prepare_source(source, source_dir)
    if media['duration_sec'] <= 90 * count * speed:
        raise ValueError(f"Nguồn dài {media['duration_sec']:.3f}s, không đủ cho {count} Part trên 90 giây "
                         f"ở {speed:.2f}× nếu không lặp hình. Cần hơn {90 * count * speed:.3f}s nguồn.")
    src = Path(media['source_video'])
    source_stamp = [src.stat().st_size, src.stat().st_mtime_ns]
    saved = json.loads(plan_file.read_text(encoding='utf-8')) if plan_file.is_file() else {}
    reuse = (saved.get('settings') == settings and saved.get('source_stamp') == source_stamp
             and len(saved.get('parts', [])) == count)
    if resume_count and not reuse:
        raise RuntimeError('Không khớp kế hoạch hoặc nguồn của các Part đã dựng. Dừng để tránh ghép hai loạt.')
    planner = ActionStoryPlanner(pipe.llm, language=locale, final_speed=speed, job_dir=work,
                                 source_stamp=source_stamp)
    catalog = story = None
    if reuse:
        parts = saved['parts']
        voice = saved['voice_id']
        log.info('Action Story AI · Tiếp tục kế hoạch %d Part đã lưu.', count)
    else:
        catalog, story = analyze_source(pipe.llm, media, source_dir, locale, bool(cfg.get('max_quality_ai', True)))
        parts = planner.plan(catalog, story, count)
        if len(parts) != count:
            raise ValueError(f'AI chỉ lập được {len(parts)}/{count} Part. Chưa tạo giọng.')
        check_cancelled()
        for part in parts:
            part['title'] = media['title']
        voice = choose_voice(pipe.llm, settings, parts, work)
        bible = story.get('story_bible') or {}
        profile = dict(detected_genre=str(bible.get('story_archetype') or '').replace('_', ' '),
                       recommended_tone=bible.get('recommended_voice_style') or '')
        saved = dict(settings=settings, voice_id=voice, source_stamp=source_stamp, parts=parts,
                     evidence_version=EVIDENCE_VERSION, music_profile=profile)
        atomic_write_json(plan_file, saved)

    # A stopped job can have approved scripts, measured Parts, and finished masters
    # at the same time. Rebuild only Parts that still need narration or lost a WAV.
    pending = []
    for i in range(resume_count, count):
        part = parts[i]
        master = work / f'part_{i+1:02d}' / 'master.mp4'
        if (part.get('revision_request') or not part.get('expected_sec') or not (_master_ready(part, master, audio_mix)
                or all(Path(b['audio_path']).is_file() for b in part['beats']))):
            pending.append(i)
    if pending:
        if catalog is None:
            # A fresh Vision pass can group the same shots under different event IDs.
            # Resume against the catalog that was used to allocate these parts.
            catalog, story = analyze_source(pipe.llm, media, source_dir, locale, bool(cfg.get('max_quality_ai', True)),
                                            evidence_version=saved.get('evidence_version', 3))
        engine = VoiceEngine(voice_id=voice, provider=settings.get('voice_provider') or 'capcut', rate=1.0,
                             gptsovits_url=pipe.cfg.get('gptsovits_api_url') or '')
        used = [span for i, p in enumerate(parts) if i not in pending for span in _intervals(p)]
        for i in pending:
            folder = work / f'part_{i+1:02d}'
            folder.mkdir(parents=True, exist_ok=True)
            part = parts[i]
            if part.get('expected_sec') and not part.get('revision_request'):
                for key in ('output_mp4', 'master_stamp', 'master_qa', 'srt_path', 'audio_mix'):
                    part.pop(key, None)
                for beat in part['beats']:
                    peaks = {s['shot_id']: s['peak_sec'] for s in beat['evidence']}
                    for anchor in beat['action_anchors']:
                        anchor['source_sec'] = peaks[anchor['shot_id']]
            _lock_part(pipe, planner, engine, parts, i, media, catalog, story, settings, folder, used,
                       checkpoint=lambda: atomic_write_json(plan_file, saved))
            used.extend(_intervals(parts[i]))
            atomic_write_json(plan_file, saved)

    # All scripts and visual plans must be feasible before the very first render.
    for i, part in enumerate(parts):
        check_cancelled()
        if i < resume_count:
            continue
        folder = work / f'part_{i+1:02d}'
        master = folder / 'master.mp4'
        if i not in pending and _prepare_post(pipe, part, media, folder):
            atomic_write_json(plan_file, saved)
        if _master_ready(part, master, audio_mix):
            verify_action_mp4(master, part['expected_sec'])
            continue
        if not all(Path(b['audio_path']).is_file() for b in part['beats']):
            raise RuntimeError(f"Tệp giọng Part {i+1} vừa bị mất. Chạy lại để tạo lại lời còn thiếu.")
        log.info('Action Story AI · Đang dựng Part %d/%d.', i + 1, count)
        form = load_form('basic_preview_16x9')
        form.setdefault('subtitles', {}).update(burn_in=False, enabled=False)
        editor = BeatLockedEditor(form=form, variant_index=i + 1, random_mirror=False)
        result = editor.render(
            source_video=media['source_video'], proxy_video=media['proxy_video'], beats=part['beats'],
            source_duration=media['duration_sec'], job_dir=folder, output_mp4=master,
            action_story_plan=part['beats'], final_speed=speed, keep_original_audio=False,
            action_audio=audio_mix, review_sources=[media],
            review_analysis={'content_profile': saved.get('music_profile') or {}},
            final_volume_pct=float(settings.get('final_volume_pct') or 100))
        try:
            qa = verify_action_mp4(master, part['expected_sec'])
        except ActionStoryRevisionRequired as exc:
            request_revision(output_dir, i + 1, exc)
            raise
        part.update(output_mp4=str(master), srt_path=result['srt_path'], master_qa=qa, audio_mix=audio_mix,
                    master_stamp=[master.stat().st_size, master.stat().st_mtime_ns])
        atomic_write_json(plan_file, saved)
    return parts[:resume_count] + [_display_part(p, cfg, locale) for p in parts[resume_count:]]
