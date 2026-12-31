"""Regression tests for synchronising verified Review frames with narrated words."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from review_engine import beat_locked_editor as editor, review_evidence as evidence
from review_engine.review_features import review_scope
from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI
from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.contracts import make_source_hash
from review_engine.review_evidence import audit_review_plan
from review_engine.timeline_solver import SolvePolicy, build_valid_media_domains, solve_beat_clips


def shot(sid, start, end, source='main.mp4', **extra):
    return dict(shot_id=sid, start=start, end=end, usable=True, source_video=source, **extra)


def solve(shots, assigned, duration, point, word, *, limit=2, used=None, **bounds):
    # Fix speed so an unsafe splice cannot be hidden by slowing down one shot.
    policy = SolvePolicy(min_video_speed=1., max_video_speed=1., max_segments_per_beat=limit)
    return solve_beat_clips(
        assigned, [s for s in shots if s['shot_id'] in assigned], shots, duration, used or {},
        policy=policy, domain_by_src=build_valid_media_domains(shots),
        action_anchor=dict(shot_id=assigned[0], source_sec=point, audio_sec=word), **bounds)


class ReviewAnchorTest(TestCase):
    def test_hook_skips_dark_transition_without_moving_the_spoken_cue(self):
        # Measured timing of the opening line of the 17-aircraft review.
        shots = [shot('S001', 0., 7.433, clean_start=.39, clean_end=7.04),
                 shot('S002', 7.433, 11.267)]
        ids = ['S001', 'S002']
        catalog = dict(shots=shots, duration_sec=11.267)
        beats = [dict(beat_id=1, role='hook', shot_ids=ids, audio_duration_sec=6.559,
                      review_evidence=dict(overview_ids=ids, hook_ids=['S001']),
                      action_anchor=dict(shot_id='S001', source_sec=3.733, audio_sec=.76, timing='word'))]
        with patch('core.hardware_manager.get_hardware_profile', return_value={}):
            editor = BeatLockedEditor({}, random_mirror=False)
        plan = editor.plan_timeline_from_catalog(beats, catalog, final_speed=1.10)
        first, second = plan[0]['planned_shots']
        self.assertLessEqual(first['src_end'], 7.04)
        self.assertGreaterEqual(second['src_start'], 7.433)
        check, = audit_review_plan(plan, beats, catalog, 1.10)
        self.assertEqual(check['covered'], ids)
        self.assertEqual(check['approved_fraction'], 1.)
        self.assertAlmostEqual(check['drift_sec'], 0., places=3)

    def test_slowed_clip_uses_output_time_across_an_internal_black_dip(self):
        shots = [shot('S001', 0, 10, black_dip_intervals=[(3., 4.)])]
        domains = build_valid_media_domains(shots)
        result = solve_beat_clips(
            ['S001'], shots, shots, 9.5, {}, domain_by_src=domains,
            action_anchor=dict(shot_id='S001', source_sec=6., audio_sec=5.25))
        first, last = result.segments
        self.assertLess(first.speed, 1.)
        self.assertLessEqual(first.src_end, 2.96)
        self.assertGreaterEqual(last.src_start, 4.04)
        self.assertAlmostEqual(first.out_duration + (6. - last.src_start) / last.speed, 5.25, delta=.002)
        self.assertAlmostEqual(first.out_duration + last.out_duration, 9.5, delta=.002)

    def test_tail_padding_is_short_and_marked_for_visual_review(self):
        shots = [shot('S001', 0, 8), shot('S002', 8, 11)]
        result = solve(shots, ['S001'], 8., 7.5, 5.9)
        main, tail = result.segments
        self.assertEqual((main.match_level, tail.match_level), ('exact', 'fallback_same_src'))
        self.assertEqual(tail.covered_shot_ids, ('S002',))
        self.assertGreaterEqual(tail.src_start, 8.)
        self.assertLessEqual(tail.out_duration, 2.)
        self.assertAlmostEqual(main.out_duration + tail.out_duration, 8.)
        self.assertAlmostEqual((7.5 - main.src_start) / main.speed, 5.9)

    def test_padding_never_borrows_another_source_or_a_reserved_neighbour(self):
        main, tail = shot('S001', 0, 8), shot('S002', 8, 11)
        for other, bounds in [(shot('V2_S002', 8, 11), {}), (shot('S002', 8, 11, 'other.mp4'), {}),
                              (tail, dict(reserved_shot_ids={'S002'})),
                              (tail, dict(max_forward_ceiling_sec=8.))]:
            with self.subTest(other=other, bounds=bounds):
                self.assertFalse(solve([main, other], ['S001'], 8., 7.5, 5.9, **bounds).feasible)

    def test_reserved_micro_cut_is_not_reintroduced_by_span_merging(self):
        shots = [shot('S001', 0, 4), shot('S002', 4, 5), shot('S003', 5, 9)]
        result = solve(shots, ['S001', 'S003'], 6., 2., 1., reserved_shot_ids={'S002'})
        self.assertEqual(len(result.segments), 2, result)
        first, second = result.segments
        self.assertLessEqual(first.src_end, 4.)
        self.assertGreaterEqual(second.src_start, 5.)
        self.assertAlmostEqual(first.out_duration + second.out_duration, 6.)
        self.assertAlmostEqual(2. - first.src_start, 1.)

    def test_used_and_reserved_windows_are_skipped_before_timing_the_last_piece(self):
        key = ('V1', make_source_hash('main.mp4'))
        bounds = dict(prefer_assigned=True, used={key: [(4., 6.)]}, reserved_intervals_by_src={key: [(8., 10.)]},
                      min_src_start_sec=1., max_forward_ceiling_sec=14.)
        shots = [shot('S001', 0, 20)]
        result = solve(shots, ['S001'], 9., 11., 6., limit=3, **bounds)
        self.assertEqual([(s.src_start, s.src_end) for s in result.segments], [(1, 4), (6, 8), (10, 14)])
        first, second, last = result.segments
        self.assertAlmostEqual(first.out_duration + second.out_duration + (11. - last.src_start), 6.)
        self.assertFalse(solve(shots, ['S001'], 9., 11., 6., limit=2, **bounds).feasible)

    def test_estimated_word_stays_in_action_shot_without_a_cut_to_unrelated_footage(self):
        # The first scene is separated from three connected shots, with a portrait afterwards.
        shots = [shot('S053', 261.967, 269.8), shot('S058', 287.017, 291.367),
                 shot('S059', 291.367, 296.667), shot('S060', 296.667, 301.383),
                 shot('S061', 301.383, 306.1)]
        ids = [s['shot_id'] for s in shots[:-1]]
        anchor = dict(shot_id='S060', source_sec=300.933, audio_sec=11.0994, timing='estimate')
        def plan():
            return solve_beat_clips(ids, shots[:-1], shots, 14.21, {},
                                    policy=SolvePolicy(max_video_speed=1.2, max_segments_per_beat=5),
                                    action_anchor=anchor, domain_by_src=build_valid_media_domains(shots))
        result = plan()
        self.assertEqual([sid for c in result.segments for sid in c.covered_shot_ids], ids)
        first, last = result.segments
        word_frame = last.src_start + (anchor['audio_sec'] - first.out_duration) * last.speed
        self.assertLessEqual(shots[3]['start'], word_frame)
        self.assertLess(word_frame, last.src_end)
        self.assertLess(anchor['source_sec'], last.src_end)
        self.assertLessEqual(last.src_end, shots[3]['end'])
        # A measured cue must remain exactly locked even when that requires a short extension.
        anchor['timing'] = 'word'
        elapsed = 0.
        for clip in plan().segments:
            if clip.src_start <= anchor['source_sec'] < clip.src_end:
                self.assertAlmostEqual(elapsed + (anchor['source_sec'] - clip.src_start) / clip.speed,
                                       anchor['audio_sec'], delta=.002)
                break
            elapsed += clip.out_duration
        else:
            self.fail('Lost the verified frame')


class ReadyToEncode(Exception):
    """Stop at the media boundary. No files, audio models or API calls needed."""


class OriginalInsertConflict(TestCase):
    def setUp(self):
        self.enterContext(review_scope())
        self.enterContext(patch('core.hardware_manager.get_hardware_profile', return_value={}))
        quote = 'This is a quoted original!'
        shots = [dict(shot_id=f'S{i:03d}', start=(i-1)*6., end=i*6., usable=True, srt_text=quote)
                 for i in range(1, 7)]
        self.catalog = dict(shots=shots, duration_sec=36.)
        ids = [s['shot_id'] for s in shots]
        comp = dict(overview_shot_ids=ids, content_profile={'source_audio_type': 'movie_dialogue'})
        plan = dict(hook_shot_ids=['S001'])
        draft = dict(beats=[dict(beat_id=i, role='setup', narration='They open the door.',
                                 shot_ids=[f'S{i:03d}']) for i in (1, 2, 3)])
        draft['beats'][1].update(action_anchor=dict(shot_id='S002', phrase='open'),
                                 original_insert=dict(enabled=True, shot_id='S002', reason='quote'))
        checked = evidence._checked_beats(
            draft, dict(checked_beat_ids=[1, 2, 3], patches=[]), dict(zip(ids, shots)),
            dict(S002=dict(time_sec=8.)), 'chronological', comp, plan)
        script = dict(beats=checked, review_checked=True, plan_id='x', plan_revision=1,
                      review_language='en', hashtags=[], checked_title='')
        result = AdaptiveStorytellerAI(llm=object())._sanitize_script(
            script, plan, self.catalog, comp, 'chronological', True, 3, 'off', 5,
            [dict(start=6.5, end=11.5, text=quote)], 'en')
        self.beats = result['beats']
        for beat in self.beats:
            beat.update(audio_duration_sec=3., beat_index=beat['beat_id'])
        self.beats[1]['action_anchor'].update(timing='word', audio_sec=1.)
        self.editor = BeatLockedEditor({}, random_mirror=False)

    def test_protect_only_overlapping_quotes_from_same_source(self):
        before = deepcopy(self.beats)
        before[0]['original_insert'] = dict(enabled=True, start=7., end=9., source_video='other.mp4')
        before[2]['original_insert'] = dict(enabled=True, start=20., end=23.)
        filtered = self.editor._protect_review_actions(before, self.catalog)
        self.assertEqual([b['original_insert']['enabled'] for b in filtered], [True, False, True])
        self.assertTrue(before[1]['original_insert']['enabled'])

    def test_failed_plan_retried_once_then_still_rejected(self):
        self.beats[1]['original_insert'].update(start=9., end=11.)
        with patch.object(Path, 'mkdir'), patch.object(evidence, '_audio_marks', return_value={2: 1.}), \
             patch.object(self.editor, '_resolve_native_canvas'), \
             patch.object(self.editor, 'plan_timeline_from_catalog', return_value=[]) as solver, \
             self.assertRaises(evidence.ReviewMismatch):
            self.editor.render('source.mp4', 'proxy.mp4', self.beats, 36., 'unused', 'unused.mp4',
                               shot_catalog=self.catalog, final_speed=1.)
        self.assertEqual(solver.call_count, 2)
        self.assertTrue(solver.call_args_list[0].kwargs['beats'][1]['original_insert']['enabled'])
        self.assertFalse(solver.call_args_list[1].kwargs['beats'][1]['original_insert'])

    def test_render_recovers_the_verified_action_without_the_quote(self):
        reports = {}
        def capture(path, data):
            reports[Path(path).name] = deepcopy(data)

        with patch.object(Path, 'mkdir'), patch.object(editor, 'atomic_write_json', side_effect=capture), \
             patch.object(evidence, '_audio_marks', return_value={2: 1.}), \
             patch.object(self.editor, '_resolve_native_canvas'), \
             patch.object(self.editor, '_render_single_shot', side_effect=ReadyToEncode), \
             self.assertRaises(ReadyToEncode):
            self.editor.render('source.mp4', 'proxy.mp4', self.beats, 36., 'unused', 'unused.mp4',
                               shot_catalog=self.catalog, final_speed=1.)
        planned = reports['beat_edit_plan.json']
        self.assertEqual([b['beat_id'] for b in planned], [1, 2, 3])
        self.assertFalse((planned[1].get('original_insert') or {}).get('enabled'))
        self.assertEqual(planned[1]['action_anchor']['source_sec'], 8.)
        self.assertEqual(planned[1]['action_anchor']['audio_sec'], 1.)
        checks = reports['review_coverage.json']
        self.assertEqual(checks[1]['drift_sec'], 0.)
        self.assertEqual(checks[1]['covered'], ['S002'])
