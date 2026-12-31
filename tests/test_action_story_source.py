"""Offline checks for evidence identity, precise sampling and final visual review."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import cancel_manager
from core.action_story_output import ActionStoryRevisionRequired
from review_engine import action_story_source as source
from review_engine.llm_client import LLMClient


class StoryEvidenceTest(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_unverified_shots_do_not_shift_batch_ids_or_receive_anchors(self):
        shots = [dict(shot_id=f'S{i}', usable=True, clean_start=10, clean_end=20) for i in range(16)]
        answers = {s['shot_id']: dict(event_id='E1', subject='Đỏ', action='rẽ', usable=True,
                                      peak_index=2, appeal='?') for s in shots}
        answers['S0'].update(usable=False)
        answers['S1'].update(peak_index=6)
        source._attach_tags(shots, answers)
        self.assertFalse(shots[0]['usable'])
        self.assertIsNone(shots[1]['peak_sec'])
        self.assertEqual(shots[14]['event_id'], 'B1_E1')
        self.assertEqual(shots[15]['event_id'], 'B2_E1')
        self.assertEqual(shots[15]['peak_sec'], 13)

    def test_review_across_batches_retains_rejection_from_either_side_of_cut(self):
        boundary = source._FRAMING_ROWS
        rows = [dict(shot_id=f'V{i}') for i in range(1, boundary + 2)]
        llm = Mock()
        llm.ask_json.side_effect = [dict(rows=[dict(r, approved=r != rows[-2]) for r in rows[:boundary]]),
                                    dict(rows=[dict(r, approved=True) for r in rows[-2:]])]
        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'):
            results = source._vision(llm, 'offline', rows, self.root, True, source._FRAMING)
        self.assertEqual(len(results), len(rows))
        self.assertFalse(results[rows[-2]['shot_id']]['approved'])
        self.assertEqual(json.loads(llm.ask_json.call_args.kwargs['user_prompt']), rows[-2:])

    def test_shared_shot_keeps_the_strongest_verdict_in_either_order(self):
        rows = [dict(shot_id=f'V{i}') for i in range(1, source._FRAMING_ROWS + 2)]
        sid = rows[-2]['shot_id']
        clean = dict(approved=True, kind='ok')
        advice = dict(approved=True, kind='minor_crop')
        rejection = dict(approved=False, kind='hidden_key_detail')
        for weaker, stronger in ((clean, advice), (advice, rejection), (dict(advice, approved=False), rejection)):
            for first, second in ((weaker, stronger), (stronger, weaker)):
                with self.subTest(first=first, second=second):
                    llm = Mock()
                    llm.ask_json.side_effect = [
                        dict(rows=[dict(r, **(verdict if r['shot_id'] == sid else clean)) for r in batch])
                        for batch, verdict in ((rows[:-1], first), (rows[-2:], second))]
                    with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'):
                        result = source._vision(llm, 'offline', rows, self.root, True, source._FRAMING)
                    self.assertEqual(result[sid], dict(stronger, shot_id=sid))

    def test_wrong_or_incomplete_ids_do_not_pass_as_visual_evidence(self):
        rows = [dict(shot_id='S1'), dict(shot_id='S2')]
        llm = Mock()
        llm.ask_json.side_effect = [dict(rows=[rows[0]]), dict(rows=[rows[0], rows[0]])]
        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'), self.assertRaises(ValueError):
            source._vision(llm, 'offline', rows, self.root, True, source._TAG)

    def test_anchor_samples_stay_inside_the_approved_interval_of_the_peak(self):
        shot = dict(shot_id='S181', clean_start=619.703, clean_end=624.191)
        beat = dict(beat_id=5, evidence=[dict(shot_id='S181', intervals=[[619.703, 620], [622, 624.131]])])
        times = source._anchor_times(beat, shot, 623.742)
        self.assertEqual(len(set(times)), 7)
        self.assertEqual(times[3], 623.742)
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(622 <= t <= 624.091 for t in times))
        with self.assertRaisesRegex(ValueError, 'S181'):
            source._anchor_times(beat, shot, 621)

    def test_missing_verdict_retries_instead_of_rejecting_content(self):
        rows = [dict(shot_id='S1')]
        for prompt, flag in ((source._TAG, 'usable'), (source._FRAMING, 'approved')):
            llm = Mock()
            llm.ask_json.side_effect = [dict(rows=rows), dict(rows=[dict(shot_id='S1', **{flag: True})])]
            with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'):
                found = source._vision(llm, 'offline', rows, self.root, True, prompt)
            self.assertIs(found['S1'][flag], True)
            self.assertEqual(llm.ask_json.call_count, 2)
        llm.ask_json.side_effect = None
        llm.ask_json.return_value = dict(rows=[dict(shot_id='S1', approved='true')])
        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'), self.assertRaises(RuntimeError):
            source._vision(llm, 'offline', rows, self.root, True, source._FRAMING)

    def test_only_verified_peaks_resume_after_interruption_and_inputs_are_rechecked(self):
        video = self.root / 'proxy.mp4'
        video.touch()
        rows = [dict(shot_id=f'S{i}', times=list(range(7)), keyword='turn', narration='They turn.')
                for i in range(5)]
        llm = Mock()
        calls = []

        def ask(**kwargs):
            batch = json.loads(kwargs['user_prompt'])
            calls.append([r['shot_id'] for r in batch])
            if len(calls) == 2:
                raise InterruptedError('stop')
            return dict(rows=[dict(shot_id=sid, peak_index=None if len(calls) == 1 and sid == 'S1' else 4)
                              for sid in calls[-1]])

        llm.ask_json.side_effect = ask
        def run():
            return source._refine_results(llm, str(video), rows, self.root)

        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'):
            with self.assertRaises(InterruptedError):
                run()
            results = run()
            self.assertEqual(calls, [['S0', 'S1', 'S2'], ['S3', 'S4'], ['S1', 'S3', 'S4']])
            self.assertEqual([r['peak_index'] for r in results.values()], [4] * 5)
            self.assertEqual(len(run()), 5)
            self.assertEqual(len(calls), 3)
            rows[0]['narration'] = 'They turn again.'
            rows[2]['times'] = list(range(1, 8))
            run()
            self.assertEqual(calls[-1], ['S0', 'S2'])
            video.write_bytes(b'changed')
            run()
            self.assertEqual(calls[-2:], [['S0', 'S1', 'S2'], ['S3', 'S4']])
            (self.root / 'verified_anchors_v1.json').write_text('{', encoding='utf-8')
            run()
            self.assertEqual(len(calls), 8)

    def test_invalid_peak_does_not_rewrite_story_or_create_checkpoint(self):
        video = self.root / 'proxy.mp4'
        video.touch()
        rows = [dict(shot_id='S1', times=list(range(7)))]
        llm = Mock()
        llm.ask_json.side_effect = [dict(rows=[dict(shot_id='S1')]), dict(rows=[dict(shot_id='S1', peak_index=8)])]
        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'), self.assertRaises(RuntimeError):
            source._refine_results(llm, str(video), rows, self.root)
        self.assertFalse((self.root / 'verified_anchors_v1.json').exists())
        self.assertEqual(llm.ask_json.call_count, 2)

    def test_explicit_missing_action_still_requires_story_repair(self):
        video = self.root / 'proxy.mp4'
        video.touch()
        beat = dict(beat_id=5, narration='Xe rẽ trái', action_anchors=[dict(shot_id='S1', keyword='rẽ', source_sec=2)])
        catalog = dict(shots=[dict(shot_id='S1', subject='xe', clean_start=1, clean_end=3)])
        llm = Mock()
        llm.ask_json.return_value = dict(rows=[dict(shot_id='S1', peak_index=None, reason='xe dừng')])
        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'), \
                self.assertRaisesRegex(source.StoryAnchorError, 'Đoạn 5.*xe dừng') as error:
            source.refine_anchors(llm, dict(proxy_video=str(video)), catalog, [beat], self.root, {})
        self.assertEqual(error.exception.findings, [dict(beat_id=5, shot_id='S1', keyword='rẽ',
                                                         narration='Xe rẽ trái', reason='xe dừng')])
        self.assertEqual(json.loads((self.root / 'verified_anchors_v1.json').read_text()), {})

    def test_alternative_requires_an_explicit_peak_from_the_feasible_frames(self):
        beat = dict(narration='They stand nose-to-nose.', action_anchors=[dict(keyword='nose-to-nose')])
        choices = [(dict(shot_id=sid, subject='driver'), list(range(start, start + 7)))
                   for sid, start in [('A', 10), ('B', 20)]]
        rows = dict(A=dict(peak_index=None), B=dict(peak_index=None))
        with patch.object(source, '_refine_results', return_value=rows) as check:
            def run():
                return source.verify_alternate_angles(Mock(), dict(proxy_video='offline'), beat, choices, self.root)

            self.assertIsNone(run())
            self.assertEqual(check.call_args.args[2][1]['keyword'], 'nose-to-nose')
            self.assertEqual(check.call_args.args[2][1]['times'], choices[1][1])
            rows['B']['peak_index'] = 4
            self.assertEqual(run(), ('B', 23))

    def test_review_samples_word_and_action_and_identifies_rejected_source_shot(self):
        beat = dict(beat_id=2, narration='Xe đỏ rẽ trái', new_info='đổi hướng', final_speed=1.2,
                    action_anchors=[dict(shot_id='S8', source_sec=32.4, keyword='rẽ', final_sec=52.2)],
                    evidence=[dict(subject='đỏ', shot_id='S8')],
                    planned_shots=[dict(src_start=30, src_end=36, final_start_sec=50,
                                        final_duration_sec=5, covered_shot_ids=['S8'])])
        with patch.object(source, '_vision', return_value={'V001': dict(approved=False, reason='che bánh')}) as check:
            with self.assertRaisesRegex(ActionStoryRevisionRequired, 'Part 2.*S8.*che bánh'):
                source.check_final_frames(Mock(), self.root / 'final.mp4', dict(part_index=2, beats=[beat]))
        row = check.call_args.args[2][0]
        self.assertIn(52, row['times'])
        self.assertIn(52.2, row['times'])
        self.assertEqual(row['keyword'], 'rẽ')

    def test_framing_advice_is_logged_and_preserved_without_rejecting_the_part(self):
        kinds = ['style', 'pacing', 'minor_crop', 'timing_preference']
        answers = {f'V{i:03d}': dict(approved=i % 2 == 0, kind=kind, reason='Optional suggestion')
                   for i, kind in enumerate(kinds, 1)}
        answers['V005'] = dict(approved=True)
        shots = [dict(covered_shot_ids=[f'S{i}'], final_start_sec=i * 5, final_duration_sec=5)
                 for i in range(1, 6)]
        beat = dict(beat_id=3, narration='A car passes.', new_info='race', action_anchors=[],
                    evidence=[], planned_shots=shots)
        with patch.object(source, '_vision', return_value=answers), self.assertLogs(source.log, 'WARNING') as logs:
            result = source.check_final_frames(Mock(), self.root / 'final.mp4', dict(part_index=2, beats=[beat]))
        self.assertTrue(result['approved'])
        self.assertEqual(result['checked_shots'], 5)
        self.assertEqual([w['kind'] for w in result['warnings']], kinds)
        self.assertEqual(result['warnings'][0], dict(kind='style', reason='Optional suggestion', shot_id='V001',
                                                    source_ids=['S1'], beat_id=3, time_sec=5.6))
        self.assertEqual(len(logs.output), 4)
        self.assertIn('Góp ý về bố cục hoặc góc quay ở Part 2, đoạn 3, S1', logs.output[0])

    def test_serious_or_unclassified_rejections_still_block_framing(self):
        beat = dict(beat_id=3, narration='A car passes.', new_info='race', action_anchors=[], evidence=[],
                    planned_shots=[dict(covered_shot_ids=['S5'], final_start_sec=0, final_duration_sec=5)])
        for kind, approved in [('wrong_subject', False), ('wrong_action', False), ('wrong_outcome', False),
                               ('continuity', False), ('missing_action', True), ('hidden_key_detail', True),
                               ('unknown', False)]:
            answers = {'V001': dict(approved=approved, kind=kind, reason='bad frame')}
            with self.subTest(kind=kind), patch.object(source, '_vision', return_value=answers), \
                    self.assertRaisesRegex(ActionStoryRevisionRequired, 'Part 2.*S5.*bad frame'):
                source.check_final_frames(Mock(), self.root / 'final.mp4', dict(part_index=2, beats=[beat]))

    def test_legacy_gemini_route_receives_actual_images_in_order(self):
        for i in (2, 1):
            (self.root / f'shot_sheet_0{i}.jpg').write_bytes(bytes([i]))
        with patch('review_engine.llm_client.load_config', return_value=dict(gemini_api_key='offline')), \
                patch('requests.post') as post:
            post.return_value.json.return_value = {'candidates': [{'content': {'parts': [{'text': '{}'}]}}]}
            LLMClient(backend='gemini').ask_json('vision', 'rows', str(self.root), sheets_dir=str(self.root))
        parts = post.call_args.kwargs['json']['contents'][0]['parts']
        self.assertEqual([base64.b64decode(p['inlineData']['data']) for p in parts[1:]], [bytes([1]), bytes([2])])
