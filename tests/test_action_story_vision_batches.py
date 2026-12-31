"""Offline coverage of Action Story's visual request sizes and recovery."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import cancel_manager
from review_engine import action_story_source as source
from review_engine.llm_client import VisionBatchError


class VisionBatchesTest(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = []
        self.high_quality = []
        self.accepted = []

    def _run(self, prompt, count, limit, *, reject=None, error=None, accept_small_image=False):
        self.calls.clear()
        self.high_quality.clear()
        self.accepted.clear()
        frames = {source._REFINE: 7, source._FRAMING: 6, source._TAG: 5}[prompt]
        rows = [dict(shot_id=f'S{i}', times=list(range(frames))) for i in range(count)]

        def ask(**kwargs):
            batch = json.loads(kwargs['user_prompt'])
            self.assertEqual(batch, sheets.call_args.args[1])
            args, options = sheets.call_args
            hq = args[3] if len(args) > 3 else options['hq']
            self.high_quality.append(hq)
            ids = [row['shot_id'] for row in batch]
            self.assertEqual(batch, [rows[int(sid[1:])] for sid in ids])
            self.calls.append(ids)
            self.assertLessEqual(len(self.calls), 4 * count, 'Batch recovery did not terminate')
            if error is not None:
                raise error
            if len(batch) > limit and (hq or not accept_small_image):
                raise VisionBatchError('offline')
            self.accepted.append(ids)
            return dict(rows=[dict(shot_id=sid, approved=(reject != (sid, ids[0])), event_id='E1',
                                   usable=True, subject='driver', action='turns', peak_index=3)
                              for sid in ids])

        llm = Mock()
        llm.ask_json.side_effect = ask
        with patch.object(source.cv2, 'VideoCapture') as capture, patch.object(source, '_sheets') as sheets:
            try:
                return source._vision(llm, 'offline', rows, self.root, True, prompt)
            finally:
                capture.return_value.release.assert_called_once()

    def test_nine_anchors_start_in_three_small_requests(self):
        result = self._run(source._REFINE, 9, 9)
        self.assertEqual([len(ids) for ids in self.calls], [3, 3, 3])
        self.assertTrue(all(self.high_quality))
        self.assertEqual(set(result), {f'S{i}' for i in range(9)})

    def test_split_refinement_keeps_every_anchor_and_all_seven_samples(self):
        result = self._run(source._REFINE, 9, 1)
        self.assertEqual(self.calls[0], ['S0', 'S1', 'S2'])
        self.assertTrue(all(self.high_quality))
        self.assertCountEqual(self.accepted, [[f'S{i}'] for i in range(9)])
        self.assertEqual({sid: item['peak_index'] for sid, item in result.items()},
                         {f'S{i}': 3 for i in range(9)})

    def test_split_tag_groups_cannot_merge_independent_event_numbers(self):
        result = self._run(source._TAG, 15, 4)
        self.assertEqual(len(self.calls[0]), 15)
        self.assertCountEqual([sid for ids in self.accepted for sid in ids], [f'S{i}' for i in range(15)])
        shots = [dict(shot_id=f'S{i}', usable=True, clean_start=0, clean_end=1) for i in range(15)]
        source._attach_tags(shots, result)
        events = {shot['shot_id']: shot['event_id'] for shot in shots}
        for ids in self.accepted:
            self.assertEqual(len({events[sid] for sid in ids}), 1)
        self.assertEqual(len(set(events.values())), len(self.accepted))

    def test_final_review_checks_each_cut_even_after_recursive_splits(self):
        # S2 appears at the end of one pair and at the start of the next.
        for first_id in ('S1', 'S2'):
            with self.subTest(first_id=first_id):
                result = self._run(source._FRAMING, 8, 2, reject=('S2', first_id))
                self.assertEqual(len(self.calls[0]), 4)
                self.assertTrue(all(2 <= len(ids) <= 4 for ids in self.calls))
                self.assertCountEqual(self.accepted, [[f'S{i}', f'S{i+1}'] for i in range(7)])
                self.assertEqual(set(result), {f'S{i}' for i in range(8)})
                self.assertFalse(result['S2']['approved'])

    def test_smaller_image_can_recover_without_losing_cut_context_or_samples(self):
        result = self._run(source._FRAMING, 2, 0, accept_small_image=True)
        self.assertEqual(self.calls, [['S0', 'S1'], ['S0', 'S1']])
        self.assertEqual(self.high_quality, [True, False])
        self.assertEqual(set(result), {'S0', 'S1'})

    def test_smallest_failed_batch_stops_after_one_smaller_image(self):
        for prompt, minimum in ((source._TAG, 1), (source._REFINE, 1), (source._FRAMING, 2)):
            with self.subTest(prompt=prompt[:12]):
                with self.assertRaises(VisionBatchError):
                    self._run(prompt, 4, 0)
                self.assertEqual(min(map(len, self.calls)), minimum)
                self.assertEqual(len(self.calls[-1]), minimum)
                self.assertEqual(self.calls[-2], self.calls[-1])
                self.assertTrue(all(self.high_quality[:-1]))
                self.assertFalse(self.high_quality[-1])

    def test_unrelated_failure_or_stop_never_splits(self):
        for error in (RuntimeError('local error'), InterruptedError('stop')):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(type(error)) as raised:
                    self._run(source._REFINE, 9, 1, error=error)
                self.assertIs(raised.exception, error)
                self.assertEqual(self.calls, [['S0', 'S1', 'S2']])
