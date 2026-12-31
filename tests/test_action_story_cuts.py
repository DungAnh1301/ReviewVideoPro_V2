"""Verify that Action Story never infers an unbroken take from a failed detector."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from review_engine import shot_indexer as indexer


def _timecode(seconds):
    return Mock(get_seconds=Mock(return_value=seconds))


class ActionStoryCutsTests(unittest.TestCase):
    def setUp(self):
        manager = self.enterContext(patch('scenedetect.SceneManager'))
        self.detector = manager.return_value
        self.enterContext(patch('scenedetect.open_video'))

    def detect(self, boundaries, *, strict=True):
        self.detector.get_scene_list.return_value = [
            (_timecode(a), _timecode(b)) for a, b in zip(boundaries, boundaries[1:])
        ]
        return indexer._detect_raw_atomic_shots_with_meta(
            'test.mp4', boundaries[-1], require_boundaries=strict,
        )

    def test_single_take_without_any_camera_cut_is_valid(self):
        self.assertEqual(self.detect([0, 3.2]), [(0, 3.2, 'source_start')])
        self.detector.get_scene_list.assert_called_once_with(start_in_scene=True)
        # Long takes may be subdivided for thumbnails. None of those divisions is a cut.
        self.assertEqual(self.detect([0, 9]), [(0, 3, 'source_start'), (3, 6, 'artificial_split'),
                                               (6, 9, 'artificial_split')])

    def test_two_or_three_takes_preserve_the_real_edit_points(self):
        for end in (4.8, 7.25):
            edges = [0, 1.75, 4.8] if end == 4.8 else [0, 1.75, 4.8, end]
            result = self.detect(edges)
            self.assertEqual(result, [(a, b, 'hard_cut' if a else 'source_start')
                                      for a, b in zip(edges, edges[1:])])

    def test_scan_failure_or_empty_result_stops_strict_mode(self):
        for times in ([0], [3, 3]):
            with self.assertRaisesRegex(RuntimeError, 'PySceneDetect'):
                self.detect(times)
        self.detector.detect_scenes.side_effect = OSError('hỏng video')
        with self.assertRaisesRegex(RuntimeError, 'hỏng video') as err:
            self.detect([0, 10])
        self.assertIsInstance(err.exception.__cause__, OSError)
        self.detector.detect_scenes.side_effect = InterruptedError('đã dừng')
        with self.assertRaises(InterruptedError):
            self.detect([0, 10])

    def test_legacy_fallback_is_unchanged(self):
        expected = [(0, 5, 'source_start'), (5, 8, 'artificial_split')]
        self.assertEqual(self.detect([0, 4, 8], strict=False), expected)
        self.detector.get_scene_list.assert_called_once_with()
        self.detector.detect_scenes.side_effect = OSError('hỏng video')
        with self.assertLogs('ShotIndexer', level='WARNING'):
            self.assertEqual(indexer._detect_raw_atomic_shots_with_meta('test.mp4', 8), expected)

    def test_catalog_does_not_reuse_or_overwrite_legacy_shot_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = dict(schema_version=6, shots=[dict(shot_id='legacy')])
            path = Path(tmp) / 'shot_catalog.json'
            path.write_text(json.dumps(legacy), encoding='utf-8')
            args = dict(proxy_video_path='test.mp4', duration_sec=3, job_dir=tmp, skip_sheets=True)
            self.detector.get_scene_list.return_value = [(_timecode(0), _timecode(3))]
            bounds = dict(clean_start=0, clean_end=3, is_outro_cta=False, black_dip_intervals=[])
            with patch.object(indexer.cv2, 'VideoCapture'), \
                    patch.object(indexer, '_score_and_grab_shot_frame', return_value=(object(), 80, 12)), \
                    patch.object(indexer, '_analyze_shot_clean_bounds_and_slate', return_value=bounds):
                strict = indexer.ShotIndexer.build_catalog(**args, require_boundaries=True)
                self.assertEqual(strict['shots'][0]['shot_id'], 'S001')
                self.assertEqual(indexer.ShotIndexer.build_catalog(**args, require_boundaries=True), strict)
                self.assertEqual(indexer.ShotIndexer.build_catalog(**args), legacy)
            self.detector.get_scene_list.assert_called_once_with(start_in_scene=True)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), legacy)
