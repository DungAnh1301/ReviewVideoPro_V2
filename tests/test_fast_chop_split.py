"""Keep Fast Chop cuts near equal divisions and preserve its duration floor."""

from pathlib import Path
from array import array
import math
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import wave

from core import v2_frame_sub_renderer as renderer


class FastChopSplitTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = folder / 'source.mp4'
        self.source.write_bytes(b'local placeholder')

    def ranges(self, duration, count, **options):
        settings = dict(trim_start_sec=0, trim_end_sec=0)
        settings.update(options)
        return renderer.compute_fast_chop_ranges(duration, count, **settings)

    def assert_continuous(self, ranges, start, end, speed=1.0):
        self.assertAlmostEqual(ranges[0][0], start, places=3)
        self.assertAlmostEqual(ranges[-1][1], end, places=3)
        for index, (left, right) in enumerate(ranges):
            self.assertGreater(right, left)
            if len(ranges) > 1:
                self.assertGreater((right - left) / speed, 70.0)
            if index:
                self.assertEqual(ranges[index - 1][1], left)

    def test_twenty_minutes_two_parts_stay_near_ten_minute_center(self):
        with patch.object(renderer, '_find_nearest_silence_cut', return_value=610.0) as find:
            ranges = self.ranges(1200.0, 2, src_path=self.source)
        self.assertEqual(ranges, [(0.0, 610.0), (610.0, 1200.0)])
        self.assertEqual(find.call_args.args[:2], (self.source, 600.0))
        self.assertAlmostEqual(find.call_args.kwargs['window_sec'], 30.0)
        self.assert_continuous(ranges, 0, 1200)

    def test_silence_near_start_cannot_turn_twenty_minutes_into_seventy_seconds_and_the_rest(self):
        with patch.object(renderer, '_find_nearest_silence_cut', return_value=71.0):
            ranges = self.ranges(1200.0, 2, src_path=self.source)
        self.assertEqual(ranges, [(0.0, 600.0), (600.0, 1200.0)])

    def test_silence_outside_the_balanced_search_window_is_rejected(self):
        for candidate in (550.0, 650.0):
            with self.subTest(candidate=candidate), \
                    patch.object(renderer, '_find_nearest_silence_cut', return_value=candidate):
                ranges = self.ranges(1200.0, 2, src_path=self.source)
            self.assertEqual(ranges, [(0.0, 600.0), (600.0, 1200.0)])

    def test_each_search_uses_the_original_equal_grid_without_drifting(self):
        targets = []

        def find(_source, target, **_options):
            targets.append(target)
            return target + 20.0

        with patch.object(renderer, '_find_nearest_silence_cut', side_effect=find):
            ranges = self.ranges(800.0, 4, src_path=self.source)
        self.assertEqual(targets, [200.0, 400.0, 600.0])
        self.assertEqual(ranges, [(0.0, 220.0), (220.0, 420.0),
                                  (420.0, 620.0), (620.0, 800.0)])
        self.assert_continuous(ranges, 0, 800)

    def test_shorter_parts_have_a_proportionally_smaller_search_window(self):
        with patch.object(renderer, '_find_nearest_silence_cut', return_value=100.0) as find:
            ranges = self.ranges(200.0, 2, src_path=self.source)
        self.assertAlmostEqual(find.call_args.kwargs['window_sec'], 15.0)
        self.assert_continuous(ranges, 0, 200)

    def test_one_minute_source_requested_as_two_parts_remains_one(self):
        with patch.object(renderer, '_find_nearest_silence_cut') as find:
            ranges = self.ranges(60.0, 2, src_path=self.source)
        self.assertEqual(ranges, [(0.0, 60.0)])
        find.assert_not_called()

    def test_exactly_two_minutes_twenty_cannot_produce_two_parts_over_seventy_seconds(self):
        self.assertEqual(self.ranges(140.0, 2), [(0.0, 140.0)])

    def test_two_minutes_thirty_can_make_two_seventy_five_second_parts(self):
        ranges = self.ranges(150.0, 2)
        self.assertEqual(ranges, [(0.0, 75.0), (75.0, 150.0)])
        self.assert_continuous(ranges, 0, 150)

    def test_requested_part_count_is_reduced_to_what_the_source_can_support(self):
        ranges = self.ranges(300.0, 5)
        self.assertEqual(len(ranges), 4)
        self.assert_continuous(ranges, 0, 300)

    def test_minimum_duration_is_measured_after_playback_speed(self):
        ranges = self.ranges(300.0, 3, speed=2.0)
        self.assertEqual(len(ranges), 2)
        self.assert_continuous(ranges, 0, 300, speed=2.0)

    def test_trims_are_applied_before_equal_targets_and_speed_floor(self):
        ranges = self.ranges(300.0, 3, trim_start_sec=5, trim_end_sec=10, speed=1.2)
        self.assertEqual(ranges, [(5.0, 100.0), (100.0, 195.0), (195.0, 290.0)])
        self.assert_continuous(ranges, 5, 290, speed=1.2)

    def test_negative_trims_do_not_create_out_of_source_ranges(self):
        ranges = self.ranges(300.0, 3, trim_start_sec=-50, trim_end_sec=-30)
        self.assertEqual(ranges, [(0.0, 100.0), (100.0, 200.0), (200.0, 300.0)])

    def test_excessive_trimming_keeps_a_valid_single_source_range(self):
        ranges = self.ranges(100.0, 2, trim_start_sec=300, trim_end_sec=300)
        self.assertEqual(len(ranges), 1)
        self.assertGreaterEqual(ranges[0][0], 0)
        self.assertLessEqual(ranges[0][1], 100)
        self.assertGreater(ranges[0][1] - ranges[0][0], 70)

    def test_zero_preserves_the_existing_automatic_part_mode(self):
        ranges = self.ranges(312.0, 0)
        self.assertEqual(len(ranges), 4)
        self.assert_continuous(ranges, 0, 312)

    def test_missing_audio_source_uses_balanced_cuts_without_running_ffmpeg(self):
        with patch.object(renderer, '_find_nearest_silence_cut') as find:
            ranges = self.ranges(1200.0, 2, src_path=self.source.with_name('missing.mp4'))
        self.assertEqual(ranges, [(0.0, 600.0), (600.0, 1200.0)])
        find.assert_not_called()

    def test_silence_search_respects_the_duration_left_for_every_following_part(self):
        with patch.object(renderer, '_find_nearest_silence_cut', return_value=85.0):
            ranges = self.ranges(150.0, 2, src_path=self.source)
        self.assertEqual(ranges, [(0.0, 75.0), (75.0, 150.0)])
        self.assert_continuous(ranges, 0, 150)

    def test_supplied_sentence_cues_are_forwarded_to_the_audio_search(self):
        cues = [{'start': 570, 'end': 608, 'text': 'A complete thought.'}]
        with patch.object(renderer, '_find_nearest_silence_cut', return_value=608.0) as find:
            ranges = self.ranges(1200.0, 2, src_path=self.source, cues=cues)
        self.assertEqual(find.call_args.kwargs['cues'], cues)
        self.assertEqual(ranges, [(0.0, 608.0), (608.0, 1200.0)])


class FastChopAudioBoundaryTests(unittest.TestCase):
    def test_nearest_pause_inside_the_search_window_provides_the_cut(self):
        result = SimpleNamespace(returncode=0, stderr=(
            '[silencedetect] silence_start: 35.0\n'
            '[silencedetect] silence_end: 35.6 | silence_duration: 0.6\n'))
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0)
        self.assertAlmostEqual(cut, 605.3, places=3)

    def test_no_detected_pause_or_sentence_returns_the_equal_target(self):
        result = SimpleNamespace(returncode=0, stderr='')
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0)
        self.assertEqual(cut, 600.0)

    def test_an_out_of_window_pause_cannot_override_the_equal_target(self):
        result = SimpleNamespace(returncode=0, stderr=(
            '[silencedetect] silence_start: 200.0\n'
            '[silencedetect] silence_end: 200.6 | silence_duration: 0.6\n'))
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0,
                min_cut_sec=580.0, max_cut_sec=620.0)
        self.assertEqual(cut, 600.0)

    def test_audio_failure_falls_back_to_a_nearby_complete_sentence(self):
        cues = [{'start': 605.0, 'end': 608.0, 'text': 'The story continues.'}]
        with patch.object(renderer.subprocess, 'run', side_effect=OSError('Audio unavailable')):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0,
                min_cut_sec=570.0, max_cut_sec=630.0, cues=cues)
        self.assertEqual(cut, 608.0)

    def test_audio_failure_without_sentence_data_uses_the_equal_target(self):
        with patch.object(renderer.subprocess, 'run', side_effect=OSError('Audio unavailable')):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0)
        self.assertEqual(cut, 600.0)

    def test_failed_ffmpeg_with_no_audio_uses_the_equal_target(self):
        result = SimpleNamespace(returncode=1, stderr='Output file does not contain any stream')
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0)
        self.assertEqual(cut, 600.0)

    def test_long_pause_containing_the_equal_target_keeps_the_equal_target(self):
        result = SimpleNamespace(returncode=0, stderr=(
            '[silencedetect] silence_start: 0.0\n'
            '[silencedetect] silence_end: 60.0 | silence_duration: 60.0\n'))
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0)
        self.assertEqual(cut, 600.0)

    def test_duration_bounds_limit_both_ffmpeg_scan_and_selected_pause(self):
        result = SimpleNamespace(returncode=0, stderr=(
            '[silencedetect] silence_start: 4.0\n'
            '[silencedetect] silence_end: 6.0 | silence_duration: 2.0\n'))
        with patch.object(renderer.subprocess, 'run', return_value=result) as run:
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0,
                min_cut_sec=595.0, max_cut_sec=620.0)
        self.assertEqual(cut, 600.0)
        command = run.call_args.args[0]
        self.assertEqual(float(command[command.index('-ss') + 1]), 595.0)
        self.assertEqual(float(command[command.index('-t') + 1]), 25.0)

    def test_sentence_outside_the_permitted_window_is_ignored(self):
        result = SimpleNamespace(returncode=0, stderr='')
        cues = [{'start': 550.0, 'end': 565.0, 'text': 'Outside the search.'}]
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0, cues=cues)
        self.assertEqual(cut, 600.0)

    def test_clear_gap_between_cues_can_supply_a_sentence_boundary(self):
        result = SimpleNamespace(returncode=0, stderr='')
        cues = [
            {'start': 590.0, 'end': 605.0, 'text': 'A clause without punctuation'},
            {'start': 605.4, 'end': 620.0, 'text': 'Next sentence continues'},
        ]
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0, cues=cues)
        self.assertAlmostEqual(cut, 605.2, places=3)

    def test_a_sentence_aligned_pause_can_outweigh_a_slightly_closer_pause(self):
        result = SimpleNamespace(returncode=0, stderr=(
            '[silencedetect] silence_start: 31.5\n'
            '[silencedetect] silence_end: 32.5 | silence_duration: 1.0\n'
            '[silencedetect] silence_start: 35.0\n'
            '[silencedetect] silence_end: 36.0 | silence_duration: 1.0\n'))
        cues = [{'start': 602.0, 'end': 605.2, 'text': 'This thought ends here.'}]
        with patch.object(renderer.subprocess, 'run', return_value=result):
            cut = renderer._find_nearest_silence_cut(
                'source.mp4', 600.0, window_sec=30.0, cues=cues)
        self.assertGreaterEqual(cut, 605.0)
        self.assertLessEqual(cut, 606.0)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_real_ffmpeg_finds_a_quarter_second_pause_in_a_local_test_tone(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'pause.wav'
            sample_rate = 8000
            samples = array('h', (
                0 if 5.1 <= index / sample_rate < 5.35 else
                int(4000 * math.sin(2 * math.pi * 440 * index / sample_rate))
                for index in range(10 * sample_rate)
            ))
            with wave.open(str(source), 'wb') as output:
                output.setparams((1, 2, sample_rate, 0, 'NONE', 'not compressed'))
                output.writeframes(samples.tobytes())
            cut = renderer._find_nearest_silence_cut(source, 5.0, window_sec=1.0)
        self.assertGreater(cut, 5.1)
        self.assertLess(cut, 5.35)


if __name__ == '__main__':
    unittest.main()
