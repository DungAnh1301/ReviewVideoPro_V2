"""Action Story output timing, series identity and resume checks. No GPU, TTS or network."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from core import action_story_output as output


def streams(video=100, audio=100, *, video_start=0, audio_start=0):
    return [dict(codec_type="video", duration=str(video), start_time=str(video_start)),
            dict(codec_type="audio", duration=str(audio), start_time=str(audio_start))]


class StoryTimingTests(unittest.TestCase):
    def test_strict_common_playing_interval_after_speed(self):
        for sec in (89.999, 90):
            for pair in ((sec, sec), (sec, 90.01), (90.01, sec)):
                with self.subTest(pair=pair), self.assertRaises(ValueError):
                    output.check_streams(streams(*pair))
        self.assertEqual(output.check_streams(streams(90.001, 90.003))["duration_sec"], 90.001)
        # Both durations are above 90 seconds but the shared interval is exactly 90.
        with self.assertRaises(ValueError):
            output.check_streams(streams(90.03, 90.03, audio_start="0.03"))

    def test_missing_stream_cover_art_and_unreadable_durations(self):
        video, audio = streams()
        for data in ([], [video], [audio], [dict(video, disposition={"attached_pic": 1}), audio],
                     [video, {"codec_type": "audio"}], streams("NaN"), streams(audio="N/A"),
                     streams(audio_start="Infinity"), streams(0), streams(audio=-1)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                output.check_streams(data)
        cover = dict(video, duration="1", disposition={"attached_pic": 1})
        self.assertEqual(output.check_streams([cover, video, audio])["duration_sec"], 100)

    def test_start_end_and_expected_duration_tolerances(self):
        output.check_streams(streams(audio=100.04, audio_start=0.08))
        output.check_streams(streams(), expected_sec=100.15)
        with self.assertRaises(ValueError):
            output.check_streams(streams(audio_start=.081))
        with self.assertRaises(ValueError):
            output.check_streams(streams(audio=99.879))
        with self.assertRaises(ValueError):
            output.check_streams(streams(), expected_sec=100.151)

    @patch("core.action_story_output.subprocess.run")
    def test_probe_checks_streams_and_fails_closed(self, run):
        run.return_value.stdout = json.dumps({"streams": streams(), "format": {"duration": 180}})
        self.assertEqual(output.verify_action_mp4("part.mp4", 100)["duration_sec"], 100)
        self.assertEqual(run.call_args.args[0][0], "ffprobe")
        run.return_value.stdout = '{"format": {"duration": 180}}'
        with self.assertRaises(RuntimeError):
            output.verify_action_mp4("part.mp4")
        run.side_effect = subprocess.TimeoutExpired("ffprobe", 30)
        with self.assertRaises(RuntimeError):
            output.verify_action_mp4("part.mp4")

    def test_settings_use_parts_and_ignore_legacy_controls(self):
        config = dict(split_parts=0, final_speed=.75, voice_id="abc")
        base = output.action_settings("source", config)
        self.assertEqual(base["split_parts"], 1)
        hidden = dict(config, duration_percent=95, auto_channel_extra_count=4,
                      random_mirror=True, hook_placement="start_and_middle", keep_original_audio=True)
        self.assertEqual(output.settings_key(base), output.settings_key(output.action_settings("source", hidden)))
        for key, value in (("split_parts", 10), ("final_speed", 2), ("voice_id", "different"),
                           ("frame_sub", {"sub_enabled": False})):
            other = output.action_settings("source", {**config, key: value})
            self.assertNotEqual(output.settings_key(base), output.settings_key(other))
        for invalid in (dict(split_parts=-1), dict(split_parts=11), dict(final_speed=.74),
                        dict(final_speed=2.01), dict(final_speed=float("nan"))):
            with self.subTest(config=invalid), self.assertRaises(ValueError):
                output.action_settings("source", invalid)


class StoryOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "out"
        self.settings = output.action_settings("source", dict(split_parts=2, final_speed=1.25))
        self.manifest = self.resume()

    def resume(self, **changes):
        return output.action_checkpoint(self.out, 42, 7, {**self.settings, **changes})

    def store(self, index):
        path = self.out / ("Z.mp4" if index == 1 else "A.mp4")
        path.write_bytes(b"test" * 3500)
        expected = 100.0 + index
        output.store_action_part(self.out, self.manifest, index, path, expected,
                                 f"Chuyện {index}", f"#tag{index}", dict(duration_sec=expected))
        return path

    @patch("core.action_story_output.verify_action_mp4")
    def test_resume_rechecks_in_story_order_and_stops_at_first_bad_file(self, verify):
        first, second = self.store(1), self.store(2)
        self.assertEqual(self.resume()["parts"], [str(first), str(second)])
        self.assertEqual(verify.call_args_list, [call(first, 101.0), call(second, 102.0)])
        caption = (self.out / "caption.txt").read_text(encoding="utf-8")
        self.assertIn("Chuyện 1 #tag1", caption)
        self.assertIn("Chuyện 2 #tag2", caption)
        verify.side_effect = [None, ValueError("short audio")]
        self.assertEqual(self.resume()["parts"], [str(first)])
        first.write_bytes(b"replaced")
        self.assertEqual(self.resume()["parts"], [])

    def test_out_of_order_parts_and_stale_settings(self):
        with self.assertRaises(ValueError):
            self.store(2)
        self.store(1)
        self.assertEqual(self.resume(final_speed=1.2)["parts"], [])
        self.assertEqual(self.resume(split_parts=1)["total_parts"], 1)

    def test_never_resume_another_job_or_outside_files(self):
        first = self.store(1)
        saved = output.read_manifest(self.out)
        outside = self.root / "external.mp4"
        first.rename(outside)
        saved["action_parts"][0]["path"] = str(outside)
        output.atomic_write_json(self.out / "manifest.json", saved)
        self.assertEqual(self.resume()["parts"], [])
        self.assertEqual(output.action_checkpoint(self.out, 43, 7, self.settings)["job_id"], 43)

    def test_partial_upload_does_not_reset_or_replace_modified_files(self):
        first = self.store(1)
        self.store(2)
        saved = output.read_manifest(self.out)
        saved["uploaded_parts"] = [1]
        output.atomic_write_json(self.out / "manifest.json", saved)
        first.write_bytes(b"changed")
        for changes in ({}, dict(split_parts=3), dict(final_speed=1.75), dict(source="other")):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                self.resume(**changes)
        self.assertEqual(output.read_manifest(self.out), saved)
        (self.out / "manifest.json").write_text("{", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            self.resume()

    def test_framing_disallows_double_speed_mirror_resplit_and_short_voice(self):
        from core import v2_frame_sub_renderer as renderer

        master = self.root / "master.mp4"
        master.touch()
        with patch.object(renderer, "_probe_video_info", return_value=(640, 360, 101)), \
                patch.object(renderer, "_run_ffmpeg_with_fallback") as encode:
            for invalid in (dict(speed=1.25), dict(volume_pct=120), dict(mirror=True),
                            dict(split_parts=2), dict(custom_ranges=[(0, 101)]),
                            dict(action_expected_sec=90), dict(action_expected_sec=None)):
                kwargs = {"action_expected_sec": 101, **invalid}
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    renderer.render_v2_final_parts(master, self.out, {"color_enabled": False},
                                                   action_manifest=self.manifest, **kwargs)
            encode.assert_not_called()

    def test_framing_checks_before_callback_and_keeps_correct_part_number(self):
        from core import v2_frame_sub_renderer as renderer

        first = self.store(1)
        master = self.root / "master.mp4"
        master.touch()
        ready = Mock()
        visual_check = Mock(side_effect=ValueError("wrong framing"))

        def fake_render(args, *_args, **_kwargs):
            Path(args[-1]).write_bytes(b"mock output" * 1000)

        def frame():
            return renderer.render_v2_final_parts(
                master, self.out, {"sub_enabled": False, "color_enabled": False}, title_text="Bridge",
                action_manifest=self.manifest, action_expected_sec=102, on_part_ready=ready,
                action_visual_check=visual_check)

        with patch.object(renderer, "_probe_video_info", return_value=(640, 360, 102)), \
                patch.object(renderer, "_gpu_encoder_args", return_value=("test", [])), \
                patch.object(renderer, "render_title_overlay_png", return_value=""), \
                patch.object(renderer, "_run_ffmpeg_with_fallback", side_effect=fake_render), \
                patch.object(output, "verify_action_mp4", side_effect=ValueError("too short")) as verify:
            with self.assertRaises(ValueError):
                frame()
            visual_check.assert_not_called()
            ready.assert_not_called()
            self.assertEqual(output.read_manifest(self.out)["parts"], [str(first)])
            verify.side_effect = None
            verify.return_value = dict(duration_sec=102)
            with self.assertRaisesRegex(ValueError, "wrong framing"):
                frame()
            ready.assert_not_called()
            self.assertEqual(list(self.out.glob('*.mp4')), [first])
            self.assertEqual(output.read_manifest(self.out)["parts"], [str(first)])
            visual_check.side_effect = None
            visual_check.return_value = {"accepted": True}
            second = frame()["parts"][0]
            self.assertIn("Part 2", Path(second).name)
            verify.assert_called_with(self.out / '_v2_tmp' / 'story_check_2.mp4', 102)
            self.assertTrue(Path(second).is_file())
            ready.assert_called_once_with(2, 2, second)
            saved = output.read_manifest(self.out)
            self.assertEqual(saved["parts"], [str(first), second])
            self.assertEqual(saved["action_parts"][1]["qa"]["framing"], {"accepted": True})
