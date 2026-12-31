# -*- coding: utf-8 -*-
"""Unit tests for lightweight 1080p30 CapCut-like output settings in the V2 renderer."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import v2_frame_sub_renderer as rnd  # noqa: E402


class TestComputeOutputSize(unittest.TestCase):
    """Chuẩn CapCut 1080p: cạnh ngắn 1080, cạnh dài tối đa 1920, giữ tỉ lệ."""

    def test_34_1440x1920_scales_to_1080x1440(self):
        self.assertEqual(rnd._compute_output_size(1440, 1920, {}), (1080, 1440))

    def test_916_1080x1920_stays(self):
        self.assertEqual(rnd._compute_output_size(1080, 1920, {}), (1080, 1920))

    def test_43_1440x1080_stays(self):
        self.assertEqual(rnd._compute_output_size(1440, 1080, {}), (1440, 1080))

    def test_45_1080x1350_stays(self):
        self.assertEqual(rnd._compute_output_size(1080, 1350, {}), (1080, 1350))

    def test_11_1080x1080_stays(self):
        self.assertEqual(rnd._compute_output_size(1080, 1080, {}), (1080, 1080))

    def test_169_1920x1080_stays(self):
        self.assertEqual(rnd._compute_output_size(1920, 1080, {}), (1920, 1080))

    def test_4k_landscape_scales_to_1920x1080(self):
        self.assertEqual(rnd._compute_output_size(3840, 2160, {}), (1920, 1080))

    def test_4k_vertical_scales_to_1080x1920(self):
        self.assertEqual(rnd._compute_output_size(2160, 3840, {}), (1080, 1920))

    def test_2k_square_scales_to_1080x1080(self):
        self.assertEqual(rnd._compute_output_size(2160, 2160, {}), (1080, 1080))

    def test_tall_canvas_capped_by_height(self):
        self.assertEqual(rnd._compute_output_size(1080, 2400, {}), (864, 1920))

    def test_even_dimensions_and_override(self):
        out = rnd._compute_output_size(1440, 1920, {"max_output_width": 720, "max_output_height": 1280})
        self.assertEqual(out, (720, 960))
        self.assertEqual(out[0] % 2, 0)
        self.assertEqual(out[1] % 2, 0)


class TestCapcutEncoderArgs(unittest.TestCase):
    """Hồ sơ xuất chuẩn CapCut: HEVC Main hvc1 1080p ~7.1 Mbps (3:4), AAC 44.1kHz 192k."""

    def _args_for(self, hw_enc: str, hevc_ok: bool = True):
        with patch.object(rnd.hardware_manager, "get_hardware_profile", return_value={"encoder": hw_enc}), \
                patch.object(rnd, "_hevc_encoder_available", return_value=hevc_ok):
            return rnd._gpu_encoder_args()

    def _assert_capcut_common(
        self,
        args: list[str],
        codec: str,
        rate_args: tuple[str, ...] = ("-b:v", "7.1M", "-maxrate", "10.2M", "-bufsize", "14.2M"),
    ):
        joined = " ".join(args)
        self.assertIn(f"-c:v {codec}", joined)
        self.assertIn(" ".join(rate_args), joined)
        self.assertIn("-profile:v main", joined)
        self.assertIn("-tag:v hvc1", joined)
        self.assertIn("-pix_fmt yuv420p", joined)
        self.assertIn("-colorspace bt709", joined)
        self.assertIn("-color_primaries bt709", joined)
        self.assertIn("-color_trc bt709", joined)
        self.assertIn("-color_range tv", joined)

    def test_nvenc_uses_capcut_hevc_profile(self):
        enc, args = self._args_for("h264_nvenc")
        self.assertEqual(enc, "hevc_nvenc")
        joined = " ".join(args)
        self.assertIn("-preset p4", joined)
        self.assertIn("-rc vbr", joined)
        self._assert_capcut_common(args, "hevc_nvenc")

    def test_qsv_and_amf_use_hevc_when_available(self):
        for hw, expected in (("h264_qsv", "hevc_qsv"), ("h264_amf", "hevc_amf")):
            enc, args = self._args_for(hw)
            self.assertEqual(enc, expected)
            self._assert_capcut_common(args, expected)

    def test_cpu_only_falls_back_to_libx265_same_profile(self):
        enc, args = self._args_for("libx264")
        self.assertEqual(enc, "libx265")
        self._assert_capcut_common(args, "libx265")

    def test_nvenc_unavailable_falls_back_to_libx265(self):
        enc, args = self._args_for("h264_nvenc", hevc_ok=False)
        self.assertEqual(enc, "libx265")
        self._assert_capcut_common(args, "libx265")

    def test_single_1080p30_tier_not_pixel_scaled(self):
        """CapCut thật: 3:4 (1080×1440) và 9:16 (1080×1920) đều tag 10200000, video ~7.1–7.2 Mbps."""
        self.assertEqual(
            rnd._capcut_rate_args(),
            ["-b:v", "7.1M", "-maxrate", "10.2M", "-bufsize", "14.2M"],
        )
        self.assertEqual(rnd.CAPCUT_VIDEO_BITRATE, "7.1M")
        self.assertEqual(rnd.CAPCUT_VIDEO_MAXRATE, "10.2M")

    def test_audio_and_color_match_capcut(self):
        self.assertEqual(rnd.CAPCUT_AUDIO_BITRATE, "192k")
        self.assertEqual(rnd.CAPCUT_AUDIO_SAMPLE_RATE, "44100")
        self.assertIn("color_primaries=bt709", rnd.CAPCUT_COLOR_FILTER)
        self.assertIn("color_trc=bt709", rnd.CAPCUT_COLOR_FILTER)
        self.assertIn("colorspace=bt709", rnd.CAPCUT_COLOR_FILTER)
        self.assertIn("range=tv", rnd.CAPCUT_COLOR_FILTER)

    def test_hevc_availability_is_cached(self):
        rnd._HEVC_AVAIL_CACHE.clear()
        with patch.object(rnd.hardware_manager, "test_encoder_with_options", return_value=True) as m:
            self.assertTrue(rnd._hevc_encoder_available("hevc_nvenc"))
            self.assertTrue(rnd._hevc_encoder_available("hevc_nvenc"))
            self.assertEqual(m.call_count, 1)
        rnd._HEVC_AVAIL_CACHE.clear()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class TestFirstVideoFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.source = cls.root / "late_first_frame.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2",
             "-vf", "drawbox=x=100:y=50:w=120:h=80:color=blue:t=fill,setpts=PTS+1/(30*TB)",
             "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "18", "-c:a", "aac", str(cls.source)],
            check=True, capture_output=True, timeout=30, creationflags=rnd.CREATE_NO_WINDOW,
        )
        cls.background = cls.root / "background.png"
        Image.new("RGB", (320, 480), "red").save(cls.background)

    def test_frame_zero_contains_video_after_seeking_and_speed_changes(self):
        info = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=start_time", "-of", "json", str(self.source)],
            check=True, capture_output=True, timeout=20, creationflags=rnd.CREATE_NO_WINDOW,
        )
        self.assertGreater(float(json.loads(info.stdout)["streams"][0]["start_time"]), 0.02)
        cases = [("style", 0.0, 1.0), ("image", 0.711, 1.0),
                 ("color", 0.2, 1.5), ("black", 0.711, 0.75), ("blur", 0.711, 1.0)]
        encoder = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p"]
        for mode, start, speed in cases:
            with self.subTest(background=mode, start=start, speed=speed):
                config = dict(canvas_width=320, canvas_height=480, bg_mode=mode, bg_style="sunburst",
                              bg_color="#FF0000", bg_image_path=str(self.background),
                              sub_enabled=False, color_enabled=False, show_part_header=False, show_part_badge=False)
                with patch.object(rnd, "_gpu_encoder_args", return_value=("test", encoder)):
                    result = rnd.render_v2_final_parts(
                        self.source, self.root / mode, config,
                        custom_ranges=[(start, start + 0.6)], speed=speed)
                decoded = subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", result["parts"][0],
                     "-frames:v", "2", "-vf", "crop=16:16:(iw-16)/2:(ih-16)/2",
                     "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                    check=True, capture_output=True, timeout=30, creationflags=rnd.CREATE_NO_WINDOW,
                )
                frame_bytes = 16 * 16 * 3
                self.assertEqual(len(decoded.stdout), 2 * frame_bytes)
                for index in range(2):
                    pixels = decoded.stdout[index * frame_bytes:(index + 1) * frame_bytes]
                    red, green, blue = [sum(pixels[channel::3]) / 256 for channel in range(3)]
                    self.assertGreater(blue, max(red, green) + 100, f"Frame {index} is missing foreground video")


if __name__ == "__main__":
    unittest.main(verbosity=2)
