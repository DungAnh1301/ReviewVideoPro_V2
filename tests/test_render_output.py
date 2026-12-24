# -*- coding: utf-8 -*-
"""Unit tests for lightweight 1080p30 CapCut-like output settings in the V2 renderer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
