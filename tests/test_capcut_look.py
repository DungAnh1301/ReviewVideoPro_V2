# -*- coding: utf-8 -*-
"""Regression tests for CapCut PC 3:4 framing/title (subtitle style intentionally unchanged)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import v2_frame_sub_renderer as rnd  # noqa: E402
from data import bkt_db  # noqa: E402


class TestCapCutFraming(unittest.TestCase):
    def test_34_uses_independent_xy_scale_like_capcut(self):
        cfg = {
            "aspect_ratio": "3:4",
            "canvas_width": 1440,
            "canvas_height": 1920,
            "video_zoom_pct": 116.0,
            "video_scale_x_pct": 116.0,
            "video_scale_y_pct": 171.0,
        }
        layout = rnd._compute_video_layout(1440, 1920, 1920, 1080, cfg)
        # fit-inside 16:9 -> 1440x810; CapCut 116% x 171% -> ~1670x1385
        self.assertAlmostEqual(layout["full_w"], 1440 * 1.16, delta=1.0)
        self.assertAlmostEqual(layout["full_h"], 810 * 1.71, delta=1.0)
        self.assertEqual(layout["fg_w"] % 2, 0)
        self.assertEqual(layout["fg_h"] % 2, 0)
        # Blur bands ~14% mỗi bên giống export CapCut 1080x1440 thật
        bars = (1920 - layout["fg_h"]) / 2.0
        self.assertGreater(bars, 230)
        self.assertLess(bars, 300)

    def test_legacy_zoom_fallback_when_xy_are_default(self):
        layout = rnd._compute_video_layout(
            1440, 1920, 1920, 1080,
            {"video_zoom_pct": 120.0, "video_scale_x_pct": 100, "video_scale_y_pct": 100},
        )
        self.assertAlmostEqual(layout["sx"], 1.20, places=3)
        self.assertAlmostEqual(layout["sy"], 1.20, places=3)

    def test_merge_account_config_keeps_independent_scales(self):
        merged = bkt_db.merge_account_config({
            "frame_sub": {
                "aspect_ratio": "3:4",
                "video_zoom_pct": 116.0,
                "video_scale_x_pct": 116.0,
                "video_scale_y_pct": 171.0,
            }
        })
        fs = merged["frame_sub"]
        self.assertEqual(fs["video_scale_x_pct"], 116.0)
        self.assertEqual(fs["video_scale_y_pct"], 171.0)
        self.assertEqual(fs["part_layout_mode"], "combined")


class TestCapCutTitle(unittest.TestCase):
    def test_bundled_capcut_title_font_exists(self):
        self.assertTrue((ROOT / "assets" / "fonts" / "Metropolis-Medium.ttf").is_file())
        # Không đụng style phụ đề: không bundle ZY Oliver nữa.
        self.assertFalse((ROOT / "assets" / "fonts" / "ZY Oliver.ttf").exists())
        font = rnd._pick_multinational_font("Can his tough-guy act survive her", "US", 56)
        self.assertEqual(font.getname()[0], "Metropolis")
        # Dấu câu thông minh / fullwidth phổ biến vẫn giữ font CapCut, không rơi về Segoe UI.
        for sample in ("America’s Funniest Home Videos", "Why did she do that？"):
            f2 = rnd._pick_multinational_font(rnd._normalize_title_punctuation(sample), "US", 56)
            self.assertEqual(f2.getname()[0], "Metropolis")

    def test_title_white_pill_geometry_and_greedy_wrap(self):
        cfg = {
            "canvas_width": 1440,
            "canvas_height": 1920,
            "part_header_style": "white_pill",
            "part_header_y_pct": 12.0,
            "part_header_font_size": 75,
            "show_part_header": True,
            "show_part_badge": False,
        }
        title = "Why did a simple shoulder rub turn into spine squatting？"
        font = rnd._pick_multinational_font(rnd._normalize_title_punctuation(title), "US", 75)
        draw = ImageDraw.Draw(Image.new("RGBA", (1440, 1920)))
        lines = rnd._wrap_text_by_pixels(
            draw, rnd._normalize_title_punctuation(title), font, int(1440 * 0.845)
        )
        self.assertEqual(lines, ["Why did a simple shoulder rub", "turn into spine squatting?"])
        with tempfile.TemporaryDirectory() as td:
            out = rnd.render_title_overlay_png(title, cfg, Path(td) / "title.png")
            im = Image.open(out)
            bb = im.getchannel("A").getbbox()
        self.assertIsNotNone(bb)
        x0, y0, x1, y1 = bb
        # Pill trắng canh giữa ngang, tâm dọc đúng 12% chiều cao khung (chuẩn export CapCut thật).
        self.assertAlmostEqual((x0 + x1) / 2.0, 720.0, delta=2.5)
        self.assertAlmostEqual((y0 + y1) / 2.0, 1920 * 0.12, delta=2.5)
        self.assertGreater(x1 - x0, 1440 * 0.78)
        self.assertLessEqual(x1 - x0, 1440 * 0.90)
        self.assertGreaterEqual(y0, 16)
        self.assertGreater(x0, 40)
        self.assertLess(x1, 1400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
