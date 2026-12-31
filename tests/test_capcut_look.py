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
    def test_imported_background_survives_original_removal(self):
        from unittest.mock import patch
        from core import canvas_library
        from core.canvas_backgrounds import export_canvas_bg_png

        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "Ảnh ngoài.jpg"
            Image.new("RGB", (70, 40), "#223344").save(source)
            with patch.object(canvas_library, "LIBRARY_DIR", Path(root) / "Thư viện"):
                key = canvas_library.import_image(source)
                self.assertEqual(canvas_library.import_image(source), key)
                self.assertEqual(canvas_library.library_files(), [key])
                source.unlink()
                path = export_canvas_bg_png(dict(bg_mode="style", bg_style=key,
                                                canvas_width=180, canvas_height=320), Path(root) / "Nền.png")
                with Image.open(path) as image:
                    self.assertEqual(image.size, (180, 320))
                with self.assertRaises(ValueError):
                    canvas_library.load_image("../outside.png", 180, 320)

    def test_imported_frame_renders_alone_and_below_title(self):
        from unittest.mock import patch
        from core import canvas_library

        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "Viền.png"
            frame = Image.new("RGBA", (400, 700), (0, 0, 0, 0))
            ImageDraw.Draw(frame).rectangle((0, 0, 399, 200), fill=(200, 0, 0, 255))
            frame.save(source)
            with patch.object(canvas_library, "LIBRARY_DIR", Path(root) / "library"):
                key = canvas_library.import_image(source)
                cfg = dict(frame_overlay=key, canvas_width=400, canvas_height=700,
                           show_part_header=False, show_part_badge=False)
                output = Path(root) / "overlay.png"
                rnd.render_title_overlay_png("", cfg, output)
                with Image.open(output) as image:
                    self.assertEqual(image.getpixel((200, 70)), (200, 0, 0, 255))
                    self.assertEqual(image.getpixel((200, 500))[3], 0)
                cfg.update(show_part_header=True, part_header_style="white_pill", part_header_y_pct=12)
                rnd.render_title_overlay_png("Frame test", cfg, output)
                with Image.open(output) as image:
                    colors = image.crop((30, 50, 370, 120)).getcolors(maxcolors=24000)
                    self.assertTrue(any(color == (255, 255, 255, 255) for _, color in colors))

    def test_zoomed_pattern_aligns_with_export_on_thin_lines(self):
        import cv2
        import numpy as np
        from core.canvas_backgrounds import export_canvas_bg_png, render_style_preview_bgr

        cfg = dict(bg_mode="style", bg_style="art_deco", bg_style_zoom_pct=146,
                   bg_style_dim_pct=26, canvas_width=1440, canvas_height=1080)
        with tempfile.TemporaryDirectory() as root:
            path = export_canvas_bg_png(cfg, Path(root) / "Ảnh nền.png")
            full = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(full.shape, (1080, 1440, 3))
        # Rounding the zoom crop at preview size shifts the fan's fine lines.
        expected = cv2.resize(full, (480, 360), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(render_style_preview_bgr(cfg, 1440, 1080), expected)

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


class TestCapCutBlur(unittest.TestCase):
    def test_blur_preserves_solid_color_at_all_presets(self):
        import numpy as np
        from core.canvas_backgrounds import render_live_blur_bgr

        source = np.full((180, 320, 3), (51, 132, 209), np.uint8)
        for strength in (4, 12, 26, 44, 68, 80):
            with self.subTest(strength=strength):
                result = render_live_blur_bgr(source, 260, 347, strength)
                self.assertEqual(result.shape, (347, 260, 3))
                np.testing.assert_array_equal(result, np.broadcast_to(source[0, 0], result.shape))

    def test_blur_strength_scales_with_canvas_size(self):
        import cv2
        import numpy as np
        from core.canvas_backgrounds import blur_sigma, render_live_blur_bgr

        source = np.zeros((180, 320, 3), np.uint8)
        source[:, 160:] = 255
        for strength in (12, 26, 44, 68):
            with self.subTest(strength=strength):
                small = render_live_blur_bgr(source, 360, 480, strength)
                large = render_live_blur_bgr(source, 1440, 1920, strength)
                reduced = cv2.resize(large, (360, 480), interpolation=cv2.INTER_AREA)
                self.assertLess(np.abs(small.astype(float) - reduced).mean(), 0.4)
                self.assertAlmostEqual(blur_sigma(strength, 1440, 1920),
                                       4 * blur_sigma(strength, 360, 480))

    def test_gpu_blur_texture_refreshes_for_frame_strength_and_aspect(self):
        import numpy as np
        from unittest.mock import MagicMock, patch
        from studios.capcut_preview_gpu import PreviewGPURenderer

        fn = MagicMock()
        fn.glGetError.return_value = 0
        renderer = PreviewGPURenderer(fn)
        source = np.full((180, 320, 3), 100, np.uint8)
        with patch.object(renderer, "_gen_tex", return_value=7):
            renderer.upload_frame(source)
            fn.reset_mock()
            self.assertEqual(renderer.get_live_bg_texture(1440, 1920, 68), (7, 0.75))
            self.assertEqual(fn.glTexImage2D.call_count, 1)
            renderer.get_live_bg_texture(1440, 1920, 68)
            fn.glTexSubImage2D.assert_not_called()
            renderer.get_live_bg_texture(1440, 1920, 26)
            self.assertEqual(fn.glTexSubImage2D.call_count, 1)
            renderer.upload_frame(source + 50)
            fn.reset_mock()
            renderer.get_live_bg_texture(1440, 1920, 26)
            fn.glTexSubImage2D.assert_called_once()
            uploaded = fn.glTexSubImage2D.call_args.args[-1]
            self.assertEqual(int(uploaded[0, 0, 0]), 150)
            renderer.get_live_bg_texture(1920, 1080, 26)
            fn.glTexImage2D.assert_called_once()

    def test_ffmpeg_blur_matches_preview_at_edges_and_center(self):
        import shutil
        import subprocess
        import numpy as np
        from core.canvas_backgrounds import blur_ffmpeg_filter, render_live_blur_bgr

        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg is unavailable")
        source = np.zeros((180, 320, 3), np.uint8)
        source[:90, :160] = (30, 140, 230)
        source[:90, 160:] = (210, 60, 20)
        source[90:, :160] = (90, 230, 30)
        source[90:, 160:] = (240, 190, 150)
        source[-7:] = (10, 10, 10)
        for strength in (12, 26, 44, 68):
            for width, height in ((360, 480), (480, 270), (360, 450)):
                with self.subTest(strength=strength, size=(width, height)):
                    process = subprocess.run(
                        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                         "-s", "320x180", "-i", "pipe:0", "-vf",
                         blur_ffmpeg_filter(width, height, strength),
                         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                        input=source.tobytes(), capture_output=True, timeout=30,
                        creationflags=rnd.CREATE_NO_WINDOW, check=True,
                    )
                    exported = np.frombuffer(process.stdout, np.uint8).reshape(height, width, 3)
                    preview = render_live_blur_bgr(source, width, height, strength)
                    error = np.abs(exported.astype(float) - preview.astype(float))
                    self.assertLess(error.mean(), 1.5)
                    self.assertLess(np.percentile(error, 99), 5)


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
