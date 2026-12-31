"""Rich subtitle frames share source timing and export with real alpha."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops
import numpy as np

from core import capcut_text_styles as styles
from core.capcut_caption_scene import CaptionScene, render_overlay, sample_keyframes, word_state


class CaptionSceneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(styles, "LIBRARY_DIR", self.root))
        (self.root / "fonts").mkdir()
        font = Path(__file__).resolve().parents[1] / "assets/fonts/Metropolis-Medium.ttf"
        shutil.copyfile(font, self.root / "fonts/font.ttf")
        self.record = {"id": "12345", "label": "Scene test", "font_file": "fonts/font.ttf",
            "font_family": "Metropolis", "style": {"font_file": "fonts/font.ttf", "font_family": "Metropolis",
                "fill": {"content": {"render_type": "gradient", "gradient": {"color": [[1, 0, 0], [0, 0, 1]], "angle": 90}}},
                "strokes": [], "shadows": []},
            "caption_scene": {"motion": {"mode": "word_fade", "words_per_page": 2}}}
        styles._save_style(self.record)
        self.cfg = {"canvas_width": 320, "canvas_height": 480, "sub_font_size": 40, "sub_y_pct": 70}
        styles.apply_style(self.cfg, "12345")
        self.cues = [{"start": 0, "end": 3, "text": "First second", "words": [
            {"start": 0, "end": 1, "text": "First"}, {"start": 1.2, "end": 3, "text": "second"}]}]

    def test_rich_style_configuration_and_gradient_frame(self):
        self.assertEqual(self.cfg["sub_text_color"], "#FF0000")
        scene = CaptionScene(self.cfg, self.cues)
        frame = scene.frame(0.5)
        box = frame.getbbox()
        self.assertIsNotNone(box)
        self.assertLess(box[2], 160)
        pixels = np.asarray(frame)
        self.assertTrue(np.any((pixels[:, :, 0] > pixels[:, :, 2]) & (pixels[:, :, 3] > 0)))
        self.assertTrue(np.any((pixels[:, :, 2] > pixels[:, :, 0]) & (pixels[:, :, 3] > 0)))
        self.assertIsNone(scene.frame(3.1).getbbox())

    def test_cropped_overlay_matches_full_frame(self):
        scene = CaptionScene(self.cfg, self.cues)
        top, height = scene.overlay_region()
        full = scene.frame(2)
        cropped = scene.frame(2, top, height)
        self.assertIsNone(ImageChops.difference(full.crop((0, top, 320, top + height)), cropped).getbbox())

    def test_word_fade_hold_and_cut_phase(self):
        motion = {"mode": "word_fade"}
        self.assertEqual(word_state(motion, 1, 2, 0.5)["alpha"], 0)
        self.assertEqual(word_state(motion, 1, 2, 1.5)["alpha"], 0.5)
        self.assertEqual(word_state(motion, 1, 2, 2.25)["alpha"], 1)
        # A part cut at 1.25 played at 2x reaches the same source phase after .125s.
        self.assertEqual(word_state(motion, 1, 2, 1.25 + 0.125 * 2)["alpha"], 0.5)

    def test_motion_endpoints_and_highlight_persistence(self):
        elastic = {"mode": "word_elastic", "decay": 7, "phase": .075, "period": .3}
        self.assertEqual(word_state(elastic, 0, 1, 0)["scale"], 0)
        self.assertGreater(word_state(elastic, 0, 1, .1)["scale"], 1.2)
        self.assertEqual(word_state(elastic, 0, 1, .1, pop=0)["scale"], 1)
        pop = {"mode": "word_pop", "active_color": [0, 1, 1], "after_color": [1, 1, 1]}
        self.assertEqual(word_state(pop, 1, 2, .5)["alpha"], 0)
        self.assertAlmostEqual(word_state(pop, 1, 2, 1.5)["alpha"], 2 ** -.5)
        self.assertEqual(word_state(pop, 1, 2, 2.1)["color"], [1, 1, 1])
        highlight = {"mode": "word_highlight", "active_color": [1, 1, 0], "keep_color": True}
        self.assertEqual(word_state(highlight, 1, 2, 2.5)["color"], [1, 1, 0])

    def test_manual_active_color_and_keyword_style_are_rendered(self):
        self.record["style"]["fill"] = {"content": {"solid": {"color": [.9, 0, 0]}}}
        self.record["caption_scene"]["motion"] = {"mode": "word_highlight", "words_per_page": 2,
                                                    "active_color": [1, 1, 0], "color_if_white": True}
        self.record["caption_scene"]["keyword_style"] = {**self.record["style"],
            "fill": {"content": {"solid": {"color": [0, 0, 1]}}}, "size_scale": 1.2}
        styles._save_style(self.record)
        styles.apply_style(self.cfg, "12345")
        self.assertEqual(self.cfg["sub_active_color"], "#E60000")
        self.cfg["sub_active_color"] = "#00FF00"
        ordinary = np.asarray(CaptionScene(self.cfg, self.cues).frame(.5))
        self.assertTrue(np.any((ordinary[:, :, 1] > 200) & (ordinary[:, :, 3] > 0)))
        self.cues[0]["words"][0]["is_keyword"] = True
        keyword = np.asarray(CaptionScene(self.cfg, self.cues).frame(.5))
        self.assertTrue(np.any((keyword[:, :, 2] > 200) & (keyword[:, :, 3] > 0)))

    def test_additional_motion_modes_generate_visible_frames(self):
        (self.root / "caption_assets").mkdir()
        Image.new("RGBA", (30, 40), "white").save(self.root / "caption_assets/paper.png")
        mapping = {"words": {"1": {"first": ["car"]}}, "assets": {"car": "caption_assets/paper.png"}}
        (self.root / "caption_assets/emoji.json").write_text(json.dumps(mapping), encoding="utf-8")
        modes = [
            {"mode": "word_elastic", "words_per_page": 1},
            {"mode": "word_reveal", "words_per_page": 2},
            {"mode": "character_reveal", "words_per_page": 2, "reveal_span": .15},
            {"mode": "page_wipe", "words_per_page": 1, "overlap": .12},
            {"mode": "word_box", "words_per_page": 2, "box_color": [0, 0, 1]},
            {"mode": "typewriter_cursor", "weights": [1, 2], "slow_weights": [1, 2],
             "cursor_file": "caption_assets/paper.png"},
            {"mode": "word_highlight", "words_per_page": 2, "emoji": True,
             "emoji_map": "caption_assets/emoji.json", "active_color": [1, 1, 0]},
            {"mode": "collage", "adaptive_pages": True, "page_patterns": [[1], [10, 10], [8]],
             "page_cases": [0, 2, 1], "paper_files": ["caption_assets/paper.png"] * 8,
             "jitter_points": {"1": [[400, 400], [401, 399], [398, 402], [400, 400], [401, 401]]}},
        ]
        for motion in modes:
            with self.subTest(mode=motion["mode"]):
                self.record["caption_scene"]["motion"] = motion
                styles._save_style(self.record)
                styles.apply_style(self.cfg, "12345")
                scene = CaptionScene(self.cfg, self.cues)
                self.assertIsNotNone(scene.frame(.5).getbbox())
                self.assertIsNotNone(scene.frame(2.5).getbbox())

    def test_lsanim_cubic_keeps_endpoints_and_handles(self):
        frames = [{"t": 0, "v": 0, "it": "cubic", "vo": 0.33, "vto": 0.165},
                  {"t": 0.5, "v": 1, "it": "cubic", "vi": 0.66, "vti": -0.17}]
        self.assertEqual(sample_keyframes(frames, 0), 0)
        self.assertAlmostEqual(sample_keyframes(frames, 0.5), 1, places=6)
        self.assertAlmostEqual(sample_keyframes(frames, 0.25), 0.5, delta=0.015)

    def test_gui_selection_roundtrip_and_shared_preview(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtWidgets import QApplication
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget
        app = QApplication.instance() or QApplication([])
        widget = CapCutFrameSubStudioWidget({"hdr_strength": 17})
        try:
            widget.cmb_sub_style.setCurrentIndex(widget.cmb_sub_style.findData("12345"))
            cfg = widget.get_config()
            self.assertEqual(cfg["sub_capcut_style"], "12345")
            self.assertEqual(cfg["sub_font"], "Metropolis")
            self.assertEqual(cfg["hdr_strength"], 17)
            self.assertFalse(widget.spn_wpl.isEnabled())
            self.assertEqual(widget.spn_wpl.value(), 2)
            self.assertFalse(widget.cmb_sub_animation.isEnabled())
            self.assertFalse(widget.sld_pop.isEnabled())
            widget.load_config(json.loads(json.dumps(cfg)))
            self.assertEqual(widget.get_config(), cfg)
            widget.canvas._word_progress = 0.5
            image = QImage(270, 480, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            widget.canvas._paint_caption_scene(painter, QRectF(0, 0, 270, 480))
            painter.end()
            self.assertEqual(widget.canvas._caption_scene_error, "")
            self.assertIsNotNone(image.constBits())
            self.assertTrue(any(image.pixelColor(x, y).alpha() for x in range(270) for y in range(480)))
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()

    def test_gui_template_picker_button_opens_list_in_full_width_group(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QComboBox
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget
        app = QApplication.instance() or QApplication([])
        with patch.object(QComboBox, "showPopup") as show_popup:
            widget = CapCutFrameSubStudioWidget(self.cfg)
        try:
            selector = widget.cmb_sub_style
            group = selector.parentWidget()
            group.resize(320, group.sizeHint().height())
            group.layout().activate()
            self.assertEqual(group.title(), "Mẫu phụ đề CapCut")
            self.assertEqual(selector.accessibleName(), "Chọn mẫu phụ đề")
            self.assertEqual(selector.width(), group.layout().contentsRect().width())
            self.assertGreaterEqual(selector.height(), 34)
            self.assertTrue(group.rect().contains(widget.btn_choose_sub_template.geometry().topLeft()))
            self.assertTrue(group.rect().contains(widget.btn_scan_sub_templates.geometry().bottomRight()))
            self.assertIsNot(group, widget.cmb_font.parentWidget())
            before = widget.get_config()
            widget.btn_choose_sub_template.click()
            show_popup.assert_called_once()
            self.assertEqual(widget.get_config(), before)
            self.assertEqual(selector.currentData(), "12345")
            self.assertEqual(selector.toolTip(), selector.currentText())
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()

    def test_gui_scan_reloads_presets_and_preserves_configuration(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMessageBox
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget
        app = QApplication.instance() or QApplication([])
        widget = CapCutFrameSubStudioWidget(self.cfg)
        try:
            before = widget.get_config()
            self.record["id"] = "54321"
            self.record["label"] = "New download"
            styles._save_style(self.record)
            with patch.object(QMessageBox, "information") as message:
                widget._on_sub_templates_imported({"results": [{"id": "54321", "status": "imported"}]})
            self.assertGreaterEqual(widget.cmb_sub_style.findData("54321"), 0)
            self.assertEqual(widget.get_config(), before)
            self.assertEqual(widget.cmb_sub_style.currentData(), "12345")
            self.assertTrue(widget.btn_scan_sub_templates.isEnabled())
            message.assert_called_once()
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()

    def test_normal_render_limits_sped_up_scene_to_part_duration(self):
        from core import v2_frame_sub_renderer as renderer
        from review_engine.review_features import review_scope
        source = self.root / "source.mp4"
        source.write_bytes(b"source")
        overlay = self.root / "overlay.mov"
        overlay.write_bytes(b"overlay")
        commands = []
        def finish(gpu_command, cpu_command, **kwargs):
            commands.extend((gpu_command, cpu_command))
            Path(gpu_command[-1]).write_bytes(b"v" * 10001)
        with patch.object(renderer, "_probe_video_info", return_value=(320, 240, 6)), \
             patch.object(renderer, "_gpu_encoder_args", return_value=("test", [])), \
             patch.object(renderer, "render_title_overlay_png", return_value=""), \
             patch.object(renderer, "_run_ffmpeg_with_fallback", side_effect=finish), \
             patch("core.capcut_caption_scene.render_overlay", return_value=(str(overlay), 200)) as render, review_scope():
            renderer.render_v2_final_parts(source, self.root / "output", dict(self.cfg, bg_mode="black"),
                                           word_cues=self.cues, custom_ranges=[(1.7, 4.7)], speed=1.5)
        self.assertEqual(render.call_args.args[-3:], (1.7, 4.7, 1.5))
        for command in commands:
            limits = [command[i + 1] for i, value in enumerate(command) if value == "-t"]
            self.assertEqual(limits, ["3.000", "2.000000"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_overlay_export_uses_alpha_and_speed_duration(self):
        path, top = render_overlay(self.cues, self.cfg, self.root / "overlay.mov", 0.5, 1.5, speed=2)
        result = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                 "stream=pix_fmt,nb_frames:format=duration", "-of", "json", path],
                                capture_output=True, text=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        probe = json.loads(result.stdout)
        self.assertEqual(probe["streams"][0]["pix_fmt"], "argb")
        self.assertEqual(int(probe["streams"][0]["nb_frames"]), 15)
        self.assertAlmostEqual(float(probe["format"]["duration"]), 0.5, places=2)
        self.assertGreaterEqual(top, 0)
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1",
                                  "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"],
                                 capture_output=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        scene = CaptionScene(self.cfg, self.cues)
        region_top, height = scene.overlay_region()
        frame = Image.frombytes("RGBA", (scene.width, height), decoded.stdout)
        self.assertIsNone(ImageChops.difference(frame, scene.frame(.5, region_top, height)).getbbox())


if __name__ == "__main__":
    unittest.main()
