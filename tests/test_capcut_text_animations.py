"""Downloaded caption motion reveals words and shares the preview easing."""

import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import capcut_text_animations as animations
from core.v2_frame_sub_renderer import build_karaoke_ass


class CapCutTextAnimationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(patch.object(animations, "LIBRARY_DIR", self.root / "library"))
        self.source = self.root / "96434224" / "package" / "TextAnim.lua"
        self.source.parent.mkdir(parents=True)
        self.source.write_text("""
            local beforeReadWordFunc = function()
                local alpha = 0
                local scale = 0
            end
            local readingWordFunc = function(_obj, _p)
                local function sineOut(t) return math.sin(math.pi * t * .5) end
                local scale = mix(1.30, 1, sineOut(_p))
                local alpha = sineOut(_p)
                letterColorRGBA = Amaz.Color(0.12,1,0.86, 1)
            end
            local afterReadWordFunc = function()
                letterColorRGBA = Amaz.Color(1, 1, 1, 1)
            end
        """, encoding="utf-8")
        self.key = animations.import_word_pop_animation(self.source, "Mẫu chuyển động")
        self.cfg = {"canvas_width": 1080, "canvas_height": 1920, "sub_font": "Arial Black",
                    "sub_font_size": 88, "sub_words_per_line": 3}
        animations.apply_animation(self.cfg, self.key)

    def test_profile_persists_with_parameters_from_download(self):
        self.source.unlink()
        profile = animations.list_animations()[0]
        self.assertEqual(profile["id"], self.key)
        self.assertEqual(profile["scale_from"], 1.3)
        self.assertEqual(profile["active_color"], "#1FFFDB")
        self.assertEqual(self.cfg["sub_pop_scale_pct"], 130)
        self.assertIsNone(animations.get_animation("../escape"))

    def test_unsupported_motion_is_rejected(self):
        self.source.write_text("return {}", encoding="utf-8")
        with self.assertRaises(ValueError):
            animations.import_word_pop_animation(self.source, "Unsupported")

    def test_easing_and_layout_share_fixed_word_centers(self):
        self.assertEqual(animations.word_transform(self.cfg, 0), (1.3, 0))
        scale, alpha = animations.word_transform(self.cfg, 0.5)
        self.assertAlmostEqual(alpha, math.sqrt(0.5))
        self.assertAlmostEqual(scale, 1.3 - 0.3 * math.sqrt(0.5))
        self.assertEqual(animations.word_transform(self.cfg, 1), (1, 1))
        centers, fit = animations.word_layout([800, 650], 25, 984, 1.3)
        self.assertLess(fit, 1)
        self.assertLessEqual(max(abs(x) + width * fit * 1.3 / 2
                                 for x, width in zip(centers, [800, 650])), 492.01)

    def test_ass_uses_word_times_and_delays_future_words(self):
        cues = [{"start": 1, "end": 4, "text": "First second",
                 "words": [{"start": 1, "end": 1.5, "text": "First"},
                           {"start": 1.75, "end": 4, "text": "second"}]}]
        path = build_karaoke_ass(cues, self.cfg, self.root / "motion.ass", speed=2)
        text = Path(path).read_text(encoding="utf-8")
        rows = [row.split(",", 9) for row in text.splitlines() if row.startswith("Dialogue:")]
        self.assertEqual(len(rows), 3)
        first, hold, second = rows
        self.assertEqual(first[1:3], ["0:00:00.50", "0:00:00.75"])
        self.assertEqual(second[1:3], ["0:00:00.88", "0:00:02.00"])
        self.assertIn("\\alpha&HFF&", first[-1])
        self.assertIn("\\fscx130.000", first[-1])
        self.assertIn("\\alpha&H00&", first[-1])
        self.assertIn("\\an5", first[-1])
        self.assertTrue(first[-1].endswith("First"))
        self.assertTrue(second[-1].endswith("second"))
        self.assertNotIn("second", first[-1])
        self.assertEqual(first[-1].split("\\pos(")[1].split(")")[0],
                         hold[-1].split("\\pos(")[1].split(")")[0])

    def test_saved_selection_and_preview_use_imported_animation(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtWidgets import QApplication
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget

        app = QApplication.instance() or QApplication([])
        widget = CapCutFrameSubStudioWidget({"hdr_strength": 17})
        try:
            widget.cmb_sub_animation.setCurrentIndex(widget.cmb_sub_animation.findData(self.key))
            config = widget.get_config()
            self.assertEqual(config["sub_capcut_animation"], self.key)
            self.assertEqual(config["hdr_strength"], 17)
            self.assertEqual(config["sub_active_color"], "#1FFFDB")
            widget.load_config(json.loads(json.dumps(config)))
            self.assertEqual(widget.cmb_sub_animation.currentData(), self.key)
            canvas = widget.canvas
            self.assertEqual(canvas._anim_timer.interval(), 33)
            canvas._word_tick = 0
            image = QImage(270, 480, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            canvas._word_progress = 0.5
            canvas._paint_capcut_word_animation(painter, QRectF(0, 0, 270, 480), 0.25)
            painter.end()
            self.assertTrue(any(image.pixelColor(x, y).alpha() for x in range(270) for y in range(340, 410)))
            widget.cmb_sub_animation.setCurrentIndex(0)
            self.assertEqual(widget.get_config()["sub_capcut_animation"], "")
            self.assertEqual(canvas._anim_timer.interval(), 520)
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()

    def test_trim_resumes_motion_and_keeps_completed_words(self):
        cues = [{"start": 0, "end": 3, "text": "First second third",
                 "words": [{"start": 0, "end": 1, "text": "First"},
                           {"start": 1, "end": 2, "text": "second"},
                           {"start": 2, "end": 3, "text": "third"}]}]
        path = build_karaoke_ass(cues, self.cfg, self.root / "trim.ass", clip_start=1.5, clip_end=2.5)
        rows = [row.split(",", 9) for row in Path(path).read_text(encoding="utf-8").splitlines()
                if row.startswith("Dialogue:")]
        first = next(row for row in rows if row[-1].endswith("First"))
        second = next(row for row in rows if row[-1].endswith("second"))
        third = next(row for row in rows if row[-1].endswith("third"))
        self.assertEqual(first[1:3], ["0:00:00.00", "0:00:01.00"])
        self.assertIn("\\fscx108.787", second[-1])
        self.assertIn("\\alpha&H4B&", second[-1])
        self.assertEqual(third[1:3], ["0:00:00.50", "0:00:01.00"])
        self.assertTrue(third[-1].endswith("\\alpha&H4B&)}third"))

    def _import_elastic(self):
        source = self.root / "7122705805966578177" / "package" / "TextAnim.lua"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("""
            self.c_module:splitPage().wordCountPerPageLimit(1)
            t = math.exp(-7.0 * t) * 1.0 * math.sin((t - 0.075) * (2.0*math.pi) / 0.3) + 1.0
            local scale = funcEaseAction3(_p,0,1)
            self.trans.localScale = Amaz.Vector3f(scale,scale,1)
        """, encoding="utf-8")
        return animations.import_elastic_animation(source, "Nảy từng từ")

    def test_elastic_motion_preserves_downloaded_curve_and_intensity(self):
        key = self._import_elastic()
        animations.apply_animation(self.cfg, key)
        self.assertEqual(animations.word_transform(self.cfg, 0), (0, 1))
        self.assertEqual(animations.word_transform(self.cfg, 1), (1, 1))
        expected = math.exp(-7 * 0.1) * math.sin((0.1 - 0.075) * 2 * math.pi / 0.3) + 1
        self.assertAlmostEqual(animations.word_transform(self.cfg, 0.1)[0], expected)
        self.assertGreater(animations.peak_scale(self.cfg), 1.36)
        self.cfg["sub_pop_scale_pct"] = 100
        self.assertEqual(animations.word_transform(self.cfg, 0.1), (1, 1))
        self.assertEqual(animations.peak_scale(self.cfg), 1)

    def test_elastic_caption_has_one_centered_word_at_a_time(self):
        animations.apply_animation(self.cfg, self._import_elastic())
        self.cfg.update(sub_words_per_line=4, sub_uppercase=True)
        cues = [{"start": 0, "end": 2, "text": "Look here",
                 "words": [{"start": 0, "end": 1, "text": "Look"},
                           {"start": 1, "end": 2, "text": "here"}]}]
        path = build_karaoke_ass(cues, self.cfg, self.root / "elastic.ass")
        rows = [row.split(",", 9) for row in Path(path).read_text(encoding="utf-8").splitlines()
                if row.startswith("Dialogue:")]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][1:3], ["0:00:00.00", "0:00:01.00"])
        self.assertEqual(rows[1][1:3], ["0:00:01.00", "0:00:02.00"])
        self.assertTrue(rows[0][-1].endswith("LOOK"))
        self.assertTrue(rows[1][-1].endswith("HERE"))
        self.assertIn("\\fscx0.000", rows[0][-1])
        self.assertIn("\\pos(540.00,", rows[0][-1])
        self.assertIn("\\pos(540.00,", rows[1][-1])

    def test_caption_template_persists_actual_font_and_reloads_in_studio(self):
        from core import capcut_text_styles as styles
        self.enterContext(patch.object(styles, "LIBRARY_DIR", self.root / "style_library"))
        animation_key = self._import_elastic()
        font = Path(__file__).resolve().parents[1] / "assets/fonts/Metropolis-Medium.ttf"
        font_source = self.root / "888" / "package" / "font.ttf"
        font_source.parent.mkdir(parents=True)
        shutil.copyfile(font, font_source)
        template_source = self.root / "7576446622083665153" / "package" / "content.json"
        template_source.parent.mkdir(parents=True)
        template_source.write_text(json.dumps({"children": [{"type": "text",
            "anims": [{"anim_resource_id": animation_key, "anim_type": "caption"}],
            "text_params": {"capital": "upper"}}]}), encoding="utf-8")
        solid = lambda rgb: {"render_type": "solid", "solid": {"color": rgb}}
        material = {"content": json.dumps({"styles": [{
            "font": {"id": "888", "path": str(font_source)},
            "fill": {"content": solid([0, 0, 0])},
            "strokes": [{"content": solid([1, 1, 0]), "width": 0.15}],
            "shadows": [{"content": solid([0.8, 0.8, 0.8]), "diffuse": 0.05,
                         "angle": 45, "distance": 7, "alpha": 0.5}],
        }]})}
        key = styles.import_caption_template(template_source, material, "LA đen viền vàng")
        styles.apply_style(self.cfg, key)
        font_source.unlink()
        self.assertTrue(styles.font_path(self.cfg).is_file())
        self.assertEqual(self.cfg["sub_capcut_animation"], animation_key)
        self.assertTrue(self.cfg["sub_uppercase"])
        self.assertEqual(self.cfg["sub_active_color"], "#000000")
        self.assertEqual(self.cfg["sub_outline_color"], "#FFFF00")
        self.assertGreater(styles.shadow_layers(self.cfg)[0]["blur"], 0)
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtWidgets import QApplication
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget

        app = QApplication.instance() or QApplication([])
        widget = CapCutFrameSubStudioWidget({"sub_font_size": 88, "hdr_strength": 17})
        try:
            widget.cmb_sub_style.setCurrentIndex(widget.cmb_sub_style.findData(key))
            self.assertEqual(widget.cmb_sub_style.currentData(), key)
            self.assertEqual(widget.cmb_sub_animation.currentData(), animation_key)
            self.assertEqual(widget.cmb_font.currentData(), self.cfg["sub_font"])
            self.assertFalse(widget.spn_wpl.isEnabled())
            saved = widget.get_config()
            self.assertEqual(saved["hdr_strength"], 17)
            widget.load_config(json.loads(json.dumps(saved)))
            self.assertEqual(widget.cmb_sub_animation.currentData(), animation_key)
            image = QImage(270, 480, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            widget.canvas._word_progress = 0.14
            widget.canvas._paint_capcut_word_animation(painter, QRectF(0, 0, 270, 480), 0.25)
            painter.end()
            self.assertTrue(any(image.pixelColor(x, y).alpha() for x in range(270) for y in range(340, 410)))
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
