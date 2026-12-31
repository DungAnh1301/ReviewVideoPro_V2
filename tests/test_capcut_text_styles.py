"""Imported subtitle styles keep the same timing and survive source removal."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import capcut_text_styles as styles
from core.v2_frame_sub_renderer import build_karaoke_ass


def solid(rgb):
    return {"render_type": "solid", "solid": {"color": rgb}}


class CapCutTextStyleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.enterContext(patch.object(styles, "LIBRARY_DIR", self.root / "library"))
        self.source = self.root / "12345" / "package" / "effectStyle.json"
        self.source.parent.mkdir(parents=True)
        self.source.write_text(json.dumps({
            "fill": {"content": solid([1, 1, 1])},
            "strokes": [{"content": solid([0, 0, 0]), "width": 0.06, "enable": True}],
            "shadows": [
                {"content": solid([0, 0, 0]), "alpha": 1, "angle": -144, "distance": 10},
                {"content": solid([0, 0, 0]), "alpha": 0.5, "angle": -144, "distance": 14},
            ],
        }), encoding="utf-8")
        self.key = styles.import_style(self.source, "Mẫu thử")
        self.cfg = {"sub_font": "Arial Black", "sub_font_size": 88, "sub_words_per_line": 2,
                    "video_zoom_pct": 123, "hdr_strength": 17}
        styles.apply_style(self.cfg, self.key)

    def test_import_preserves_source_and_persists_without_cache(self):
        self.assertTrue(self.source.exists())
        self.source.unlink()
        self.assertEqual(styles.list_styles()[0]["id"], self.key)
        self.assertEqual(self.cfg["video_zoom_pct"], 123)
        self.assertEqual(self.cfg["hdr_strength"], 17)
        self.assertEqual(self.cfg["sub_font"], "Arial Black")
        self.assertEqual(self.cfg["sub_text_color"], "#FFFFFF")
        self.assertEqual(self.cfg["sub_active_color"], "#FFFFFF")
        self.assertEqual(self.cfg["sub_outline_width"], 4)
        self.assertIsNone(styles.get_style("../outside"))

    def test_shadow_geometry_scales_with_font_and_respects_toggle(self):
        layers = styles.shadow_layers(self.cfg)
        smaller = styles.shadow_layers(dict(self.cfg, sub_font_size=44))
        self.assertEqual(len(layers), 2)
        self.assertGreater(layers[0]["dx"], 0)
        self.assertGreater(layers[0]["dy"], 0)
        self.assertAlmostEqual(layers[0]["dx"], 2 * smaller[0]["dx"])
        self.assertEqual(styles.shadow_layers(dict(self.cfg, sub_shadow=False)), [])

    def test_ass_renders_two_shadow_layers_at_the_same_word_times(self):
        cue = {"start": 0, "end": 1, "text": "Hello world"}
        path = build_karaoke_ass([cue], self.cfg, self.root / "demo.ass")
        text = Path(path).read_text(encoding="utf-8")
        self.assertIn("Style: CCShadow0,", text)
        self.assertIn("Style: CCShadow1,Arial Black,125,&H80000000", text)
        rows = [line.split(",", 9) for line in text.splitlines() if line.startswith("Dialogue:")]
        self.assertEqual(len(rows), 6)
        self.assertEqual([row[0] for row in rows[:3]], ["Dialogue: 0", "Dialogue: 1", "Dialogue: 2"])
        self.assertEqual(rows[0][1:3], rows[2][1:3])
        self.assertIn("\\rCCShadow0", rows[0][-1])
        self.assertIn("\\pos(", rows[0][-1])
        self.assertNotIn("\\pos(", rows[2][-1])

    def test_legacy_style_and_zero_outline_remain_available(self):
        path = build_karaoke_ass([{"start": 0, "end": 1, "text": "Hello world"}],
                                 {"sub_outline_width": 0}, self.root / "legacy.ass")
        text = Path(path).read_text(encoding="utf-8")
        self.assertNotIn("CCShadow", text)
        self.assertIn(",1,0.0,4,2,", text)
        self.assertEqual(text.count("Dialogue:"), 2)

    def test_gui_selection_and_reload_keep_the_preset(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget

        app = QApplication.instance() or QApplication([])
        widget = CapCutFrameSubStudioWidget({"sub_font_size": 88, "hdr_strength": 17})
        try:
            widget.cmb_sub_style.setCurrentIndex(widget.cmb_sub_style.findData(self.key))
            config = widget.get_config()
            self.assertEqual(config["sub_capcut_style"], self.key)
            self.assertEqual(config["hdr_strength"], 17)
            self.assertEqual(config["sub_text_color"], "#FFFFFF")
            widget.load_config(config)
            self.assertEqual(widget.cmb_sub_style.currentData(), self.key)
            widget.chk_shadow.setChecked(False)
            self.assertFalse(widget.get_config()["sub_shadow"])
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
