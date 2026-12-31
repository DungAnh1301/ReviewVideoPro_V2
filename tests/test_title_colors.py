"""Title palette regressions across saved settings, the editor and PNG output."""

from collections import Counter
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.bkt_db import BKTDatabase, DEFAULT_FRAME_SUB_CONFIG
from core.v2_frame_sub_renderer import render_title_overlay_png, title_header_colors


BACKGROUND = '#C72A65'
FOREGROUND = '#30ED89'


class TitlePaletteTests(unittest.TestCase):
    def test_legacy_default_pair_retains_each_preset_appearance(self):
        expected = {
            'white_pill': ('#FFFFFF', '#000000'),
            'dark_pill': ('#0F172A', '#FFFFFF'),
            'sharp_sync': ('#056ED9', '#FFFFFF'),
            'rounded_custom': ('#056ED9', '#FFFFFF'),
        }
        for style, colors in expected.items():
            with self.subTest(style=style):
                config = dict(DEFAULT_FRAME_SUB_CONFIG, part_header_style=style)
                self.assertEqual(title_header_colors(config), colors)
                self.assertEqual(title_header_colors({'part_header_style': style}), colors)

    def test_existing_saved_custom_pair_is_honored_without_new_marker(self):
        for style in ('white_pill', 'dark_pill'):
            with self.subTest(style=style):
                config = dict(part_header_style=style, part_header_bg_color=BACKGROUND.lower(),
                              part_header_text_color=FOREGROUND.lower())
                self.assertEqual(title_header_colors(config), (BACKGROUND, FOREGROUND))
                self.assertNotIn('part_header_custom_colors', config)

    def test_explicit_default_pair_remains_a_custom_choice(self):
        for style in ('white_pill', 'dark_pill'):
            with self.subTest(style=style):
                config = dict(DEFAULT_FRAME_SUB_CONFIG, part_header_style=style,
                              part_header_custom_colors=True)
                self.assertEqual(title_header_colors(config), ('#056ED9', '#FFFFFF'))

    def test_png_uses_selected_background_and_text_for_every_box_style(self):
        with tempfile.TemporaryDirectory() as root:
            for style, alpha in [('sharp_sync', 255), ('rounded_custom', 248),
                                 ('white_pill', 255), ('dark_pill', 228)]:
                with self.subTest(style=style):
                    config = dict(canvas_width=720, canvas_height=1280, show_part_badge=False,
                                  part_header_style=style, part_header_font_size=64,
                                  part_header_bg_color=BACKGROUND, part_header_text_color=FOREGROUND)
                    output = Path(root) / (style + '.png')
                    render_title_overlay_png('COLOR CHECK', config, output)
                    with Image.open(output) as image:
                        colors = Counter(image.getdata())
                    self.assertGreater(colors[(199, 42, 101, alpha)], 1000)
                    self.assertGreater(colors[(48, 237, 137, 255)], 50)

    def test_shadow_text_uses_selected_foreground_with_transparent_background(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'shadow.png'
            render_title_overlay_png('COLOR CHECK', dict(
                canvas_width=720, canvas_height=1280, show_part_badge=False,
                part_header_style='shadow_text', part_header_font_size=64,
                part_header_bg_color=BACKGROUND, part_header_text_color=FOREGROUND), output)
            with Image.open(output) as image:
                colors = Counter(image.getdata())
            self.assertGreater(colors[(48, 237, 137, 255)], 50)
            self.assertEqual(sum(count for color, count in colors.items() if color[:3] == (199, 42, 101)), 0)
            self.assertGreater(colors[(0, 0, 0, 0)], 720 * 1280 * .9)

    def test_renderer_honors_a_low_contrast_text_choice(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'same-colors.png'
            render_title_overlay_png('COLOR CHECK', dict(
                canvas_width=720, canvas_height=1280, show_part_badge=False,
                part_header_style='sharp_sync', part_header_bg_color=BACKGROUND,
                part_header_text_color=BACKGROUND), output)
            with Image.open(output) as image:
                opaque_colors = {color for color in image.getdata() if color[3] == 255}
            self.assertEqual(opaque_colors, {(199, 42, 101, 255)})


class TitleColorEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QImage, QPainter
        from PySide6.QtWidgets import QApplication
        from studios import capcut_frame_sub_studio as studio

        cls.studio = studio
        cls.app = QApplication.instance() or QApplication([])
        cls.QRectF, cls.Qt = QRectF, Qt
        cls.QColor, cls.QImage, cls.QPainter = QColor, QImage, QPainter

    def setUp(self):
        # PySide inspects the widget class while connecting its timers. Keep this a real method.
        self.enterContext(patch.object(self.studio.CapCutPreviewCanvas, 'load_builtin_grading_clip', lambda canvas: False))

    def editor(self, config=None):
        widget = self.studio.CapCutFrameSubStudioWidget(config or {})
        self.addCleanup(self.app.processEvents)
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        return widget

    def test_buttons_and_picker_show_actual_preset_colors(self):
        widget = self.editor()
        self.assertIn('#FFFFFF', widget.btn_head_bg.styleSheet())
        self.assertIn('#000000', widget.btn_head_fg.styleSheet())
        changed = []
        widget.configChanged.connect(changed.append)
        with patch.object(self.studio.QColorDialog, 'getColor', return_value=self.QColor(FOREGROUND)) as picker:
            widget.btn_head_fg.click()
        self.assertEqual(picker.call_args.args[0].name().upper(), '#000000')
        self.assertEqual(title_header_colors(widget.get_config()), ('#FFFFFF', FOREGROUND))
        self.assertTrue(widget.cfg['part_header_custom_colors'])
        self.assertEqual(widget.cfg['part_header_style'], 'white_pill')
        self.assertEqual(changed, [widget.get_config()])

    def test_cancelled_picker_preserves_configuration_and_emits_nothing(self):
        widget = self.editor({'part_header_style': 'dark_pill'})
        before = widget.get_config()
        changed = []
        widget.configChanged.connect(changed.append)
        with patch.object(self.studio.QColorDialog, 'getColor', return_value=self.QColor()):
            widget.btn_head_bg.click()
        self.assertEqual(widget.get_config(), before)
        self.assertEqual(changed, [])

    def test_color_edit_survives_save_database_reload_and_render(self):
        widget = self.editor({'part_header_style': 'white_pill', 'part_header_font_size': 67,
                              'part_header_y_pct': 16, 'sub_enabled': False})
        changed, saved = [], []
        widget.configChanged.connect(changed.append)
        widget.configSaved.connect(saved.append)
        widget._set_part_color('part_header_bg_color', BACKGROUND)
        widget._set_part_color('part_header_text_color', FOREGROUND)
        widget._emit_save()
        config = widget.get_config()
        self.assertEqual(changed[-1], config)
        self.assertEqual(saved, [config])
        self.assertEqual(widget.canvas.cfg['part_header_text_color'], FOREGROUND)
        with tempfile.TemporaryDirectory() as root:
            db = BKTDatabase(Path(root) / 'settings.db')
            channel = db.upsert_channel('Color test', config={'frame_sub': config})
            loaded = db.get_channel(channel)['config']['frame_sub']
            widget.load_config(loaded)
            self.assertEqual(title_header_colors(widget.get_config()), (BACKGROUND, FOREGROUND))
            self.assertEqual(widget.cfg['part_header_style'], 'white_pill')
            self.assertEqual(widget.cfg['part_header_font_size'], 67)
            self.assertEqual(widget.cfg['part_header_y_pct'], 16)
            output = Path(root) / 'saved-title.png'
            render_title_overlay_png('COLOR CHECK', loaded, output)
            with Image.open(output) as image:
                colors = Counter(image.getdata())
            self.assertGreater(colors[(199, 42, 101, 255)], 1000)
            self.assertGreater(colors[(48, 237, 137, 255)], 50)

    def test_editing_one_header_color_preserves_other_effective_preset_color(self):
        for style, background, foreground in [('white_pill', '#FFFFFF', '#000000'),
                                               ('dark_pill', '#0F172A', '#FFFFFF')]:
            with self.subTest(style=style):
                widget = self.editor({'part_header_style': style})
                widget._set_part_color('part_header_bg_color', BACKGROUND)
                self.assertEqual(title_header_colors(widget.cfg), (BACKGROUND, foreground))
                widget.load_config(dict(DEFAULT_FRAME_SUB_CONFIG, part_header_style=style))
                widget._set_part_color('part_header_text_color', FOREGROUND)
                self.assertEqual(title_header_colors(widget.cfg), (background, FOREGROUND))

    def test_part_color_edit_preserves_title_palette_and_configuration(self):
        widget = self.editor()
        before = widget.get_config()
        widget._set_part_color('part_badge_bg_color', BACKGROUND)
        self.assertEqual(widget.get_config(), dict(before, part_badge_bg_color=BACKGROUND))
        self.assertEqual(title_header_colors(widget.cfg), ('#FFFFFF', '#000000'))

    def test_shadow_background_controls_disable_and_reenable_with_box_style(self):
        widget = self.editor({'part_header_style': 'shadow_text'})
        self.assertTrue(all(not button.isEnabled() for button in widget._head_bg_buttons))
        self.assertTrue(widget.btn_head_fg.isEnabled())
        widget.cmb_head_style.setCurrentIndex(widget.cmb_head_style.findData('white_pill'))
        self.assertTrue(all(button.isEnabled() for button in widget._head_bg_buttons))

    def test_preview_paints_selected_title_colors_for_both_pill_styles(self):
        for style in ('white_pill', 'dark_pill'):
            with self.subTest(style=style):
                widget = self.editor(dict(part_header_style=style, part_header_font_size=100,
                                          part_header_bg_color=BACKGROUND, part_header_text_color=FOREGROUND,
                                          show_part_badge=False, sub_enabled=False))
                canvas = widget.canvas
                canvas.resize(540, 960)
                image = self.QImage(540, 960, self.QImage.Format.Format_RGBA8888)
                image.fill(self.Qt.GlobalColor.transparent)
                painter = self.QPainter(image)
                rect = self.QRectF(0, 0, 540, 960)
                try:
                    canvas._paint_overlays(painter, rect, rect, rect)
                finally:
                    painter.end()
                header = image.copy(canvas._title_rect.toAlignedRect())
                data = bytes(header.bits())
                pixels = Counter(data[index:index + 4] for index in range(0, len(data), 4))
                self.assertGreater(sum(count for color, count in pixels.items() if color[:3] == bytes((199, 42, 101))), 1000)
                self.assertGreater(sum(count for color, count in pixels.items() if color[:3] == bytes((48, 237, 137))), 10)


if __name__ == '__main__':
    unittest.main()
