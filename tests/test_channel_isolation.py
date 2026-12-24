import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from data.bkt_db import BKTDatabase, merge_account_config


class ChannelIsolationTests(unittest.TestCase):
    def test_drag_after_asymmetric_crop_and_isolated_controls(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from studios.capcut_compat_eval import _mev
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget
        from core.v2_frame_sub_renderer import _compute_video_layout
        app = QApplication.instance() or QApplication([])
        editor = CapCutFrameSubStudioWidget(dict(
            aspect_ratio='3:4', crop_right_pct=20, part_layout_mode='separate',
            cg_vignette=23, hdr_strength=16, part_header_y_pct=8.123,
            capcut_filter='unavailable', sub_font='unavailable'))
        w = editor.canvas
        w.resize(460, 760)
        w._src_size = (1920, 1080)
        before = editor.get_config()
        def visible():
            return w._cropped_video_rect(w._video_rect(w._canvas_rect()))
        start = visible()
        x, y = start.right(), start.center().y()
        w.mousePressEvent(_mev('press', x, y))
        w.mouseMoveEvent(_mev('move', x + 30, y))
        w.mouseReleaseEvent(_mev('release', x + 30, y))
        self.assertAlmostEqual(visible().right() - x, 30, delta=.03)
        self.assertAlmostEqual(visible().center().x(), start.center().x(), delta=.03)
        editor.chk_uniform.setChecked(True)
        ratio = visible().width() / visible().height()
        editor.sld_sx.setValue(155)
        self.assertAlmostEqual(visible().width() / visible().height(), ratio, places=5)
        for aspect in ('9:16', '3:4', '4:3', '1:1', '4:5', '16:9'):
            editor._crop_center(aspect)
            a, b = map(int, aspect.split(':'))
            self.assertAlmostEqual(visible().width() / visible().height(), a/b, places=5)
        editor._crop_center(None)
        editor._apply_quick_fit_preset('cover_uniform')
        editor._apply_quick_fit_preset('fit_width')
        editor._reset_transform()
        editor.sld_blur.setValue(67)
        editor.sld_rad.setValue(7)
        for key, val in before.items():
            if not key.startswith(('video_', 'crop_', 'bg_')):
                self.assertEqual(editor.cfg[key], val, key)
        state = editor.get_config()
        editor.chk_title_bold.click()
        self.assertEqual(editor.cfg, dict(state, part_header_bold=True))
        self.assertTrue(w.cfg['part_header_bold'])
        layout = _compute_video_layout(1440, 1920, 1920, 1080, dict(crop_left_pct=45, crop_right_pct=45))
        self.assertEqual(layout['fg_w'], 144)
        editor.close()
        editor.deleteLater()
        app.processEvents()

    def test_bold_title_has_more_ink(self):
        from PIL import Image
        from core.v2_frame_sub_renderer import render_title_overlay_png
        with tempfile.TemporaryDirectory() as root:
            ink = []
            for bold in (False, True):
                path = Path(root) / 'title.png'
                render_title_overlay_png('How did she sit still?', dict(
                    part_header_font_size=75, part_header_bold=bold, part_header_style='white_pill'), path)
                with Image.open(path) as image:
                    ink.append(image.getcolors(maxcolors=1000000))
            counts = [sum(n for n, rgba in colors if rgba[0] < 100 and rgba[3] > 128) for colors in ink]
            self.assertGreater(counts[1], counts[0] * 1.1)

    def test_save_preserves_other_channel_and_previous_settings(self):
        with tempfile.TemporaryDirectory() as root:
            db = BKTDatabase(Path(root) / 'studio.db')
            original = merge_account_config({'part_delay_sec': 8})
            a = db.upsert_channel('A', config=original)
            b = db.upsert_channel('B', config=original)
            edited = db.get_channel(a)['config']
            self.assertEqual(edited['part_delay_sec'], 8)
            edited['frame_sub']['hsl']['red']['s'] = 42
            db.upsert_channel('A', config=edited, channel_id=a)
            db.upsert_channel('New name', channel_id=a)
            self.assertEqual(db.get_channel(a)['config'], edited)
            self.assertEqual(db.get_channel(b)['config'], original)
            with closing(sqlite3.connect(db.db_path)) as con:
                rows = con.execute('SELECT channel_id, config_json FROM channel_config_history').fetchall()
                self.assertEqual([(i, json.loads(s)) for i, s in rows], [(a, original)])

    def test_frame_preset_preserves_overlay_and_grading(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget
        app = QApplication.instance() or QApplication([])
        widget = CapCutFrameSubStudioWidget({
            'part_layout_mode': 'separate', 'part_badge_y_pct': 94,
            'show_part_header': False, 'part_header_font_size': 49,
            'hdr_strength': 23, 'cg_vignette': 31, 'capcut_filter': 'missing-id',
            'capcut_filter_intensity': 47, 'hsl': {'red': {'h': 7}},
        })
        before = widget.get_config()
        widget._apply_quick_fit_preset('capcut_34')
        after = widget.get_config()
        self.assertEqual(after['aspect_ratio'], '3:4')
        self.assertEqual(after['part_layout_mode'], 'separate')
        allowed = {'aspect_ratio', 'canvas_width', 'canvas_height', 'video_zoom_pct',
                   'video_scale_x_pct', 'video_scale_y_pct', 'video_offset_x_pct',
                   'video_offset_y_pct', 'bg_mode', 'bg_blur_strength'}
        self.assertLessEqual({k for k in before if before[k] != after[k]}, allowed)
        widget.close()
        widget.deleteLater()
        app.processEvents()
