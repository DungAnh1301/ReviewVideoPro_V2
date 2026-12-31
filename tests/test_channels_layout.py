"""Render the real channel page against temporary data without network or workers."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


class ChannelsLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app_v2 as gui
        from PySide6.QtGui import QFontDatabase
        from PySide6.QtTest import QTest

        cls.gui = gui
        cls.QTest = QTest
        cls.app = gui.QApplication.instance() or gui.QApplication([])
        for name in ['segoeui.ttf', 'segoeuib.ttf', 'seguiemj.ttf']:
            font = Path('C:/Windows/Fonts') / name
            if font.is_file():
                QFontDatabase.addApplicationFont(str(font))

    def setUp(self):
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.enterContext(patch('urllib.request.urlopen', side_effect=AssertionError('No HTTP')))
        old_style = self.app.styleSheet()
        self.addCleanup(self.app.setStyleSheet, old_style)
        self.app.setStyleSheet(self.gui.DARK_QSS)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        gui = self.gui
        self.win = gui.ReviewVideoV2Window.__new__(gui.ReviewVideoV2Window)
        gui.QMainWindow.__init__(self.win)
        self.addCleanup(self.win.deleteLater)
        self.addCleanup(self.win.hide)
        self.db = self.win.db = gui.BKTDatabase(root / 'layout.db')
        self.channel = self.db.upsert_channel(
            'A channel with a long name that must remain readable in a tooltip',
            'https://www.youtube.com/@sourcewithalonghandle', notes='Find this hidden note',
            config={'work_mode': 'action_story', 'split_parts': 3, 'final_speed': 1.2})
        self.other = self.db.upsert_channel('Second channel', '@second', config={'work_mode': 'condense'})
        self.db.upsert_account('a.very.long.tiktok.nickname', channel_id=self.channel)
        self.group = self.db.save_channel_group('A long shared YouTube group name',
                                                [self.channel, self.other], base_channel_id=self.channel)
        self.db.set_channel_watch(self.channel, True)
        # Enough rows to exercise simultaneous vertical scrolling.
        for i in range(25):
            self.db.upsert_channel(f'Extra channel {i:02}', f'@extra{i}')
        self.win._avatar_cache = {}
        for name in ('_ensure_channel_avatar_async', '_ensure_tiktok_avatar_async',
                     '_refresh_sidebar_status', '_on_channel_watch_item_changed',
                     '_edit_selected_channel_group', '_edit_selected_channel',
                     '_open_studio_for_selected_channel', '_add_channel_dialog',
                     '_delete_selected_channel', '_refresh_channel_pool'):
            setattr(self.win, name, Mock())
        self.win._channel_web_status = lambda _: 'unchecked'
        self.page = self.win._build_page_channels()
        self.win.setCentralWidget(self.page)
        self.win._refresh_channels_table()
        self.table = self.win.tbl_channels

    def show_at(self, app_width=1220):
        # Reserve the same 162 logical pixels as the main app's sidebar.
        self.win.resize(app_width - 162, 580)
        self.win.show()
        for _ in range(3):
            self.app.processEvents()
        self.assertEqual(self.win.width(), app_width - 162)

    def row_for(self, cid):
        return next(row for row in range(self.table.rowCount())
                    if self.table.item(row, 0).data(self.gui.Qt.ItemDataRole.UserRole) == cid)

    def assert_fits(self):
        self.assertEqual(self.table.horizontalScrollBar().maximum(), 0)
        self.assertLessEqual(self.table.horizontalHeader().length(), self.table.viewport().width())
        for col in (0, 2, 3, 4, 6, 7, 8, 9):
            self.assertFalse(self.table.isColumnHidden(col))
            rect = self.table.visualItemRect(self.table.item(0, col))
            self.assertGreaterEqual(rect.left(), 0)
            self.assertLess(rect.right(), self.table.viewport().width())

    def load_daily_schedule(self):
        channel_id = 'UC1234567890123456789012'
        self.win._vps_logged_in = True
        self.win._vps_channels_scan_complete = True
        self.win._vps_channels = [{
            'channel_id': channel_id,
            'channel_url': '@sourcewithalonghandle',
        }]
        self.win._vps_schedules_loaded = True
        self.win._vps_schedule_error = ''
        self.schedule = {
            'slot_text': '08:00–08:30',
            'rate_short_text': 'TB 1 video/ngày',
            'daily_regular': True,
            'history_complete': True,
            'daily_active_days': 7,
            'daily_window_days': 7,
            'timezone': 'Asia/Ho_Chi_Minh',
        }
        self.win._vps_schedules = {channel_id: self.schedule}
        self.win._refresh_channels_table()

    def test_compact_table_fits_every_supported_window_width(self):
        self.assertEqual(self.table.columnCount(), 10)
        self.assertEqual(self.table.horizontalHeaderItem(9).text(), 'Giờ đăng dự kiến (VN)')
        for width in (980, 1024, 1220, 1366, 1920):
            with self.subTest(width=width):
                self.show_at(width)
                self.assert_fits()
                self.assertTrue(self.table.isColumnHidden(1))
                self.assertTrue(self.table.isColumnHidden(5))

    def test_optional_link_and_notes_also_fit_without_horizontal_scrolling(self):
        self.show_at(980)
        self.QTest.mouseClick(self.win.chk_ch_details, self.gui.Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(self.win.chk_ch_details.isChecked())
        self.assertFalse(self.table.isColumnHidden(1))
        self.assertFalse(self.table.isColumnHidden(5))
        self.assert_fits()
        self.QTest.mouseClick(self.win.chk_ch_details, self.gui.Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(self.table.isColumnHidden(1))
        self.assertTrue(self.table.isColumnHidden(5))
        self.assert_fits()

    def test_fast_chop_row_omits_subtitle_controls_and_labels(self):
        chop = self.db.upsert_channel('Chop', '@chop', config={'work_mode': 'fast_chop'})
        self.win._refresh_channels_table()
        row = self.row_for(chop)
        self.assertNotIn('Sub', self.table.item(row, 4).text())
        self.assertNotIn('Sub', self.table.item(row, 4).toolTip())
        self.assertIn('Sub gốc', self.table.item(self.row_for(self.channel), 4).text())

    def test_action_story_refresh_does_not_force_a_wide_column(self):
        self.show_at(980)
        for _ in range(3):
            self.win._refresh_channels_table()
            self.app.processEvents()
            self.assert_fits()
            self.assertLess(self.table.columnWidth(3), 200)
        row = self.row_for(self.channel)
        self.assertEqual(self.table.item(row, 3).text(), 'Action Story · 3P')
        self.assertEqual(self.table.item(row, 3).toolTip(), 'Action Story AI · 3 Part · 1,20× · > 01:30/Part')

    def test_full_metadata_remains_accessible_in_tooltips(self):
        self.show_at()
        row = self.row_for(self.channel)
        ch = self.db.get_channel(self.channel)
        tip = self.table.item(row, 0).toolTip()
        for text in (ch['name'], ch['youtube_url'], ch['notes'], 'A long shared YouTube group name'):
            self.assertIn(text, tip)
        self.assertIn('a.very.long.tiktok.nickname', self.table.item(row, 2).toolTip())
        self.assertIn('A long shared YouTube group name', self.table.item(row, 8).toolTip())
        self.assertEqual(self.table.item(row, 4).toolTip(), self.table.item(row, 4).text())

    def test_daily_schedule_icon_preserves_channel_avatar_and_metadata(self):
        channel = self.db.get_channel(self.channel)
        pixmap = self.gui.QPixmap(24, 24)
        pixmap.fill(self.gui.QColor('#38bdf8'))
        avatar = self.gui.QIcon(pixmap)
        self.win._avatar_cache[channel['name'].strip().lower()] = avatar
        self.load_daily_schedule()
        self.show_at()
        self.assert_fits()
        row = self.row_for(self.channel)
        schedule_item = self.table.item(row, 9)
        self.assertFalse(schedule_item.icon().isNull())
        self.assertIn('08:00', schedule_item.text())
        self.assertIn('08:00', schedule_item.toolTip())
        self.assertIn('TB 1 video/ngày', schedule_item.toolTip())
        self.assertEqual(self.table.item(row, 0).icon().cacheKey(), avatar.cacheKey())
        self.assertIn(channel['youtube_url'], self.table.item(row, 0).toolTip())

    def test_daily_icon_clears_when_channel_stops_posting_every_day(self):
        self.load_daily_schedule()
        row = self.row_for(self.channel)
        self.assertFalse(self.table.item(row, 9).icon().isNull())
        self.schedule.update(daily_regular=False, daily_active_days=4)
        self.win._refresh_channels_table()
        row = self.row_for(self.channel)
        self.assertTrue(self.table.item(row, 9).icon().isNull())
        self.assertIn('08:00', self.table.item(row, 9).text())

    def test_stale_schedule_clears_daily_icon_and_explains_error(self):
        self.load_daily_schedule()
        self.win._vps_schedule_error = 'Mất kết nối VPS'
        self.win._refresh_channels_table()
        item = self.table.item(self.row_for(self.channel), 9)
        self.assertTrue(item.icon().isNull())
        self.assertIn('Mất kết nối VPS', item.toolTip())

    def test_unlinked_schedule_rows_have_no_daily_icon(self):
        self.load_daily_schedule()
        for row in range(self.table.rowCount()):
            channel_id = self.table.item(row, 0).data(self.gui.Qt.ItemDataRole.UserRole)
            if channel_id != self.channel:
                item = self.table.item(row, 9)
                self.assertTrue(item.icon().isNull())
                self.assertTrue(item.text())

    def test_search_and_filter_work_with_hidden_columns(self):
        self.show_at()
        self.win.edt_ch_search.setText('Find this hidden note')
        self.app.processEvents()
        self.assertEqual(self.table.rowCount(), 1)
        self.assertEqual(self.table.item(0, 0).data(self.gui.Qt.ItemDataRole.UserRole), self.channel)
        self.win.edt_ch_search.clear()
        self.win.cmb_ch_filter.setCurrentIndex(self.win.cmb_ch_filter.findData('active'))
        self.assertEqual(self.table.rowCount(), 1)
        self.win.cmb_ch_filter.setCurrentIndex(self.win.cmb_ch_filter.findData('backup'))
        self.assertEqual(self.table.rowCount(), 25)
        self.app.processEvents()
        self.assert_fits()

    def test_edit_links_button_and_watch_checkbox_keep_their_callbacks(self):
        self.show_at(980)
        self.QTest.mouseClick(self.win.btn_edit_channel, self.gui.Qt.MouseButton.LeftButton)
        self.win._edit_selected_channel.assert_called_once()
        row = self.row_for(self.channel)
        item = self.table.item(row, 7)
        self.table.scrollToItem(item)
        self.app.processEvents()
        self.win._on_channel_watch_item_changed.reset_mock()
        self.QTest.mouseClick(self.table.viewport(), self.gui.Qt.MouseButton.LeftButton,
                              pos=self.table.visualItemRect(item).center())
        self.assertEqual(item.checkState(), self.gui.Qt.CheckState.Unchecked)
        self.win._on_channel_watch_item_changed.assert_called_once_with(item)

    def test_toolbar_controls_stay_inside_the_page_at_minimum_width(self):
        self.show_at(980)
        for widget in self.page.findChildren(self.gui.QPushButton) + [
                self.win.edt_ch_search, self.win.cmb_ch_filter, self.win.chk_ch_details, self.win.lbl_ch_stats]:
            point = widget.mapTo(self.page, widget.rect().topLeft())
            self.assertGreaterEqual(point.x(), 0, widget.objectName())
            self.assertLessEqual(point.x() + widget.width(), self.page.width())

    def test_layout_changes_do_not_modify_saved_channel_settings(self):
        before = self.db.list_channels()
        self.show_at(980)
        self.win.chk_ch_details.setChecked(True)
        self.win._refresh_channels_table()
        self.win.chk_ch_details.setChecked(False)
        self.win._refresh_channels_table()
        self.assertEqual(self.db.list_channels(), before)


if __name__ == '__main__':
    unittest.main()
