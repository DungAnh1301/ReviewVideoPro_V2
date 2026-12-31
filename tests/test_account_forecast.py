"""Account forecasts, daily filters and selection on the offline Qt page."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import post_status
from core.channel_schedule import account_video_forecast, channel_schedule_view, ScheduleView, source_week_text


NOW = datetime(2026, 12, 30, 16, 40, tzinfo=timezone.utc)  # 23:40 VN


class AccountForecastTests(unittest.TestCase):
    def test_source_week_counts_use_only_explicit_seven_day_totals(self):
        remote = {'channel_url': '@source', 'channel_id': 'UC' + 'A'*22}
        for fields, expected in [
            (dict(week_count=0, rate_badge_text='3 video/7 ngày'), 0),
            (dict(week_count='15', week_complete=True), 15),
            (dict(week_text='4 video/7 ngày'), 4),
            (dict(rate_short_text='TB 1 video/ngày', rate_badge_text='📊 7 video/7 ngày · TB 1 video/ngày'), 7),
            (dict(rate_short_text='TB 0,71 video/ngày', daily_active_days=4), None),
            (dict(week_count=-5), None), (dict(week_count=True), None),
            (dict(week_count=3, week_complete=False, week_text='3 video/7 ngày'), None),
            (dict(history_complete=False, week_count=2), None),
        ]:
            with self.subTest(fields=fields):
                view = channel_schedule_view({'youtube_url': '@source'}, {remote['channel_id']: fields},
                                             [remote], connected=True, now=NOW)
                self.assertEqual(view.week_count, expected)

    def test_source_week_total_counts_distinct_channels_and_marks_partial_data(self):
        a = ScheduleView('', '', week_count=5, channel_id='A')
        b = ScheduleView('', '', week_count=5, channel_id='B')
        unknown = ScheduleView('', '')
        self.assertEqual(source_week_text([a, a, b]), '10 video/7 ngày')
        self.assertEqual(source_week_text([a, unknown]), '≥5 video/7 ngày')
        self.assertEqual(source_week_text([unknown]), '— video/7 ngày')
        self.assertEqual(source_week_text([ScheduleView('', '', week_count=0)]), '0 video/7 ngày')

    def test_active_vps_window_crosses_midnight_and_beats_a_later_channel(self):
        remote = {'channel_url': '@night', 'channel_id': 'UC' + 'N'*22}
        line = 'Dự kiến · Đang trong khung · 23:30–00:15 VN'
        schedule = dict(slot_text='Chưa có khung giờ ổn định', estimate_line=line,
                        next_est_utc='2026-12-30T16:30:00Z')
        active = '01:40 · 23:30–00:15 (UTC+7)'
        for elapsed, expected in [(0, active), (30, active), (36, '01:40 (UTC+7)')]:
            now = NOW + timedelta(minutes=elapsed)
            view = channel_schedule_view({'youtube_url': '@night'}, {remote['channel_id']: schedule},
                                         [remote], connected=True, now=now)
            later = ScheduleView('', '', next_at=NOW + timedelta(hours=2))
            result = account_video_forecast([('Later', later), ('Night', view)], now)
            self.assertEqual(result.text, expected)
            if expected == active:
                self.assertEqual(result.sort_at, now)
                self.assertIn(line, result.tooltip)

    def test_web_estimate_line_without_date_and_no_daily_slots_is_hidden_on_logout(self):
        remote = {'channel_url': '@source', 'channel_id': 'UC' + 'A'*22}
        line = 'Dự kiến · 00:00–03:00 VN'
        data = dict(estimate_line=line, next_est_utc=None, slot_text='Chưa có khung giờ ổn định')
        for connected, dormant, expected in [(True, False, '00:00–03:00 (UTC+7)'), (False, False, 'Chưa có dự báo'),
                                             (True, True, 'Chưa có dự báo')]:
            payload = {remote['channel_id']: dict(data, is_dormant=dormant)}
            view = channel_schedule_view({'youtube_url': '@source'}, payload, [remote], connected=connected, now=NOW)
            self.assertEqual(account_video_forecast([('Source', view)], NOW).text, expected)

    def test_cached_tomorrow_label_does_not_survive_midnight(self):
        remote = {'channel_url': '@daily', 'channel_id': 'UC' + 'D'*22}
        data = dict(slot_text='01:00–02:00', next_est_utc='2026-12-30T18:00:00Z',
                    estimate_line='Dự kiến · Ngày mai · 01:00–02:00 VN', generated_at_utc=NOW.isoformat())
        after = NOW + timedelta(minutes=25)
        view = channel_schedule_view({'youtube_url': '@daily'}, {remote['channel_id']: data}, [remote],
                                     connected=True, now=after)
        self.assertEqual(account_video_forecast([('Daily', view)], after).text, '01:00–02:00 (UTC+7)')

    def test_only_future_predictions_can_win_and_date_is_only_in_tooltip(self):
        sources = [('Old', ScheduleView('', '', next_at=NOW - timedelta(hours=3))),
                   ('New', ScheduleView('', '', next_at=NOW + timedelta(minutes=35)))]
        result = account_video_forecast(sources, NOW)
        self.assertEqual(result.text, '00:15 (UTC+7)')
        self.assertIn('New dự kiến', result.tooltip)
        self.assertEqual(result.sort_at, NOW + timedelta(minutes=35))
        later = ScheduleView('', '', next_at=NOW + timedelta(days=2))
        result = account_video_forecast([('New', later)], NOW)
        self.assertEqual(result.text, '23:40 (UTC+7)')
        self.assertIn('01/01', result.tooltip)

    def test_legacy_slots_sort_by_nearest_window_without_making_up_a_publication_date(self):
        result = account_video_forecast([
            ('Night', ScheduleView('', '', slot_text='08:00 · 23:50–00:15')),
            ('Morning', ScheduleView('', '', slot_text='07:45–08:45')),
        ], NOW)
        self.assertEqual(result.text, '07:45–08:45 · 08:00 · 23:50–00:15 (UTC+7)')
        self.assertEqual(result.sort_at, NOW + timedelta(minutes=10))
        after_midnight = NOW + timedelta(minutes=25)
        inside = account_video_forecast([('Night', ScheduleView('', '', slot_text='23:50–00:15'))], after_midnight)
        self.assertEqual(inside.sort_at, after_midnight)

    def test_complete_vps_slots_override_a_single_estimate_without_changing_sort_time(self):
        remote = {'channel_url': '@daily', 'channel_id': 'UC' + 'D'*22}
        data = dict(slot_text='23:50–00:15', slot_labels=['08:00–08:45', '16:00–17:00', '23:50–00:15'],
                    estimate_line='Dự kiến · Hôm nay · 23:50–00:15 VN', next_est_utc='2026-12-30T16:50:00Z')
        view = channel_schedule_view({'youtube_url': '@daily'}, {remote['channel_id']: data}, [remote],
                                     connected=True, now=NOW)
        result = account_video_forecast([('Daily', view)], NOW)
        self.assertEqual(result.text, '08:00–08:45 · 16:00–17:00 · 23:50–00:15 (UTC+7)')
        self.assertEqual(result.sort_at, NOW + timedelta(minutes=10))
        self.assertIn('Hôm nay · 23:50–00:15', result.tooltip)

    def test_partial_vps_summaries_do_not_hide_a_third_daily_slot(self):
        remote = {'channel_url': '@daily', 'channel_id': 'UC' + 'D'*22}
        labels = ['07:00–08:00', '15:00–16:00', '23:50–00:15']
        for field in ('slot_labels', 'slot_text', 'estimate_line'):
            with self.subTest(full_schedule=field):
                data = {key: labels if key == field else labels[1:]
                        for key in ('slot_labels', 'slot_text', 'estimate_line')}
                data['slot_text'] = ' · '.join(data['slot_text'])
                data['estimate_line'] = 'Dự kiến · ' + ' · '.join(data['estimate_line']) + ' VN'
                view = channel_schedule_view({'youtube_url': '@daily'}, {remote['channel_id']: data},
                                             [remote], connected=True, now=NOW)
                result = account_video_forecast([('Daily', view)], NOW)
                self.assertEqual(result.text, ' · '.join(labels) + ' (UTC+7)')
                self.assertEqual(result.sort_at, NOW + timedelta(minutes=10))

    def test_group_deduplicates_ranges_and_keeps_multi_time_estimate_lines(self):
        result = account_video_forecast([
            ('A', ScheduleView('', '', slot_text='8:00 - 9:00 · 17:00')),
            ('B', ScheduleView('', '', estimate_line='Dự kiến · 08:00–09:00 · 20:00–21:00 VN')),
        ], NOW)
        self.assertEqual(result.text, '08:00–09:00 · 17:00 · 20:00–21:00 (UTC+7)')

    def test_missing_expired_dormant_and_unknown_schedules_are_not_promises(self):
        self.assertIsNone(account_video_forecast([], NOW).sort_at)
        remote = {'channel_url': '@example', 'channel_id': 'UC' + 'Z'*22}
        for payload in (
            {'slot_text': 'Đang học giờ đăng'},
            {'slot_text': '', 'next_est_utc': '2026-12-30T11:00:00Z'},
            {'slot_text': 'Giờ đăng chưa ổn định', 'next_est_utc': 'bad'},
            {'slot_text': '23:50', 'next_est_utc': '2026-12-30T16:50:00Z', 'is_dormant': True},
        ):
            with self.subTest(schedule=payload):
                view = channel_schedule_view({'youtube_url': '@example'}, {remote['channel_id']: payload},
                                             [remote], connected=True, now=NOW)
                result = account_video_forecast([('Example', view)], NOW)
                self.assertIsNone(result.sort_at)
                self.assertEqual(result.text, 'Chưa có dự báo')


class NickPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import app_v2 as gui
        from PySide6.QtGui import QFontDatabase
        cls.gui = gui
        cls.app = gui.QApplication.instance() or gui.QApplication([])
        for font in ('segoeui.ttf', 'segoeuib.ttf', 'seguiemj.ttf'):
            path = Path('C:/Windows/Fonts') / font
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))

    def setUp(self):
        gui = self.gui
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.enterContext(patch('urllib.request.urlopen', side_effect=AssertionError('No HTTP')))
        self.clock = self.enterContext(patch.object(post_status, 'now_utc', return_value=NOW))
        self.addCleanup(self.app.setStyleSheet, self.app.styleSheet())
        self.app.setStyleSheet(gui.DARK_QSS)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        win = self.win = gui.ReviewVideoV2Window.__new__(gui.ReviewVideoV2Window)
        gui.QMainWindow.__init__(win)
        self.addCleanup(win.deleteLater)
        self.addCleanup(win.hide)
        db = win.db = gui.BKTDatabase(self.root / 'demo.db')
        win._avatar_cache = {}
        win._ensure_channel_avatar_async = Mock()
        win._ensure_tiktok_avatar_async = Mock()
        win._refresh_sidebar_status = Mock()
        win._vps_logged_in = win._vps_schedules_loaded = True
        win._vps_channels = []
        win._vps_schedules = {}
        self.ids = []
        for i, (name, minutes) in enumerate([('Tin buổi sáng', None), ('Ẩm thực', 35), ('Đời sống', 19),
                                             ('Chuyện công sở', 10), ('Du lịch', None), ('Thể thao', None)]):
            remote_id = 'UC' + str(i)*22
            url = f'@demo{i}'
            self.ids.append(db.upsert_channel(name, url))
            win._vps_channels.append({'channel_id': remote_id, 'channel_url': url})
            if minutes is not None:
                win._vps_schedules[remote_id] = dict(slot_text='Giờ đăng chưa ổn định',
                                                    next_est_utc=(NOW + timedelta(minutes=minutes)).isoformat())
        db.upsert_account('demo.tin', channel_id=self.ids[0])
        db.upsert_account('demo.amthuc', channel_id=self.ids[1])
        self.group_account = db.upsert_account('demo.doisong', channel_id=self.ids[2])
        db.save_channel_group('Nhóm Đời sống', self.ids[2:4], base_channel_id=self.ids[2])
        cap = db.upsert_account('demo.dulich', channel_id=self.ids[4])
        jid = db.add_job(cap, 'draft', channel_id=self.ids[4])
        db.claim_next_pending_job(os.getpid())
        draft = self.root / 'draft'
        draft.mkdir()
        for name in ['draft_content.json', 'draft_meta_info.json']:
            (draft / name).write_text('{}')
        self.assertTrue(db.mark_capcut_completed(jid, cap, str(draft)))
        upload = db.upsert_account('demo.thethao', channel_id=self.ids[5])
        jid = db.add_job(upload, 'posted', channel_id=self.ids[5])
        (self.root / 'manifest.json').write_text(json.dumps(dict(job_id=jid, account_id=upload,
            uploaded_parts=[1, 2], uploaded_at=(NOW - timedelta(hours=1)).isoformat())))
        db.update_job_stage(jid, 'completed', output_dir=str(self.root))
        win.setCentralWidget(win._build_page_accounts())
        self.table = win.tbl_accounts
        win._refresh_accounts_table()
        win.resize(1058, 320)
        win.show()
        self.app.processEvents()

    def names(self):
        return [self.table.item(i, 0).text() for i in range(self.table.rowCount())]

    def filter(self, name):
        combo = self.win.cmb_status_filter
        combo.setCurrentIndex(combo.findData(name))

    def source_dialog(self, account=None):
        with patch.object(self.gui.BKTAccountDialog, '_fetch_tt_preview', new=lambda self: None), \
             patch('core.vpn_resolver.list_expressvpn_locations', return_value=[]):
            dlg = self.gui.BKTAccountDialog(self.win.db, account, self.win)
        self.addCleanup(dlg.deleteLater)
        self.addCleanup(dlg.hide)
        dlg.show()
        self.app.processEvents()
        return dlg

    def test_source_popup_shows_three_hours_and_week_count_and_retains_data_when_closed(self):
        hours = '06:00–07:15 · 18:00–20:45 · 23:00–01:00'
        self.win._vps_schedules['UC'+'0'*22] = dict(slot_text=hours, week_count=11,
            estimate_line='Dự kiến · Hôm nay · 23:00–01:00 VN')
        for i in range(12):
            self.win.db.upsert_channel(f'Long source name for testing the scroll bar {i}', f'@extra{i}')
        dlg = self.source_dialog()
        combo = dlg.cmb_channel
        self.assertEqual(combo.currentData(), 0)
        self.assertEqual(dlg.lbl_source_week.text(), '')
        row = combo.findData(self.ids[0])
        combo.showPopup()
        self.app.processEvents()
        view = combo.view()
        self.assertEqual(view.horizontalScrollBar().maximum(), 0)
        self.assertGreater(view.verticalScrollBar().maximum(), 0)
        self.assertGreaterEqual(view.viewport().width(), view.fontMetrics().horizontalAdvance(hours + ' (UTC+7)') + 41)
        self.assertIn('11 video/7 ngày', combo.itemData(row, self.gui.Qt.ItemDataRole.AccessibleTextRole))
        from PySide6.QtTest import QTest
        QTest.mouseClick(view.viewport(), self.gui.Qt.MouseButton.LeftButton,
                         pos=view.visualRect(combo.model().index(row, 0)).center())
        self.app.processEvents()
        self.assertEqual(dlg.get_payload()['channel_id'], self.ids[0])
        self.assertEqual(dlg.lbl_source_hours.text(), hours)
        self.assertEqual(dlg.lbl_source_week.text(), '11 video/7 ngày')
        self.assertNotIn('video/7 ngày', combo.currentText())
        self.assertFalse(view.isVisible())
        combo.setCurrentIndex(0)
        self.assertEqual(dlg.lbl_source_hours.text(), 'Chưa gán kênh')
        self.assertEqual(dlg.lbl_source_week.text(), '')

    def test_open_source_picker_refreshes_group_totals_and_preserves_assignment(self):
        self.win.tbl_channels = self.gui.QTableWidget(self.win)
        self.win._vps_schedules['UC'+'2'*22] = dict(slot_text='05:00 · 09:00 · 17:00', week_count=4)
        self.win._vps_schedules['UC'+'3'*22] = dict(slot_text='09:00 · 20:00', week_count=5)
        acc = self.win.db.get_account(self.group_account)
        dlg = self.source_dialog(acc)
        combo = dlg.cmb_channel
        self.assertEqual(dlg.lbl_source_hours.text(), '05:00 · 09:00 · 17:00\n20:00')
        self.assertEqual(dlg.lbl_source_week.text(), '9 video/7 ngày')
        self.assertIn('Đời sống', combo.toolTip())
        self.assertIn('Chuyện công sở', combo.toolTip())
        self.assertTrue(combo.model().item(combo.currentIndex()).isEnabled())
        dlg.edt_notes.setText('Đang sửa')
        combo.showPopup()
        self.win._vps_schedules['UC'+'3'*22] = dict(slot_text='17:00', week_complete=False, week_count=3)
        self.win._refresh_channel_schedule_cells()
        self.app.processEvents()
        self.assertTrue(combo.view().isVisible())
        self.assertEqual(dlg.lbl_source_hours.text(), '05:00 · 09:00 · 17:00')
        self.assertEqual(dlg.lbl_source_week.text(), '≥4 video/7 ngày')
        self.assertIn('Chưa đủ dữ liệu', combo.toolTip())
        combo.hidePopup()
        self.win._vps_logged_in = False
        self.win._refresh_channel_schedule_cells()
        self.assertEqual(dlg.lbl_source_hours.text(), 'Chưa có dự báo')
        self.assertEqual(dlg.lbl_source_week.text(), '— video/7 ngày')
        self.assertNotIn('05:00', combo.toolTip())
        self.assertEqual(dlg.get_payload()['group_id'], acc['group_id'])
        self.assertEqual(dlg.get_payload()['notes'], 'Đang sửa')
        self.assertEqual(self.win.db.get_account(self.group_account), acc)

    def test_filters_and_timestamps(self):
        self.assertEqual(self.table.horizontalScrollBar().maximum(), 0)
        self.assertIn('Chưa đăng', self.table.item(2, 6).text())
        self.filter('unposted_today')
        self.assertEqual(self.names(), ['demo.doisong', 'demo.amthuc', 'demo.tin'])
        self.assertEqual(self.table.item(0, 6).text().splitlines()[1], '23:50 · 23:59 (UTC+7)')
        self.assertIn('Chuyện công sở', self.table.item(0, 6).toolTip())
        self.assertEqual(self.table.item(1, 6).text().splitlines()[1], '00:15 (UTC+7)')
        self.assertIn('Chưa có dự báo', self.table.item(2, 6).text())
        self.filter('posted_today')
        self.assertEqual(self.names(), ['demo.dulich', 'demo.thethao'])
        self.assertIn('CapCut 16:40 UTC', self.table.item(0, 6).text())
        self.assertIn('2 Part', self.table.item(1, 6).text())
        self.win.edt_search_acc.setText('dulich')
        self.assertEqual(self.names(), ['demo.dulich'])

    def test_posted_and_capcut_keep_first_line_and_get_vps_forecast_on_second_line(self):
        self.assertEqual(self.table.columnCount(), 7)
        self.win.tbl_channels = self.gui.QTableWidget(self.win)
        cap_line = 'Dự kiến · 08:00–08:30 VN'
        posted_line = 'Dự kiến · Ngày mai · 19:15–20:00 VN'
        self.win._vps_schedules['UC'+'4'*22] = dict(slot_text='08:00–08:30', estimate_line=cap_line)
        self.win._vps_schedules['UC'+'5'*22] = dict(slot_text='19:00–20:00', next_est_utc='2026-12-31T12:15:00Z',
                                                   estimate_line=posted_line)
        self.win._refresh_channel_schedule_cells()
        for status in ('all', 'posted_today'):
            self.filter(status)
            cap = self.table.item(self.names().index('demo.dulich'), 6)
            posted = self.table.item(self.names().index('demo.thethao'), 6)
            self.assertEqual(cap.text().splitlines(), ['✅ Đã đăng · CapCut 16:40 UTC', '08:00–08:30 (UTC+7)'])
            self.assertEqual(posted.text().splitlines(), ['✅ Đã đăng · 15:40 UTC (2 Part)', '19:15–20:00 (UTC+7)'])
            self.assertIn(posted_line, posted.toolTip())
            self.assertIn('19:00–20:00', posted.toolTip())
            self.assertIn('08:00–08:30', cap.toolTip())
            self.assertEqual(posted.foreground().color().name(), '#34d399')
        self.win._vps_logged_in = False
        self.win._refresh_channel_schedule_cells()
        self.assertEqual(self.table.item(1, 6).text().splitlines(),
                         ['✅ Đã đăng · 15:40 UTC (2 Part)', 'Chưa có dự báo'])
        self.assertNotIn('19:15', self.table.item(1, 6).toolTip())

    def test_posted_group_gets_earliest_next_video_and_keeps_all_channels_in_tooltip(self):
        new_id = self.win.db.upsert_channel('Tin mới', '@new')
        self.win.db.save_channel_group('Nhóm đã đăng', [self.ids[4], new_id], base_channel_id=self.ids[4])
        cid = 'UC' + 'A'*22
        self.win._vps_channels.append({'channel_id': cid, 'channel_url': '@new'})
        line = 'Dự kiến · Hôm nay · 23:49–23:50 VN'
        self.win._vps_schedules[cid] = dict(slot_text='23:45–23:55', next_est_utc='2026-12-30T16:49:00Z',
                                            estimate_line=line)
        self.win._vps_schedules['UC'+'4'*22] = dict(slot_text='08:00', next_est_utc='2026-12-31T01:00:00Z')
        self.filter('posted_today')
        item = self.table.item(self.names().index('demo.dulich'), 6)
        self.assertEqual(item.text().splitlines(), ['✅ Đã đăng · CapCut 16:40 UTC', '08:00 · 23:49–23:50 (UTC+7)'])
        self.assertIn('Du lịch', item.toolTip())
        self.assertIn('Tin mới', item.toolTip())
        self.clock.return_value = NOW + timedelta(minutes=11)
        self.win._refresh_account_clock()
        self.assertEqual(self.table.item(self.names().index('demo.dulich'), 6).text().splitlines()[1],
                         '08:00 · 23:45–23:55 (UTC+7)')

    def test_forecast_stays_visible_in_narrow_window_with_scrollbar(self):
        for i in range(12):
            self.win.db.upsert_account(f'test.account.number.{i}')
        labels = ['06:00–07:15', '18:00–20:45', '23:00–01:00']
        for i, count in [(1, 2), (4, 3), (5, 3)]:
            self.win._vps_schedules['UC'+str(i)*22] = dict(slot_text=' · '.join(labels[:count]),
                estimate_line='Dự kiến · Hôm nay · 23:00–01:00 VN' if count == 3 else 'Dự kiến · 06:00–07:15 VN')
        self.win._refresh_accounts_table()
        for nick, count in [('demo.amthuc', 2), ('demo.dulich', 3), ('demo.thethao', 3)]:
            item = self.table.item(self.names().index(nick), 6)
            self.assertEqual(item.text().splitlines()[1:], [' · '.join(labels[:count]) + ' (UTC+7)'])
        for app_width in [980, 1100, 1220, 1920]:
            with self.subTest(width=app_width):
                self.win.resize(app_width - 162, 340)
                self.app.processEvents()
                self.assertEqual(self.table.horizontalScrollBar().maximum(), 0)
                self.assertLessEqual(self.table.sizeHintForColumn(6), self.table.columnWidth(6))
                self.assertLess(self.table.visualItemRect(self.table.item(0, 6)).right(), self.table.viewport().width())

    def test_large_group_wraps_whole_slots_and_resets_row_height_after_refresh(self):
        self.win._vps_schedules['UC'+'2'*22] = dict(slot_text='05:00–06:00 · 09:00–10:00')
        self.win._vps_schedules['UC'+'3'*22] = dict(slot_text='09:00–10:00 · 17:00–18:00 · 21:00–22:00')
        self.win._refresh_accounts_table()
        row = self.names().index('demo.doisong')
        lines = self.table.item(row, 6).text().splitlines()
        self.assertEqual(lines[1:], ['05:00–06:00 · 09:00–10:00 · 17:00–18:00', '21:00–22:00 (UTC+7)'])
        default = self.table.verticalHeader().defaultSectionSize()
        self.assertGreater(self.table.rowHeight(row), default)
        self.win._vps_schedules.clear()
        self.win._refresh_accounts_table()
        self.assertEqual(self.table.rowHeight(row), default)

    def test_irregular_channel_only_uses_current_vps_schedule(self):
        win = self.win
        channels = win._vps_channels
        cid = channels[0]['channel_id']
        win._new_convitcon_client()
        self.addCleanup(win._close_convitcon_client)
        win._vps_retry = Mock()
        win._append_run_log = Mock()
        win.tbl_channels = self.gui.QTableWidget(win)
        win._vps_logged_in = win._vps_channels_scan_complete = True
        win._vps_channels = channels
        win._youtube_channel_ids = {}
        self.filter('unposted_today')
        self.assertEqual(win._vps_schedule_timer.interval(), 300_000)
        irregular = dict(slot_text='Chưa có khung giờ ổn định', next_est_utc=None,
                         week_count=7, daily_active_days=6, rate_short_text='TB 1 video/ngày')
        prediction = dict(irregular, next_est_utc='2026-12-31T13:00:00Z', confidence_text='Tin cậy thấp')
        with patch.object(win._vps_client, 'fetch_channel_schedules_checked') as fetch, \
             patch.object(win._vps_bridge, 'run', side_effect=lambda fn, done: done(fn(), '')) as worker, \
             patch('requests.sessions.Session.request', side_effect=AssertionError('Unexpected HTTP')) as http:
            for schedule, text in [(irregular, 'Chưa có dự báo'), (prediction, '20:00 (UTC+7)'),
                                   (dict(irregular, slot_text='17:45–21:15'), '17:45–21:15 (UTC+7)'),
                                   (irregular, 'Chưa có dự báo')]:
                with self.subTest(expected=text):
                    fetch.return_value = (True, {cid: schedule}, '')
                    worker.reset_mock()
                    win._refresh_periodic_convitcon_schedules()
                    worker.assert_called_once()
                    self.assertIs(worker.call_args.args[0], fetch)
                    item = self.table.item(self.names().index('demo.tin'), 6)
                    self.assertEqual(item.text().splitlines()[1], text)
                    if schedule is prediction:
                        self.assertIn('Tin cậy thấp', item.toolTip())
                    http.assert_not_called()

    def test_cache_refresh_reorders_by_time_and_keeps_selected_account(self):
        self.filter('unposted_today')
        self.table.setCurrentCell(0, 0)
        self.win._ensure_tiktok_avatar_async.reset_mock()
        self.win._ensure_channel_avatar_async.reset_mock()
        self.win.tbl_channels = self.gui.QTableWidget(self.win)
        self.win._vps_schedules['UC'+'1'*22]['next_est_utc'] = (NOW + timedelta(minutes=1)).isoformat()
        self.win._refresh_channel_schedule_cells()
        self.assertEqual(self.names()[0], 'demo.amthuc')
        self.assertEqual(self.win._selected_account_id(), self.group_account)
        self.win._ensure_tiktok_avatar_async.assert_not_called()
        self.win._ensure_channel_avatar_async.assert_not_called()
        self.win._vps_logged_in = False
        self.win._refresh_channel_schedule_cells()
        self.assertIn('Chưa có dự báo', self.table.item(0, 6).text())
        self.filter('posted_today')
        self.assertEqual(self.win._selected_account_id(), 0)

    def test_local_midnight_and_utc_day_rollover_are_different(self):
        self.clock.return_value = NOW + timedelta(minutes=21)
        self.win._refresh_account_clock()
        self.assertEqual(self.table.item(1, 6).text().splitlines()[1], '00:15 (UTC+7)')
        self.assertIn('CapCut', self.table.item(3, 6).text())
        self.filter('posted_today')
        self.clock.return_value = datetime(2026, 12, 31, tzinfo=timezone.utc)
        self.win._refresh_account_clock()
        self.assertEqual(self.names(), [])
        self.win._refresh_sidebar_status.assert_called_once()
