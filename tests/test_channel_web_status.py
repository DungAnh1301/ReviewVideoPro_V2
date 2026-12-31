"""Resolve Convitcon badges and schedule cells from the same channel identity."""

import os
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from core.vps_client import ConvitconVPSClient


FIRST_ID = 'UC' + 'A' * 22
SECOND_ID = 'UC' + 'B' * 22


class ChannelIdentityResolutionTests(unittest.TestCase):
    def setUp(self):
        self.remote = {
            'channel_id': FIRST_ID,
            'channel_url': 'https://www.youtube.com/channel/' + FIRST_ID,
            'channel_name': 'Remote channel title',
        }
        self.alias = '@inyourshoes'
        self.resolved = {'handle:inyourshoes': FIRST_ID}

    def test_verified_handle_resolves_a_canonical_remote_record(self):
        match = ConvitconVPSClient.find_matching_channel(
            [self.remote], self.alias, allow_name_fallback=False, resolved_ids=self.resolved)
        self.assertEqual(match, self.remote)

    def test_direct_url_match_has_priority_over_stale_resolved_identity(self):
        direct = dict(self.remote, channel_id=SECOND_ID, channel_url=self.alias)
        match = ConvitconVPSClient.find_matching_channel(
            [self.remote, direct], self.alias, resolved_ids=self.resolved)
        self.assertEqual(match, direct)

    def test_verified_identity_has_priority_over_a_same_name_record(self):
        same_name = dict(self.remote, channel_id=SECOND_ID, channel_url='@another',
                         channel_name='In Your Shoes')
        match = ConvitconVPSClient.find_matching_channel(
            [same_name, self.remote], self.alias, 'In Your Shoes', resolved_ids=self.resolved)
        self.assertEqual(match, self.remote)

    def test_unrelated_alias_cannot_reuse_another_handles_resolved_identity(self):
        match = ConvitconVPSClient.find_matching_channel(
            [self.remote], '@different', allow_name_fallback=False, resolved_ids=self.resolved)
        self.assertIsNone(match)

    def test_same_name_keeps_the_optional_fallback_without_confirming_identity(self):
        self.remote['channel_name'] = 'In Your Shoes'
        strict = ConvitconVPSClient.find_matching_channel(
            [self.remote], self.alias, 'In Your Shoes', allow_name_fallback=False)
        fallback = ConvitconVPSClient.find_matching_channel(
            [self.remote], self.alias, 'In Your Shoes')
        self.assertIsNone(strict)
        self.assertEqual(fallback, self.remote)


class ChannelWebStatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import app_v2

        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def setUp(self):
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.enterContext(patch('urllib.request.urlopen', side_effect=AssertionError('No HTTP')))
        self.channel = {
            'id': 1, 'name': 'In Your Shoes', 'youtube_url': '@inyourshoes',
            'vps_channel_id': FIRST_ID, 'watch_enabled': True,
        }
        self.remote = {
            'channel_id': FIRST_ID,
            'channel_url': 'https://www.youtube.com/channel/' + FIRST_ID,
            'channel_name': 'Remote channel title',
        }
        self.win = SimpleNamespace(
            db=Mock(), _vps_client=ConvitconVPSClient, _vps_channels_scan_complete=True,
            _vps_channels=[self.remote], _youtube_channel_ids={},
            _vps_logged_in=True, _vps_schedules_loaded=True, _vps_schedule_error='',
            _vps_schedule_resolving=set(), _refreshing_channels_table=False,
            _vps_schedules={FIRST_ID: {
                'slot_text': '14:05–15:25', 'rate_short_text': 'TB 1 video/ngày',
                'daily_regular': True, 'history_complete': True,
            }},
        )
        for name in ('_channel_web_status', '_channel_schedule_view',
                     '_set_channel_web_status_cell', '_set_channel_schedule_cell'):
            method = getattr(self.gui.ReviewVideoV2Window, name)
            setattr(self.win, name, MethodType(method, self.win))

    def test_verified_alias_confirms_the_web_badge(self):
        self.win._youtube_channel_ids['handle:inyourshoes'] = FIRST_ID
        self.assertEqual(self.win._channel_web_status(self.channel), 'present')
        self.assertIn('14:05', self.win._channel_schedule_view(self.channel).text)

    def test_saved_id_alone_cannot_confirm_a_changed_channel_link(self):
        self.channel['youtube_url'] = '@different'
        self.win._youtube_channel_ids['handle:inyourshoes'] = FIRST_ID
        self.assertEqual(self.win._channel_web_status(self.channel), 'missing')

    def test_same_name_with_a_different_identity_is_ambiguous(self):
        self.remote['channel_name'] = self.channel['name']
        self.win._youtube_channel_ids['handle:inyourshoes'] = SECOND_ID
        self.assertEqual(self.win._channel_web_status(self.channel), 'same_name')

    def test_unscanned_and_empty_link_keep_their_status(self):
        self.win._vps_channels_scan_complete = False
        self.assertEqual(self.win._channel_web_status(self.channel), 'unchecked')
        self.win._vps_channels_scan_complete = True
        self.channel['youtube_url'] = ''
        self.assertEqual(self.win._channel_web_status(self.channel), 'no_link')

    def test_alias_resolution_refreshes_web_and_schedule_cells_together(self):
        gui = self.gui
        table = self.win.tbl_channels = gui.QTableWidget(1, 10)
        self.addCleanup(table.deleteLater)
        label = gui.QTableWidgetItem(self.channel['name'])
        label.setData(gui.Qt.ItemDataRole.UserRole, self.channel['id'])
        table.setItem(0, 0, label)
        watch = gui.QTableWidgetItem()
        watch.setCheckState(gui.Qt.CheckState.Checked)
        table.setItem(0, 7, watch)
        self.win._web_icons = {
            state: gui._web_status_icon(state, color)
            for state, (color, _description) in gui._WEB_STATES.items()
        }
        self.win._daily_schedule_icon = self.win._web_icons['present']
        self.win.db.list_channel_collections.return_value = [self.channel]

        refresh = gui.ReviewVideoV2Window._refresh_channel_schedule_cells
        refresh(self.win)
        self.assertEqual(table.item(0, 6).toolTip(), gui._WEB_STATES['missing'][1])
        self.win._youtube_channel_ids['handle:inyourshoes'] = FIRST_ID
        refresh(self.win)

        web = table.item(0, 6)
        self.assertEqual(web.toolTip(), gui._WEB_STATES['present'][1])
        self.assertEqual(web.data(gui.Qt.ItemDataRole.AccessibleTextRole), web.toolTip())
        self.assertEqual(web.icon().cacheKey(), self.win._web_icons['present'].cacheKey())
        self.assertIn('14:05–15:25', table.item(0, 9).text())
        self.assertFalse(table.item(0, 9).icon().isNull())
        self.assertIs(table.item(0, 7), watch)
        self.assertEqual(watch.checkState(), gui.Qt.CheckState.Checked)
        self.assertFalse(self.win._refreshing_channels_table)


if __name__ == '__main__':
    unittest.main()
