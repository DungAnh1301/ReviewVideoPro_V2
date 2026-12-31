"""Many YouTube links share one TikTok account. Tests never touch real data or post."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from core import post_status
from core.bkt_db import BKTDatabase


class SingleTikTokGroupTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('urllib.request.urlopen', side_effect=AssertionError('No network')))
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No network')))
        self.db = BKTDatabase(root / 'single_nick.db')
        self.base = self.db.upsert_channel('Base', '@base', config={
            'work_mode': 'condense', 'voice_id': 'keep-voice', 'duration_percent': 44,
            'frame_sub': {'aspect_ratio': '3:4', 'sub_font_size': 57}})
        self.nick = self.db.upsert_account('one.nick', channel_id=self.base,
            gpm_profile_id='keep-profile', vpn_location='keep-vpn')
        self.original_config = self.db.get_channel(self.base)['config']
        self.db.save_channel_collection(self.base, name='Base', youtube_url='@base',
                                       extra_urls=['@second', '@third'])
        self.group = self.db.get_channel(self.base)['group_id']

    def test_three_youtube_links_share_exactly_one_nick_and_config(self):
        collection = self.db.get_channel_collection(self.base)
        self.assertEqual(collection['member_count'], 3)
        self.assertEqual(collection['assigned_count'], 1)
        self.assertEqual(collection['assigned_accounts'], 'one.nick')
        self.assertEqual(len(self.db.list_channel_collections()), 1)
        self.assertEqual(len(self.db.list_accounts()), 1)
        for channel in collection['members']:
            self.assertEqual(channel['config'], self.original_config)
            self.assertEqual([a['id'] for a in self.db.find_accounts_for_channel(channel['id'])], [self.nick])
        account = self.db.get_account(self.nick)
        self.assertEqual(account['gpm_profile_id'], 'keep-profile')
        self.assertEqual(account['vpn_location'], 'keep-vpn')

    def test_second_nick_is_rejected_through_group_or_any_member(self):
        collection = self.db.get_channel_collection(self.base)
        assignments = [{'group_id': self.group}] + [{'channel_id': c['id']} for c in collection['members']]
        for values in assignments:
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'một nick TikTok'):
                self.db.upsert_account('another.nick', **values)
        self.assertEqual(len(self.db.list_accounts()), 1)

    def test_editing_the_owner_keeps_its_assignment(self):
        self.db.upsert_account('renamed.nick', account_id=self.nick, group_id=self.group, notes='changed')
        self.assertEqual(self.db.get_account(self.nick)['group_id'], self.group)
        self.assertEqual(self.db.get_channel_collection(self.base)['assigned_accounts'], 'renamed.nick')

    def test_paused_owner_still_reserves_the_single_nick_assignment(self):
        self.db.upsert_account('one.nick', account_id=self.nick, group_id=self.group, status='paused')
        with self.assertRaisesRegex(ValueError, 'một nick TikTok'):
            self.db.upsert_account('another.nick', group_id=self.group)
        self.assertEqual(self.db.get_account(self.nick)['status'], 'paused')

    def test_one_click_assignment_cannot_add_a_second_nick(self):
        other = self.db.upsert_account('other.nick')
        with self.assertRaisesRegex(ValueError, 'một nick TikTok'):
            self.db.assign_channel_to_account(other, self.base)
        self.assertIsNone(self.db.get_account(other)['group_id'])
        self.assertIsNone(self.db.get_account(other)['channel_id'])

    def test_explicit_unassignment_allows_a_replacement_nick(self):
        self.db.assign_channel_to_account(self.nick, None)
        replacement = self.db.upsert_account('replacement.nick', channel_id=self.base)
        self.assertIsNone(self.db.get_account(self.nick)['group_id'])
        for member in self.db.get_channel_collection(self.base)['members']:
            self.assertEqual([a['id'] for a in self.db.find_accounts_for_channel(member['id'])], [replacement])

    def test_adding_source_with_another_nick_rolls_back_every_change(self):
        other_channel = self.db.upsert_channel('Other', '@other', config={'voice_id': 'other-voice'})
        other = self.db.upsert_account('other.nick', channel_id=other_channel, gpm_profile_id='other-profile')
        before = self.db.get_channel_collection(self.base)
        other_before = self.db.get_account(other)
        with self.assertRaisesRegex(ValueError, 'một nick TikTok'):
            self.db.save_channel_collection(self.base, name='Unsaved', youtube_url='@unsaved',
                config={'voice_id': 'unsaved'}, extra_urls=['@second', '@third', '@newsource', '@other'])
        self.assertEqual(self.db.get_channel_collection(self.base), before)
        self.assertEqual(self.db.get_account(other), other_before)
        self.assertIsNone(self.db.get_channel(other_channel)['group_id'])
        self.assertEqual(len(self.db.list_channels()), 4)

    def test_raw_group_creation_cannot_merge_two_assigned_nicks(self):
        a = self.db.upsert_channel('A', '@a')
        b = self.db.upsert_channel('B', '@b')
        one = self.db.upsert_account('nick.a', channel_id=a)
        two = self.db.upsert_account('nick.b', channel_id=b)
        with self.assertRaisesRegex(ValueError, 'một nick TikTok'):
            self.db.save_channel_group('Invalid', [a, b], base_channel_id=a, move_assigned=True)
        self.assertEqual(self.db.get_account(one)['channel_id'], a)
        self.assertEqual(self.db.get_account(two)['channel_id'], b)
        self.assertIsNone(self.db.get_channel(a)['group_id'])
        self.assertIsNone(self.db.get_channel(b)['group_id'])

    def test_watch_from_each_source_targets_the_same_single_nick(self):
        for i, member in enumerate(self.db.get_channel_collection(self.base)['members']):
            self.db.set_channel_watch(member['id'], True)
            received = self.db.queue_watched_video(
                member['id'], f'video{i:06}', f'https://youtu.be/video{i:06}', published_ts=post_status.now_utc().timestamp(),
            )
            self.assertEqual([j['account_id'] for j in received['jobs']], [self.nick])

    def test_concurrent_assignments_cannot_claim_two_nicks(self):
        self.db.assign_channel_to_account(self.nick, None)
        databases = [BKTDatabase(self.db.db_path), BKTDatabase(self.db.db_path)]

        def assign(item):
            i, db = item
            try:
                return db.upsert_account(f'candidate{i}', group_id=self.group)
            except ValueError:
                return None

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(assign, enumerate(databases)))
        self.assertEqual(sum(value is not None for value in results), 1)
        self.assertEqual(len(self.db.get_channel_group(self.group)['accounts']), 1)

    def test_database_unique_index_prevents_bypassing_the_rule(self):
        other = self.db.upsert_account('other.nick')
        with self.assertRaises(sqlite3.IntegrityError), self.db._connect() as con:
            con.execute('UPDATE accounts SET group_id=? WHERE id=?', (self.group, other))
        self.assertIsNone(self.db.get_account(other)['group_id'])

    def test_legacy_invalid_group_is_preserved_and_does_not_fan_out(self):
        other = self.db.upsert_account('legacy.other')
        with self.db._connect() as con:
            con.execute('DROP INDEX idx_single_tiktok_per_youtube_group')
            con.execute('UPDATE accounts SET group_id=? WHERE id=?', (self.group, other))
        reloaded = BKTDatabase(self.db.db_path)
        self.assertEqual(len(reloaded.get_channel_group(self.group)['accounts']), 2)
        with self.assertRaisesRegex(ValueError, 'nhiều nick TikTok'):
            reloaded.find_accounts_for_channel(self.base)
        self.assertEqual(reloaded.list_jobs(), [])


class SingleTikTokGroupGuiTests(unittest.TestCase):
    setUp = SingleTikTokGroupTests.setUp

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import app_v2
        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def account_dialog(self, account=None):
        with (patch.object(self.gui.BKTAccountDialog, '_fetch_tt_preview', new=lambda self: None),
              patch('core.vpn_resolver.list_expressvpn_locations', return_value=[])):
            dialog = self.gui.BKTAccountDialog(self.db, account)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_group_option_is_disabled_for_a_second_tiktok_account(self):
        dialog = self.account_dialog()
        option = dialog.cmb_channel.model().item(dialog.cmb_channel.findData(-self.group))
        self.assertFalse(option.isEnabled())
        self.assertIn('one.nick', option.toolTip())

    def test_owner_can_edit_its_group_and_sees_three_sources_to_one_nick(self):
        dialog = self.account_dialog(self.db.get_account(self.nick))
        option = dialog.cmb_channel.model().item(dialog.cmb_channel.findData(-self.group))
        self.assertTrue(option.isEnabled())
        self.assertEqual(dialog.get_payload()['group_id'], self.group)
        self.assertIn('3 kênh → 1 nick', dialog.lbl_yt_info.text())


if __name__ == '__main__':
    unittest.main()
