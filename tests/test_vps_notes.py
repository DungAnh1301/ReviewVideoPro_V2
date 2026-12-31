"""Note synchronization uses temporary databases and an offline web client."""
import copy
import tempfile
import unittest
from pathlib import Path

from core.bkt_db import BKTDatabase
from core.vps_notes import sync_vps_channel_notes


class OfflineClient:
    username = "owner"

    def __init__(self):
        self.channels = [
            {"id": 787, "channel_id": "UC000000000000000000000A", "channel_url": "@origin", "channel_name": "Origin POV", "note": "nova.jane30"},
            {"id": 791, "channel_id": "UC000000000000000000000B", "channel_url": "@aero", "channel_name": "Aero Exposed", "note": "Dự bị"},
            {"id": 999, "channel_id": "UC000000000000000000000C", "channel_url": "@unrelated", "note": "keep this"},
        ]
        self.posts = []
        self.failure = False
        self.before_update = None

    def fetch_my_channels_checked(self):
        return True, copy.deepcopy(self.channels), "ok"

    def update_channel_note(self, row_id, remote_id, note):
        self.posts.append((row_id, remote_id, note))
        if self.failure:
            return False, "offline"
        if self.before_update:
            action, self.before_update = self.before_update, None
            action()
        target = next(c for c in self.channels if c["id"] == row_id and c["channel_id"] == remote_id)
        target["note"] = note
        return True, "ok"


class VPSNoteSyncTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "notes.db"
        self.db = BKTDatabase(self.path)
        self.client = OfflineClient()
        self.a = self.db.upsert_channel("Origin POV", "@origin")
        self.b = self.db.upsert_channel("Aero Exposed", "https://www.youtube.com/@aero")
        self.nick = self.db.upsert_account("nova.jane30", channel_id=self.a)

    def sync(self, ids=None):
        return sync_vps_channel_notes(self.db, self.client, ids)

    def notes(self):
        return [c["note"] for c in self.client.channels]

    def target(self, cid):
        return next(t for t in self.db.list_vps_note_targets() if t["local_channel_id"] == cid)

    def test_move_without_watch_or_saved_remote_id_cleans_old_and_sets_new_note(self):
        self.db.assign_channel_to_account(self.nick, self.b)
        self.sync([self.a, self.b])
        self.assertEqual(self.notes(), ["Dự bị", "nova.jane30", "keep this"])
        self.assertFalse(self.db.get_channel(self.a)["watch_enabled"])
        self.assertEqual(self.db.get_channel(self.a)["vps_channel_id"], self.client.channels[0]["channel_id"])
        self.client.posts.clear()
        self.sync()
        self.assertEqual(self.client.posts, [])

    def test_existing_backup_always_becomes_exact_backup_note(self):
        self.db.delete_account(self.nick)
        self.client.channels[1]["note"] = "river.lynn46"
        self.sync()
        self.assertEqual(self.notes(), ["Dự bị", "Dự bị", "keep this"])

    def test_offline_delete_survives_restart_and_retries_failed_post(self):
        self.db.set_vps_note_owner(self.a, "owner")
        self.db.delete_channel(self.a)
        self.db = BKTDatabase(self.path)
        self.client.failure = True
        self.assertTrue(self.sync()["retry_needed"])
        pending = self.target(self.a)
        self.assertTrue(pending["deleted"])
        self.assertGreater(pending["revision"], pending["synced_revision"])
        self.client.failure = False
        self.sync()
        self.assertEqual(self.notes()[0], "Dự bị")
        completed = self.target(self.a)
        self.assertEqual(completed["revision"], completed["synced_revision"])
        self.assertIsNone(self.db.get_channel(self.a))

    def test_delete_after_sync_keeps_identity_and_account_scope(self):
        self.sync()
        self.db.delete_channel(self.a)
        self.client.username = "another-user"
        self.sync()
        self.assertEqual(self.notes()[0], "nova.jane30")
        self.client.username = "owner"
        self.client.channels[0]["id"] = 788
        self.sync()
        self.assertEqual(self.notes()[0], "nova.jane30")
        self.client.channels[0]["id"] = 787
        self.sync()
        self.assertEqual(self.notes()[0], "Dự bị")

    def test_offline_rename_recognizes_plain_old_nickname_without_previous_sync(self):
        self.db.upsert_account("new.nick", channel_id=self.a, account_id=self.nick)
        self.db = BKTDatabase(self.path)
        self.sync()
        self.assertEqual(self.notes()[0], "new.nick")

    def test_active_custom_note_is_preserved_and_backup_replaces_it(self):
        self.client.channels[0]["note"] = "Máy 2"
        self.sync()
        self.assertEqual(self.notes()[0], "Máy 2 | V2 Nick: nova.jane30")
        self.db.upsert_account("nova.jane30", channel_id=self.a, status="paused", account_id=self.nick)
        self.sync()
        self.assertEqual(self.notes()[0], "Dự bị")

    def test_group_assignment_removal_and_member_delete(self):
        self.db.save_channel_group("Origin", [self.a, self.b], base_channel_id=self.a)
        self.sync()
        self.assertEqual(self.notes()[:2], ["nova.jane30", "nova.jane30"])
        self.db.delete_channel(self.b)
        self.sync([self.b])
        self.assertEqual(self.notes()[:2], ["nova.jane30", "Dự bị"])
        self.db.assign_channel_to_account(self.nick, None)
        self.sync()
        self.assertEqual(self.notes()[:2], ["Dự bị", "Dự bị"])

    def test_removing_member_offline_cleans_its_old_note(self):
        group = self.db.save_channel_group("Origin", [self.a, self.b], base_channel_id=self.a)
        self.sync()
        self.db.save_channel_group("Origin", [self.a], group_id=group)
        self.db = BKTDatabase(self.path)
        self.sync()
        self.assertEqual(self.notes()[:2], ["nova.jane30", "Dự bị"])

    def test_removed_and_readded_identity_uses_current_assignment(self):
        self.sync()
        self.db.delete_channel(self.a)
        cid = self.db.upsert_channel("Origin again", "@origin")
        self.db.assign_channel_to_account(self.nick, cid)
        self.sync([self.a])
        self.assertEqual(self.notes()[0], "nova.jane30")
        self.assertNotIn("Dự bị", [p[2] for p in self.client.posts])

    def test_changes_during_post_remain_pending_until_latest_assignment_is_synced(self):
        self.db.upsert_account("new.nick", channel_id=self.a, account_id=self.nick)
        self.client.before_update = lambda: self.db.assign_channel_to_account(self.nick, self.b)
        self.assertTrue(self.sync()["retry_needed"])
        self.sync()
        self.assertEqual(self.notes(), ["Dự bị", "new.nick", "keep this"])

    def test_matching_never_uses_display_name_and_never_overrides_saved_id(self):
        self.db.upsert_channel("Origin POV", "@different", channel_id=self.a)
        self.sync()
        self.assertEqual(self.notes()[0], "nova.jane30")
        self.db.set_vps_channel_id(self.a, "UC_missing")
        self.db.upsert_channel("Origin POV", "@origin", channel_id=self.a)
        self.db.delete_account(self.nick)
        self.sync()
        self.assertEqual(self.notes()[0], "nova.jane30")

    def test_legacy_managed_deleted_source_is_cleaned_by_exact_user_and_web_row(self):
        remote_id = self.client.channels[2]["channel_id"]
        self.db.set_vps_nick_note("other-user", remote_id, 999, "keep this")
        self.sync()
        self.assertEqual(self.notes()[2], "keep this")
        self.db.set_vps_nick_note("owner", remote_id, 998, "keep this")
        self.sync()
        self.assertEqual(self.notes()[2], "keep this")
        self.db.set_vps_nick_note("owner", remote_id, 999, "keep this")
        self.sync()
        self.assertEqual(self.notes()[2], "Dự bị")

    def test_failed_update_does_not_forget_previous_managed_note(self):
        self.sync()
        remote_id = self.client.channels[0]["channel_id"]
        self.db.upsert_account("new.nick", channel_id=self.a, account_id=self.nick)
        self.client.failure = True
        self.sync()
        self.assertEqual(self.db.get_vps_nick_note("owner", remote_id, 787), "nova.jane30")
        self.client.failure = False
        self.sync()
        self.assertEqual(self.notes()[0], "new.nick")

    def test_new_source_created_during_a_post_requests_another_pass(self):
        self.db.upsert_account("new.nick", channel_id=self.a, account_id=self.nick)
        self.client.before_update = lambda: self.db.upsert_channel("New source", "@unrelated")
        self.assertTrue(self.sync()["retry_needed"])
        self.sync()
        self.assertEqual(self.notes()[2], "Dự bị")

    def test_closed_client_does_not_change_notes_or_tracking(self):
        before = self.db.list_vps_note_targets()
        self.client._closed = True
        self.assertTrue(self.sync()["retry_needed"])
        self.assertEqual(self.db.list_vps_note_targets(), before)
        self.assertEqual(self.client.posts, [])

    def test_explicit_new_owner_discards_the_previous_owners_web_row_binding(self):
        self.sync()
        self.db.set_vps_note_owner(self.a, "new-owner")
        self.assertEqual(self.target(self.a)["web_row_id"], 0)
        self.db.delete_channel(self.a)
        self.client.username = "new-owner"
        self.client.channels[0]["id"] = 788
        self.sync()
        self.assertEqual(self.notes()[0], "Dự bị")

    def test_full_web_scan_clears_unassigned_web_only_notes_and_preserves_active_nick(self):
        for old in ("DeviceNoName", "123456789", "old.nick", "Máy cũ", ""):
            with self.subTest(old=old):
                self.client.channels[2]["note"] = old
                sync_vps_channel_notes(self.db, self.client, include_unassigned_web=True)
                self.assertEqual(self.notes(), ["nova.jane30", "Dự bị", "Dự bị"])

    def test_full_web_scan_with_empty_local_pool_makes_every_web_row_backup(self):
        empty = BKTDatabase(self.root / "empty.db")
        sync_vps_channel_notes(empty, self.client, include_unassigned_web=True)
        self.assertEqual(self.notes(), ["Dự bị", "Dự bị", "Dự bị"])

    def test_failed_web_only_backup_update_is_retried(self):
        self.client.failure = True
        result = sync_vps_channel_notes(self.db, self.client, include_unassigned_web=True)
        self.assertTrue(result["retry_needed"])
        self.assertEqual(self.notes()[2], "keep this")
        self.client.failure = False
        result = sync_vps_channel_notes(self.db, self.client, include_unassigned_web=True)
        self.assertFalse(result["retry_needed"])
        self.assertEqual(self.notes()[2], "Dự bị")


if __name__ == "__main__":
    unittest.main()
