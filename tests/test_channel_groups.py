"""YouTube groups tested with temporary SQLite databases, no posting or network."""
import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core import post_status
from core.bkt_db import BKTDatabase


class ChannelGroupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clock = self.enterContext(patch.object(post_status, "now_utc", return_value=datetime(2026, 12, 29, 12, tzinfo=timezone.utc)))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("No network")))
        self.db = BKTDatabase(self.root / "groups.db")
        self.a = self.db.upsert_channel("Nguồn A", "@sourcea", config={"work_mode": "condense", "voice_id": "voice-a", "frame_sub": {"sub_font_size": 60}})
        self.b = self.db.upsert_channel("Nguồn B", "@sourceb", config={"work_mode": "fast_chop", "voice_id": "voice-b"})
        self.account = self.db.upsert_account("nick-a", channel_id=self.a)
        self.original_b = self.db.get_channel(self.b)["config"]
        self.group = self.db.save_channel_group("Nhóm A+B", [self.a, self.b], base_channel_id=self.a)
        for cid in (self.a, self.b):
            self.db.set_channel_watch(cid, True)

    def receive(self, cid, video):
        return self.db.queue_watched_video(
            cid, video, f"https://youtu.be/{video}", published_ts=self.clock.return_value.timestamp(),
        )

    def first_job(self, cid=None, video="video000001"):
        return self.receive(cid or self.a, video)["jobs"][0]["job_id"]

    def edit(self, cid, **updates):
        ch = self.db.get_channel(cid)
        cfg = dict(ch["config"], **updates)
        self.db.upsert_channel(ch["name"], ch["youtube_url"], config=cfg, channel_id=cid)

    def manifest(self, job_id, *, account_id=None, stamp=None, parts=(1,), job_identity=None):
        folder = self.root / f"output_{job_id}"
        folder.mkdir(exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(dict(
            job_id=job_identity or job_id, account_id=account_id or self.account, uploaded_parts=list(parts),
            uploaded_at=stamp or self.clock.return_value.isoformat(), total_parts=2)), encoding="utf-8")
        self.db.update_job_stage(job_id, "failed", output_dir=str(folder))

    def test_keep_base_assignment_and_shared_complete_config(self):
        account = self.db.get_account(self.account)
        self.assertIsNone(account["channel_id"])
        self.assertEqual(account["group_id"], self.group)
        self.assertEqual(set(account["channel_ids"]), {self.a, self.b})
        self.assertEqual(self.db.get_channel(self.a)["config"], self.db.get_channel(self.b)["config"])
        self.assertEqual(account["config"]["voice_id"], "voice-a")
        self.assertEqual(account["config"]["frame_sub"]["sub_font_size"], 60)
        self.assertIn("Nhóm A+B", account["channel_name"])

    def test_added_link_ignores_older_notifications_without_resetting_existing_links(self):
        extra = self.db.upsert_channel("New source", "@added")
        self.db.set_channel_watch(extra, True)
        self.clock.return_value = datetime(2026, 12, 29, 13, tzinfo=timezone.utc)
        joined = int(self.clock.return_value.timestamp())
        self.db.save_channel_group("A+B+C", [self.a, self.b, extra], group_id=self.group)
        self.clock.return_value = datetime(2026, 12, 29, 13, 0, 30, tzinfo=timezone.utc)
        self.db.save_channel_group("Renamed", [self.a, self.b, extra], group_id=self.group)
        def event(cid, video, ts):
            return self.db.queue_watched_video(cid, video, f"https://youtu.be/{video}", published_ts=ts)
        self.assertEqual(event(extra, "older000001", joined - 1)["skip_reason"], "before_assignment")
        self.assertEqual(self.receive(extra, "older000001")["jobs"], [])
        self.assertEqual(len(event(self.b, "valid000001", joined - 1)["jobs"]), 1)
        self.assertEqual(len(event(extra, "valid000002", joined + 1)["jobs"]), 1)

    def test_edit_any_member_updates_whole_group_and_pending_jobs(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.edit(self.b, work_mode="documentary", voice_id="new-voice", export_mode="mp4_only")
        for cid in (self.a, self.b):
            cfg = self.db.get_channel(cid)["config"]
            self.assertEqual((cfg["work_mode"], cfg["voice_id"], cfg["export_mode"]), ("documentary", "new-voice", "mp4_only"))
        self.assertEqual(self.db.get_job(one)["work_mode"], "documentary")
        self.assertEqual(self.db.get_job(two)["work_mode"], "documentary")
        self.assertEqual(self.db.get_account(self.account)["config"]["voice_id"], "new-voice")

    def test_removal_restores_original_motif_without_losing_group_account(self):
        self.edit(self.b, work_mode="documentary")
        self.db.save_channel_group("Renamed", [self.a], group_id=self.group)
        self.assertEqual(self.db.get_channel(self.b)["config"], self.original_b)
        self.assertIsNone(self.db.get_channel(self.b)["group_id"])
        self.assertEqual(self.db.get_account(self.account)["group_id"], self.group)
        self.assertEqual(self.db.find_accounts_for_channel(self.b), [])

    def test_getters_matching_watched_config_and_assignment_info(self):
        self.db.set_vps_channel_id(self.b, "UC-b")
        self.edit(self.a, work_mode="documentary")
        self.assertEqual(self.db.find_channel_by_vps_id("UC-b")["config"]["work_mode"], "documentary")
        self.assertTrue(all(c["config"]["work_mode"] == "documentary" for c in self.db.list_watched_channels()))
        self.assertTrue(all(c["assigned_count"] == 1 for c in self.db.list_channels()))
        self.assertEqual(len(self.db.list_channels("Nhóm A+B")), 2)
        self.assertEqual(len(self.db.list_accounts(search="Nhóm A+B")), 1)
        channel, accounts = self.db.find_channel_and_accounts_for_youtube(["https://youtube.com/@sourceb"])
        self.assertEqual(channel["id"], self.b)
        self.assertEqual([a["id"] for a in accounts], [self.account])
        self.assertEqual(self.db.assignment_channel_ids(accounts[0]), [self.a, self.b])

    def test_join_cannot_merge_a_second_tiktok_account(self):
        third = self.db.upsert_channel("Nguồn C", "@sourcec")
        nick = self.db.upsert_account("nick-c", channel_id=third, status="paused")
        with self.assertRaisesRegex(ValueError, "nick-c"):
            self.db.save_channel_group("Nhóm A+B", [self.a, self.b, third], group_id=self.group)
        self.assertIsNone(self.db.get_channel(third)["group_id"])
        self.assertEqual(self.db.get_account(nick)["channel_id"], third)
        with self.assertRaisesRegex(ValueError, "một nick TikTok"):
            self.db.save_channel_group("Nhóm A+B", [self.a, self.b, third], group_id=self.group, move_assigned=True)
        self.assertEqual(self.db.get_account(nick)["channel_id"], third)
        self.assertIsNone(self.db.get_account(nick)["group_id"])
        self.assertEqual(self.db.get_account(nick)["status"], "paused")

    def test_add_pasted_channels_deduplicates_and_rolls_back_on_error(self):
        self.db.save_channel_group("Nhóm A+B", [self.a, self.b], group_id=self.group, new_urls=["https://youtube.com/@sourceb/videos"])
        self.assertEqual(len(self.db.list_channels()), 2)
        self.db.save_channel_group("Nhóm A+B", [self.a, self.b], group_id=self.group, new_urls=["@newsource", "https://youtube.com/@newsource/videos"])
        self.assertEqual(len(self.db.get_channel_group(self.group)["members"]), 3)
        with self.assertRaises(ValueError):
            self.db.save_channel_group("Nhóm A+B", [self.a], group_id=self.group, new_urls=["@another", "https://youtu.be/video000001"])
        self.assertEqual(len(self.db.list_channels()), 3)
        with self.assertRaises(ValueError):
            self.db.save_channel_group("Nhóm A+B", [self.a], base_channel_id=self.a, new_urls=["@rollback"])
        self.assertEqual(len(self.db.list_channels()), 3)

    def test_member_cannot_belong_to_two_groups(self):
        third = self.db.upsert_channel("Other", "@other")
        with self.assertRaisesRegex(ValueError, "nhóm khác"):
            self.db.save_channel_group("Other group", [third, self.b], base_channel_id=third)
        self.assertEqual(len(self.db.list_channel_groups()), 1)

    def test_direct_assignment_of_member_selects_whole_group(self):
        self.db.assign_channel_to_account(self.account, None)
        nick = self.db.upsert_account("nick-b", channel_id=self.b)
        self.assertEqual(self.db.get_account(nick)["group_id"], self.group)
        self.db.assign_channel_to_account(nick, None)
        self.assertIsNone(self.db.get_account(nick)["group_id"])
        self.db.assign_channel_to_account(nick, self.a)
        self.assertEqual(self.db.get_account(nick)["group_id"], self.group)

    def test_delete_group_requires_reassigning_accounts_then_restores_motifs(self):
        with self.assertRaises(ValueError):
            self.db.delete_channel_group(self.group)
        self.db.assign_channel_to_account(self.account, None)
        self.db.delete_channel_group(self.group)
        self.assertIsNone(self.db.get_channel(self.a)["group_id"])
        self.assertEqual(self.db.get_channel(self.b)["config"], self.original_b)

    def test_first_arrival_wins_and_reserves_across_database_instances(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], one)
        other_db = BKTDatabase(self.db.db_path)
        self.assertIsNone(other_db.claim_next_pending_job(202))
        self.assertEqual(self.db.get_job(two)["status"], "pending")

    def test_preview_does_not_reserve_the_group_turn(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        preview = self.db.claim_next_pending_job(101, preview_only=True)
        self.assertEqual((preview['id'], preview['status']), (one, 'pending'))
        self.assertEqual(self.db.get_job(one)['status'], 'pending')
        self.assertEqual(self.db.claim_next_pending_job(202, allowed_job_ids={two})['id'], two)

    def test_atomic_concurrent_claims_select_one_source_only(self):
        self.first_job()
        self.first_job(self.b, "video000002")
        others = [BKTDatabase(self.db.db_path), BKTDatabase(self.db.db_path)]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda db: db.claim_next_pending_job(101), others))
        self.assertEqual(sum(r is not None for r in results), 1)

    def test_failure_before_upload_releases_turn_for_next_member(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.db.claim_next_pending_job(101)
        self.db.update_job_stage(one, "failed", owner_pid=0)
        self.assertEqual(self.db.claim_next_pending_job(202)["id"], two)

    def test_first_part_blocks_other_sources_but_allows_same_job_resume(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.db.claim_next_pending_job(101)
        self.db.record_job_upload(one, self.clock.return_value)
        self.assertEqual(self.db.get_job(two)["status"], "skipped")
        self.db.update_job_stage(one, "pending", owner_pid=0)
        self.assertEqual(self.db.claim_next_pending_job(101, allowed_job_ids={one})["id"], one)
        self.assertEqual(self.receive(self.b, "video000003")["jobs"], [])
        self.assertFalse(self.db.record_job_upload(one, self.clock.return_value))

    def test_partial_manifest_recovers_day_after_interrupted_db_write(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.manifest(one)
        self.db.skip_posted_watch_jobs()
        self.assertEqual(self.db.get_job(two)["status"], "skipped")
        self.db.update_job_stage(one, "pending")
        self.assertEqual(self.db.claim_next_pending_job(101, allowed_job_ids={one})["id"], one)

    def test_manifest_for_another_account_does_not_block_group(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.manifest(one, account_id=999)
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], two)

    def test_daily_record_survives_deleting_job_and_database_restart(self):
        one = self.first_job()
        self.db.record_job_upload(one, self.clock.return_value)
        self.db.delete_job(one)
        self.db = BKTDatabase(self.db.db_path)
        self.assertEqual(self.receive(self.b, "video000002")["jobs"], [])
        self.clock.return_value = datetime(2026, 12, 30, tzinfo=timezone.utc)
        self.assertEqual(len(self.receive(self.b, "video000003")["jobs"]), 1)

    def test_one_daily_turn_for_the_single_group_account(self):
        jobs = self.receive(self.a, "video000001")["jobs"]
        self.assertEqual([j["account_id"] for j in jobs], [self.account])
        one = next(j["job_id"] for j in jobs if j["account_id"] == self.account)
        self.db.record_job_upload(one, self.clock.return_value)
        later = self.receive(self.b, "video000002")["jobs"]
        self.assertEqual(later, [])

    def test_manual_url_uses_video_identity_and_blocks_other_watch_sources(self):
        job = self.db.add_job(self.account, "https://youtube.com/watch?v=manual00001", channel_id=self.b)
        self.assertEqual(self.db.get_job(job)["group_id"], self.group)
        self.db.record_job_upload(job, self.clock.return_value)
        self.assertEqual(self.receive(self.a, "video000002")["jobs"], [])
        self.db.update_job_stage(job, "pending")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], job)

    def test_no_surplus_carries_into_next_utc_day(self):
        old = self.first_job(self.b)
        self.clock.return_value = datetime(2026, 12, 30, tzinfo=timezone.utc)
        new = self.first_job(self.a, "video000002")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], new)
        self.assertEqual(self.db.get_job(old)["status"], "skipped")

    def test_old_partial_upload_still_resumes_after_midnight(self):
        one = self.first_job()
        self.manifest(one)
        self.clock.return_value = datetime(2026, 12, 30, tzinfo=timezone.utc)
        self.db.update_job_stage(one, "pending")
        self.assertEqual(self.db.claim_next_pending_job(101, allowed_job_ids={one})["id"], one)

    def test_group_video_without_nick_stays_skipped_on_next_day_assignment(self):
        self.db.assign_channel_to_account(self.account, None)
        self.assertEqual(self.receive(self.b, "video000001")["skip_reason"], "no_active_account")
        self.assertEqual(self.db.list_watched_video_inbox(), [])
        self.clock.return_value = datetime(2026, 12, 30, tzinfo=timezone.utc)
        self.db.upsert_account("nick-a", account_id=self.account, group_id=self.group)
        self.assertEqual(self.db.release_watched_videos(), [])
        self.assertEqual(self.receive(self.b, "video000001")["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])
        self.assertEqual(len(self.receive(self.a, "video000002")["jobs"]), 1)

    def test_render_only_group_also_ignores_unassigned_videos(self):
        self.db.assign_channel_to_account(self.account, None)
        self.edit(self.a, export_mode="mp4_only")
        self.assertEqual(self.receive(self.b, "video000001")["skip_reason"], "no_active_account")
        self.db.upsert_account("nick-a", account_id=self.account, group_id=self.group)
        self.assertEqual(self.db.release_watched_videos(), [])
        self.assertEqual(self.receive(self.b, "video000001")["jobs"], [])
        self.assertIsNone(self.db.claim_next_pending_job(101, enforce_group_daily=False))
        self.assertEqual(len(self.receive(self.b, "video000002")["jobs"]), 1)

    def test_new_group_imports_pending_job_mode_and_legacy_utc_day(self):
        third = self.db.upsert_channel("Legacy", "@legacy", config={"work_mode": "documentary"})
        nick = self.db.upsert_account("legacy-nick", channel_id=third)
        self.db.set_channel_watch(third, True)
        job = self.first_job(third, "legacy00001")
        with self.db._connect() as con:
            con.execute("UPDATE jobs SET received_utc_day='',created_at='2026-12-27 12:00:00' WHERE id=?", (job,))
        self.db.save_channel_group("Legacy group", [third], base_channel_id=third)
        self.assertEqual(self.db.get_job(job)["work_mode"], "documentary")
        self.assertLess(self.db.get_job(job)["received_utc_day"], "2026-12-29")

    def test_group_creation_keeps_daily_marker_after_old_job_was_deleted(self):
        third = self.db.upsert_channel("Already posted", "@posted")
        self.db.set_channel_watch(third, True)
        nick = self.db.upsert_account("posted-nick", channel_id=third)
        job = self.db.add_job(nick, "https://youtu.be/posted00001", channel_id=third, video_id="posted00001")
        self.db.record_job_upload(job, self.clock.return_value)
        self.db.delete_job(job)
        self.db.save_channel_group("Posted group", [third], base_channel_id=third)
        self.assertEqual(self.receive(third, "next0000001")["jobs"], [])

    def test_yesterdays_single_channel_marker_does_not_discard_todays_queue(self):
        third = self.db.upsert_channel("Posted yesterday", "@yesterday")
        self.db.set_channel_watch(third, True)
        nick = self.db.upsert_account("yesterday-nick", channel_id=third)
        job = self.db.add_job(nick, "https://youtu.be/posted00001", channel_id=third, video_id="posted00001")
        self.db.record_job_upload(job, datetime(2026, 12, 28, tzinfo=timezone.utc))
        fresh = self.first_job(third, "next0000001")
        self.db.save_channel_group("New day group", [third], base_channel_id=third)
        self.assertEqual(self.db.get_job(fresh)["status"], "pending")

    def test_render_only_mode_and_render_only_run_bypass_daily_selection(self):
        one, two = self.first_job(), self.first_job(self.b, "video000002")
        self.db.claim_next_pending_job(101, enforce_group_daily=False)
        self.assertEqual(self.db.claim_next_pending_job(202, enforce_group_daily=False)["id"], two)
        self.db.update_job_stage(one, "completed")
        self.db.update_job_stage(two, "completed")
        self.db.record_job_upload(one, self.clock.return_value)
        self.edit(self.a, export_mode="mp4_only")
        third = self.first_job(self.b, "video000003")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], third)

    def test_manual_render_only_run_can_render_after_group_has_posted(self):
        one = self.first_job()
        self.db.record_job_upload(one, self.clock.return_value)
        self.db.update_job_stage(one, "completed")
        two = self.db.add_job(self.account, "https://youtu.be/video000002", channel_id=self.b)
        self.db.skip_posted_watch_jobs(enforce_group_daily=False)
        self.assertEqual(self.db.claim_next_pending_job(101, enforce_group_daily=False)["id"], two)

    def test_pause_skips_every_member_and_new_video_uses_current_group_work_mode(self):
        self.db.upsert_account("nick-a", account_id=self.account, group_id=self.group, status="paused")
        self.assertEqual(self.db.find_active_accounts_for_channel(self.b), [])
        for channel in (self.a, self.b):
            self.assertEqual(self.receive(channel, "video000001")["skip_reason"], "no_active_account")
        self.edit(self.a, work_mode="documentary")
        self.db.upsert_account("nick-a", account_id=self.account, group_id=self.group)
        self.assertEqual(self.db.release_watched_videos(), [])
        self.assertEqual(self.db.list_jobs(), [])
        new = self.first_job(self.b, "video000002")
        self.assertEqual(self.db.get_job(new)["work_mode"], "documentary")

    def test_each_existing_single_channel_is_already_a_collection(self):
        third = self.db.upsert_channel("Third", "@third")
        collection = self.db.get_channel_collection(third)
        self.assertEqual(collection["member_ids"], [third])
        self.assertEqual(collection["member_count"], 1)
        self.assertEqual(len(self.db.list_channel_collections()), 2)
        self.assertIsNone(self.db.get_channel(third)["group_id"])

    def test_single_save_adds_links_without_group_name_or_nick_reassignment(self):
        root = self.db.upsert_channel("Existing channel", "@existing", config={"voice_id": "keep-voice"})
        nick = self.db.upsert_account("existing-nick", channel_id=root)
        self.db.set_channel_watch(root, True)
        self.db.save_channel_collection(root, name="Existing channel", youtube_url="@existing",
                                       extra_urls=["@newone", "@newtwo"])
        collection = self.db.get_channel_collection(root)
        self.assertEqual(collection["name"], "Existing channel")
        self.assertEqual(collection["member_count"], 3)
        self.assertEqual(self.db.get_account(nick)["config"]["voice_id"], "keep-voice")
        for member in collection["members"]:
            self.assertTrue(member["watch_enabled"])
            self.assertEqual([a["id"] for a in self.db.find_accounts_for_channel(member["id"])], [nick])
        self.assertEqual(len(self.db.list_channel_collections()), 2)

    def test_invalid_extra_link_rolls_back_metadata_config_and_members(self):
        before = self.db.get_channel_collection(self.a)
        config = dict(before["config"], voice_id="unsaved")
        with self.assertRaises(ValueError):
            self.db.save_channel_collection(self.a, name="Unsaved", youtube_url="@unsaved", config=config,
                                           extra_urls=["@sourceb", "@new", "invalid"])
        self.assertEqual(self.db.get_channel_collection(self.a), before)
        self.assertEqual(len(self.db.list_channels()), 2)

    def test_removing_extra_line_restores_that_members_own_motif(self):
        self.db.save_channel_collection(self.a, name="Nguồn A", youtube_url="@sourcea", extra_urls=[])
        self.assertEqual(self.db.get_channel_collection(self.a)["member_ids"], [self.a])
        self.assertEqual(self.db.get_channel(self.b)["config"], self.original_b)
        self.assertEqual(self.db.get_account(self.account)["group_id"], self.group)

    def test_duplicate_links_do_not_duplicate_sources_and_search_finds_container(self):
        self.db.save_channel_collection(self.a, name="Nguồn A", youtube_url="@sourcea",
                                       extra_urls=["@sourceb", "https://youtube.com/@sourceb/videos"])
        self.assertEqual(len(self.db.list_channels()), 2)
        self.assertEqual([c["id"] for c in self.db.list_channel_collections("sourceb")], [self.a])

    def test_later_created_channel_keeps_its_row_name_when_adding_older_source(self):
        older = self.db.upsert_channel("Older", "@older")
        later = self.db.upsert_channel("Keep this name", "@later")
        self.db.save_channel_collection(later, name="Keep this name", youtube_url="@later", extra_urls=["@older"])
        collection = self.db.get_channel_collection(older)
        self.assertEqual(collection["id"], later)
        self.assertEqual(collection["name"], "Keep this name")

    def test_collection_watch_switch_controls_all_its_sources(self):
        self.assertEqual(self.db.set_collection_watch(self.a, False), [self.a, self.b])
        self.assertTrue(all(not c["watch_enabled"] for c in self.db.list_channels()))
        self.db.set_collection_watch(self.a, True)
        self.assertTrue(all(c["watch_enabled"] for c in self.db.list_channels()))

    def test_single_source_save_keeps_config_history_and_assignment(self):
        third = self.db.upsert_channel("Third", "@third", config={"voice_id": "original"})
        nick = self.db.upsert_account("third-nick", channel_id=third)
        self.db.save_channel_collection(third, name="Third edited", youtube_url="@third", config={"voice_id": "edited"})
        self.assertEqual(self.db.get_account(nick)["channel_id"], third)
        self.assertEqual(self.db.get_channel(third)["config"]["voice_id"], "edited")
        with self.db._connect() as con:
            original = json.loads(con.execute("SELECT config_json FROM channel_config_history WHERE channel_id=?", (third,)).fetchone()[0])
        self.assertEqual(original["voice_id"], "original")


class ChannelCollectionEditorTests(unittest.TestCase):
    setUp = ChannelGroupTests.setUp

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import app_v2
        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def dialog(self, channel_id=None):
        dlg = self.gui.ChannelMotifDialog(self.db.get_channel_collection(channel_id or self.a))
        self.addCleanup(dlg.deleteLater)
        self.addCleanup(dlg.reject)
        return dlg

    def test_existing_editor_displays_extra_links_without_group_setup(self):
        dlg = self.dialog()
        self.assertEqual(dlg.edt_extra_youtube_urls.toPlainText(), "@sourceb")
        self.assertFalse(hasattr(dlg, "cmb_group"))
        self.assertFalse(hasattr(dlg, "chk_move_assigned"))
        dlg._on_save()
        self.assertEqual(dlg.result(), self.gui.QDialog.DialogCode.Accepted)

    def test_single_channel_already_has_an_empty_add_link_field(self):
        third = self.db.upsert_channel("Third", "@third")
        dlg = self.dialog(third)
        self.assertEqual(dlg.edt_extra_youtube_urls.toPlainText(), "")
        self.assertIn("Dán thêm", dlg.edt_extra_youtube_urls.placeholderText())

    def test_cancel_has_no_database_effect(self):
        dlg = self.dialog()
        dlg.edt_name.setText("Unsaved")
        dlg.edt_extra_youtube_urls.setPlainText("@notcreated")
        dlg.reject()
        self.assertEqual(len(self.db.list_channels()), 2)
        self.assertEqual(self.db.get_channel_group(self.group)["name"], "Nhóm A+B")

    def test_account_editor_round_trips_group_assignment_and_preview(self):
        with (patch.object(self.gui.BKTAccountDialog, "_fetch_tt_preview", new=lambda self: None),
              patch("core.vpn_resolver.list_expressvpn_locations", return_value=[])):
            dlg = self.gui.BKTAccountDialog(self.db, self.db.get_account(self.account))
        self.addCleanup(dlg.deleteLater)
        self.assertEqual(dlg.cmb_channel.currentData(), -self.group)
        self.assertEqual(dlg.get_payload()["group_id"], self.group)
        self.assertIsNone(dlg.get_payload()["channel_id"])
        self.assertIn("2 kênh", dlg.lbl_yt_info.text())
        self.assertEqual(dlg.cmb_channel.findData(self.b), -1)
        self.db.upsert_account(**dlg.get_payload(), account_id=self.account)
        self.assertEqual(self.db.get_account(self.account)["group_id"], self.group)

    def window(self):
        win = self.gui.ReviewVideoV2Window.__new__(self.gui.ReviewVideoV2Window)
        self.gui.QMainWindow.__init__(win)
        self.addCleanup(win.deleteLater)
        win.db = self.db
        win._avatar_cache = {}
        win._run_async = lambda fn, done: done(fn(), "")
        for attr in ("_refresh_accounts_table", "_refresh_queue_table", "_append_run_log",
                     "_ensure_channel_avatar_async", "_ensure_tiktok_avatar_async", "_refresh_sidebar_status"):
            setattr(win, attr, Mock())
        return win

    def test_channel_table_displays_group_and_keeps_watch_column(self):
        win = self.window()
        win._channel_web_status = lambda _: "unchecked"
        page = win._build_page_channels()
        self.addCleanup(page.deleteLater)
        win._refresh_channels_table()
        self.assertEqual(win.btn_edit_channel.text(), "⚙️ Sửa / Thêm link")
        self.assertFalse(hasattr(win, "btn_channel_group"))
        self.assertEqual(win.tbl_channels.columnCount(), 10)
        self.assertEqual(win.tbl_channels.rowCount(), 1)
        self.assertEqual(win.tbl_channels.horizontalHeaderItem(7).text(), "Canh V2")
        self.assertEqual(win.tbl_channels.horizontalHeaderItem(9).text(), "Giờ đăng dự kiến (VN)")
        self.assertEqual(win.tbl_channels.item(0, 8).text(), "2 kênh")
        self.assertIn("nick-a", win.tbl_channels.item(0, 2).text())

    def test_double_click_opens_the_current_channel_editor(self):
        win = self.window()
        win.tbl_channels = self.gui.QTableWidget(1, 1, win)
        item = self.gui.QTableWidgetItem("Nguồn A")
        item.setData(self.gui.Qt.ItemDataRole.UserRole, self.a)
        win.tbl_channels.setItem(0, 0, item)
        win._open_channel_editor = Mock()
        win._open_channel_in_browser = Mock()
        win._on_channel_double_clicked(0, 0)
        win._open_channel_editor.assert_called_once_with(self.a)
        win._open_channel_in_browser.assert_not_called()

    def test_one_editor_save_adds_sources_and_keeps_the_original_account(self):
        win = self.window()
        for attr in ("_remember_last_motif_config", "_refresh_all_views",
                     "_sync_watched_vps_channel_notes", "_ensure_watched_channel_registrations"):
            setattr(win, attr, Mock())
        def save_dialog(dialog):
            dialog.edt_extra_youtube_urls.setPlainText("@sourceb\n@newsource")
            dialog._on_save()
            return dialog.result()
        with patch.object(self.gui.ChannelMotifDialog, "exec", new=save_dialog):
            win._open_channel_editor(self.a)
        collection = self.db.get_channel_collection(self.a)
        self.assertEqual(collection["member_count"], 3)
        self.assertEqual(self.db.get_account(self.account)["group_id"], self.group)
        win._ensure_watched_channel_registrations.assert_called_once_with(collection["member_ids"])

    def test_new_watched_link_is_registered_without_another_watch_click(self):
        self.db.save_channel_collection(self.a, name="Nguồn A", youtube_url="@sourcea",
                                       extra_urls=["@sourceb", "@newsource"])
        for cid in (self.a, self.b):
            self.db.set_vps_channel_id(cid, f"UC-{cid}")
        win = self.window()
        win._vps_logged_in, win._vps_paused = True, False
        win._vps_client = Mock()
        win._vps_client.ensure_channel.return_value = (True, {"channel_id": "UC-new"}, "OK")
        win._vps_bridge = SimpleNamespace(run=lambda fn, done: done(fn(), ""))
        for attr in ("_refresh_channels_table", "_sync_watched_vps_channel_notes"):
            setattr(win, attr, Mock())
        win._ensure_watched_channel_registrations()
        win._vps_client.ensure_channel.assert_called_once_with("https://www.youtube.com/@newsource")
        new = self.db.find_channel_by_hints(["@newsource"])
        self.assertEqual(new["vps_channel_id"], "UC-new")
        self.assertTrue(new["watch_enabled"])

    def test_manual_paste_of_second_member_resolves_group_account_and_motif(self):
        win = self.window()
        win.txt_urls = self.gui.QPlainTextEdit(win)
        win.btn_enqueue = self.gui.QPushButton(win)
        win._resolve_youtube_channel_hints = lambda _: (["@sourceb"], "Nguồn B", "Video B")
        win.txt_urls.setPlainText("https://youtu.be/video000001")
        with patch("core.post_status.get_accounts_today_status", return_value={}):
            win._enqueue_youtube_links()
        jobs = self.db.list_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual((jobs[0]["channel_id"], jobs[0]["account_id"], jobs[0]["work_mode"]),
                         (self.b, self.account, "condense"))


class ChannelGroupMigrationTests(unittest.TestCase):
    def test_old_database_upgrade_preserves_channels_accounts_and_jobs(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "legacy.db"
            with patch.object(BKTDatabase, "_init_group_schema", return_value=None), \
                    patch.object(BKTDatabase, "_init_vps_note_schema", return_value=None):
                BKTDatabase(path)
            with closing(sqlite3.connect(path)) as con, con:
                con.execute("INSERT INTO source_channels(id,name,youtube_url,watch_enabled,config_json,created_at,updated_at) VALUES (1,'Old','@old',1,?, '2026-12-20 12:00:00','2026-12-20 12:00:00')", (json.dumps({"voice_id": "saved-voice"}),))
                con.execute("INSERT INTO accounts(id,name,channel_id,config_json,created_at,updated_at) VALUES (1,'Old nick',1,'{}','2026-12-20 12:00:00','2026-12-20 12:00:00')")
                con.execute("INSERT INTO jobs(id,account_id,channel_id,source_url,status,created_at,updated_at) VALUES (1,1,1,'https://youtu.be/video000001','failed','2026-12-20 12:00:00','2026-12-20 12:00:00')")
            db = BKTDatabase(path)
            self.assertEqual(db.get_channel(1)["config"]["voice_id"], "saved-voice")
            self.assertEqual(db.get_account(1)["channel_id"], 1)
            self.assertTrue(db.get_channel(1)["watch_enabled"])
            self.assertEqual(db.get_job(1)["status"], "failed")
            self.assertEqual(db.list_channel_groups(), [])
            BKTDatabase(path)  # Running the migration again is safe.


if __name__ == "__main__":
    unittest.main()
