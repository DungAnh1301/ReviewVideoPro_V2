"""Watched clips supersede unstarted manual queue entries using temporary data."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core import post_status
from core.bkt_db import BKTDatabase


class WatchPriorityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.now = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)
        self.clock = self.enterContext(patch.object(post_status, "now_utc", return_value=self.now))
        self.db = BKTDatabase(self.root / "queue.db")
        self.channel = self.db.upsert_channel("Watched source", "@watched", config={"work_mode": "condense"})
        self.account = self.db.upsert_account("nick-a", channel_id=self.channel)
        self.db.set_channel_watch(self.channel, True)

    def manual(self, video="older000001", **options):
        return self.db.add_job(self.account, f"https://youtu.be/{video}", channel_id=self.channel,
                               work_mode="condense", **options)

    def receive(self, video="newer000001", channel=None):
        return self.db.queue_watched_video(
            channel or self.channel, video, f"https://youtu.be/{video}", published_ts=self.clock.return_value.timestamp(),
        )

    def other(self):
        cid = self.db.upsert_channel("Other source", "@other")
        aid = self.db.upsert_account("nick-b", channel_id=cid)
        return cid, aid

    def posted_part(self, job, *, stamp=None, identity=None):
        folder = self.root / f"output_{job}"
        folder.mkdir(exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps({
            "job_id": identity or job, "account_id": self.account, "uploaded_parts": [1],
            "total_parts": 2, "uploaded_at": (stamp or self.now).isoformat(),
        }), encoding="utf-8")
        self.db.update_job_stage(job, "pending", output_dir=str(folder))

    def test_new_watch_replaces_pending_manual_and_runs_before_other_channels(self):
        cid, aid = self.other()
        running = self.db.add_job(aid, "https://youtu.be/current0001", channel_id=cid)
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], running)
        old = self.manual()
        later = self.db.add_job(aid, "https://youtu.be/another0001", channel_id=cid)
        result = self.receive()
        watched = result["jobs"][0]["job_id"]
        self.assertEqual(result["superseded_job_ids"], [old])
        self.assertEqual(self.db.get_job(old)["status"], "skipped")
        self.assertIn(f"#{watched}", self.db.get_job(old)["error_msg"])
        self.assertEqual(self.db.get_job(running)["status"], "rendering")
        self.assertEqual(self.db.get_job(later)["status"], "pending")
        self.db.update_job_stage(running, "completed")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], watched)
        self.db.update_job_stage(watched, "completed")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], later)
        self.assertIsNone(self.db.claim_next_pending_job(101))

    def test_same_url_only_legacy_video_is_promoted_in_place(self):
        old = self.manual("same0000001")
        result = self.receive("same0000001")
        self.assertEqual(result["jobs"], [{"job_id": old, "account_id": self.account}])
        self.assertEqual(len(self.db.list_jobs()), 1)
        job = self.db.get_job(old)
        self.assertEqual((job["source_kind"], job["video_id"], job["queue_priority"]), ("watch", "same0000001", 100))
        self.assertEqual(self.db.claim_next_pending_job(101, "watch")["id"], old)

    def test_same_video_with_saved_id_is_reused(self):
        old = self.manual("same0000001", video_id="same0000001")
        self.assertEqual(self.receive("same0000001")["jobs"][0]["job_id"], old)
        self.assertEqual(len(self.db.list_jobs()), 1)

    def test_legacy_duplicate_urls_leave_only_one_renderable_watch(self):
        first = self.manual("same0000001")
        duplicate = self.manual("same0000001")
        self.receive("same0000001")
        self.assertEqual(self.db.get_job(first)["source_kind"], "watch")
        self.assertEqual(self.db.get_job(duplicate)["status"], "skipped")

    def test_query_parameter_does_not_make_different_video_a_match(self):
        old = self.db.add_job(self.account, "https://youtube.com/watch?v=older000001&list=newer000001", channel_id=self.channel)
        new = self.receive()["jobs"][0]["job_id"]
        self.assertNotEqual(new, old)
        self.assertEqual(self.db.get_job(old)["status"], "skipped")

    def test_running_jobs_are_preserved_for_every_active_stage(self):
        for status in ("rendering", "uploading", "rendering_uploading"):
            with self.subTest(status=status):
                old = self.manual()
                self.db.update_job_stage(old, status, owner_pid=101)
                self.receive()
                self.assertEqual(self.db.get_job(old)["status"], status)
                self.assertEqual(self.db.get_job(old)["owner_pid"], 101)

    def test_same_video_already_rendering_does_not_create_second_job(self):
        old = self.manual("same0000001")
        self.db.update_job_stage(old, "rendering", owner_pid=101)
        self.assertEqual(self.receive("same0000001")["jobs"], [])
        self.assertEqual(len(self.db.list_jobs()), 1)
        self.assertEqual(self.db.get_job(old)["status"], "rendering")

    def test_pending_job_with_uploaded_part_is_preserved(self):
        old = self.manual()
        self.posted_part(old, stamp=self.now - timedelta(days=1))
        before = self.db.get_job(old)
        self.receive()
        self.assertEqual(self.db.get_job(old), before)

    def test_same_video_with_uploaded_part_is_not_promoted_or_duplicated(self):
        old = self.manual("same0000001")
        self.posted_part(old, stamp=self.now - timedelta(days=1))
        self.assertEqual(self.receive("same0000001")["jobs"], [])
        self.assertEqual(self.db.get_job(old)["source_kind"], "manual")
        self.assertEqual(len(self.db.list_jobs()), 1)

    def test_bad_manifest_for_another_job_does_not_protect_unstarted_work(self):
        old = self.manual()
        self.posted_part(old, stamp=self.now - timedelta(days=1), identity=999)
        self.receive()
        self.assertEqual(self.db.get_job(old)["status"], "skipped")

    def test_another_nicks_job_is_not_cancelled(self):
        _, aid = self.other()
        other = self.db.add_job(aid, "https://youtu.be/older000001", channel_id=self.channel)
        self.manual()
        self.receive()
        self.assertEqual(self.db.get_job(other)["status"], "pending")

    def test_group_member_watch_replaces_manual_of_another_member(self):
        member = self.db.upsert_channel("Second member", "@member")
        self.db.save_channel_group("Together", [self.channel, member], base_channel_id=self.channel)
        self.db.set_channel_watch(member, True)
        old = self.manual()
        self.receive(channel=member)
        self.assertEqual(self.db.get_job(old)["status"], "skipped")

    def test_duplicate_saved_under_another_source_does_not_cancel_that_sources_queue(self):
        other_channel, _ = self.other()
        # Simulate a legacy job saved under the wrong source before the account was moved.
        with self.db._connect() as con:
            known = con.execute(
                "INSERT INTO jobs(account_id,channel_id,source_url,video_id,source_kind,watch_session,"
                "queue_priority,created_at,updated_at) VALUES (?,?,'https://youtu.be/newer000001',"
                "'newer000001','watch','old',100,'now','now')", (self.account, other_channel),
            ).lastrowid
        other_pending = self.db.add_job(self.account, "https://youtu.be/another0001", channel_id=other_channel)
        pending = self.manual("newer000001")
        self.assertEqual(self.receive()["jobs"], [])
        self.assertEqual(self.db.get_job(known)["status"], "pending")
        self.assertEqual(self.db.get_job(other_pending)["status"], "pending")
        self.assertEqual(self.db.get_job(pending)["status"], "pending")

    def test_persisted_part_record_protects_pending_resume_without_manifest(self):
        self.db.save_channel_group("Single group", [self.channel], base_channel_id=self.channel)
        old = self.manual()
        self.db.record_job_upload(old, self.now - timedelta(days=1))
        self.receive()
        self.assertEqual(self.db.get_job(old)["status"], "pending")

    def test_other_pending_watch_clips_keep_their_existing_order(self):
        first = self.receive("first000001")["jobs"][0]["job_id"]
        second = self.receive()["jobs"][0]["job_id"]
        self.assertEqual(self.db.get_job(first)["status"], "pending")
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], first)
        self.assertEqual(self.db.get_job(second)["status"], "pending")

    def test_duplicate_watch_notification_is_idempotent(self):
        old = self.manual()
        first = self.receive()
        second = self.receive()
        self.assertEqual(second["jobs"], [])
        self.assertEqual(second["superseded_job_ids"], [])
        self.assertEqual(len(self.db.list_jobs()), 2)
        self.assertEqual(self.db.get_job(old)["status"], "skipped")
        self.assertEqual(len(first["jobs"]), 1)

    def test_failure_rolls_back_promotion_and_old_pending_state(self):
        old = self.manual("same0000001")
        with patch.object(self.db, "_stamp_group_job", side_effect=RuntimeError("test failure")):
            with self.assertRaises(RuntimeError):
                self.receive("same0000001")
        self.assertEqual(self.db.get_job(old)["source_kind"], "manual")
        self.assertEqual(self.db.get_job(old)["status"], "pending")
        self.assertEqual(self.db.list_watched_video_inbox(), [])

    def test_paused_nick_does_not_supersede_manual_work_until_a_fresh_video_arrives(self):
        old = self.manual()
        self.db.upsert_account("nick-a", account_id=self.account, channel_id=self.channel, status="paused")
        self.assertEqual(self.receive()["skip_reason"], "no_active_account")
        self.db.upsert_account("nick-a", account_id=self.account, channel_id=self.channel)
        self.assertEqual(self.db.release_watched_videos(), [])
        self.assertEqual(self.receive()["jobs"], [])
        self.assertIsNone(self.db.claim_next_pending_job(101, "watch"))
        self.assertEqual(self.db.get_job(old)["status"], "pending")
        self.assertEqual(self.receive("fresh000001")["superseded_job_ids"], [old])
        self.assertEqual(self.db.get_job(old)["status"], "skipped")

    def test_stopped_unposted_group_reservation_yields_to_new_watch(self):
        self.db.save_channel_group("Single group", [self.channel], base_channel_id=self.channel)
        old = self.manual()
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], old)
        self.db.update_job_stage(old, "pending", owner_pid=0)
        new = self.receive()["jobs"][0]["job_id"]
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], new)

    def test_manual_added_after_watch_is_skipped_at_claim(self):
        watched = self.receive()["jobs"][0]["job_id"]
        later = self.manual()
        self.assertEqual(self.db.claim_next_pending_job(101)["id"], watched)
        self.assertEqual(self.db.get_job(later)["status"], "skipped")

    def test_skipped_manual_cannot_be_claimed_after_restart_or_by_id_filter(self):
        old = self.manual()
        self.receive()
        reopened = BKTDatabase(self.db.db_path)
        self.assertIsNone(reopened.claim_next_pending_job(101, allowed_job_ids={old}))

    def test_completed_or_failed_same_video_is_not_duplicated(self):
        for i, status in enumerate(("completed", "failed")):
            video = f"history{i:04}"
            old = self.manual(video)
            self.db.update_job_stage(old, status)
            self.assertEqual(self.receive(video)["jobs"], [])
            self.assertEqual(self.db.get_job(old)["status"], status)
        self.assertEqual(len(self.db.list_jobs()), 2)

    def test_disabled_watch_leaves_manual_pending_unchanged(self):
        old = self.manual()
        self.db.set_channel_watch(self.channel, False)
        self.assertEqual(self.receive()["jobs"], [])
        self.assertEqual(self.db.get_job(old)["status"], "pending")

    def test_superseding_does_not_delete_existing_rendered_files(self):
        old = self.manual()
        folder = self.root / "saved_mp4"
        folder.mkdir()
        saved = folder / "Part 1.mp4"
        saved.write_bytes(b"saved output")
        self.db.update_job_stage(old, "pending", output_dir=str(folder), mp4_parts=[str(saved)])
        self.receive()
        self.assertEqual(self.db.get_job(old)["status"], "skipped")
        self.assertEqual(saved.read_bytes(), b"saved output")

    def test_claim_and_watch_arrival_race_never_cancels_a_started_job(self):
        old = self.manual()
        other_db = BKTDatabase(self.db.db_path)
        with ThreadPoolExecutor(2) as pool:
            claim = pool.submit(self.db.claim_next_pending_job, 101)
            watch = pool.submit(other_db.queue_watched_video, self.channel, "newer000001", "https://youtu.be/newer000001",
                                published_ts=self.clock.return_value.timestamp())
            claimed, result = claim.result(), watch.result()
        status = self.db.get_job(old)["status"]
        self.assertIn(status, ("rendering", "skipped"))
        if claimed and claimed["id"] == old:
            self.assertEqual(status, "rendering")
        self.assertEqual(len(result["jobs"]), 1)


class WatchPriorityGuiTests(unittest.TestCase):
    setUp = WatchPriorityTests.setUp
    manual = WatchPriorityTests.manual

    @classmethod
    def setUpClass(cls):
        import app_v2
        cls.gui = app_v2

    def window(self):
        self.db.set_vps_channel_id(self.channel, "UC-source")
        return SimpleNamespace(
            db=self.db, _vps_paused=False, _vps_schedule_debounce=Mock(),
            _append_run_log=Mock(), _refresh_queue_table=Mock(), _refresh_accounts_table=Mock(),
            _worker=SimpleNamespace(isRunning=lambda: True),
        )

    def test_video_event_refreshes_skipped_status_and_logs_the_old_job_number(self):
        old = self.manual()
        win = self.window()
        self.gui.ReviewVideoV2Window._on_convitcon_video_ready(win, {
            "channel_id": "UC-source", "url": "https://youtu.be/newer000001", "title": "New watched video",
            "published_ts": self.clock.return_value.timestamp(),
        })
        self.assertEqual(self.db.get_job(old)["status"], "skipped")
        self.assertTrue(win._watch_auto_resume)
        win._refresh_queue_table.assert_called()
        self.assertIn(f"#{old}", str(win._append_run_log.call_args_list))
        self.assertIn("Bỏ qua", str(win._append_run_log.call_args_list))

    def test_no_account_event_logs_skip_and_never_wakes_auto_upload(self):
        win = self.window()
        win._watch_auto_resume = False
        self.db.assign_channel_to_account(self.account, None)
        self.gui.ReviewVideoV2Window._on_convitcon_video_ready(win, {
            "channel_id": "UC-source", "url": "https://youtu.be/newer000001", "title": "While unassigned",
            "published_ts": self.clock.return_value.timestamp(),
        })
        self.assertFalse(win._watch_auto_resume)
        self.assertEqual(self.db.list_watched_video_inbox(), [])
        self.assertEqual(self.db.list_jobs(), [])
        log = str(win._append_run_log.call_args_list).lower()
        self.assertIn("bỏ qua", log)
        self.assertNotIn("lưu chờ", log)

    def test_same_video_event_wakes_the_promoted_job_without_creating_a_duplicate(self):
        old = self.manual("same0000001")
        win = self.window()
        self.clock.return_value = self.now + timedelta(seconds=30)
        self.gui.ReviewVideoV2Window._on_convitcon_video_ready(win, {
            "channel_id": "UC-source", "url": "https://youtu.be/same0000001",
            "published_ts": self.now.timestamp() + 13,
        })
        self.assertTrue(win._watch_auto_resume)
        self.assertEqual(self.db.get_job(old)["source_kind"], "watch")
        self.assertEqual(self.db.get_job(old)["published_ts"], self.now.timestamp() + 13)
        self.assertEqual(len(self.db.list_jobs()), 1)


if __name__ == "__main__":
    unittest.main()
