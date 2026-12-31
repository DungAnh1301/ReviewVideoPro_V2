import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from core import post_status
from core.bkt_db import BKTDatabase


class WatchQueueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.db = BKTDatabase(Path(self.temporary.name) / "bkt_studio.db")

    def _channel_and_account(self):
        channel_id = self.db.upsert_channel("Nguon A", "https://youtube.com/@nguona")
        account_id = self.db.upsert_account("@nick-a", channel_id=channel_id, status="active")
        self.db.set_channel_watch(channel_id, True)
        return channel_id, account_id

    def _receive(self, channel, video):
        return self.db.queue_watched_video(
            channel, video, f"https://youtu.be/{video}", published_ts=post_status.now_utc().timestamp(),
        )

    def _write_manifest(self, job_id, parts, timestamp, status):
        folder = Path(self.temporary.name) / str(job_id)
        folder.mkdir(exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps({
            "job_id": job_id, "uploaded_parts": parts, "uploaded_at": timestamp,
        }), encoding="utf-8")
        self.db.update_job_stage(job_id, status, output_dir=str(folder))

    @patch("core.post_status.now_utc")
    def test_skip_survives_restart_and_ends_exactly_at_utc_midnight(self, now):
        now.return_value = datetime(2026, 12, 24, 23, 59, 59, tzinfo=timezone.utc)
        channel, account = self._channel_and_account()
        job = self.db.add_job(account, "manual", channel_id=channel)
        self.db.record_job_upload(job, now.return_value)
        self.db.delete_job(job)
        self.db = BKTDatabase(self.db.db_path)
        self.db.set_channel_watch(channel, False)
        self.db.set_channel_watch(channel, True)
        skipped = self._receive(channel, "skip0000001")
        self.assertEqual(skipped["skip_reason"], "posted_today")
        self.assertFalse(skipped["waiting_for_account"])
        self.assertEqual(self.db.add_watched_job(
            account, "url", "skip0000002", published_ts=now.return_value.timestamp(),
        ), (None, False))
        self.assertEqual(self.db.list_watched_video_inbox(), [])
        self.assertEqual(self.db.list_jobs(), [])

        now.return_value = datetime(2026, 12, 25, tzinfo=timezone.utc)
        self.assertTrue(self.db.get_channel(channel)["watch_enabled"])
        self.assertEqual(self._receive(channel, "skip0000001")["skip_reason"], "previously_skipped")
        self.assertEqual(self.db.release_watched_videos(), [])
        self.assertEqual(len(self._receive(channel, "next0000001")["jobs"]), 1)

    def test_only_other_watched_clips_of_posted_channel_are_skipped(self):
        channel, account = self._channel_and_account()
        self.db.upsert_account("@nick-2", channel_id=channel)
        first, second = self._receive(channel, "first000001")["jobs"]
        self.db.claim_next_pending_job(1)
        backlog = self._receive(channel, "later000001")["jobs"]
        other = self.db.upsert_channel("Nguon B", "@nguonb")
        self.db.set_channel_watch(other, True)
        self.db.upsert_account("@nick-b", channel_id=other)
        other_job = self._receive(other, "other000001")["jobs"][0]
        self.db.record_job_upload(first["job_id"], datetime.now(timezone.utc))
        self.assertEqual(self.db.get_job(first["job_id"])["status"], "rendering")
        for job in backlog:
            self.assertEqual(self.db.get_job(job["job_id"])["status"], "skipped")
        manual = self.db.add_job(account, "manual", channel_id=channel, video_id="later000001")
        self.assertEqual(self.db.claim_next_pending_job(1, "watch")["id"], second["job_id"])
        self.assertEqual(self.db.claim_next_pending_job(1, "watch")["id"], other_job["job_id"])
        self.assertEqual(self.db.claim_next_pending_job(1)["id"], manual)
        self.assertIsNone(self.db.claim_next_pending_job(1))

    @patch("core.post_status.now_utc")
    def test_manifest_from_manual_job_blocks_new_video_after_nick_change(self, now):
        now.return_value = datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc)
        channel, account = self._channel_and_account()
        job = self.db.add_job(account, "manual", channel_id=channel)
        self.db.assign_channel_to_account(account, None)
        self.assertEqual(self._receive(channel, "wait0000001")["skip_reason"], "no_active_account")
        # Partial upload at 06:20 in Vietnam belongs to the preceding UTC day.
        self._write_manifest(job, [1], "2026-12-25T06:20:00+07:00", "failed")
        self.db.upsert_account("@replacement", channel_id=channel)
        self.assertEqual(self.db.release_watched_videos(channel), [])
        self.assertEqual(self.db.list_watched_video_inbox(), [])
        self.assertEqual(self._receive(channel, "skip0000001")["skip_reason"], "posted_today")
        now.return_value = datetime(2026, 12, 25, tzinfo=timezone.utc)
        self.assertEqual(self._receive(channel, "wait0000001")["jobs"], [])
        self.assertEqual(len(self._receive(channel, "next0000001")["jobs"]), 1)

    def test_claim_rechecks_success_after_render_only_and_skips_to_next_channel(self):
        channel, account = self._channel_and_account()
        manual = self.db.add_job(account, "manual", channel_id=channel)
        timestamp = datetime.now(timezone.utc).isoformat()
        self._write_manifest(manual, [], timestamp, "completed")
        queued = self._receive(channel, "later000001")["jobs"][0]
        other = self.db.upsert_channel("Nguon B", "@nguonb")
        self.db.set_channel_watch(other, True)
        self.db.upsert_account("@nick-b", channel_id=other)
        next_job = self._receive(other, "other000001")["jobs"][0]
        self._write_manifest(manual, [1], timestamp, "uploading")
        self.assertEqual(self.db.claim_next_pending_job(1, "watch")["id"], next_job["job_id"])
        self.assertEqual(self.db.get_job(queued["job_id"])["status"], "skipped")

    def test_watch_job_is_visible_and_claimed_after_current_job(self):
        channel_id, account_id = self._channel_and_account()
        source_url = "https://www.youtube.com/watch?v=abc123def45"

        current_id = self.db.add_job(account_id, "https://youtu.be/current0001", channel_id=channel_id)
        claimed = self.db.claim_next_pending_job(1001)
        self.assertEqual(claimed["id"], current_id)

        queued = self.db.queue_watched_video(
            channel_id, "abc123def45", source_url, "Video moi", published_ts=post_status.now_utc().timestamp(),
        )
        manual_id = self.db.add_job(account_id, source_url + "&list=manual", channel_id=channel_id)
        watch_id = queued["jobs"][0]["job_id"]

        visible_ids = [job["id"] for job in self.db.list_jobs(limit=10, queue_order=True)]
        self.assertEqual(visible_ids[:3], [current_id, watch_id, manual_id])
        self.assertEqual(self.db.claim_next_pending_job(1001)["id"], watch_id)
        self.assertEqual(self.db.get_job(manual_id)["status"], "skipped")

    @patch("core.post_status.now_utc")
    def test_watch_completion_keeps_youtube_time_across_replay_and_restart(self, now):
        now.return_value = datetime(2026, 12, 24, 23, 59, tzinfo=timezone.utc)
        channel, account = self._channel_and_account()
        now.return_value = datetime(2026, 12, 24, 23, 59, 30, tzinfo=timezone.utc)
        published = int(now.return_value.timestamp()) - 15
        video = "wait0000001"
        url = f"https://youtu.be/{video}"
        result = self.db.queue_watched_video(channel, video, url, published_ts=float(published))
        job_id = result["jobs"][0]["job_id"]
        self.assertEqual(self._receive(channel, video)["jobs"], [])
        self.db = BKTDatabase(self.db.db_path)
        now.return_value = datetime(2026, 12, 25, 0, 1, tzinfo=timezone.utc)
        self.db.update_job_stage(job_id, "uploading", output_dir="out")
        self.assertFalse(self.db.mark_job_completed_strict(job_id, account, "wrong"))
        self.assertIsNone(self.db.get_job(job_id)["completed_ts"])
        now.return_value = datetime(2026, 12, 25, 0, 3, tzinfo=timezone.utc)
        self.assertTrue(self.db.mark_job_completed_strict(job_id, account, "out"))
        now.return_value = datetime(2026, 12, 25, 0, 6, tzinfo=timezone.utc)
        self.db.update_job_stage(job_id, "pending")
        self.db.update_job_stage(job_id, "completed")  # Cancelled resume.
        job = BKTDatabase(self.db.db_path).list_jobs()[0]
        self.assertEqual(job["published_ts"], published)
        self.assertEqual(job["completed_ts"] - job["published_ts"], 225)

    def test_missing_or_invalid_publication_time_skips_first_event_and_any_replay(self):
        channel, _ = self._channel_and_account()
        self.db.upsert_account("@second", channel_id=channel)
        for i, invalid in enumerate((None, True, -1, "bad", float("nan"), 1_800_000_000_000)):
            with self.subTest(value=invalid):
                video = f"invalid{i:04}"
                event = self.db.queue_watched_video(
                    channel, video, f"https://youtu.be/{video}", published_ts=invalid,
                )
                self.assertEqual(event["jobs"], [])
                self.assertEqual(event["skip_reason"], "unknown_publish_time")
                self.assertEqual(self._receive(channel, video)["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])
        self.assertEqual(self.db.list_watched_video_inbox(), [])
        self.assertEqual(len(self._receive(channel, "fresh000001")["jobs"]), 2)
        self.assertEqual(self._receive(channel, "fresh000001")["jobs"], [])

    def test_no_nick_skips_immediately_and_vps_replay_after_assignment_stays_skipped(self):
        channel = self.db.upsert_channel("Nguon B", "https://youtube.com/@nguonb")
        self.db.set_channel_watch(channel, True)
        video = "xyz123def45"
        first = self._receive(channel, video)
        self.assertEqual(first["skip_reason"], "no_active_account")
        self.assertFalse(first["waiting_for_account"])
        self.assertEqual(first["jobs"], [])
        self.assertEqual(self._receive(channel, video)["jobs"], [])
        self.assertEqual(self.db.list_watched_video_inbox(channel), [])
        inbox = self.db.list_watched_video_inbox(channel, pending_only=False)
        self.assertEqual([(row["video_id"], row["status"]) for row in inbox], [(video, "skipped")])

        self.db = BKTDatabase(self.db.db_path)
        account = self.db.upsert_account("@nick-b", channel_id=channel)
        self.assertEqual(self.db.release_watched_videos(channel), [])
        self.assertEqual(self._receive(channel, video)["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])
        new = self._receive(channel, "next0000001")["jobs"]
        self.assertEqual([job["account_id"] for job in new], [account])

    def _insert_pending_inbox_row(self, channel, video, received_day):
        with self.db._connect() as con:
            con.execute(
                "INSERT INTO watched_video_inbox "
                "(channel_id, video_id, source_url, status, created_at, updated_at, received_utc_day) "
                "VALUES (?, ?, ?, 'pending', ?, ?, ?)",
                (channel, video, f"https://youtu.be/{video}", self.db._now(), self.db._now(), received_day),
            )

    @patch("core.post_status.now_utc")
    def test_old_running_window_cannot_save_unassigned_videos_for_later(self, now):
        now.return_value = datetime(2026, 12, 31, 3, 5, tzinfo=timezone.utc)
        _, account = self._channel_and_account()
        channel = self.db.upsert_channel("Unassigned", "@unassigned")
        self.db.set_channel_watch(channel, True)
        self._insert_pending_inbox_row(channel, "older000001", "2026-12-29")
        self._insert_pending_inbox_row(channel, "today000001", "2026-12-31")
        self.assertEqual(self.db.list_watched_video_inbox(channel), [])
        self.db.assign_channel_to_account(account, channel)
        self.assertEqual(self.db.release_watched_videos(), [])
        inbox = self.db.list_watched_video_inbox(channel, pending_only=False)
        self.assertEqual([row["status"] for row in inbox], ["skipped", "skipped"])
        self.db = BKTDatabase(self.db.db_path)
        self.assertEqual(self.db.release_watched_videos(channel), [])
        for row in inbox:
            self.assertEqual(self._receive(channel, row["video_id"])["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])
        self.assertEqual(len(self._receive(channel, "newer000001")["jobs"]), 1)

    def test_legacy_inbox_skipped_on_release_or_upgrade_without_changing_existing_jobs(self):
        channel, _ = self._channel_and_account()
        job = self._receive(channel, "active00001")["jobs"][0]["job_id"]
        self._insert_pending_inbox_row(channel, "older000001", "2026-12-29")
        self.assertEqual(self.db.release_watched_videos(channel), [])
        self.assertEqual(self.db.list_watched_video_inbox(channel), [])
        self._insert_pending_inbox_row(channel, "older000002", "")
        self.db = BKTDatabase(self.db.db_path)
        inbox = self.db.list_watched_video_inbox(channel, pending_only=False)
        self.assertEqual([row["status"] for row in inbox], ["queued", "skipped", "skipped"])
        self.assertEqual([row["id"] for row in self.db.list_jobs()], [job])
        self.assertEqual(self.db.get_job(job)["status"], "pending")

    def test_legacy_waiting_video_cannot_be_replayed_before_cleanup(self):
        channel, _ = self._channel_and_account()
        self._insert_pending_inbox_row(channel, "older000001", "")
        self.assertEqual(self._receive(channel, "older000001")["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])

    def test_replacing_nick_does_not_requeue_a_known_video_with_or_without_publish_time(self):
        channel, original = self._channel_and_account()
        old = self._receive(channel, "older000001")["jobs"][0]["job_id"]
        self.db.delete_job(old)
        self.db.assign_channel_to_account(original, None)
        replacement = self.db.upsert_account("@replacement", channel_id=channel)
        self.assertEqual(self.db.queue_watched_video(channel, "older000001", "https://youtu.be/older000001")["jobs"], [])
        self.assertEqual(self._receive(channel, "older000001")["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])
        new = self._receive(channel, "fresh000001")["jobs"]
        self.assertEqual([job["account_id"] for job in new], [replacement])

    @patch("core.post_status.now_utc")
    def test_channel_switch_rejects_older_publications_and_note_edit_preserves_cutoff(self, now):
        now.return_value = datetime(2026, 12, 31, 2, tzinfo=timezone.utc)
        _, account = self._channel_and_account()
        channel = self.db.upsert_channel("Other", "@other")
        self.db.set_channel_watch(channel, True)
        now.return_value += timedelta(hours=1)
        switched = int(now.return_value.timestamp())
        self.db.upsert_account("@nick-a", account_id=account, channel_id=channel)
        now.return_value += timedelta(seconds=30)
        self.db.upsert_account("@nick-a", account_id=account, channel_id=channel, notes="edited")
        self.db = BKTDatabase(self.db.db_path)
        stale = self.db.queue_watched_video(
            channel, "older000001", "https://youtu.be/older000001", published_ts=switched - 1,
        )
        self.assertEqual(stale["skip_reason"], "before_assignment")
        self.assertEqual(stale["jobs"], [])
        self.assertEqual(self._receive(channel, "older000001")["jobs"], [])
        fresh = self.db.queue_watched_video(
            channel, "fresh000001", "https://youtu.be/fresh000001", published_ts=switched + 1,
        )
        self.assertEqual([job["account_id"] for job in fresh["jobs"]], [account])

    @patch("core.post_status.now_utc")
    def test_publication_cutoff_is_per_nick_and_resets_on_reactivation(self, now):
        now.return_value = datetime(2026, 12, 31, 2, tzinfo=timezone.utc)
        channel, first = self._channel_and_account()
        second = self.db.upsert_account("@nick-b", channel_id=channel)
        self.db.upsert_account("@nick-b", channel_id=channel, account_id=second, status="paused")
        now.return_value += timedelta(hours=1)
        self.db.upsert_account("@nick-b", channel_id=channel, account_id=second, status="active")
        published = int(now.return_value.timestamp()) - 1
        event = self.db.queue_watched_video(
            channel, "older000001", "https://youtu.be/older000001", published_ts=published,
        )
        self.assertEqual([job["account_id"] for job in event["jobs"]], [first])
        self.assertEqual(self._receive(channel, "older000001")["jobs"], [])
        self.assertEqual({job["account_id"] for job in self._receive(channel, "fresh000001")["jobs"]},
                         {first, second})

    def test_stale_watch_cannot_claim_detached_nick_or_supersede_manual_job(self):
        channel, nick = self._channel_and_account()
        watched = self._receive(channel, "older000001")["jobs"][0]["job_id"]
        manual = self.db.add_job(nick, "manual", channel_id=channel)
        self.db.assign_channel_to_account(nick, self.db.upsert_channel("New source", "@new"))
        self.assertIsNone(self.db.claim_next_pending_job(1, "watch"))
        self.assertEqual(self.db.get_job(watched)["status"], "skipped")
        self.assertEqual(self.db.get_job(manual)["status"], "pending")

    def test_legacy_single_job_api_cannot_revive_a_skipped_video(self):
        channel, nick = self._channel_and_account()
        self.db.assign_channel_to_account(nick, None)
        args = nick, "https://youtu.be/older000001", "older000001"
        self.assertEqual(self.db.add_watched_job(
            *args, channel_id=channel, published_ts=post_status.now_utc().timestamp(),
        ), (None, False))
        self.db.assign_channel_to_account(nick, channel)
        self.assertEqual(self.db.add_watched_job(
            *args, channel_id=channel, published_ts=post_status.now_utc().timestamp(),
        ), (None, False))
        self.assertEqual(self._receive(channel, "older000001")["jobs"], [])
        self.assertEqual(self.db.list_jobs(), [])

    def test_claim_restricts_single_job_and_preserves_other_pending_jobs(self):
        channel, account = self._channel_and_account()
        first = self.db.add_job(account, "first", channel_id=channel)
        chosen = self.db.add_job(account, "chosen", channel_id=channel)
        last = self.db.add_job(account, "last", channel_id=channel)
        self.assertEqual(self.db.claim_next_pending_job(1, allowed_job_ids={chosen})["id"], chosen)
        self.assertIsNone(self.db.claim_next_pending_job(1, allowed_job_ids={chosen}))
        self.assertEqual(self.db.get_job(first)["status"], "pending")
        self.assertEqual(self.db.get_job(last)["status"], "pending")
        self.assertIsNone(self.db.claim_next_pending_job(1, allowed_job_ids=set()))
        self.assertEqual(self.db.claim_next_pending_job(1)["id"], first)

    def test_deferring_new_job_on_account_does_not_defer_its_resume_job(self):
        channel, account = self._channel_and_account()
        new = self.db.add_job(account, "new", channel_id=channel)
        resume = self.db.add_job(account, "resume", channel_id=channel)
        self.assertEqual(self.db.claim_next_pending_job(1, deferred_job_ids={new})["id"], resume)
        self.assertIsNone(self.db.claim_next_pending_job(1, deferred_job_ids={new}))
        self.assertEqual(self.db.get_job(new)["status"], "pending")


if __name__ == "__main__":
    unittest.main()
