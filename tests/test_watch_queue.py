import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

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
        return self.db.queue_watched_video(channel, video, f"https://youtu.be/{video}")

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
        self.assertEqual(self.db.add_watched_job(account, "url", "skip0000002"), (None, False))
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
    def test_manifest_from_manual_job_blocks_waiting_video_after_nick_change(self, now):
        now.return_value = datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc)
        channel, account = self._channel_and_account()
        job = self.db.add_job(account, "manual", channel_id=channel)
        self.db.assign_channel_to_account(account, None)
        self.assertTrue(self._receive(channel, "wait0000001")["waiting_for_account"])
        # Partial upload at 06:20 in Vietnam belongs to the preceding UTC day.
        self._write_manifest(job, [1], "2026-12-25T06:20:00+07:00", "failed")
        self.db.upsert_account("@replacement", channel_id=channel)
        self.assertEqual(self.db.release_watched_videos(channel), [])
        self.assertEqual(self.db.list_watched_video_inbox(), [])
        self.assertEqual(self._receive(channel, "skip0000001")["jobs"], [])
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

        current_id = self.db.add_job(account_id, source_url, channel_id=channel_id)
        claimed = self.db.claim_next_pending_job(1001)
        self.assertEqual(claimed["id"], current_id)

        queued = self.db.queue_watched_video(channel_id, "abc123def45", source_url, "Video moi")
        manual_id = self.db.add_job(account_id, source_url + "&list=manual", channel_id=channel_id)
        watch_id = queued["jobs"][0]["job_id"]

        visible_ids = [job["id"] for job in self.db.list_jobs(limit=10, queue_order=True)]
        self.assertEqual(visible_ids[:3], [current_id, watch_id, manual_id])
        self.assertEqual(self.db.claim_next_pending_job(1001)["id"], watch_id)

    def test_video_waits_for_active_account_and_is_released_once(self):
        channel_id = self.db.upsert_channel("Nguon B", "https://youtube.com/@nguonb")
        self.db.set_channel_watch(channel_id, True)
        source_url = "https://www.youtube.com/watch?v=xyz123def45"

        first = self.db.queue_watched_video(channel_id, "xyz123def45", source_url, "Video cho")
        duplicate = self.db.queue_watched_video(channel_id, "xyz123def45", source_url, "Video cho")
        self.assertTrue(first["waiting_for_account"])
        self.assertFalse(duplicate["created"])
        inbox = self.db.list_watched_video_inbox(channel_id)
        self.assertEqual(len(inbox), 1)
        self.assertEqual(inbox[0]["status"], "pending")

        self.db.upsert_account("@nick-b", channel_id=channel_id, status="active")
        released = self.db.release_watched_videos(channel_id)

        self.assertEqual(len(released), 1)
        self.assertEqual(released[0]["video_id"], "xyz123def45")
        self.assertEqual(self.db.release_watched_videos(channel_id), [])


if __name__ == "__main__":
    unittest.main()
