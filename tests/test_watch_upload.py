"""Exercise both upload paths offline, with real manifests and a temporary V2 queue."""

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import post_status, v2_auto_uploader as uploader  # noqa: E402
from core.bkt_db import BKTDatabase  # noqa: E402


class WatchUploadTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.now = datetime(2026, 12, 24, 23, 59, 59, tzinfo=timezone.utc)
        self.enterContext(patch.object(post_status, "now_utc", return_value=self.now))
        self.db = BKTDatabase(root / "queue.db")
        self.channel = self.db.upsert_channel("Source", "@source")
        self.db.set_channel_watch(self.channel, True)
        self.account = self.db.upsert_account("@nick", channel_id=self.channel)
        self.job_id = self.db.add_job(self.account, "https://youtu.be/video000001", channel_id=self.channel)
        self.db.update_job_stage(self.job_id, "uploading", output_dir=str(root))
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({"job_id": self.job_id}), encoding="utf-8")
        self.parts = [str(root / "one.mp4"), str(root / "two.mp4")]
        for path in self.parts:
            Path(path).touch()
        self.driver = Mock(current_url="offline")
        self.post = self.enterContext(patch.object(uploader, "_autott_upload_and_post_part"))

    def upload(self):
        with (
            patch.object(uploader, "_attach_selenium", return_value=self.driver),
            patch.object(uploader, "_ensure_tiktok_upload_tab", return_value=(True, "ok")),
            patch.object(uploader, "_navigate_next_part_to_upload"),
            patch.object(uploader.time, "sleep"),
        ):
            return uploader.upload_parts_via_tiktok_studio(
                "", "", self.parts, "caption", manifest_path=self.manifest, db=self.db, job_id=self.job_id
            )

    def queue_next(self, video_id):
        return self.db.queue_watched_video(self.channel, video_id, f"https://youtu.be/{video_id}")

    def test_second_part_failure_does_not_undo_first_post(self):
        self.post.side_effect = [(True, "ok"), (False, "second part failed")]
        self.assertEqual(self.upload(), (False, "second part failed"))
        info = post_status.read_manifest_upload_info(self.manifest.parent)
        self.assertEqual(info["uploaded_parts"], [1])
        self.assertEqual(info["last_post_at"], self.now)
        self.assertEqual(self.db.get_channel(self.channel)["last_post_utc_day"], "2026-12-24")
        self.assertEqual(self.queue_next("video000002")["skip_reason"], "posted_today")

    def test_resuming_finished_parts_from_yesterday_does_not_count_as_posting_today(self):
        self.manifest.write_text(json.dumps({
            "job_id": self.job_id, "uploaded_parts": [1, 2], "uploaded_at": "2026-12-23T23:59:59Z"
        }), encoding="utf-8")
        self.assertTrue(self.upload()[0])
        self.post.assert_not_called()
        self.assertEqual(len(self.queue_next("video000002")["jobs"]), 1)

    def test_streaming_locks_only_on_success_and_skips_waiting_video_immediately(self):
        stream = uploader.StreamingTikTokUploader(self.db, {"id": self.account}, "caption", "", job_id=self.job_id)
        self.driver.execute_script.side_effect = [100, False, 100, False]
        self.post.side_effect = [(False, "failed"), (True, "ok")]
        self.assertFalse(stream._upload_single_part(self.driver, self.parts[0], 1, 2, True)[0])
        waiting = self.queue_next("video000002")["jobs"][0]["job_id"]
        self.assertTrue(stream._upload_single_part(self.driver, self.parts[0], 1, 2, True)[0])
        self.assertEqual(self.db.get_job(waiting)["status"], "skipped")
        self.assertEqual(post_status.read_manifest_upload_info(self.manifest.parent)["last_post_at"], self.now)
        self.assertEqual(self.queue_next("video000003")["skip_reason"], "posted_today")
