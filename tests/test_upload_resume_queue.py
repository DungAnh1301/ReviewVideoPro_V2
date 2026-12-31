"""Retry a partial post without the new-video warning or unrelated queue jobs.

All data and MP4 placeholders live in temporary directories. Workers, network,
browser sessions and posting are mocked.
"""

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core import post_status
from core.bkt_db import BKTDatabase


class ResumeQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import app_v2

        cls.gui = app_v2

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No HTTP")))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("No HTTP")))
        self.enterContext(patch.object(post_status, "now_utc", return_value=datetime(
            2026, 12, 29, 11, 26, 41, tzinfo=timezone.utc)))
        post_status.clear_manifest_cache()
        self.addCleanup(post_status.clear_manifest_cache)
        self.db = BKTDatabase(self.root / "queue.db")
        self.channel = self.db.upsert_channel("Demo", "@demo", config={"export_mode": "mp4_auto_up"})
        self.account = self.db.upsert_account("Demo account", channel_id=self.channel)
        self.partial = self.db.add_job(self.account, "https://youtu.be/video000001", channel_id=self.channel)
        self.folder = self.root / "parts"
        self.folder.mkdir()
        self.parts = [str(self.folder / "Part 1.mp4"), str(self.folder / "Part 2.mp4")]
        for part in self.parts:
            Path(part).write_bytes(b"0" * 60_000)
        self.manifest = dict(job_id=self.partial, account_id=self.account, total_parts=2,
                             parts=self.parts, uploaded_parts=[1], uploaded_at="2026-12-29T11:26:41Z")
        self.write_manifest()
        self.db.update_job_stage(self.partial, "pending", output_dir=str(self.folder), mp4_parts=self.parts)
        self.worker = self.enterContext(patch.object(self.gui, "V2PipelineWorker"))
        self.information = self.enterContext(patch.object(self.gui.QMessageBox, "information"))
        self.win = SimpleNamespace(
            db=self.db, _worker=None, v2_settings={"output_dir": str(self.root / "output")},
            _refresh_queue_table=Mock(), _refresh_accounts_table=Mock(), _refresh_sidebar_status=Mock(),
            _append_run_log=Mock(), _confirm_nicks_posted_today=Mock(return_value=False),
            _on_v2_queue_finished=Mock(), statusBar=Mock(),
            btn_run_auto_up=Mock(), btn_run_only=Mock(), btn_stop_queue=Mock(),
        )
        self.win._start_v2_queue = lambda **kw: self.gui.ReviewVideoV2Window._start_v2_queue(self.win, **kw)

    def write_manifest(self):
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def new_job(self):
        return self.db.add_job(self.account, "https://youtu.be/video000002", channel_id=self.channel)

    def test_retry_one_of_two_parts_starts_without_today_confirmation(self):
        self.assertTrue(self.win._start_v2_queue())
        self.win._confirm_nicks_posted_today.assert_not_called()
        self.worker.return_value.start.assert_called_once()
        self.assertIn("Part đã đăng", str(self.win._append_run_log.call_args_list))

    def test_fresh_job_on_same_account_still_needs_confirmation(self):
        self.db.update_job_stage(self.partial, "completed")
        self.new_job()
        self.assertFalse(self.win._start_v2_queue())
        self.win._confirm_nicks_posted_today.assert_called_once()
        self.worker.assert_not_called()

    def test_mixed_queue_checks_new_job_even_with_a_resume_on_same_account(self):
        self.new_job()
        self.assertFalse(self.win._start_v2_queue())
        items = self.win._confirm_nicks_posted_today.call_args.args[0]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][1]["parts_today"], 1)
        self.worker.assert_not_called()

    def test_silent_mixed_queue_runs_resume_and_defers_only_new_job(self):
        new = self.new_job()
        self.assertTrue(self.win._start_v2_queue(silent=True))
        self.win._confirm_nicks_posted_today.assert_not_called()
        kwargs = self.worker.call_args.kwargs
        self.assertEqual(kwargs["deferred_job_ids"], {new})
        self.assertFalse(kwargs["deferred_accounts"])
        self.assertEqual(kwargs["allowed_job_ids"], {self.partial})
        self.assertEqual(self.db.claim_next_pending_job(1, deferred_job_ids=kwargs["deferred_job_ids"])["id"],
                         self.partial)
        self.assertIsNone(self.db.claim_next_pending_job(1, deferred_job_ids=kwargs["deferred_job_ids"]))

    def test_single_job_resume_leaves_other_pending_jobs_outside_worker(self):
        new = self.new_job()
        self.db.update_job_stage(self.partial, "failed", error_msg="Part 2 upload timeout")
        self.gui.ReviewVideoV2Window._resume_upload_single_job(self.win, self.partial)
        self.win._confirm_nicks_posted_today.assert_not_called()
        self.assertEqual(self.worker.call_args.kwargs["allowed_job_ids"], {self.partial})
        self.assertEqual(self.db.get_job(new)["status"], "pending")
        self.assertEqual(self.db.get_job(self.partial)["status"], "pending")

    def test_resume_while_worker_active_does_not_reset_job(self):
        self.db.update_job_stage(self.partial, "uploading", owner_pid=999)
        self.win._worker = Mock()
        self.win._worker.isRunning.return_value = True
        self.gui.ReviewVideoV2Window._resume_upload_single_job(self.win, self.partial)
        job = self.db.get_job(self.partial)
        self.assertEqual((job["status"], job["owner_pid"]), ("uploading", 999))
        self.worker.assert_not_called()

    def test_rejected_resume_restores_original_failure_message(self):
        self.db.update_job_stage(self.partial, "failed", error_msg="Part 2 upload timeout")
        self.win._start_v2_queue = Mock(return_value=False)
        self.gui.ReviewVideoV2Window._resume_upload_single_job(self.win, self.partial)
        job = self.db.get_job(self.partial)
        self.assertEqual((job["status"], job["error_msg"]), ("failed", "Part 2 upload timeout"))

    def test_missing_or_changed_files_do_not_skip_confirmation(self):
        Path(self.parts[1]).unlink()
        self.assertFalse(self.win._start_v2_queue())
        self.win._confirm_nicks_posted_today.assert_called_once()
        self.worker.assert_not_called()

    def test_bad_manifest_or_wrong_job_or_account_cannot_be_treated_as_resume(self):
        for change in ({"job_id": 999}, {"account_id": 999}, {"uploaded_parts": []},
                       {"uploaded_parts": [0]}, {"uploaded_parts": [3]},
                       {"uploaded_parts": [True]}, {"uploaded_parts": "1"},
                       {"uploaded_parts": [1, 2]}, {"parts": list(reversed(self.parts))}):
            with self.subTest(change=change):
                original = self.manifest.copy()
                self.manifest.update(change)
                self.write_manifest()
                self.assertFalse(post_status.is_job_upload_continuation(self.db.get_job(self.partial)))
                self.manifest = original
        (self.folder / "manifest.json").write_text("{", encoding="utf-8")
        self.assertFalse(post_status.is_job_upload_continuation(self.db.get_job(self.partial)))

    def test_worker_reuses_rendered_parts_and_applies_single_job_filter(self):
        from core import v2_pipeline_worker as worker

        self.db.update_job_stage(self.partial, 'pending', title='Full original title')
        self.manifest['caption'] = 'Full original title #cars #restoration'
        self.write_manifest()
        unrelated = self.new_job()
        pipeline = Mock()
        task = worker.V2PipelineWorker(self.db, {}, self.root, allowed_job_ids={self.partial})
        with (
            patch.object(task, "_sync_runtime_ai_config", return_value="codex"),
            patch("review_engine.pipeline.ReviewPipeline", return_value=pipeline),
            patch.object(worker, "_probe_video_info", return_value=(1080, 1920, 100)),
            patch.object(worker, "auto_upload_job_parts", return_value=(True, "done")) as upload,
        ):
            task.run()
        upload.assert_called_once()
        self.assertEqual(upload.call_args.kwargs["parts"], self.parts)
        self.assertEqual(upload.call_args.kwargs["manifest_path"], self.folder / "manifest.json")
        self.assertEqual(upload.call_args.kwargs["caption_text"], 'Full original title #cars #restoration')
        self.assertEqual(self.db.get_job(self.partial)["status"], "completed")
        self.assertEqual(self.db.get_job(unrelated)["status"], "pending")
        pipeline.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
