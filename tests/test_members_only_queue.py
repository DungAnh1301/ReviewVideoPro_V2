"""Members-only sources leave the queue as skipped while the next job completes."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core.bkt_db import BKTDatabase
from core.downloader_processor import DownloaderProcessor, MembersOnlyVideoError
from core import v2_pipeline_worker as worker


class MembersOnlyQueueTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = BKTDatabase(self.folder / 'queue.db')
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.enterContext(patch('urllib.request.urlopen', side_effect=AssertionError('No HTTP')))

    def run_queue(self, error, work_mode='condense'):
        account = self.db.upsert_account(
            'Queue test', config=dict(work_mode=work_mode, export_mode='mp4_only'))
        first = self.db.add_job(account, 'https://youtu.be/members0001', work_mode=work_mode)
        following = self.db.add_job(account, 'https://youtu.be/public00001', work_mode=work_mode)
        rendered = self.folder / 'next_job'
        rendered.mkdir()
        part = rendered / 'Part 1.mp4'
        part.write_bytes(b'0' * 60_000)
        (rendered / 'manifest.json').write_text(
            json.dumps(dict(job_id=following, total_parts=1)), encoding='utf-8')
        self.db.update_job_stage(following, 'pending', output_dir=str(rendered), mp4_parts=[str(part)])

        pipeline = Mock()
        pipeline.run_condense_full.side_effect = error
        task = worker.V2PipelineWorker(self.db, {}, self.folder, auto_upload=False)
        logs, summaries = [], []
        task.log_line.connect(logs.append)
        task.finished_all.connect(summaries.append)
        with (
            patch.object(task, '_sync_runtime_ai_config', return_value='codex'),
            patch('review_engine.pipeline.ReviewPipeline', return_value=pipeline),
            patch.object(worker, 'preflight_ai_route_for_job'),
            patch.object(worker, '_probe_video_info', return_value=(1080, 1920, 100)),
            patch.object(worker.time, 'sleep'),
            patch.object(DownloaderProcessor, 'download_high_res_video', side_effect=error) as download,
        ):
            task.run()

        self.assertEqual(self.db.get_job(following)['status'], 'completed')
        self.assertEqual(self.db.get_job(following)['owner_pid'], 0)
        self.assertIsNone(self.db.claim_next_pending_job(123, enforce_group_daily=False))
        self.assertEqual(task.current_job_id, 0)
        if work_mode == 'fast_chop':
            download.assert_called_once()
            pipeline.run_condense_full.assert_not_called()
        else:
            pipeline.run_condense_full.assert_called_once()
            download.assert_not_called()
        return self.db.get_job(first), '\n'.join(logs), summaries

    def assert_members_only_skipped(self, work_mode):
        reason = 'Video chỉ dành cho hội viên. Cookie YouTube hiện tại chưa có quyền xem.'
        first, logs, summaries = self.run_queue(MembersOnlyVideoError(reason), work_mode)
        self.assertEqual(first['status'], 'skipped')
        self.assertEqual(first['owner_pid'], 0)
        self.assertEqual(first['error_msg'], reason)
        self.assertIn(f"[Job #{first['id']}] Bỏ qua", logs)
        self.assertIn('video chỉ dành cho hội viên', logs.lower())
        self.assertIn('cookie youtube hiện tại chưa có quyền xem', logs.lower())
        self.assertIn('Chuyển sang video tiếp theo', logs)
        self.assertNotIn(f"[Job #{first['id']}] Lỗi", logs)
        self.assertEqual(len(summaries), 1)
        self.assertIn('1 thành công', summaries[0])
        self.assertIn('1 bỏ qua', summaries[0])
        self.assertIn('0 lỗi', summaries[0])

    def test_condense_members_only_is_skipped_and_next_job_completes(self):
        self.assert_members_only_skipped('condense')

    def test_fast_chop_members_only_is_skipped_and_next_job_completes(self):
        self.assert_members_only_skipped('fast_chop')

    def test_ordinary_download_failure_remains_failed_and_next_job_completes(self):
        reason = 'HTTP Error 503: Service Unavailable'
        first, logs, summaries = self.run_queue(RuntimeError(reason))
        self.assertEqual(first['status'], 'failed')
        self.assertEqual(first['owner_pid'], 0)
        self.assertEqual(first['error_msg'], reason)
        self.assertIn(f"[Job #{first['id']}] Lỗi", logs)
        self.assertEqual(len(summaries), 1)
        self.assertIn('1 thành công', summaries[0])
        self.assertIn('1 lỗi', summaries[0])
        self.assertNotIn('bỏ qua', summaries[0])


if __name__ == '__main__':
    unittest.main()
