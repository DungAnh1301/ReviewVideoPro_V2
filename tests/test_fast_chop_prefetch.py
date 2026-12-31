"""Run the real queue and its background transfer with offline media and a fake uploader."""

import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from core import cancel_manager, post_status, v2_pipeline_worker as worker
from core.bkt_db import BKTDatabase
from core.downloader_processor import DownloaderProcessor, MembersOnlyVideoError


class FastChopPrefetchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = BKTDatabase(self.root / 'queue.db')
        cfg = dict(work_mode='fast_chop', export_mode='mp4_auto_up', split_parts=1)
        self.channel = self.db.upsert_channel('Next', '@next', config=cfg)
        self.db.set_channel_watch(self.channel, True)
        self.account = self.db.upsert_account('Nick', channel_id=self.channel)
        self.first = self.db.add_job(self.db.upsert_account('First', config=cfg), 'https://youtu.be/first000001')
        self.url = 'https://youtu.be/next0000001'
        self.second = self.db.add_job(self.account, self.url, channel_id=self.channel)
        self.task = worker.V2PipelineWorker(self.db, {}, self.root, auto_upload=True)
        self.addCleanup(self.task._download_pool.shutdown, wait=True)
        self.logs = []
        self.task.log_line.connect(self.logs.append)
        self.transfers = []
        self.rendered = []
        self.ahead_started = Event()
        self.cancelled = Event()
        self.on_upload = None
        self.transfer_error = None
        self.pipeline = Mock()
        self.pipeline.llm.ask_json.return_value = dict(language='fr', hashtags=['#Paris'])
        self.enterContext(patch('review_engine.pipeline.ReviewPipeline', return_value=self.pipeline))
        self.enterContext(patch.object(self.task, '_sync_runtime_ai_config', return_value='codex'))
        self.enterContext(patch.object(DownloaderProcessor, 'download_high_res_video', side_effect=self.download))
        self.enterContext(patch.object(worker, 'prepare_frame_assets'))
        self.enterContext(patch.object(worker, 'render_v2_final_parts', side_effect=self.render))
        self.enterContext(patch.object(worker, 'StreamingTikTokUploader', side_effect=self.stream))
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        cancel_manager.reset_cancel()

    def download(self, url, path, **options):
        ahead = Path(path).parent.name.startswith('prefetch_')
        self.transfers.append((url, ahead))
        if ahead:
            self.ahead_started.set()
            if self.transfer_error:
                raise self.transfer_error
        metadata = dict(title=url.split('/')[-1], duration=180, _audio_language='fr')
        options['on_metadata_ready'](metadata)
        if ahead and self.on_upload:
            try:
                for _ in range(300):
                    options['check_cancelled']()
                    self.cancelled.wait(0.01)
            except InterruptedError:
                self.cancelled.set()
                raise
            raise AssertionError('Obsolete prefetch was not cancelled')
        Path(path).write_text(url)
        Path(path).with_suffix('.source.json').write_text(url)
        return metadata

    def render(self, **kw):
        self.rendered.append(kw['job_id'])
        source = kw['source_mp4']
        url = self.db.get_job(kw['job_id'])['source_url']
        self.assertEqual(source.read_text(), url)
        self.assertEqual(source.with_suffix('.source.json').read_text(), url)
        self.assertEqual(kw['title_text'], url.split('/')[-1])
        self.assertEqual(kw['hashtags_text'], '#Paris')
        out = kw['output_dir']
        out.mkdir(parents=True)
        part = out / 'test.mp4'
        part.touch()
        kw['on_part_ready'](1, 1, str(part))
        return dict(parts=[str(part)], output_dir=str(out))

    def stream(self, **kwargs):
        stream = Mock()
        def upload(index, total, path):
            kwargs['on_last_part']()
            if kwargs['job_id'] == self.first and self.task._prefetch:
                self.assertTrue(self.ahead_started.wait(3))
                self.assertEqual(self.db.get_job(self.second)['status'], 'pending')
                self.assertEqual(self.pipeline.llm.ask_json.call_count, 1)
                if self.on_upload:
                    self.on_upload()
        stream.push_part.side_effect = upload
        stream.finish_and_wait.return_value = True, 'ok'
        return stream

    def run_queue(self):
        self.task.run()
        self.assertEqual(self.db.get_job(self.first)['status'], 'completed', self.logs)
        self.assertIn('0 lỗi', self.logs[-1], self.logs)

    def test_prefetch_does_not_claim_or_charge_ai_and_uses_file_once(self):
        self.run_queue()
        self.assertEqual(self.rendered, [self.first, self.second])
        self.assertEqual(self.transfers[1:], [(self.url, True)])
        self.assertEqual(self.pipeline.llm.ask_json.call_count, 2)
        self.assertFalse(list((self.root / '_fast_chop_tmp').glob('prefetch_*')))

    def test_new_watch_job_supersedes_in_flight_manual_download(self):
        def arrival():
            incoming = self.db.queue_watched_video(
                self.channel, 'watch000001', 'https://youtu.be/watch000001', published_ts=post_status.now_utc().timestamp(),
            )
            self.watched = incoming['jobs'][0]['job_id']
        self.on_upload = arrival
        self.run_queue()
        self.assertTrue(self.cancelled.wait(2))
        self.assertEqual(self.rendered, [self.first, self.watched])
        self.assertEqual(self.db.get_job(self.second)['status'], 'skipped')
        self.assertFalse((self.root / '_fast_chop_tmp' / f'job_{self.second}').exists())

    def test_transient_prefetch_error_falls_back_only_when_claimed(self):
        self.transfer_error = RuntimeError('offline')
        self.run_queue()
        self.assertEqual(self.rendered, [self.first, self.second])
        self.assertEqual(self.transfers[1:], [(self.url, True), (self.url, False)])

    def test_members_only_during_prefetch_is_skipped_at_its_own_turn(self):
        self.transfer_error = MembersOnlyVideoError('members only')
        self.run_queue()
        self.assertEqual(self.db.get_job(self.second)['status'], 'skipped')
        self.assertEqual(self.transfers[1:], [(self.url, True)])

    def test_filters_apply_to_preview_and_real_claim(self):
        for options in (dict(allowed_job_ids={self.first}), dict(job_source_filter='watch'),
                        dict(deferred_accounts={self.account}), dict(deferred_job_ids={self.second})):
            with self.subTest(options=options):
                task = worker.V2PipelineWorker(self.db, {}, self.root, **options)
                self.db.update_job_stage(self.first, 'uploading')
                task._prefetch_next_source()
                self.assertIsNone(task._prefetch)
                self.assertIsNone(task._next_job())
                self.assertEqual(self.db.get_job(self.second)['status'], 'pending')
        self.assertFalse(self.transfers)
