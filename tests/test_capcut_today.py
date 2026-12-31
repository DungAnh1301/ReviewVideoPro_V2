"""Daily account status for CapCut drafts, using only temporary files and SQLite."""

import json
import logging
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from core import post_status as ps
from core.bkt_db import BKTDatabase


class CapCutTodayTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 30, 23, 59, 59, tzinfo=timezone.utc)
        self.clock = self.enterContext(patch.object(ps, 'now_utc', return_value=self.now))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = BKTDatabase(self.root / 'test.db')
        self.channel = self.db.upsert_channel('Example', '@example', config={
            'work_mode': 'condense', 'export_mode': 'capcut_draft', 'auto_channel_extra_count': 0,
        })
        self.aid = self.db.upsert_account('@example', channel_id=self.channel)
        self.jid = self.db.add_job(self.aid, 'example', channel_id=self.channel, work_mode='condense')
        self.draft = self.root / 'Custom CapCut folder' / 'Draft'
        self.draft.mkdir(parents=True)
        (self.draft / 'draft_content.json').write_text(json.dumps(dict(tracks=[])), encoding='utf-8')
        self.meta = self.draft / 'draft_meta_info.json'
        self.meta.write_text(json.dumps(dict(tm_draft_create=int(self.now.timestamp() * 1_000_000))), encoding='utf-8')

    def status(self):
        return ps.get_account_today_status(self.db, self.aid)

    def complete(self):
        job = self.db.claim_next_pending_job(os.getpid())
        self.assertEqual(job['id'], self.jid)
        self.assertTrue(self.db.mark_capcut_completed(self.jid, self.aid, str(self.draft)))

    def test_completed_draft_counts_once_without_inventing_tiktok_upload(self):
        self.complete()
        other = self.db.upsert_account('@other')
        statuses = ps.get_accounts_today_status(self.db, [self.aid, other])
        self.assertFalse(statuses[other]['posted_today'])
        st = statuses[self.aid]
        self.assertTrue(st['posted_today'])
        self.assertEqual(st['parts_today'], 0)
        self.assertIsNone(st['last_post_at'])
        self.assertEqual(st['last_capcut_at'], self.now)
        self.assertEqual(st['capcut_job_ids_today'], [self.jid])
        self.assertIn('CapCut', ps.format_today_status_short(st))
        self.assertIn('CapCut', ps.format_today_status_tooltip(st))
        self.assertFalse(ps.get_accounts_today_status(self.db, [self.aid], include_capcut=False)[self.aid]['posted_today'])
        self.assertFalse((self.draft / 'manifest.json').exists())

    def test_saved_timestamp_survives_draft_move_and_expires_at_utc_midnight(self):
        self.complete()
        self.draft.rename(self.root / 'Moved')
        self.db = BKTDatabase(self.db.db_path)
        self.assertEqual(self.status()['last_capcut_at'], self.now)
        self.clock.return_value = self.now + timedelta(seconds=1)
        self.assertFalse(self.db.mark_capcut_completed(self.jid, self.aid, str(self.root / 'Moved')))
        self.assertFalse(self.status()['posted_today'])

    def test_configuration_or_unfinished_job_does_not_count_even_if_draft_exists(self):
        self.assertFalse(self.status()['posted_today'])
        for state in ('pending', 'rendering', 'rendered', 'failed', 'skipped'):
            with self.subTest(state=state):
                self.db.update_job_stage(self.jid, state, output_dir=str(self.draft))
                self.assertFalse(self.status()['posted_today'])

    def test_wrong_account_or_incomplete_draft_cannot_complete_job(self):
        self.db.claim_next_pending_job(os.getpid())
        self.assertFalse(self.db.mark_capcut_completed(self.jid, self.aid + 1, str(self.draft)))
        self.meta.write_bytes(b'')
        with self.assertRaises(ValueError):
            self.db.mark_capcut_completed(self.jid, self.aid, str(self.draft))
        self.assertEqual(self.db.get_job(self.jid)['status'], 'rendering')
        self.assertFalse(self.status()['posted_today'])

    def test_legacy_draft_uses_creation_time_despite_later_edits_and_config_changes(self):
        self.db.update_job_stage(self.jid, 'completed', output_dir=str(self.draft))
        self.db.upsert_channel('Example', '@example', channel_id=self.channel, config={'export_mode': 'mp4_auto_up'})
        self.assertEqual(self.status()['last_capcut_at'], self.now)
        self.clock.return_value = self.now + timedelta(days=1)
        job = dict(self.db.get_job(self.jid), updated_at=self.clock.return_value.isoformat())
        self.assertFalse(ps.get_accounts_today_status(self.db, jobs=[job])[self.aid]['posted_today'])

    def test_legacy_draft_without_creation_time_uses_local_job_time(self):
        self.meta.write_text(json.dumps(dict(draft_name='Example')), encoding='utf-8')
        local_time = self.now.astimezone().replace(tzinfo=None).isoformat(' ')
        job = dict(self.db.get_job(self.jid), status='completed', updated_at=local_time, output_dir=str(self.draft))
        st = ps.get_accounts_today_status(self.db, jobs=[job])[self.aid]
        self.assertEqual(st['last_capcut_at'], self.now)
        self.meta.unlink()
        self.assertFalse(ps.get_accounts_today_status(self.db, jobs=[job])[self.aid]['posted_today'])

    def test_real_upload_and_capcut_same_account_keep_separate_timestamps_and_counts(self):
        self.complete()
        actual = self.now - timedelta(hours=2)
        upload = self.db.add_job(self.aid, 'other clip', channel_id=self.channel)
        folder = self.root / 'mp4'
        folder.mkdir()
        (folder / 'manifest.json').write_text(json.dumps({
            'job_id': upload, 'account_id': self.aid, 'uploaded_parts': [1], 'uploaded_at': actual.isoformat(),
        }), encoding='utf-8')
        self.db.update_job_stage(upload, 'completed', output_dir=str(folder))
        st = self.status()
        self.assertEqual(st['parts_today'], 1)
        self.assertEqual(st['last_post_at'], actual)
        self.assertEqual(st['last_capcut_at'], self.now)
        self.assertTrue(ps.get_accounts_today_status(self.db, include_capcut=False)[self.aid]['posted_today'])

    def run_worker(self, result):
        from core import v2_pipeline_worker as worker
        task = worker.V2PipelineWorker(self.db, {}, self.root, auto_upload=True)
        self.addCleanup(logging.getLogger().setLevel, logging.getLogger().level)
        with (patch.object(task, '_sync_runtime_ai_config', return_value='mock'),
              patch.object(worker, 'preflight_ai_route_for_job'),
              patch.object(worker, 'cancel_manager'),
              patch.object(worker, 'auto_upload_job_parts') as upload,
              patch.object(worker, 'StreamingTikTokUploader') as stream,
              patch('review_engine.pipeline.ReviewPipeline') as pipeline):
            pipeline.return_value.run_condense_full.return_value = result
            task.run()
            pipeline.return_value.run_condense_full.assert_called_once()
            upload.assert_not_called()
            stream.assert_not_called()
        return self.db.get_job(self.jid)

    def test_worker_marks_verified_export_without_upload(self):
        job = self.run_worker({'capcut_draft_path': str(self.draft), 'tiktok_title': 'Example',
                               'tiktok_hashtags': ['#example']})
        self.assertEqual(job['status'], 'completed', job['error_msg'])
        self.assertEqual(datetime.fromisoformat(job['capcut_exported_at']), self.now)
        self.assertEqual((job['title'], job['hashtags']), ('Example', '#example'))
        self.assertTrue(self.status()['posted_today'])

    def test_worker_does_not_count_a_pipeline_output_folder_as_a_draft(self):
        job = self.run_worker({'output_dir': str(self.root)})
        self.assertEqual(job['status'], 'failed')
        self.assertFalse(job['capcut_exported_at'])
        self.assertFalse(self.status()['posted_today'])
