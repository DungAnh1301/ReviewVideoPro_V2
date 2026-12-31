"""Live Canh eligibility, with fake time, a local queue and no render worker."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core import post_status
from core.bkt_db import BKTDatabase
from core.watch_priority import WATCH_MAX_DELAY_SEC


class LiveWatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.now = self.enterContext(patch.object(post_status, 'now_utc'))
        self.now.return_value = datetime(2026, 12, 31, 1, tzinfo=timezone.utc)
        self.db = BKTDatabase(self.root / 'test.db')
        self.db.reset_watch_session()
        self.channel = self.db.upsert_channel('StewyZone', '@stewy')
        self.nick = self.db.upsert_account('active', channel_id=self.channel)
        self.db.set_channel_watch(self.channel, True)
        self.now.return_value += timedelta(minutes=30)

    def timestamp(self, age=0):
        return int(self.now.return_value.timestamp()) - age

    def receive(self, video='video000001', age=5, **options):
        return self.db.queue_watched_video(self.channel, video, 'https://youtu.be/' + video,
                                          published_ts=self.timestamp(age), **options)

    def job(self, video='video000001'):
        return self.receive(video)['jobs'][0]['job_id']

    def test_old_notification_does_not_promote_or_replace_a_manual_link(self):
        pasted = self.db.add_job(self.nick, 'https://youtu.be/video000001', channel_id=self.channel)
        self.assertEqual(self.receive(age=WATCH_MAX_DELAY_SEC + 1)['skip_reason'], 'old_notification')
        self.assertEqual(self.receive()['jobs'], [])
        self.assertEqual(self.db.get_job(pasted)['source_kind'], 'manual')
        self.assertIsNone(self.db.claim_next_pending_job(1, 'watch'))
        self.assertEqual(self.db.claim_next_pending_job(1)['id'], pasted)

    def test_plain_job_insertion_cannot_bypass_watch_admission(self):
        with self.assertRaises(ValueError):
            self.db.add_job(self.nick, 'https://youtu.be/video000001', channel_id=self.channel, source_kind='watch')
        self.assertEqual(self.db.list_jobs(), [])

    def test_account_posted_on_another_source_cannot_leave_a_watch_for_tomorrow(self):
        from app_v2 import ReviewVideoV2Window
        jid = self.job()
        manual = self.db.add_job(self.nick, 'manual', channel_id=self.channel)
        win = SimpleNamespace(db=self.db, _worker=None, statusBar=Mock(),
                              _refresh_queue_table=Mock(), _append_run_log=Mock())
        with patch.object(post_status, 'get_accounts_today_status', return_value={self.nick: {'posted_today': True}}):
            self.assertFalse(ReviewVideoV2Window._start_v2_queue(win, silent=True, job_source_filter='watch'))
        self.now.return_value += timedelta(days=1)
        self.assertEqual(self.db.get_job(jid)['status'], 'skipped')
        self.assertIsNone(self.db.claim_next_pending_job(1, 'watch'))
        self.assertEqual(self.db.claim_next_pending_job(1)['id'], manual)

    def test_unknown_future_history_and_pre_connection_events_cannot_launch(self):
        self.assertEqual(self.receive(age=-1)['skip_reason'], 'unknown_publish_time')
        self.assertEqual(self.receive('video000002', historical=True)['skip_reason'], 'history')
        self.assertEqual(self.receive('video000003', stream_since=self.timestamp(3))['skip_reason'], 'before_watch')
        self.assertEqual(self.db.list_jobs(), [])
        manual = self.db.add_job(self.nick, 'https://youtu.be/video000003', channel_id=self.channel,
                                 video_id='video000003', work_mode='action_story')
        self.assertEqual(self.db.claim_next_pending_job(1)['id'], manual)

    def test_age_checked_at_receipt_not_after_waiting_for_a_running_render(self):
        first = self.job()
        self.assertEqual(self.db.claim_next_pending_job(1)['id'], first)
        queued = self.receive('video000002', age=WATCH_MAX_DELAY_SEC)['jobs'][0]['job_id']
        self.now.return_value += timedelta(minutes=10)
        self.db.update_job_stage(first, 'completed')
        self.assertEqual(self.db.claim_next_pending_job(1, preview_only=True)['id'], queued)
        self.assertEqual(self.db.claim_next_pending_job(1)['id'], queued)

    def test_restart_same_day_skips_pending_and_crashed_watch_but_keeps_manual(self):
        interrupted = self.job()
        self.db.claim_next_pending_job(999)
        waiting = self.job('video000002')
        pasted = self.db.add_job(self.nick, 'https://youtu.be/paste000001', channel_id=self.channel)
        self.db = BKTDatabase(self.db.db_path)
        with patch('core.bkt_db._pid_alive', return_value=False):
            self.db.recover_orphaned_jobs()
        self.db.reset_watch_session()
        for jid in (interrupted, waiting):
            self.assertEqual(self.db.get_job(jid)['status'], 'skipped')
        self.assertEqual(self.db.get_job(pasted)['status'], 'pending')
        self.assertEqual(self.receive('video000003')['skip_reason'], 'before_watch')
        self.assertIsNone(self.db.claim_next_pending_job(1, 'watch'))
        self.now.return_value += timedelta(seconds=10)
        fresh = self.job('video000004')
        self.assertEqual(self.db.claim_next_pending_job(1, 'watch')['id'], fresh)

    def test_reenable_expires_pending_and_keeps_active_render_untouched(self):
        running = self.job()
        self.db.claim_next_pending_job(123)
        waiting = self.job('video000002')
        self.db.set_channel_watch(self.channel, False)
        self.now.return_value += timedelta(seconds=10)
        self.db.set_channel_watch(self.channel, True)
        self.assertEqual(self.db.get_job(running)['status'], 'rendering')
        self.assertEqual(self.db.get_job(waiting)['status'], 'skipped')
        self.assertEqual(self.receive('video000003')['skip_reason'], 'before_watch')
        self.assertEqual(self.receive('video000002', age=0)['jobs'], [])
        self.assertEqual(len(self.receive('video000004', age=0)['jobs']), 1)

    def test_stop_does_not_leave_an_unstarted_retry_even_in_the_current_session(self):
        jid = self.job()
        self.db.claim_next_pending_job(123)
        self.db.interrupt_watch_job(jid)
        self.assertEqual(self.db.get_job(jid)['status'], 'skipped')
        self.assertIsNone(self.db.claim_next_pending_job(123))
        self.assertEqual(self.receive()['jobs'], [])

    def test_pasting_link_can_replace_failed_unposted_watch_in_action_story(self):
        jid = self.job()
        self.db.claim_next_pending_job(123)
        self.db.update_job_stage(jid, 'failed')
        self.assertEqual(self.db.retry_failed_jobs(), 0)
        manual = self.db.add_job(self.nick, 'https://youtu.be/video000001', work_mode='action_story',
                                 channel_id=self.channel)
        self.assertEqual(self.db.get_job(jid)['status'], 'skipped')
        self.assertIsNone(self.db.claim_next_pending_job(123, 'watch'))
        self.assertEqual(self.db.claim_next_pending_job(123)['id'], manual)

    def test_group_toggle_expires_all_links_but_not_other_sources(self):
        other = self.db.upsert_channel('Other', '@other')
        self.db.upsert_account('other', channel_id=other)
        self.db.set_channel_watch(other, True)
        untouched = self.db.queue_watched_video(other, 'other000001', 'https://youtu.be/other000001',
                                               published_ts=self.timestamp())['jobs'][0]['job_id']
        extra = self.db.upsert_channel('Extra', '@extra')
        self.db.save_channel_group('Group', [self.channel, extra], base_channel_id=self.channel)
        self.db.set_collection_watch(self.channel, True)
        self.now.return_value += timedelta(seconds=10)
        old = self.job()
        self.db.set_collection_watch(extra, False)
        self.db.set_collection_watch(extra, True)
        self.assertEqual(self.db.get_job(old)['status'], 'skipped')
        self.assertEqual(self.receive('video000002')['skip_reason'], 'before_watch')
        self.assertEqual(self.db.queue_watched_video(extra, 'video000003', 'https://youtu.be/video000003',
                                                    published_ts=self.timestamp(1))['skip_reason'], 'before_watch')
        self.assertEqual(self.db.get_job(untouched)['status'], 'pending')

    def test_legacy_running_client_cannot_insert_or_promote_unverified_events(self):
        manual = self.db.add_job(self.nick, 'https://youtu.be/video000001', channel_id=self.channel)
        with self.db._connect() as con:
            for video, delay in [('video000001', None), ('video000002', 3600), ('video000003', 5)]:
                con.execute("INSERT INTO watched_video_inbox "
                            "(channel_id, video_id, source_url, published_ts, status, created_at, updated_at) "
                            "VALUES (?, ?, ?, unixepoch()-?, 'queued', 'now', 'now')",
                            (self.channel, video, 'https://youtu.be/' + video, delay))
            con.execute("UPDATE jobs SET source_kind='watch', video_id='video000001' WHERE id=?", (manual,))
            for video in ('video000002', 'video000003', 'noinbox0001'):
                con.execute("INSERT OR IGNORE INTO jobs "
                            "(channel_id,account_id,source_kind,video_id,source_url,created_at,updated_at) "
                            "VALUES (?,?,'watch',?,?,'now','now')", (self.channel, self.nick, video, video))
        self.assertEqual(self.db.get_job(manual)['source_kind'], 'manual')
        self.assertEqual([j['video_id'] for j in self.db.list_jobs() if j['source_kind']=='watch'], ['video000003'])
        self.assertEqual([r['status'] for r in self.db.list_watched_video_inbox(pending_only=False)],
                         ['skipped', 'skipped', 'queued'])

    def test_preview_and_claim_cannot_resurrect_a_stopped_watch_with_saved_output(self):
        jid = self.job()
        self.db.claim_next_pending_job(1)
        self.db.update_job_stage(jid, 'pending', output_dir=str(self.root))
        manual = self.db.add_job(self.nick, 'manual', channel_id=self.channel)
        self.assertIsNone(self.db.claim_next_pending_job(1, 'watch', preview_only=True))
        self.assertEqual(self.db.get_job(jid)['status'], 'pending')
        self.assertEqual(self.db.claim_next_pending_job(1)['id'], manual)
        self.assertEqual(self.db.get_job(jid)['status'], 'skipped')

    def test_manual_resume_of_partial_watch_is_preserved_without_auto_resume(self):
        jid = self.job()
        self.db.claim_next_pending_job(1)
        (self.root / 'manifest.json').write_text(json.dumps({
            'job_id': jid, 'account_id': self.nick, 'uploaded_parts': [1], 'total_parts': 2,
        }), encoding='utf-8')
        self.db.update_job_stage(jid, 'pending', output_dir=str(self.root))
        self.db.reset_watch_session()
        self.assertEqual(self.db.get_job(jid)['status'], 'failed')
        self.assertEqual(self.db.retry_failed_jobs(), 0)
        self.assertIsNone(self.db.claim_next_pending_job(1, 'watch'))
        self.db.update_job_stage(jid, 'pending')
        self.db.skip_posted_watch_jobs(resume_job_id=jid)
        job = self.db.claim_next_pending_job(1, allowed_job_ids={jid})
        self.assertEqual(job['id'], jid)
        self.assertTrue(job['_watch_upload_only'])

    def test_manual_upload_of_old_watch_with_missing_mp4_cannot_start_a_render(self):
        from core import v2_pipeline_worker as worker
        jid = self.job()
        self.db.update_job_stage(jid, 'pending', output_dir=str(self.root))
        task = worker.V2PipelineWorker(self.db, {}, self.root, allowed_job_ids={jid})
        pipeline = Mock()
        with (
            patch.object(task, '_sync_runtime_ai_config', return_value='codex'),
            patch('review_engine.pipeline.ReviewPipeline', return_value=pipeline),
            patch.object(worker, 'auto_upload_job_parts') as upload,
            patch.object(worker, 'StreamingTikTokUploader') as streamer,
            patch.object(worker, 'time')
        ):
            task.run()
        self.assertEqual(self.db.get_job(jid)['status'], 'failed')
        self.assertIn('dán link thủ công', self.db.get_job(jid)['error_msg'])
        pipeline.run.assert_not_called()
        upload.assert_not_called()
        streamer.assert_not_called()

    def test_gui_ignores_replayed_and_pre_pause_callbacks_before_scheduling(self):
        from app_v2 import ReviewVideoV2Window
        self.db.set_vps_channel_id(self.channel, 'UC-source')
        win = SimpleNamespace(db=self.db, _vps_paused=False, _watch_auto_resume=False,
                              _vps_schedule_debounce=Mock(), _append_run_log=Mock(),
                              _vps_client=SimpleNamespace(stream_generation=3, stream_since=self.timestamp(10)),
                              _refresh_queue_table=Mock(), _refresh_accounts_table=Mock(),
                              _worker=SimpleNamespace(isRunning=lambda: True))
        def event(video, **overrides):
            payload = dict(channel_id='UC-source', url='https://youtu.be/' + video,
                           published_ts=self.timestamp(2), _stream_generation=3)
            ReviewVideoV2Window._on_convitcon_video_ready(win, dict(payload, **overrides))
        event('video000001', _stream_generation=2)
        event('video000002', origin='history')
        event('video000003', published_ts=self.timestamp(12))
        event('video000004', published_ts=None, time_ago='Just now', delay_sec=0)
        self.assertFalse(win._watch_auto_resume)
        self.assertEqual(self.db.list_jobs(), [])
        event('video000006', replay=True)
        event('video000005', is_history='false')
        self.assertTrue(win._watch_auto_resume)
        self.assertEqual([j['video_id'] for j in self.db.list_jobs()], ['video000005'])
