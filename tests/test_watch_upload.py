"""Exercise both upload paths offline, with real manifests and a temporary V2 queue."""

import json
import sys
import tempfile
import threading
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

    def upload(self, **options):
        with (
            patch.object(uploader, "_attach_selenium", return_value=self.driver),
            patch.object(uploader, "_ensure_tiktok_upload_tab", return_value=(True, "ok")),
            patch.object(uploader, "_navigate_next_part_to_upload"),
            patch.object(uploader.time, "sleep") as sleep,
        ):
            result = uploader.upload_parts_via_tiktok_studio(
                "", "", self.parts, "caption", manifest_path=self.manifest, db=self.db, job_id=self.job_id,
                **options,
            )
            sleep.assert_not_called()
            return result

    def test_batch_ignores_old_delay_and_persists_success_before_the_next_part(self):
        def post(driver, path, caption, index, total, **options):
            saved = json.loads(self.manifest.read_text(encoding='utf-8'))
            self.assertEqual(saved.get('uploaded_parts', []), list(range(1, index)))
            return True, 'ok'

        self.post.side_effect = post
        self.assertTrue(self.upload(part_delay_sec=8)[0])
        self.assertEqual([c.args[3] for c in self.post.call_args_list], [1, 2])

    def offline_stream(self):
        for name, result in (
            ('connect_sticky_vpn', (True, '')), ('resolve_gpm_profile_id', 'offline'),
            ('start_gpm_profile', ('offline', '')), ('close_gpm_profile', None),
            ('_attach_selenium', self.driver), ('_ensure_tiktok_upload_tab', (True, 'ok')),
        ):
            self.enterContext(patch.object(uploader, name, return_value=result))
        self.navigate = self.enterContext(patch.object(
            uploader, '_navigate_next_part_to_upload', wraps=uploader._navigate_next_part_to_upload))
        self.sleep = self.enterContext(patch.object(uploader.time, 'sleep', side_effect=AssertionError('Unexpected wait')))
        self.studio = 'https://www.tiktok.com/tiktokstudio/'
        self.driver.current_url = self.studio + 'upload'
        self.driver.window_handles = ['startup', 'studio']

        def execute(script, *args):
            if 'btn.click()' in script:
                self.driver.current_url = self.studio + 'upload'
                return True
            if 'input[type=' in script:
                return self.driver.current_url == self.studio + 'upload'
            if 'trim().length' in script:
                return 100
            if 'captcha_container' in script:
                return False
            raise AssertionError(script)

        def post(driver, path, caption, index, total, **options):
            self.assertEqual(driver.current_url, self.studio + 'upload')
            driver.current_url = self.studio + 'content'
            return True, 'ok'

        self.driver.execute_script.side_effect = execute
        self.post.side_effect = post
        self.logs = []
        return uploader.StreamingTikTokUploader(
            self.db, {'id': self.account}, 'caption', '', job_id=self.job_id,
            part_delay_sec=5, log_cb=self.logs.append,
        )

    def test_streaming_ready_parts_continue_without_cooldown(self):
        stream = self.offline_stream()
        notifications = []
        stream.on_last_part = lambda: notifications.append(self.post.call_count)
        stream.push_part(1, 2, self.parts[0])
        stream.push_part(2, 2, self.parts[1])
        stream.start_prewarm()
        ok, message = stream.finish_and_wait()
        self.assertTrue(ok, message)
        self.sleep.assert_not_called()
        self.assertFalse(any('[Giãn cách]' in line for line in self.logs))
        self.navigate.assert_called_once()
        self.driver.get.assert_not_called()
        self.assertEqual([c.args[3] for c in self.post.call_args_list], [1, 2])
        self.assertEqual(notifications, [1])
        self.assertEqual(json.loads(self.manifest.read_text(encoding='utf-8'))['uploaded_parts'], [1, 2])

    def test_resume_only_prefetches_at_the_last_remaining_part(self):
        self.manifest.write_text(json.dumps(dict(job_id=self.job_id, uploaded_parts=[2])), encoding='utf-8')
        self.post.return_value = True, 'ok'
        notifications = []
        self.assertTrue(self.upload(on_last_part=lambda: notifications.append(self.post.call_count))[0])
        self.assertEqual(notifications, [0])
        self.assertEqual(self.post.call_count, 1)
        self.assertTrue(self.upload(on_last_part=lambda: notifications.append(self.post.call_count))[0])
        self.assertEqual(notifications, [0])

    def test_ready_upload_page_does_not_require_a_navigation_sleep(self):
        self.driver.window_handles = ['studio']
        self.driver.current_url = 'https://www.tiktok.com/tiktokstudio/content'

        def navigate(script, *args):
            if 'btn.click()' in script:
                self.driver.current_url = 'https://www.tiktok.com/tiktokstudio/upload'
            return True

        self.driver.execute_script.side_effect = navigate
        with patch.object(uploader.time, 'sleep') as sleep:
            uploader._navigate_next_part_to_upload(self.driver, 2)
        sleep.assert_not_called()
        self.driver.get.assert_not_called()
        self.assertIn('/upload', self.driver.current_url)

    def test_success_dialog_still_on_previous_upload_page_gets_a_fresh_form(self):
        self.driver.window_handles = ['studio']
        self.driver.current_url = 'https://www.tiktok.com/tiktokstudio/upload?lang=en'
        self.driver.execute_script.return_value = True
        with patch.object(uploader.time, 'sleep') as sleep:
            uploader._navigate_next_part_to_upload(self.driver, 2)
        self.driver.get.assert_called_once_with(self.driver.current_url)
        sleep.assert_not_called()

    def test_streaming_waits_for_render_notification_even_when_file_already_exists(self):
        stream = self.offline_stream()
        waiting = threading.Event()
        receive = stream._q.get

        def receive_part():
            if stream.uploaded_count == 1:
                waiting.set()
            return receive()

        self.enterContext(patch.object(stream._q, 'get', side_effect=receive_part))
        stream.push_part(1, 2, self.parts[0])
        stream.start_prewarm()
        try:
            self.assertTrue(waiting.wait(3), stream.message)
            self.assertEqual([c.args[3] for c in self.post.call_args_list], [1])
            self.assertEqual(json.loads(self.manifest.read_text(encoding='utf-8'))['uploaded_parts'], [1])
            self.assertEqual(self.driver.current_url, self.studio + 'upload')
            self.assertTrue(any('sẵn sàng cho Part 2/2' in line for line in self.logs))
            self.navigate.assert_called_once()
            stream.push_part(2, 2, self.parts[1])
        finally:
            ok, message = stream.finish_and_wait()
        self.assertTrue(ok, message)
        self.sleep.assert_not_called()
        self.navigate.assert_called_once()
        self.driver.get.assert_not_called()
        self.driver.switch_to.window.assert_not_called()
        self.assertEqual([c.args[3] for c in self.post.call_args_list], [1, 2])

    def test_resume_prepares_only_the_next_unposted_part(self):
        stream = self.offline_stream()
        self.manifest.write_text(json.dumps({'job_id': self.job_id, 'uploaded_parts': [2, 4]}), encoding='utf-8')
        for index in range(1, 5):
            path = self.manifest.parent / f'part_{index}.mp4'
            path.touch()
            stream.push_part(index, 4, str(path))
        stream.start_prewarm()
        ok, message = stream.finish_and_wait()
        self.assertTrue(ok, message)
        self.assertEqual([c.args[3] for c in self.post.call_args_list], [1, 3])
        self.assertEqual([c.args[1] for c in self.navigate.call_args_list], [3])

    def test_failed_part_does_not_open_another_form(self):
        stream = self.offline_stream()
        self.post.side_effect = [(False, 'post failed')]
        stream.push_part(1, 2, self.parts[0])
        stream.start_prewarm()
        self.assertEqual(stream.finish_and_wait(), (False, 'post failed'))
        self.navigate.assert_not_called()

    def test_prepared_form_recovers_after_redirect_but_stops_if_signed_out(self):
        stream = self.offline_stream()
        self.driver.current_url = self.studio + 'content'
        self.assertTrue(stream._upload_single_part(self.driver, self.parts[0], 1, 2, True)[0])
        self.driver.current_url = 'https://www.tiktok.com/login'
        ok, message = stream._upload_single_part(self.driver, self.parts[1], 2, 2, True)
        self.assertFalse(ok)
        self.assertIn('/login', message)
        self.navigate.assert_called_once()
        self.post.assert_called_once()

    def test_slow_form_finishing_while_render_runs_is_reused_without_reloading(self):
        stream = self.offline_stream()
        self.driver.current_url = self.studio + 'content'
        execute = self.driver.execute_script.side_effect
        clock = Mock()
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds

        def slow_form(script, *args):
            if script == uploader._UPLOAD_INPUT_READY_SCRIPT:
                return now >= 30
            return execute(script, *args)

        clock.monotonic.side_effect = lambda: now
        clock.sleep.side_effect = advance
        self.driver.execute_script.side_effect = slow_form
        with patch.object(uploader, 'time', clock):
            ready = self.navigate(self.driver, 2)
            self.assertFalse(ready)
            self.assertLess(now, 30)
            self.post.assert_not_called()
            advance(20)
            ok, message = stream._upload_single_part(self.driver, self.parts[1], 2, 2, ready)
        self.assertTrue(ok, message)
        self.navigate.assert_called_once()
        self.driver.get.assert_not_called()
        self.post.assert_called_once()

    def test_stop_during_file_input_lookup_prevents_file_selection(self):
        abort = threading.Event()
        field = Mock()

        def find_file_input(*args, **kwargs):
            abort.set()
            return field, ''

        with (patch.object(uploader, '_probe_mp4_duration_sec', return_value=80),
              patch.object(uploader, '_wait_for_upload_file_input', side_effect=find_file_input)):
            ok, _ = uploader._upload_and_post_part_once(
                self.driver, self.parts[1], 'caption', 2, 2, abort_ev=abort)
        self.assertFalse(ok)
        field.send_keys.assert_not_called()

    def test_abort_while_waiting_on_prepared_page_never_sends_next_file(self):
        stream = self.offline_stream()
        prepared = threading.Event()
        stream.log_cb = lambda line: prepared.set() if 'sẵn sàng cho Part 2/2' in line else None
        stream.push_part(1, 2, self.parts[0])
        stream.start_prewarm()
        try:
            self.assertTrue(prepared.wait(3), stream.message)
        finally:
            stream.abort()
        self.assertFalse(stream.ok)
        self.assertFalse(stream._thread.is_alive())
        self.post.assert_called_once()
        self.driver.quit.assert_called_once()

    def queue_next(self, video_id):
        return self.db.queue_watched_video(
            self.channel, video_id, f"https://youtu.be/{video_id}", published_ts=self.now.timestamp(),
        )

    def test_second_part_failure_does_not_undo_first_post(self):
        self.post.side_effect = [(True, "ok"), (False, "second part failed")]
        self.assertEqual(self.upload(), (False, "second part failed"))
        info = post_status.read_manifest_upload_info(self.manifest.parent)
        self.assertEqual(info["uploaded_parts"], [1])
        self.assertEqual(info["last_post_at"], self.now)
        self.assertEqual(self.db.get_channel(self.channel)["last_post_utc_day"], "2026-12-24")
        self.assertEqual(self.queue_next("video000002")["skip_reason"], "posted_today")

    def test_batch_upload_reads_full_saved_caption_for_each_part(self):
        tags = '#flooddamagedporsche #salvageporsche #porsche911restoration #rebuilttitle #vehicleinspection'
        self.manifest.write_text(json.dumps({
            'job_id': self.job_id, 'caption': f'Full original title {tags}',
        }), encoding='utf-8')
        self.post.return_value = (True, 'ok')
        self.assertTrue(self.upload()[0])
        self.assertEqual([call.args[2] for call in self.post.call_args_list], [
            f'Full original title - Part 1 {tags}', f'Full original title - Part 2 {tags}',
        ])

    def test_streaming_upload_reads_saved_caption_after_rendering_the_part(self):
        stream = uploader.StreamingTikTokUploader(
            self.db, {'id': self.account}, 'Old title', '', job_id=self.job_id)
        self.manifest.write_text(json.dumps({
            'job_id': self.job_id, 'caption': 'Full original title #cars #restoration',
        }), encoding='utf-8')
        self.driver.execute_script.side_effect = [100, False]
        self.post.return_value = (True, 'ok')
        self.assertTrue(stream._upload_single_part(self.driver, self.parts[0], 1, 2, True)[0])
        self.assertEqual(self.post.call_args.args[2], 'Full original title - Part 1 #cars #restoration')

    def test_retry_after_second_part_failure_only_posts_the_missing_part(self):
        self.post.side_effect = [(True, "ok"), (False, "second part failed")]
        self.assertFalse(self.upload()[0])
        first_time = json.loads(self.manifest.read_text(encoding="utf-8"))["uploaded_parts_at"]["1"]
        self.post.reset_mock()
        self.post.side_effect = [(True, "ok")]
        self.assertTrue(self.upload()[0])
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args[1], str(Path(self.parts[1]).resolve()))
        self.assertEqual(self.post.call_args.args[3:5], (2, 2))
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(saved["uploaded_parts"], [1, 2])
        self.assertEqual(saved["uploaded_parts_at"]["1"], first_time)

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
