"""Upload progress and retry checks with a simulated clock and browser. No HTTP or posting."""

import os
import shutil
import subprocess
import threading
import unittest
from unittest.mock import Mock, patch

from core import cancel_manager
from core import v2_auto_uploader as uploader


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


class UploadWaitTests(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        self.addCleanup(cancel_manager.reset_cancel)
        self.clock = Clock()
        self.enterContext(patch.object(uploader.time, "monotonic", side_effect=lambda: self.clock.now))
        self.enterContext(patch.object(uploader.time, "time", side_effect=lambda: self.clock.now))
        self.enterContext(patch.object(uploader.time, "sleep", side_effect=self.clock.sleep))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No HTTP")))
        self.logs = Mock()

    def wait(self, progress, state=False, abort=None):
        driver = Mock()

        def execute(script):
            if script == uploader._UPLOAD_PROGRESS_SCRIPT:
                return progress(self.clock.now)
            if script == uploader._UPLOAD_PAGE_STATE_SCRIPT:
                return state(self.clock.now) if callable(state) else state
            self.fail("Unexpected browser action while waiting for upload")

        driver.execute_script.side_effect = execute
        return uploader._wait_for_video_upload(driver, 2, 2, log_cb=self.logs, abort_ev=abort)

    @staticmethod
    def data(mb=None, percent=None, done=False, text=""):
        return dict(currentMB=mb, percent=percent, isSuccess=done,
                    isRunningPercent=not done, text=text)

    def test_mb_keeps_growing_for_more_than_300_seconds_with_rounded_percent_unchanged(self):
        def progress(now):
            return self.data(mb=int(now / 30) / 10, percent=5, done=now >= 1000)

        self.assertEqual(self.wait(progress), (True, "OK"))
        self.assertGreaterEqual(self.clock.now, 1000)
        self.assertNotIn("/300s", str(self.logs.call_args_list))

    def test_sixty_seconds_without_mb_movement_raises_retryable_pre_post_error(self):
        with self.assertRaisesRegex(uploader.UploadStalledError, "60 giây"):
            self.wait(lambda now: self.data(mb=20, percent=30, text=f"20 MB / 100 MB · {now}s left"))
        self.assertEqual(self.clock.now, 60)

    def test_mb_has_priority_when_percentage_changes_without_mb_moving(self):
        with self.assertRaises(uploader.UploadStalledError):
            self.wait(lambda now: self.data(mb=20, percent=now))
        self.assertEqual(self.clock.now, 60)

    def test_resume_mb_progress_just_before_sixty_seconds_restarts_the_countdown(self):
        self.assertEqual(self.wait(lambda now: self.data(mb=int(now / 59), done=now >= 180)), (True, "OK"))
        self.assertEqual(self.clock.now, 180)

    def test_decreasing_mb_does_not_reset_the_stall_countdown(self):
        with self.assertRaises(uploader.UploadStalledError):
            self.wait(lambda now: self.data(mb=100 - now))
        self.assertEqual(self.clock.now, 60)

    def test_percentage_is_used_when_mb_is_not_exposed(self):
        self.assertEqual(self.wait(lambda now: self.data(percent=int(now / 50), done=now >= 400)), (True, "OK"))
        self.assertEqual(self.clock.now, 400)

    def test_units_and_decimal_comma_normalize_to_mb(self):
        for text, expected in (("512 KB / 1 GB", .5), ("1,5 GB / 2 GB", 1536),
                               ("1048576 B / 2 MB", 1), ("25.5 MB / 100 MB", 25.5)):
            with self.subTest(text=text):
                self.assertEqual(uploader._upload_progress_metrics(dict(text=text)), (expected, None))
        self.assertEqual(uploader._upload_progress_metrics(dict(text="2,5%")), (None, 2.5))

    def test_missing_progress_and_changing_estimated_time_cannot_hide_a_stall(self):
        for text in (lambda now: "", lambda now: f"Time left {now} seconds"):
            self.clock.now = 0
            with self.subTest(text=text), self.assertRaises(uploader.UploadStalledError):
                self.wait(lambda now: self.data(text=text(now)))
            self.assertEqual(self.clock.now, 60)

    def test_tiktok_failure_is_reported_before_timeout_even_if_success_badge_is_stale(self):
        ok, message = self.wait(lambda now: self.data(mb=5, done=True), state="FAIL")
        self.assertFalse(ok)
        self.assertIn("Upload failed", message)
        self.assertEqual(self.clock.now, 0)

    def test_enabled_post_button_does_not_end_wait_while_upload_progress_is_running(self):
        self.assertEqual(self.wait(lambda now: self.data(mb=now, done=now >= 400), state="GO"), (True, "OK"))
        self.assertEqual(self.clock.now, 400)

    def test_cancel_stops_immediately_without_waiting_for_sixty_seconds(self):
        abort = threading.Event()

        def progress(now):
            abort.set()
            return self.data(mb=1)

        self.assertEqual(self.wait(progress, abort=abort), (False, "Đã dừng theo yêu cầu."))
        self.assertLess(self.clock.now, 1)
        cancel_manager.request_cancel()
        with self.assertRaises(InterruptedError):
            self.wait(lambda now: self.data(mb=2))

    def browser(self, progress):
        driver = Mock(current_url="https://www.tiktok.com/tiktokstudio/upload")
        caption = Mock(text="A sufficiently long caption for this video")
        driver.find_elements.return_value = [caption]
        file_input = Mock()
        session = dict(start=0, uploads=0, post_clicks=0)

        def select_file(path):
            session['start'] = self.clock.now
            session['uploads'] += 1

        def execute(script):
            if script == uploader._UPLOAD_PROGRESS_SCRIPT:
                return progress(self.clock.now - session['start'], session['uploads'])
            if script == uploader._UPLOAD_PAGE_STATE_SCRIPT:
                return False
            if 'cover-info-tip' in script:
                return 'GOOD'
            if 'var mainBtn =' in script:
                session['post_clicks'] += 1
                return 'POST_CLICKED'
            if 'return "CLICKED_CONFIRM"' in script:
                driver.current_url = "https://www.tiktok.com/tiktokstudio/content"
                return 'SUCCESS'
            return None

        driver.execute_script.side_effect = execute
        file_input.send_keys.side_effect = select_file
        self.enterContext(patch.object(uploader, '_probe_mp4_duration_sec', return_value=120))
        self.enterContext(patch.object(uploader, '_wait_for_upload_file_input', return_value=(file_input, '')))
        # Caption editing is exercised separately in test_tiktok_caption.
        self.enterContext(patch.object(uploader, '_ensure_tiktok_caption', return_value=(True, 'OK')))
        return driver, file_input, session

    def test_slow_successful_upload_sends_file_once_and_posts_once(self):
        driver, file_input, session = self.browser(lambda now, attempt: self.data(mb=now, done=now >= 500))
        self.assertEqual(uploader._autott_upload_and_post_part(driver, 'two.mp4', 'caption', 2, 2,
                                                              log_cb=self.logs), (True, 'OK'))
        file_input.send_keys.assert_called_once_with('two.mp4')
        driver.refresh.assert_not_called()
        self.assertEqual(session['post_clicks'], 1)

    def test_stalled_upload_reloads_and_reselects_only_the_same_part_before_post(self):
        def progress(now, attempt):
            return self.data(mb=10 if attempt == 1 else now, done=attempt == 2 and now >= 20)

        driver, file_input, session = self.browser(progress)
        self.assertEqual(uploader._autott_upload_and_post_part(driver, 'two.mp4', 'caption', 2, 2,
                                                              log_cb=self.logs), (True, 'OK'))
        self.assertEqual([c.args for c in file_input.send_keys.call_args_list], [('two.mp4',), ('two.mp4',)])
        driver.refresh.assert_called_once()
        self.assertEqual(session['post_clicks'], 1)
        self.assertEqual(session['uploads'], 2)

    def test_repeated_stalls_stop_after_three_upload_attempts_without_posting(self):
        driver, file_input, session = self.browser(lambda now, attempt: self.data(mb=10))
        ok, message = uploader._autott_upload_and_post_part(driver, 'two.mp4', 'caption', 2, 2,
                                                           log_cb=self.logs)
        self.assertFalse(ok)
        self.assertIn('Đã thử 3 lần', message)
        self.assertEqual(file_input.send_keys.call_count, 3)
        self.assertEqual(driver.refresh.call_count, 2)
        self.assertEqual(session['post_clicks'], 0)

    def test_errors_after_post_are_never_automatically_replayed(self):
        driver = Mock()
        with patch.object(uploader, '_upload_and_post_part_once', return_value=(False, 'Post chưa xác nhận')) as once:
            self.assertEqual(uploader._autott_upload_and_post_part(driver, 'two.mp4', 'caption', 2, 2),
                             (False, 'Post chưa xác nhận'))
        once.assert_called_once()
        driver.refresh.assert_not_called()


class UploadProgressScriptTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node.js is optional for the browser-script check')
    def test_dom_snapshot_reads_mb_units_and_accessible_progress(self):
        script = ('function readUpload(document) {\n' + uploader._UPLOAD_PROGRESS_SCRIPT + '\n}\n' + r"""
            const element = (text='', attrs={}) => ({
                innerText:text,children:[],tagName:'DIV',classList:{contains:()=>false},
                getAttribute:k=>attrs[k]??null,getBoundingClientRect:()=>({width:100,height:10}),
                matches:()=>true
            });
            const read = (nodes,leafs=[],body='') => readUpload({body:{innerText:body},
                querySelector:()=>null,querySelectorAll:s=>s==='span, div, p'?leafs:nodes});
            for (const [label,value,mb,total] of [
                ['MB',read([element('20 MB / 200 MB (10%)')]),20,200],
                ['GB',read([element('1,5 GB / 2 GB')]),1536,2048],
                ['leaf',read([], [element('512 KB / 100 MB')]),.5,100]
            ]) {
                if(value.currentMB!==mb || value.totalMB!==total || !value.isRunningPercent)
                    throw Error(label+' '+JSON.stringify(value));
            }
            const aria=read([element('',{'aria-valuenow':'4','aria-valuemax':'10'})]);
            if(aria.progress!==40) throw Error('ARIA '+JSON.stringify(aria));
            if(!read([],[], 'Uploaded (200 MB)').isSuccess) throw Error('Uploaded badge');
        """)
        result = subprocess.run([shutil.which('node')], input=script, capture_output=True, text=True,
                                timeout=10, creationflags=0x08000000 if os.name == 'nt' else 0)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
