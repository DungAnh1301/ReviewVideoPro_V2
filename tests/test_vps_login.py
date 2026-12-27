"""Windows login persistence and offline Qt startup using a temporary installation."""

import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import requests

from core import vps_login


@unittest.skipUnless(os.name == "nt", "Windows DPAPI")
class SavedLoginTests(unittest.TestCase):
    def test_unicode_protection_replace_and_invalid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "login.dpapi"
            vps_login.save_login(path, "worker", "first-password")
            self.assertNotIn(b"first-password", path.read_bytes())
            credentials = ("người dùng", "mật khẩu thử 🤖")
            vps_login.save_login(path, *credentials)
            self.assertEqual(vps_login.load_login(path), credentials)
            self.assertEqual(list(path.parent.iterdir()), [path])
            path.write_bytes(b"corrupt")
            with self.assertRaises((OSError, ValueError)):
                vps_login.load_login(path)


@unittest.skipUnless(os.name == "nt", "Windows DPAPI")
class LoginWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import app_v2

        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

        class OfflineWindow(app_v2.ReviewVideoV2Window):
            def _skip(self, *args, **kwargs):
                pass

            _trigger_background_cloud_sync = _skip
            _trigger_background_api_pool_sync = _skip
            _trigger_background_filter_prewarm = _skip
            _refresh_sidebar_status = _skip
            _ensure_channel_avatar_async = _skip
            _ensure_tiktok_avatar_async = _skip

        cls.OfflineWindow = OfflineWindow

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.saved = self.root / "data" / "convitcon_login.dpapi"
        self.settings = self.root / "data" / "v2_settings.json"
        self.posts = []
        self.scans = 0
        self.streams = 0
        self.login_status = 200
        self.events = ["event: connected", "data: {}", ""]
        self.remote = {"channel_id": "UC1234567890abcd", "channel_url": "@watch"}
        for mock in (
            patch.object(self.gui, "APP_ROOT", self.root),
            patch.object(self.gui, "load_core_config", return_value={}),
            patch.object(self.gui, "save_core_config"),
            patch.object(self.gui.QTimer, "singleShot"),  # Unrelated update and queue timers
            patch.object(self.gui.QMessageBox, "warning"),
            patch.object(self.gui.AntigravityProcessor, "executable", return_value=""),
            patch.object(requests.Session, "request", side_effect=self.request),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def request(self, method, url, **kwargs):
        response = MagicMock(status_code=200)
        if url.endswith("/api/system_health"):
            return response
        if url.endswith("/api/pc/login"):
            self.posts.append(kwargs["json"])
            if not self.login_status:
                raise requests.ConnectionError("offline")
            response.status_code = self.login_status
            response.json.return_value = {"status": "success", "username": "watch"}
        elif url.endswith("/api/pc/my_channels"):
            self.scans += 1
            response.json.return_value = {"channels": [self.remote]}
        elif url.endswith("/api/pc/stream"):
            self.streams += 1
            response.__enter__.return_value = response
            response.iter_lines.return_value = list(self.events)
        else:
            raise AssertionError(url)
        return response

    def window(self):
        win = self.OfflineWindow()
        self.addCleanup(win.deleteLater)
        self.addCleanup(win.close)
        return win

    def wait_until(self, predicate):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(0.005)
        self.fail("VPS state did not arrive on the GUI thread")

    def login(self):
        win = self.window()
        win.edt_convitcon_username.setText("watch")
        win.edt_convitcon_password.setText("offline-test-password")
        win.btn_convitcon_login.click()
        self.wait_until(lambda: win._vps_channels_scan_complete)
        return win

    def test_reopen_scans_once_and_accepts_video_only_for_selected_channel(self):
        win = self.login()
        self.assertTrue(self.saved.is_file())
        self.assertNotIn("offline-test-password", self.settings.read_text(encoding="utf-8"))
        self.assertEqual(win.edt_convitcon_password.text(), "")
        for selected, name, remote_id in [(True, "watch", self.remote["channel_id"]),
                                          (False, "other", "UC0000000000abcd")]:
            channel = win.db.upsert_channel(name, "@" + name)
            win.db.set_vps_channel_id(channel, remote_id)
            win.db.set_channel_watch(channel, selected)
            video = {"channel_id": remote_id, "url": "https://youtu.be/" + name + "000001"}
            self.events.extend(["event: video_ready", "data: " + json.dumps(video), ""])
        win.close()
        reopened = self.window()
        self.wait_until(lambda: reopened._vps_channels_scan_complete and reopened.db.list_watched_video_inbox())
        self.assertTrue(reopened._vps_logged_in)
        self.assertEqual([v["video_id"] for v in reopened.db.list_watched_video_inbox()], ["watch000001"])
        self.assertEqual([v["name"] for v in reopened.db.list_watched_channels()], ["watch"])
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[0], self.posts[1])
        self.assertEqual((self.scans, self.streams), (2, 2))
        self.assertFalse(reopened._vps_scan_timer.isActive())

    def test_unavailable_channel_list_keeps_web_icons_and_skips_note_lookup(self):
        win = self.login()
        channel_id = win.db.upsert_channel("watch", "@watch")
        win.db.set_vps_channel_id(channel_id, self.remote["channel_id"])
        win.db.set_channel_watch(channel_id, True)
        logs = []
        win._append_run_log = logs.append
        with patch.object(win._vps_client, "fetch_my_channels_checked", return_value=(False, [], "Mất kết nối")):
            win._sync_watched_vps_channel_notes([channel_id])
            self.wait_until(lambda: logs)
        self.assertIn("Mất kết nối", logs[0])
        self.assertNotIn("Không thấy kênh", logs[0])
        self.assertEqual(win._vps_channels, [self.remote])
        self.assertTrue(win._vps_logged_in)
        self.assertTrue(self.saved.is_file())

    def test_pause_resume_and_explicit_logout(self):
        win = self.login()
        win.btn_convitcon_stop.click()
        self.assertTrue(win._vps_paused)
        self.assertTrue(self.saved.exists())
        win.btn_convitcon_login.click()
        self.wait_until(lambda: self.scans == 2)
        self.assertEqual(len(self.posts), 1)
        win.btn_convitcon_logout.click()
        self.assertFalse(self.saved.exists())
        self.assertFalse(win._vps_logged_in)
        win.close()
        reopened = self.window()
        self.app.processEvents()
        self.assertFalse(reopened._vps_retry.isActive())
        self.assertTrue(reopened.edt_convitcon_password.isEnabled())
        self.assertEqual(len(self.posts), 1)

    def test_old_username_only_needs_one_login_and_failed_attempt_is_not_saved(self):
        self.settings.parent.mkdir()
        self.settings.write_text(json.dumps({"convitcon_username": "watch"}), encoding="utf-8")
        win = self.window()
        self.assertFalse(win._vps_retry.isActive())
        self.assertEqual(win.edt_convitcon_username.text(), "watch")
        self.login_status = 401
        win.edt_convitcon_password.setText("wrong-password")
        win.btn_convitcon_login.click()
        self.wait_until(lambda: not win._vps_connecting)
        self.assertFalse(self.saved.exists())
        self.login_status = 200
        win.edt_convitcon_password.setText("offline-test-password")
        win.btn_convitcon_login.click()
        self.wait_until(lambda: win._vps_channels_scan_complete)
        self.assertEqual(vps_login.load_login(self.saved), ("watch", "offline-test-password"))

    def test_slow_stream_still_scans_and_logout_cancels_pending_retry(self):
        self.events = []
        win = self.window()
        win.edt_convitcon_username.setText("watch")
        win.edt_convitcon_password.setText("offline-test-password")
        win.btn_convitcon_login.click()
        self.wait_until(lambda: win._vps_scan_timer.isActive())
        win._vps_scan_timer.start(0)
        self.wait_until(lambda: win._vps_channels_scan_complete)
        self.assertEqual(self.scans, 1)
        win.close()
        self.login_status = 503
        reopened = self.window()
        self.wait_until(lambda: reopened._vps_retry.interval() == 30000 and reopened._vps_retry.isActive())
        reopened.btn_convitcon_logout.click()
        self.assertFalse(reopened._vps_retry.isActive())
        self.assertFalse(self.saved.exists())

    def test_offline_keeps_retrying_and_rejected_password_stops_retries(self):
        self.login().close()
        self.login_status = None
        win = self.window()
        self.wait_until(lambda: win._vps_retry.interval() == 30000 and win._vps_retry.isActive())
        win.btn_convitcon_login.click()
        self.wait_until(lambda: len(self.posts) == 3 and win._vps_retry.isActive())
        self.assertTrue(self.saved.exists())
        self.login_status = 200
        win._vps_retry.start(0)
        self.wait_until(lambda: win._vps_channels_scan_complete)
        win.close()
        self.login_status = 401
        reopened = self.window()
        self.wait_until(lambda: not self.saved.exists())
        self.assertFalse(reopened._vps_retry.isActive())
        self.assertTrue(reopened.edt_convitcon_password.isEnabled())
        self.assertEqual(len(self.posts), 5)

    def test_corrupt_login_and_failed_removal_do_not_restore_the_old_user(self):
        self.login().close()
        original = self.saved.read_bytes()
        self.saved.write_bytes(b"corrupt")
        win = self.window()
        self.wait_until(lambda: win.edt_convitcon_password.isEnabled())
        self.saved.write_bytes(original)
        with patch.object(Path, "unlink", side_effect=PermissionError()):
            win.btn_convitcon_logout.click()
        win.close()
        self.assertTrue(self.saved.exists())
        reopened = self.window()
        self.app.processEvents()
        self.assertTrue(reopened.edt_convitcon_username.isEnabled())
        self.assertEqual(len(self.posts), 1)

    def test_failed_save_allows_current_session_and_shows_warning(self):
        with patch.object(vps_login, "save_login", side_effect=OSError()):
            win = self.login()
        self.assertTrue(win._vps_logged_in)
        self.assertIn("Lưu đăng nhập thất bại", win.lbl_convitcon_status.text())
        self.assertFalse(self.saved.exists())

    def test_late_login_success_after_logout_cannot_restore_credentials(self):
        win = self.window()
        started, resume, finished = threading.Event(), threading.Event(), threading.Event()

        def delayed_login(*args):
            started.set()
            resume.wait(4)
            finished.set()
            return True, "ok"

        self.addCleanup(resume.set)
        win._vps_client.login = delayed_login
        win.edt_convitcon_username.setText("watch")
        win.edt_convitcon_password.setText("offline-test-password")
        win.btn_convitcon_login.click()
        self.assertTrue(started.wait(2))
        win.btn_convitcon_logout.click()
        resume.set()
        self.assertTrue(finished.wait(2))
        self.app.processEvents()
        self.assertFalse(win._vps_logged_in)
        self.assertFalse(self.saved.exists())
        self.assertEqual(self.streams, 0)
