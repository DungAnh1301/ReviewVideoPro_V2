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
        self.note_updates = []
        self.scans = 0
        self.schedule_scans = 0
        self.schedule_status = 200
        self.schedule_payload = {}
        self.streams = 0
        self.login_status = 200
        self.events = ["event: connected", "data: {}", ""]
        self.remote = {"channel_id": "UC" + "A" * 22, "channel_url": "@watch"}
        for mock in (
            patch.object(self.gui, "APP_ROOT", self.root),
            patch.object(self.gui, "load_core_config", return_value={}),
            patch.object(self.gui, "save_core_config"),
            patch.object(self.gui.QTimer, "singleShot"),  # Unrelated update and queue timers
            patch.object(self.gui.QMessageBox, "warning"),
            patch.object(self.gui.AntigravityProcessor, "executable", return_value=""),
            patch("core.channel_avatar.fetch_channel_info_and_avatar", return_value={}),
            patch.object(requests.Session, "request", side_effect=self.request),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        self.addCleanup(self._join_vps_workers)

    @staticmethod
    def _join_vps_workers():
        # Window close deliberately leaves network workers non-blocking. Let
        # their final temporary-DB operation finish before removing the fixture.
        for worker in threading.enumerate():
            if worker.name.startswith("ReviewVideoV2-VPS"):
                worker.join(timeout=4)

    def request(self, method, url, **kwargs):
        response = MagicMock(status_code=200, history=[])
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
            response.json.return_value = {"channels": [dict(self.remote)]}
        elif url.endswith("/api/channel_schedules"):
            self.schedule_scans += 1
            response.status_code = self.schedule_status
            response.json.return_value = dict(self.schedule_payload)
        elif url.endswith("/api/pc/update_note"):
            self.note_updates.append(kwargs["json"])
            self.remote["note"] = kwargs["json"]["note"]
            response.json.return_value = {"status": "success", "note": self.remote["note"]}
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
        self.wait_until(lambda: reopened._vps_channels_scan_complete and
                        reopened.db.list_watched_video_inbox(pending_only=False))
        self.assertTrue(reopened._vps_logged_in)
        history = reopened.db.list_watched_video_inbox(pending_only=False)
        self.assertEqual([(v["video_id"], v["status"]) for v in history], [("watch000001", "skipped")])
        self.assertEqual(reopened.db.list_watched_video_inbox(), [])
        self.assertEqual(reopened.db.list_jobs(), [])
        self.assertFalse(reopened._watch_auto_resume)
        self.assertEqual([v["name"] for v in reopened.db.list_watched_channels()], ["watch"])
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[0], self.posts[1])
        self.assertEqual((self.scans, self.streams), (2, 2))
        self.assertFalse(reopened._vps_scan_timer.isActive())

    def test_first_scan_cleans_legacy_note_and_offline_rename_replaces_plain_nick(self):
        win = self.login()
        nick = "chloe.smith5924"
        self.remote.update(id=27, note=f"DeviceNoName | V2 Nick: {nick}")
        remote_id = self.remote["channel_id"]
        channel = win.db.upsert_channel("watch", "@watch")
        win.db.set_vps_channel_id(channel, remote_id)
        win.db.set_channel_watch(channel, True)
        account = win.db.upsert_account(nick, channel_id=channel)
        db = win.db
        win.close()

        reopened = self.window()
        self.wait_until(lambda: reopened.db.get_vps_nick_note("watch", remote_id, 27) == nick)
        self.assertEqual(self.note_updates, [{"id": 27, "channel_id": remote_id, "note": nick}])
        self.assertEqual(reopened.db.get_vps_nick_note("another-user", remote_id, 27), "")
        self.assertEqual(reopened.db.get_vps_nick_note("watch", remote_id, 28), "")
        reopened.close()

        db.upsert_account("new.nick", channel_id=channel, account_id=account)
        renamed = self.window()
        self.wait_until(lambda: renamed.db.get_vps_nick_note("watch", remote_id, 27) == "new.nick")
        self.assertEqual([post["note"] for post in self.note_updates], [nick, "new.nick"])

        renamed.db.delete_account(account)
        renamed._sync_watched_vps_channel_notes([channel])
        self.wait_until(lambda: renamed.db.get_vps_nick_note("watch", remote_id, 27) == "Dự bị")
        self.assertEqual(self.remote["note"], "Dự bị")

    def test_failed_note_update_keeps_previous_nick_for_retry(self):
        win = self.login()
        self.remote.update(id=27, note="old.nick")
        remote_id = self.remote["channel_id"]
        channel = win.db.upsert_channel("watch", "@watch")
        win.db.set_vps_channel_id(channel, remote_id)
        win.db.set_channel_watch(channel, True)
        win.db.set_vps_nick_note("watch", remote_id, 27, "old.nick")
        win.db.upsert_account("new.nick", channel_id=channel)
        logs = []
        win._append_run_log = logs.append
        with patch.object(win._vps_client, "update_channel_note", return_value=(False, "offline")):
            win._sync_watched_vps_channel_notes([channel])
            self.wait_until(lambda: any("offline" in line for line in logs))
        self.assertEqual(win.db.get_vps_nick_note("watch", remote_id, 27), "old.nick")
        self.assertTrue(win._vps_note_retry.isActive())
        win._sync_watched_vps_channel_notes([channel])
        self.wait_until(lambda: win.db.get_vps_nick_note("watch", remote_id, 27) == "new.nick")
        self.assertEqual(self.remote["note"], "new.nick")

    def test_first_scan_reconciles_backup_even_when_watch_is_disabled(self):
        win = self.login()
        self.remote.update(id=27, note="old.nick")
        channel = win.db.upsert_channel("watch", "@watch")
        win.close()
        reopened = self.window()
        self.wait_until(lambda: self.remote["note"] == "Dự bị" and not reopened._vps_note_sync_busy)
        self.assertFalse(reopened.db.get_channel(channel)["watch_enabled"])
        self.assertEqual([post["note"] for post in self.note_updates], ["Dự bị"])
        self.assertEqual(self.scans, 3)  # Initial login, reopen and the successful Note update.

    def test_first_scan_clears_web_only_code_note_with_no_local_channels(self):
        win = self.login()
        self.remote.update(id=27, note="DeviceNoName")
        win.close()
        reopened = self.window()
        self.wait_until(lambda: self.remote["note"] == "Dự bị" and not reopened._vps_note_sync_busy)
        self.assertEqual(reopened.db.list_channels(), [])
        self.assertEqual([post["note"] for post in self.note_updates], ["Dự bị"])

    def test_ui_delete_while_offline_is_reconciled_on_reopen(self):
        win = self.login()
        self.remote.update(id=27, note="old.nick")
        channel = win.db.upsert_channel("watch", "@watch")
        win.db.upsert_account("old.nick", channel_id=channel)
        win._vps_logged_in = False
        with patch.object(self.gui.QMessageBox, "question", return_value=self.gui.QMessageBox.StandardButton.Yes):
            win._delete_channel_by_id(channel, "watch")
        self.assertIsNone(win.db.get_channel(channel))
        self.assertEqual(self.remote["note"], "old.nick")
        win.close()
        reopened = self.window()
        self.wait_until(lambda: self.remote["note"] == "Dự bị" and not reopened._vps_note_sync_busy)
        self.assertEqual([post["note"] for post in self.note_updates], ["Dự bị"])

    def test_rapid_assignment_changes_are_serialized_and_converge(self):
        win = self.login()
        self.remote.update(id=27, note="DeviceNoName")
        channel = win.db.upsert_channel("watch", "@watch")
        account = win.db.upsert_account("first.nick", channel_id=channel)
        started, resume = threading.Event(), threading.Event()
        original = win._vps_client.update_channel_note

        def delayed_update(*args):
            started.set()
            resume.wait(4)
            return original(*args)

        self.addCleanup(resume.set)
        with patch.object(win._vps_client, "update_channel_note", side_effect=delayed_update):
            win._sync_watched_vps_channel_notes([channel])
            self.assertTrue(started.wait(2))
            win.db.upsert_account("last.nick", channel_id=channel, account_id=account)
            win._sync_watched_vps_channel_notes([channel])
            resume.set()
            self.wait_until(lambda: self.remote["note"] == "last.nick" and not win._vps_note_sync_busy)
        self.assertEqual([post["note"] for post in self.note_updates], ["first.nick", "last.nick"])
        self.assertFalse(win._vps_note_retry.isActive())
        self.assertLess(self.scans, 8)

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
        self.assertFalse(win._vps_schedule_timer.isActive())
        self.assertFalse(win._vps_schedule_debounce.isActive())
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

    def test_schedule_fetch_updates_real_column_and_logout_clears_it(self):
        self.remote.pop("channel_url")  # The live API returns canonical IDs only.
        self.enterContext(patch("core.channel_avatar.fetch_channel_info_and_avatar", return_value={
            "channel_id": self.remote["channel_id"],
        }))
        self.schedule_payload = {self.remote["channel_id"]: {
            "slot_text": "08:00–08:30", "rate_short_text": "TB 1 video/ngày",
            "daily_regular": True, "history_complete": True,
        }}
        win = self.window()
        channel_id = win.db.upsert_channel("watch", "@watch")
        win._refresh_channels_table()
        win.edt_convitcon_username.setText("watch")
        win.edt_convitcon_password.setText("offline-test-password")
        win.btn_convitcon_login.click()
        self.wait_until(lambda: win._vps_channels_scan_complete)
        self.wait_until(lambda: win._vps_schedules_loaded)
        self.wait_until(lambda: "handle:watch" in win._youtube_channel_ids)
        item = win.tbl_channels.item(0, 9)
        self.assertIn("08:00–08:30", item.text())
        self.assertFalse(item.icon().isNull())
        self.assertEqual(self.schedule_scans, 1)
        self.assertFalse(win.db.get_channel(channel_id)["watch_enabled"])
        win.btn_convitcon_stop.click()
        self.assertTrue(win.tbl_channels.item(0, 9).icon().isNull())
        self.assertIn("tạm dừng", win.tbl_channels.item(0, 9).toolTip())
        win.btn_convitcon_logout.click()
        self.assertEqual(win._vps_schedules, {})
        self.assertTrue(win.tbl_channels.item(0, 9).icon().isNull())
        self.assertIn("Đăng nhập VPS", win.tbl_channels.item(0, 9).text())

    def test_schedule_404_finishes_loading_with_visible_error(self):
        self.schedule_status = 404
        win = self.login()
        self.wait_until(lambda: bool(win._vps_schedule_error) and not win._vps_schedule_busy)
        win.db.upsert_channel("watch", "https://www.youtube.com/channel/" + self.remote["channel_id"])
        win._refresh_channels_table()
        item = win.tbl_channels.item(0, 9)
        self.assertEqual(item.text(), "Chưa tải được giờ đăng")
        self.assertIn("404", item.toolTip())
        self.assertTrue(item.icon().isNull())
        self.assertFalse(win._vps_schedule_busy)
        self.assertFalse(win._vps_schedules_loaded)
        self.assertEqual(self.schedule_scans, 1)

    def test_empty_schedule_response_finishes_loading_in_learning_state(self):
        win = self.login()
        self.wait_until(lambda: win._vps_schedules_loaded and not win._vps_schedule_busy)
        win.db.upsert_channel("watch", "https://www.youtube.com/channel/" + self.remote["channel_id"])
        win._refresh_channels_table()
        item = win.tbl_channels.item(0, 9)
        self.assertEqual(item.text(), "Đang học giờ đăng")
        self.assertTrue(item.icon().isNull())
        self.assertEqual(win._vps_schedule_error, "")
        self.assertFalse(win._vps_schedule_busy)
        self.assertEqual(self.schedule_scans, 1)

    def test_schedule_worker_launch_failure_clears_busy_and_updates_cell(self):
        win = self.login()
        self.wait_until(lambda: win._vps_schedules_loaded and not win._vps_schedule_busy)
        win.db.upsert_channel("watch", "https://www.youtube.com/channel/" + self.remote["channel_id"])
        win._refresh_channels_table()
        with patch.object(win._vps_bridge, "run", side_effect=RuntimeError("Cannot start schedule worker")):
            win._refresh_convitcon_schedules()
        item = win.tbl_channels.item(0, 9)
        self.assertFalse(win._vps_schedule_busy)
        self.assertEqual(item.text(), "Chưa tải được giờ đăng")
        self.assertIn("Cannot start schedule worker", item.toolTip())
        self.assertTrue(item.icon().isNull())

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
        self.wait_until(lambda: win._vps_schedules_loaded and not win._vps_schedule_busy)
        self.assertEqual(self.schedule_scans, 1)
        self.assertEqual(self.scans, 0)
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
