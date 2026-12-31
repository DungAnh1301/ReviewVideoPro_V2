"""Offline Qt and temporary DB tests for the Action Story channel and queue."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import post_status
from data.bkt_db import BKTDatabase, merge_account_config


class ActionStoryGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import app_v2

        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def dialog(self, **options):
        dlg = self.gui.ChannelMotifDialog(dict(name="Race", config=merge_account_config(options)))
        self.addCleanup(dlg.deleteLater)
        self.addCleanup(dlg.reject)
        return dlg

    def test_parts_export_and_legacy_options_survive_mode_switches(self):
        dlg = self.dialog(work_mode="review", export_mode="capcut_draft", split_parts=0,
                          duration_percent=51, auto_channel_extra_count=3, hook_placement="start_only",
                          keep_original_audio=True, random_mirror=True)
        draft = dlg.cmb_export.findData("capcut_draft")
        dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData("action_story"))
        self.assertEqual(dlg.cmb_export.currentData(), "mp4_only")
        self.assertFalse(dlg.cmb_export.model().item(draft).isEnabled())
        self.assertEqual((dlg.spn_parts.minimum(), dlg.spn_parts.maximum(), dlg.spn_parts.value()), (1, 10, 1))
        self.assertIn("01:30 sau tốc độ", dlg.lbl_action_story.text())
        self.assertFalse(dlg.lbl_action_story.isHidden())
        for box in (dlg._bx_pct, dlg._bx_extra, dlg._bx_hook, dlg._bx_subm, dlg._bx_ts, dlg._bx_te,
                    dlg.chk_keep_orig, dlg.spn_orig_pct, dlg.chk_mirror):
            self.assertTrue(box.isHidden())
        for box in (dlg._voice_box, dlg.chk_auto_voice, dlg._bx_parts, dlg._bx_speed, dlg._bx_vol):
            self.assertFalse(box.isHidden())
        dlg.spn_parts.setValue(4)
        dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData("review"))
        self.assertEqual(dlg.spn_parts.value(), 0)
        self.assertEqual(dlg.cmb_export.currentData(), "capcut_draft")
        self.assertTrue(dlg.cmb_export.model().item(draft).isEnabled())
        self.assertFalse(dlg._bx_pct.isHidden())
        self.assertFalse(dlg.chk_mirror.isHidden())
        dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData("action_story"))
        dlg.chk_auto_voice.setChecked(False)
        self.assertTrue(dlg.cmb_voice.isEnabled())
        dlg.spn_speed.setValue(1.35)
        dlg._on_save()
        for key, value in dict(work_mode="action_story", split_parts=4, export_mode="mp4_only",
                               duration_percent=51, auto_channel_extra_count=3, hook_placement="start_only",
                               keep_original_audio=True, random_mirror=True, final_speed=1.35,
                               auto_voice_by_ai=False, voice_id=dlg.cmb_voice.currentData()).items():
            self.assertEqual(dlg.cfg[key], value, key)

    def test_auto_up_label_matches_story_checks_and_legacy_export_is_preserved(self):
        dlg = self.dialog(work_mode="action_story", export_mode="mp4_auto_up")
        self.assertIn("Auto-Up sau khi kiểm tra đủ Part", dlg.cmb_export.currentText())
        for mode in ("review", "condense", "documentary", "fast_chop"):
            dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData(mode))
            self.assertIn("Auto-Up cuốn chiếu", dlg.cmb_export.currentText())
        dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData("action_story"))
        self.assertIn("Auto-Up sau khi kiểm tra đủ Part", dlg.cmb_export.currentText())
        self.assertEqual(dlg.cmb_export.currentData(), "mp4_auto_up")

    def test_load_and_save_each_output_choice(self):
        for saved, expected in (("mp4_only", "mp4_only"), ("capcut_draft", "mp4_only"),
                                ("mp4_auto_up", "mp4_auto_up"), ("invalid", "mp4_only")):
            with self.subTest(saved=saved):
                dlg = self.dialog(work_mode="action_story", export_mode=saved, split_parts=0)
                self.assertEqual(dlg.spn_parts.value(), 1)
                self.assertEqual(dlg.cmb_export.currentData(), expected)
                self.assertFalse(dlg.cmb_voice.isEnabled())
                dlg._on_save()
                self.assertEqual(dlg.cfg["split_parts"], 1)
                self.assertEqual(dlg.cfg["export_mode"], expected)

    def window(self, mode="action_story"):
        gui = self.gui
        win = gui.ReviewVideoV2Window.__new__(gui.ReviewVideoV2Window)
        gui.QMainWindow.__init__(win)
        self.addCleanup(win.deleteLater)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        win.db = BKTDatabase(Path(tmp.name) / "queue.db")
        cid = win.db.upsert_channel("Race", "https://www.youtube.com/@race", config={
            "work_mode": mode, "split_parts": 3, "export_mode": "mp4_only"})
        win.db.upsert_account("Nick", channel_id=cid)
        win.db.set_channel_watch(cid, True)
        win.tbl_jobs = gui.QTableWidget(0, 7, win)
        win.tbl_channels = gui.QTableWidget(0, 8, win)
        win._web_icons = {"unchecked": gui.QIcon()}
        win._channel_web_status = lambda _: "unchecked"
        win.txt_urls = gui.QPlainTextEdit(win)
        win.btn_enqueue = gui.QPushButton(win)
        win._avatar_cache = {}
        win._run_async = lambda fn, done: done(fn(), "")
        for attr in ("_refresh_accounts_table", "_append_run_log", "_ensure_channel_avatar_async",
                     "_ensure_tiktok_avatar_async", "_refresh_sidebar_status"):
            setattr(win, attr, Mock())
        for mock in (patch("core.post_status.get_accounts_today_status", return_value={}),
                     patch("app_v2.QMessageBox.warning"),
                     patch("app_v2.urllib.request.urlopen", side_effect=AssertionError("network disabled"))):
            mock.start()
            self.addCleanup(mock.stop)
        return win, cid

    @patch("yt_dlp.YoutubeDL")
    def test_latest_regular_video_pinned_once_even_if_watch_arrives(self, ydl):
        win, cid = self.window()
        extract = ydl.return_value.__enter__.return_value.extract_info
        extract.return_value = dict(uploader_id="@race", entries=[
            dict(id="live0000001", live_status="is_live"),
            dict(id="soon0000001", live_status="is_upcoming"),
            dict(id="paid0000001", availability="subscriber_only"),
            dict(id="clip0000001", url="https://www.youtube.com/shorts/clip0000001"),
            dict(id="race0000001", title="On the bridge", duration=1100),
            dict(id="race0000002", title="Earlier race", duration=1500),
        ])
        for url in ("@race", "https://www.youtube.com/@race/videos"):
            win.txt_urls.setPlainText(url)
            win._enqueue_youtube_links()
        extract.assert_called_with("https://www.youtube.com/@race/videos", download=False)
        video = "https://www.youtube.com/watch?v=race0000001"
        queued = win.db.queue_watched_video(
            cid, "race0000001", video, published_ts=post_status.now_utc().timestamp(),
        )["jobs"]
        self.assertEqual(len(queued), 1)
        win._refresh_queue_table()
        jobs = win.db.list_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual((jobs[0]["source_kind"], jobs[0]["work_mode"], jobs[0]["source_url"], jobs[0]["video_id"]),
                         ("watch", "action_story", video, "race0000001"))
        self.assertEqual(queued[0]["job_id"], jobs[0]["id"])
        self.assertEqual(win.tbl_jobs.item(0, 3).text(), "On the bridge")
        self.assertIn(video, win.tbl_jobs.item(0, 3).toolTip())
        self.assertEqual(win.tbl_jobs.item(0, 4).text(), "Canh · Action Story AI · 3 Part")
        win._refresh_channels_table()
        self.assertEqual(win.tbl_channels.item(0, 3).text(), "Action Story · 3P")
        self.assertEqual(win.tbl_channels.item(0, 3).toolTip(), "Action Story AI · 3 Part · 1,20× · > 01:30/Part")

    def test_watched_video_stays_pinned_and_bad_channel_does_not_block_pasted_video(self):
        win, cid = self.window()
        win.db.queue_watched_video(cid, "race0000001", "https://youtu.be/race0000001", "First race",
                                   published_ts=post_status.now_utc().timestamp())
        win._resolve_youtube_channel_hints = Mock(return_value=(["@race"], "Race", "Second race"))
        win._latest_action_story_video = Mock(side_effect=ValueError("No public video"))
        win.txt_urls.setPlainText("@race\nhttps://youtu.be/race0000001\nhttps://youtu.be/race0000002")
        win._enqueue_youtube_links()
        win._latest_action_story_video.assert_called_once()
        jobs = win.db.list_jobs(queue_order=True)
        self.assertEqual([(j["video_id"], j["source_kind"]) for j in jobs],
                         [("race0000001", "watch"), ("race0000002", "manual")])
        self.assertEqual(win.tbl_jobs.item(0, 4).text(), "Canh · Action Story AI · 3 Part")

    @patch("yt_dlp.YoutubeDL")
    def test_channel_id_mismatch_or_no_video_does_not_queue_channel_page(self, ydl):
        win, _ = self.window()
        extract = ydl.return_value.__enter__.return_value.extract_info
        extract.side_effect = [dict(uploader_id="@other", entries=[dict(id="race0000001")]),
                               dict(uploader_id="@race", entries=[])]
        win.txt_urls.setPlainText("@race\n@race")
        win._enqueue_youtube_links()
        self.assertEqual(win.db.list_jobs(), [])

    def test_review_keeps_legacy_link_behavior(self):
        win, _ = self.window("review")
        win._resolve_youtube_channel_hints = Mock(return_value=(["@race"], "Race", "Title"))
        win._latest_action_story_video = Mock()
        win.txt_urls.setPlainText("https://youtu.be/race0000001\nhttps://youtu.be/race0000001")
        win._enqueue_youtube_links()
        win._latest_action_story_video.assert_not_called()
        self.assertEqual([(j["work_mode"], j["video_id"]) for j in win.db.list_jobs()], [("review", "")] * 2)

    def test_old_manual_urls_prevent_duplicate_story_only_for_same_nick(self):
        win, cid = self.window()
        first = win.db.list_accounts()[0]["id"]
        second = win.db.upsert_account("Other nick", channel_id=cid)
        old = win.db.add_job(first, "https://youtu.be/race0000001?si=123", channel_id=cid)
        win.db.update_job_stage(old, "completed")
        win._resolve_youtube_channel_hints = Mock(return_value=(["@race"], "Race", "Same video"))
        win.txt_urls.setPlainText("https://www.youtube.com/watch?v=race0000001")
        win._enqueue_youtube_links()
        self.assertEqual([(j["account_id"], j["video_id"]) for j in win.db.list_jobs()],
                         [(second, "race0000001"), (first, "")])
        self.assertIn("giữ 1 bài đã có", win.statusBar().currentMessage())
        self.assertEqual(win.db.get_job(old)["status"], "completed")

    def test_watched_story_matches_null_id_in_old_url_and_ignores_query_text(self):
        win, cid = self.window()
        aid = win.db.list_accounts()[0]["id"]
        old = win.db.add_job(aid, "https://www.youtube.com/watch?v=race0000001&list=race0000002", channel_id=cid)
        with win.db._connect() as con:
            con.execute("UPDATE jobs SET video_id=NULL WHERE id=?", (old,))
        first = win.db.queue_watched_video(cid, "race0000001", "https://youtu.be/race0000001",
                                           published_ts=post_status.now_utc().timestamp())
        second = win.db.queue_watched_video(cid, "race0000002", "https://youtu.be/race0000002",
                                            published_ts=post_status.now_utc().timestamp())
        self.assertEqual(first["jobs"], [{"job_id": old, "account_id": aid}])
        self.assertEqual(len(second["jobs"]), 1)
        self.assertEqual([(j["source_kind"], j["video_id"]) for j in win.db.list_jobs()],
                         [("watch", "race0000002"), ("watch", "race0000001")])

    def test_skipped_legacy_manual_url_does_not_block_action_story(self):
        win, cid = self.window()
        aid = win.db.list_accounts()[0]["id"]
        old = win.db.add_job(aid, "https://youtu.be/race0000001", channel_id=cid)
        win.db.update_job_stage(old, "skipped")
        new = win.db.add_job(aid, "https://www.youtube.com/watch?v=race0000001", "action_story", cid)
        self.assertEqual(win.db.get_job(new)["video_id"], "race0000001")
