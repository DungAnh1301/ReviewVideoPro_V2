"""Check queue status cells with a standalone offscreen table."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class MembersOnlyQueueUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app_v2

        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def setUp(self):
        self.table = self.gui.QTableWidget(0, 7)
        self.addCleanup(self.table.deleteLater)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setColumnWidth(5, 96)
        self.job = {
            "id": 84, "account_id": 1, "channel_name": "",
            "account_name": "", "work_mode": "condense",
            "source_url": "https://www.youtube.com/watch?v=WGX4RchSgrA",
            "status": "skipped",
            "error_msg": "Video YouTube chỉ dành cho hội viên kênh. Cần nạp Cookie YouTube của tài khoản có quyền xem.",
        }
        self.win = SimpleNamespace(
            db=Mock(), tbl_jobs=self.table, _avatar_cache={},
            _ensure_channel_avatar_async=Mock(),
            _ensure_tiktok_avatar_async=Mock(), _delete_jobs_by_ids=Mock(),
        )
        self.win.db.list_jobs.return_value = [self.job]

    def refresh(self):
        self.gui.ReviewVideoV2Window._refresh_queue_table(self.win)
        return self.table.item(0, 5)

    def test_members_only_status_is_readable_and_preserves_the_reason(self):
        item = self.refresh()
        self.assertEqual(item.text(), "Bỏ qua · Hội viên")
        self.assertEqual(item.toolTip(), self.job["error_msg"])
        self.assertEqual(item.foreground().color().name(), "#fbbf24")
        self.assertGreaterEqual(self.table.columnWidth(5),
                                self.table.fontMetrics().horizontalAdvance(item.text()) + 20)
        self.assertEqual(self.table.rowHeight(0), 34)

    def test_other_skipped_reasons_keep_the_existing_label_and_width(self):
        self.job["error_msg"] = "Kênh đã đăng video hôm nay."
        item = self.refresh()
        self.assertEqual(item.text(), "Bỏ qua")
        self.assertEqual(item.foreground().color().name(), "#94a3b8")
        self.assertEqual(item.toolTip(), self.job["error_msg"])
        self.assertEqual(self.table.columnWidth(5), 96)

    def test_pending_job_keeps_its_status_even_with_an_old_members_only_reason(self):
        self.job["status"] = "pending"
        self.assertEqual(self.refresh().text(), "pending")
        self.assertEqual(self.table.columnWidth(5), 96)

    def test_members_only_does_not_shrink_a_wider_status_column(self):
        self.table.setColumnWidth(5, 240)
        self.refresh()
        self.assertEqual(self.table.columnWidth(5), 240)

    def test_watch_duration_uses_a_small_second_line_only_for_completed_watches(self):
        self.job.update(source_kind="watch", status="completed", published_ts=1_700_000_000,
                        completed_ts=1_700_000_225)
        item = self.refresh()
        self.assertEqual(item.text(), "completed\n3p45s")
        self.assertIn("05:13:20 · 15/11/2023", item.toolTip())
        self.assertIn("05:17:05 · 15/11/2023", item.toolTip())
        self.assertEqual(self.table.rowHeight(0), 42)
        self.assertEqual(self.table.columnWidth(5), 96)
        for changed in (dict(source_kind="manual"), dict(status="rendered"), dict(status="uploading"),
                        dict(published_ts=None), dict(completed_ts=None), dict(published_ts=1_700_000_226)):
            with self.subTest(changed=changed), unittest.mock.patch.dict(self.job, changed):
                item = self.refresh()
                self.assertEqual(item.text(), self.job["status"])
                self.assertEqual(item.toolTip(), "")
                self.assertEqual(self.table.rowHeight(0), 34)

    def test_watch_duration_handles_seconds_and_hours(self):
        self.job.update(source_kind="watch", status="completed", published_ts=1_700_000_000)
        for seconds, label in ((0, "0s"), (45, "45s"), (60, "1p00s"), (3723, "1h02p03s")):
            self.job["completed_ts"] = self.job["published_ts"] + seconds
            self.assertEqual(self.refresh().text(), "completed\n" + label)


if __name__ == "__main__":
    unittest.main()
