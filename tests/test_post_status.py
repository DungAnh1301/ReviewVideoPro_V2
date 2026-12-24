# -*- coding: utf-8 -*-
"""Unit tests for per-nick "đã đăng hôm nay" status + manifest upload timestamps.

Only temp dirs / temp SQLite DB are used; production data is never opened or modified.
Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import post_status as ps  # noqa: E402
from core.v2_auto_uploader import _record_uploaded_part_index  # noqa: E402
from data.bkt_db import BKTDatabase  # noqa: E402


def _set_mtime(path: Path, dt: datetime) -> None:
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


class PostStatusTestBase(unittest.TestCase):
    def setUp(self):
        ps.clear_manifest_cache()
        self._tmp = tempfile.TemporaryDirectory(prefix="rvp_post_status_")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(ps.clear_manifest_cache)

    def make_job_dir(self, name: str, manifest: dict) -> Path:
        d = self.tmp / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return d


class TestManifestRead(PostStatusTestBase):
    def test_legacy_manifest_without_timestamps_uses_file_mtime_utc(self):
        today = date(2026, 12, 21)
        d = self.make_job_dir("job1", {"job_id": 11, "total_parts": 2, "uploaded_parts": [1, 2]})
        _set_mtime(d / "manifest.json", datetime(2026, 12, 21, 19, 59, 5, tzinfo=timezone.utc))
        info = ps.read_manifest_upload_info(d)
        self.assertEqual(info["uploaded_parts"], [1, 2])
        self.assertEqual(info["job_id"], 11)
        self.assertEqual(info["last_post_at"], datetime(2026, 12, 21, 19, 59, 5, tzinfo=timezone.utc))
        self.assertEqual(info["part_times"], {})

        st = ps.get_account_today_status(self._fake_db([{"id": 11, "account_id": 1, "output_dir": str(d)}]), 1, today=today)
        self.assertTrue(st["posted_today"])
        self.assertEqual(st["parts_today"], 2)
        self.assertEqual(st["job_ids_today"], [11])
        self.assertEqual(st["last_post_at"], datetime(2026, 12, 21, 19, 59, 5, tzinfo=timezone.utc))

    def test_explicit_part_timestamps_split_across_utc_midnight(self):
        today = date(2026, 12, 21)
        d = self.make_job_dir(
            "job2",
            {
                "job_id": 12,
                "total_parts": 2,
                "uploaded_parts": [1, 2],
                "uploaded_parts_at": {
                    "1": "2026-12-20 23:55:00+00:00",
                    "2": "2026-12-21 00:05:00+00:00",
                },
                "first_uploaded_at": "2026-12-20 23:55:00+00:00",
                "uploaded_at": "2026-12-21 00:05:00+00:00",
            },
        )
        info = ps.read_manifest_upload_info(d)
        self.assertEqual(info["part_times"][1], datetime(2026, 12, 20, 23, 55, tzinfo=timezone.utc))
        self.assertEqual(info["part_times"][2], datetime(2026, 12, 21, 0, 5, tzinfo=timezone.utc))
        self.assertEqual(info["last_post_at"], datetime(2026, 12, 21, 0, 5, tzinfo=timezone.utc))

        st = ps.get_account_today_status(self._fake_db([{"id": 12, "account_id": 1, "output_dir": str(d)}]), 1, today=today)
        self.assertTrue(st["posted_today"])
        self.assertEqual(st["parts_today"], 1)
        self.assertEqual(st["last_post_at"], datetime(2026, 12, 21, 0, 5, tzinfo=timezone.utc))

    def test_legacy_naive_timestamps_are_converted_from_local_to_utc(self):
        d = self.make_job_dir(
            "job_legacy",
            {
                "job_id": 31,
                "total_parts": 1,
                "uploaded_parts": [1],
                "uploaded_at": "2026-12-21 19:59:05",
                "uploaded_parts_at": {"1": "2026-12-21 19:59:05"},
            },
        )
        info = ps.read_manifest_upload_info(d)
        expected = datetime(2026, 12, 21, 19, 59, 5).astimezone().astimezone(timezone.utc)
        self.assertEqual(info["last_post_at"], expected)
        self.assertEqual(info["last_post_at"].tzinfo, timezone.utc)
        self.assertEqual(info["part_times"][1], expected)

    def test_zulu_suffix_and_timezone_offset_are_parsed_as_utc(self):
        d = self.make_job_dir(
            "job_z",
            {
                "job_id": 32,
                "total_parts": 2,
                "uploaded_parts": [1, 2],
                "uploaded_parts_at": {"1": "2026-12-21T08:00:00Z", "2": "2026-12-21T15:30:00+07:00"},
                "uploaded_at": "2026-12-21T15:30:00+07:00",
            },
        )
        info = ps.read_manifest_upload_info(d)
        self.assertEqual(info["part_times"][1], datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc))
        self.assertEqual(info["part_times"][2], datetime(2026, 12, 21, 8, 30, tzinfo=timezone.utc))
        self.assertEqual(info["last_post_at"], datetime(2026, 12, 21, 8, 30, tzinfo=timezone.utc))

    def test_empty_uploaded_parts_means_not_posted(self):
        today = date(2026, 12, 21)
        d = self.make_job_dir("job3", {"job_id": 13, "total_parts": 2, "uploaded_parts": []})
        st = ps.get_account_today_status(
            self._fake_db([{"id": 13, "account_id": 2, "status": "completed", "output_dir": str(d)}]), 2, today=today
        )
        self.assertFalse(st["posted_today"])
        self.assertIsNone(st["last_post_at_any"])
        self.assertEqual(ps.format_today_status_short(st), "⚪ Chưa đăng hôm nay")
        self.assertIn("CHƯA ĐĂNG", ps.format_today_status_tooltip(st, today=today))

    def test_yesterday_upload_is_not_counted_as_today(self):
        today = date(2026, 12, 21)
        d = self.make_job_dir(
            "job4",
            {
                "job_id": 14,
                "total_parts": 2,
                "uploaded_parts": [1, 2],
                "uploaded_at": "2026-12-20 22:00:00+00:00",
                "uploaded_parts_at": {"1": "2026-12-20 21:50:00+00:00", "2": "2026-12-20 22:00:00+00:00"},
            },
        )
        st = ps.get_account_today_status(self._fake_db([{"id": 14, "account_id": 3, "output_dir": str(d)}]), 3, today=today)
        self.assertFalse(st["posted_today"])
        self.assertEqual(st["last_post_at_any"], datetime(2026, 12, 20, 22, 0, tzinfo=timezone.utc))
        tip = ps.format_today_status_tooltip(st, today=today)
        self.assertIn("CHƯA ĐĂNG", tip)
        self.assertIn("20/12/2026 22:00 UTC", tip)

    def test_failed_job_with_partial_upload_still_counts_as_posted_today(self):
        today = date(2026, 12, 21)
        d = self.make_job_dir(
            "job5",
            {"job_id": 15, "total_parts": 2, "uploaded_parts": [1], "uploaded_at": "2026-12-21 09:15:00+00:00"},
        )
        st = ps.get_account_today_status(
            self._fake_db([{"id": 15, "account_id": 4, "status": "failed", "output_dir": str(d)}]), 4, today=today
        )
        self.assertTrue(st["posted_today"])
        self.assertEqual(st["parts_today"], 1)

    def test_missing_manifest_file_is_safe(self):
        st = ps.get_account_today_status(
            self._fake_db([{"id": 16, "account_id": 5, "output_dir": str(self.tmp / "no_such_dir")}]), 5,
            today=date(2026, 12, 21),
        )
        self.assertFalse(st["posted_today"])

    def test_manifest_cache_invalidates_when_file_changes(self):
        d = self.make_job_dir("job6", {"job_id": 17, "total_parts": 2, "uploaded_parts": []})
        info1 = ps.read_manifest_upload_info(d)
        self.assertEqual(info1["uploaded_parts"], [])
        time.sleep(0.02)
        (d / "manifest.json").write_text(
            json.dumps(
                {
                    "job_id": 17,
                    "total_parts": 2,
                    "uploaded_parts": [1],
                    "uploaded_at": "2026-12-21 10:00:00+00:00",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        info2 = ps.read_manifest_upload_info(d)
        self.assertEqual(info2["uploaded_parts"], [1])
        self.assertEqual(info2["last_post_at"], datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc))

    @staticmethod
    def _fake_db(jobs: list[dict]) -> "FakeDB":
        return FakeDB(jobs)


class FakeDB:
    def __init__(self, jobs: list[dict]):
        self._jobs = jobs

    def list_jobs(self, account_id=None, limit=200):
        return list(self._jobs)


class TestBatchStatus(PostStatusTestBase):
    def test_batch_status_with_real_temp_database(self):
        today = date(2026, 12, 21)
        self.addCleanup(gc.collect)
        db = BKTDatabase(self.tmp / "test_bkt.db")
        acc_posted = db.upsert_account(name="@posted_nick", gpm_profile_id="g1")
        acc_new = db.upsert_account(name="@new_nick", gpm_profile_id="g2")
        ch = db.upsert_channel(name="Test Channel", youtube_url="https://www.youtube.com/@test")
        db.assign_channel_to_account(acc_posted, ch)
        db.assign_channel_to_account(acc_new, ch)
        job1 = db.add_job(acc_posted, "https://www.youtube.com/watch?v=a", work_mode="review", channel_id=ch)
        job2 = db.add_job(acc_new, "https://www.youtube.com/watch?v=b", work_mode="review", channel_id=ch)

        out1 = self.make_job_dir(
            f"acc{acc_posted}/job_{job1}_a",
            {
                "job_id": job1,
                "account_id": acc_posted,
                "total_parts": 2,
                "uploaded_parts": [1, 2],
                "uploaded_at": "2026-12-21 19:59:05+00:00",
                "uploaded_parts_at": {"1": "2026-12-21 19:58:00+00:00", "2": "2026-12-21 19:59:05+00:00"},
            },
        )
        out2 = self.make_job_dir(
            f"acc{acc_new}/job_{job2}_b",
            {"job_id": job2, "account_id": acc_new, "total_parts": 2, "uploaded_parts": []},
        )
        db.update_job_stage(job1, "completed", output_dir=str(out1))
        db.update_job_stage(job2, "rendered", output_dir=str(out2))

        result = ps.get_accounts_today_status(db, [acc_posted, acc_new], today=today)
        self.assertTrue(result[acc_posted]["posted_today"])
        self.assertEqual(result[acc_posted]["parts_today"], 2)
        self.assertEqual(result[acc_posted]["job_ids_today"], [job1])
        self.assertFalse(result[acc_new]["posted_today"])
        self.assertEqual(result[acc_new]["parts_today"], 0)

        db.delete_job(job1)
        ps.clear_manifest_cache()
        result2 = ps.get_accounts_today_status(db, [acc_posted, acc_new], today=today)
        self.assertFalse(result2[acc_posted]["posted_today"])

    def test_unknown_account_ids_return_not_posted_defaults(self):
        res = ps.get_accounts_today_status(FakeDB([]), [9, 10], today=date(2026, 12, 21))
        self.assertEqual(set(res.keys()), {9, 10})
        self.assertFalse(res[9]["posted_today"])
        self.assertFalse(res[10]["posted_today"])

    def test_invalid_account_ids_are_ignored(self):
        res = ps.get_accounts_today_status(FakeDB([]), [0, -1, 5], today=date(2026, 12, 21))
        self.assertEqual(list(res.keys()), [5])


class TestManifestTimestampRecording(PostStatusTestBase):
    def test_record_uploaded_part_index_adds_timestamps_and_preserves_fields(self):
        d = self.make_job_dir("rec", {"job_id": 21, "account_id": 2, "total_parts": 2, "parts": ["a.mp4", "b.mp4"]})
        mp = d / "manifest.json"
        _record_uploaded_part_index(mp, 1)
        data1 = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(data1["uploaded_parts"], [1])
        self.assertIn("1", data1["uploaded_parts_at"])
        self.assertTrue(data1["uploaded_parts_at"]["1"].endswith("+00:00"))
        self.assertEqual(data1["first_uploaded_at"], data1["uploaded_parts_at"]["1"])
        self.assertEqual(data1["uploaded_at"], data1["uploaded_parts_at"]["1"])
        self.assertEqual(data1["job_id"], 21)
        self.assertEqual(data1["parts"], ["a.mp4", "b.mp4"])

        time.sleep(0.02)
        _record_uploaded_part_index(mp, 2)
        data2 = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(data2["uploaded_parts"], [1, 2])
        self.assertEqual(set(data2["uploaded_parts_at"].keys()), {"1", "2"})
        self.assertEqual(data2["first_uploaded_at"], data1["first_uploaded_at"])
        self.assertGreaterEqual(data2["uploaded_at"], data1["uploaded_at"])
        # Idempotent: ghi lại Part đã có không nhân đôi index
        _record_uploaded_part_index(mp, 2)
        data3 = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(data3["uploaded_parts"], [1, 2])

    def test_record_with_none_manifest_is_noop(self):
        _record_uploaded_part_index(None, 1)  # must not raise

    def test_record_creates_manifest_when_missing(self):
        mp = self.tmp / "fresh" / "manifest.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        _record_uploaded_part_index(mp, 3)
        data = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(data["uploaded_parts"], [3])
        self.assertIn("3", data["uploaded_parts_at"])


class TestFormatting(unittest.TestCase):
    def test_format_short_posted(self):
        st = {
            "posted_today": True,
            "last_post_at": datetime(2026, 12, 21, 19, 59, 5, tzinfo=timezone.utc),
            "parts_today": 2,
            "job_ids_today": [6],
        }
        self.assertEqual(ps.format_today_status_short(st), "✅ Đã đăng · 19:59 UTC (2 Part)")
        tip = ps.format_today_status_tooltip(st, today=date(2026, 12, 21))
        self.assertIn("21/12/2026", tip)
        self.assertIn("UTC+0", tip)
        self.assertIn("19:59:05 UTC", tip)
        self.assertIn("2 Part", tip)
        self.assertIn("#6", tip)
        line = ps.format_confirm_line("emily.carter326", st)
        self.assertIn("emily.carter326", line)
        self.assertIn("19:59 UTC", line)
        self.assertIn("2 Part", line)

    def test_now_utc_is_timezone_aware_utc(self):
        n = ps.now_utc()
        self.assertEqual(n.tzinfo, timezone.utc)
        self.assertEqual(n.utcoffset().total_seconds(), 0)

    def test_format_short_not_posted(self):
        st = {"posted_today": False, "last_post_at": None, "parts_today": 0}
        self.assertEqual(ps.format_today_status_short(st), "⚪ Chưa đăng hôm nay")
        tip = ps.format_today_status_tooltip(st, today=date(2026, 12, 21))
        self.assertIn("CHƯA ĐĂNG", tip)
        self.assertNotIn("Lần đăng gần nhất", tip)


if __name__ == "__main__":
    unittest.main(verbosity=2)
