# -*- coding: utf-8 -*-
"""Offline tests for V2 auto-update (mocks/temp dirs only; never touches production data)."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from core import update_manager, updater
import build_release


class _FakeResponse:
    def __init__(self, data: bytes):
        self._bio = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, size: int = -1) -> bytes:
        return self._bio.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class UpdateManagerTests(unittest.TestCase):
    def test_version_comparison(self):
        self.assertTrue(update_manager.is_newer("2.0.1", "2.0.0"))
        self.assertTrue(update_manager.is_newer("2.1", "2.0.9"))
        self.assertFalse(update_manager.is_newer("2.0.0", "2.0.0"))
        self.assertFalse(update_manager.is_newer("1.9.9", "2.0.0"))
        self.assertEqual(update_manager._version_tuple("v2.0.1-beta"), (2, 0, 1))

    def test_check_for_update_available_and_latest(self):
        release = {
            "html_url": "https://github.com/DungAnh1301/ReviewVideoPro_V2/releases/tag/v2.0.1",
            "body": "fix bug",
            "assets": [
                {"name": "latest.json", "browser_download_url": "https://example.test/latest.json"},
                {"name": "ReviewVideoPro_V2_v2.0.1.zip", "browser_download_url": "https://example.test/pkg.zip"},
            ],
        }
        manifest = {
            "version": "2.0.1",
            "package": "ReviewVideoPro_V2_v2.0.1.zip",
            "sha256": "abc",
            "size": 123,
        }

        def fake_read(url: str) -> bytes:
            if url.endswith("/releases/latest"):
                return json.dumps(release).encode("utf-8")
            if url.endswith("/latest.json"):
                return json.dumps(manifest).encode("utf-8")
            raise AssertionError(url)

        with patch.object(update_manager, "_read_url", side_effect=fake_read), \
                patch.object(update_manager, "current_version", return_value="2.0.0"):
            result = update_manager.check_for_update()
        self.assertTrue(result["available"])
        self.assertEqual(result["download_url"], "https://example.test/pkg.zip")
        self.assertEqual(result["release_notes"], "fix bug")
        self.assertEqual(result["current_version"], "2.0.0")

        with patch.object(update_manager, "_read_url", side_effect=fake_read), \
                patch.object(update_manager, "current_version", return_value="2.0.1"):
            result = update_manager.check_for_update()
        self.assertFalse(result["available"])

    def test_check_for_update_missing_manifest(self):
        release = {
            "html_url": "https://example.test/release",
            "body": "",
            "assets": [],
        }
        with patch.object(update_manager, "_read_url", return_value=json.dumps(release).encode("utf-8")), \
                patch.object(update_manager, "current_version", return_value="2.0.0"):
            with self.assertRaises(RuntimeError):
                update_manager.check_for_update()

    def test_download_update_checksum_ok_and_bad(self):
        payload = b"zip-content-" * 512
        digest = hashlib.sha256(payload).hexdigest()
        manifest = {
            "package": "ReviewVideoPro_V2_v2.0.1.zip",
            "download_url": "https://example.test/pkg.zip",
            "size": len(payload),
            "sha256": digest,
        }
        with tempfile.TemporaryDirectory() as tmp:
            progress_calls = []
            with patch.object(update_manager, "app_root", return_value=Path(tmp)), \
                    patch.object(update_manager, "urlopen", return_value=_FakeResponse(payload)):
                pkg = update_manager.download_update(
                    manifest, progress=lambda done, total: progress_calls.append((done, total))
                )
            self.assertTrue(pkg.is_file())
            self.assertEqual(pkg.read_bytes(), payload)
            self.assertTrue(progress_calls)
            self.assertEqual(progress_calls[-1], (len(payload), len(payload)))

            bad_manifest = dict(manifest, sha256="0" * 64)
            target = Path(tmp) / "update_download" / manifest["package"]
            target.unlink(missing_ok=True)
            with patch.object(update_manager, "app_root", return_value=Path(tmp)), \
                    patch.object(update_manager, "urlopen", return_value=_FakeResponse(payload)):
                with self.assertRaises(RuntimeError):
                    update_manager.download_update(bad_manifest, attempts=1)
            self.assertFalse(target.exists())

    def test_read_url_retries_transient_connection_drop(self):
        calls = []

        def fake_urlopen(*_args, **_kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionResetError("transient")
            return _FakeResponse(b'{"ok": true}')

        with patch.object(update_manager, "urlopen", side_effect=fake_urlopen), \
                patch.object(update_manager.time, "sleep"):
            data = update_manager._read_url("https://example.test/release")
        self.assertEqual(data, b'{"ok": true}')
        self.assertEqual(len(calls), 2)

    def test_download_update_retries_transient_connection_drop(self):
        payload = b"retry-ok"
        manifest = {
            "package": "pkg.zip",
            "download_url": "https://example.test/pkg.zip",
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        calls = []

        def fake_urlopen(*_args, **_kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionResetError("transient")
            return _FakeResponse(payload)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(update_manager, "app_root", return_value=Path(tmp)), \
                    patch.object(update_manager, "urlopen", side_effect=fake_urlopen), \
                    patch.object(update_manager.time, "sleep"):
                pkg = update_manager.download_update(manifest)
            self.assertEqual(pkg.read_bytes(), payload)
            self.assertEqual(len(calls), 2)


class UpdaterTests(unittest.TestCase):
    def _make_zip(self, path: Path, entries: dict[str, bytes]) -> None:
        with zipfile.ZipFile(path, "w") as zf:
            for name, data in entries.items():
                zf.writestr(name, data)

    def test_safe_members_blocks_traversal_and_skips_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.zip"
            self._make_zip(bad, {"../evil.txt": b"x"})
            with zipfile.ZipFile(bad, "r") as zf:
                with self.assertRaises(RuntimeError):
                    updater.safe_members(zf)

            good = Path(tmp) / "good.zip"
            self._make_zip(good, {
                "app_v2.py": b"new",
                "config.json": b"hack",
                "data/evil.txt": b"hack",
                "runtime/evil.txt": b"hack",
                "output/evil.txt": b"hack",
            })
            with zipfile.ZipFile(good, "r") as zf:
                names = [rel.as_posix() for _info, rel in updater.safe_members(zf)]
            self.assertEqual(names, ["app_v2.py"])

    def test_apply_update_replaces_code_keeps_user_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core").mkdir(parents=True)
            (root / "data").mkdir()
            (root / "runtime").mkdir()
            (root / "core" / "updater.py").write_text("# placeholder", encoding="utf-8")
            (root / "app_v2.py").write_text("old code", encoding="utf-8")
            (root / "config.json").write_text('{"api_key": "user-secret"}', encoding="utf-8")
            (root / "data" / "bkt_studio.db").write_bytes(b"user-db-bytes")
            (root / "runtime" / "keep.txt").write_text("keep", encoding="utf-8")

            pkg = root / "pkg.zip"
            self._make_zip(pkg, {
                "app_v2.py": b"new code",
                "version.json": b'{"version": "2.0.1"}',
                "config.json": b'{"api_key": "hacked"}',
                "data/bkt_studio.db": b"hacked-db",
                "data/evil.txt": b"evil",
                "runtime/keep.txt": b"overwritten",
            })

            fake_file = root / "core" / "updater.py"
            with patch.object(updater, "__file__", str(fake_file)), \
                    patch.object(updater, "wait_for_process"), \
                    patch.object(updater, "_restart_app") as restart_mock, \
                    patch.object(updater, "_console_python", return_value=root / "missing-python.exe"):
                updater.apply_update(pkg, "2.0.1", pid=0)

            self.assertEqual((root / "app_v2.py").read_text(encoding="utf-8"), "new code")
            self.assertEqual(json.loads((root / "version.json").read_text(encoding="utf-8"))["version"], "2.0.1")
            self.assertEqual((root / "config.json").read_text(encoding="utf-8"), '{"api_key": "user-secret"}')
            self.assertEqual((root / "data" / "bkt_studio.db").read_bytes(), b"user-db-bytes")
            self.assertFalse((root / "data" / "evil.txt").exists())
            self.assertEqual((root / "runtime" / "keep.txt").read_text(encoding="utf-8"), "keep")
            self.assertTrue((root / "update_success.json").is_file())
            backups = list((root / "update_backup").glob("before_2.0.1_*/app_v2.py"))
            self.assertTrue(backups)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "old code")
            restart_mock.assert_called_once_with(root)


class PackagingRulesTests(unittest.TestCase):
    def test_release_files_exclude_secrets_and_include_required_modules(self):
        entries = build_release.iter_app_files()
        build_release.validate_entries(entries)
        arcs = {arc for arc, _path in entries}
        self.assertIn("app_v2.py", arcs)
        self.assertIn("core/updater.py", arcs)
        self.assertIn("core/update_manager.py", arcs)
        self.assertIn("core/bkt_db.py", arcs)
        self.assertIn("core/vps_client.py", arcs)
        self.assertIn("data/__init__.py", arcs)
        self.assertIn("data/bkt_db.py", arcs)
        self.assertIn("assets/color_grading_sample.mp4", arcs)
        self.assertNotIn("config.json", arcs)
        self.assertNotIn("version.json", arcs)
        self.assertFalse(any(arc.startswith("data/bkt_studio.db") for arc in arcs))
        self.assertFalse(any(arc.startswith("core/cache/") for arc in arcs))
        self.assertFalse(any("youtube_cookies" in arc for arc in arcs))
        self.assertFalse(any(arc.endswith(".log") for arc in arcs))


if __name__ == "__main__":
    unittest.main()
