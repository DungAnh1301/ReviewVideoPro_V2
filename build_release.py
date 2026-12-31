#!/usr/bin/env python3
"""ReviewVideo Pro V2 - GitHub Release Packager.

Usage:
    python build_release.py --version 2.0.0 --notes "Ban dau V2"
    python build_release.py --version 2.0.1 --notes "..." --publish

Outputs into ``release_out/``:
    1. ReviewVideoPro_V2_v<version>.zip  (clean app code only; never config/data/cookie/DB)
    2. latest.json                       (manifest with version, package name, SHA-256, notes)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "release_out"
DEFAULT_REPO = "DungAnh1301/ReviewVideoPro_V2"

INCLUDE_FILES = [
    "app_v2.py",
    "launcher_v2_exe.py",
    "requirements.txt",
    "README.md",
    "HOWTO_API_SHEET.md",
    "google_apps_script_sync.gs",
    "CHAY_V2_DEBUG.bat",
    "version.example.json",
]
INCLUDE_EXTRA_FILES = [
    "data/__init__.py",
    "data/bkt_db.py",
]
INCLUDE_DIRS = [
    "core",
    "review_engine",
    "studios",
    "forms",
    "assets",
    "vendor",
    "luts",
]
EXCLUDE_DIR_NAMES = {
    "__pycache__", ".git", ".pytest_cache", "data", "temp", "output", "output_v2",
    "runtime", "release_out", "build_offline", "build_v2", "build", "dist",
    "update_backup", "update_download", "system_data", "tests", "cache",
}
EXCLUDE_FILE_NAMES = {
    "config.json", "config.json.bak", "hardware_profile.json", "youtube_cookies.txt",
    ".env", "v2_settings.json", "bkt_studio.db", "published_titles_history.json",
}
EXCLUDE_EXTS = {".pyc", ".pyo", ".log", ".tmp", ".db", ".sqlite", ".sqlite3", ".zip", ".bak"}
SECRET_CONTENT_PATTERNS = [
    re.compile(r"AKfycb[A-Za-z0-9_\-]{10,}"),
    re.compile(r"script\.google\.com/macros/s/[A-Za-z0-9_\-]{10,}"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_app_files() -> list[tuple[str, Path]]:
    """Return (archive_name, source_path) for every clean runtime file needed by the app."""
    entries: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def add(arc: str, path: Path) -> None:
        if arc in seen or not path.is_file():
            return
        entries.append((arc, path))
        seen.add(arc)

    for name in INCLUDE_FILES:
        add(name, ROOT / name)
    for name in INCLUDE_EXTRA_FILES:
        add(name, ROOT / name)
    for dirname in INCLUDE_DIRS:
        base = ROOT / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
                continue
            if path.name.lower() in EXCLUDE_FILE_NAMES or path.suffix.lower() in EXCLUDE_EXTS:
                continue
            add(rel.as_posix(), path)
    return entries


def validate_entries(entries: list[tuple[str, Path]]) -> None:
    for arc, path in entries:
        low = arc.lower()
        parts = [part.lower() for part in Path(arc).parts]
        if arc not in INCLUDE_EXTRA_FILES and any(part in EXCLUDE_DIR_NAMES for part in parts):
            raise RuntimeError(f"File không được phép đóng gói: {arc}")
        if path.name.lower() in EXCLUDE_FILE_NAMES or path.suffix.lower() in EXCLUDE_EXTS:
            raise RuntimeError(f"File nhạy cảm/không hợp lệ trong gói: {arc}")
        if low.endswith("config.json") or low.endswith("version.json"):
            raise RuntimeError(f"Không được đóng gói file cấu hình: {arc}")
        if path.stat().st_size > 2_000_000 or path.suffix.lower() not in (
            ".py", ".json", ".md", ".txt", ".gs", ".bat", ".toml", ".yaml", ".yml", ".css", ".js"
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern in SECRET_CONTENT_PATTERNS:
            if pattern.search(text):
                raise RuntimeError(f"Phát hiện nội dung nhạy cảm trong {arc}; dừng đóng gói.")


def version_metadata(version: str, repo: str) -> str:
    return json.dumps({"version": version, "github_repo": repo}, ensure_ascii=False, indent=2) + "\n"


def language_update_files() -> list[tuple[str, Path]]:
    """Older updaters preserve runtime/ and vendor/ and do not install new requirements."""
    files = []
    for name in ("langdetect", "six"):
        package = distribution(name)
        for item in package.files or ():
            arc = item.as_posix()
            if item.name in {"LICENSE", "NOTICE"}:
                arc = f"licenses/{name}/{item.name}"
            elif not (arc == "six.py" or arc == "langdetect/utils/messages.properties"
                      or re.fullmatch(r"langdetect/(?:utils/)?\w+\.py", arc)
                      or re.fullmatch(r"langdetect/profiles/[a-z-]+", arc)):
                continue
            files.append((arc, Path(item.locate())))
    required = {"six.py", "langdetect/detector_factory.py", "langdetect/utils/messages.properties",
                "langdetect/profiles/fr", "langdetect/profiles/vi", "licenses/six/LICENSE",
                "licenses/langdetect/LICENSE", "licenses/langdetect/NOTICE"}
    missing = required - {arc for arc, path in files if path.is_file()}
    if missing:
        raise RuntimeError(f"Thiếu tệp nhận diện ngôn ngữ trong gói cập nhật: {sorted(missing)}")
    return files


def build_release(version: str, notes: str = "", repo: str = DEFAULT_REPO) -> tuple[Path, Path]:
    ver = version.strip().lstrip("vV")
    if not re.fullmatch(r"\d+(\.\d+){1,3}", ver):
        raise ValueError(f"Phiên bản không hợp lệ: {version!r}")

    entries = iter_app_files() + language_update_files()
    validate_entries(entries)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pkg_name = f"ReviewVideoPro_V2_v{ver}.zip"
    pkg_path = OUT_DIR / pkg_name
    added = 0
    with zipfile.ZipFile(pkg_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arc, source in entries:
            zf.write(source, arcname=arc)
            added += 1
        zf.writestr("version.json", version_metadata(ver, repo))
        added += 1

    manifest = {
        "version": ver,
        "package": pkg_name,
        "size": pkg_path.stat().st_size,
        "sha256": sha256_file(pkg_path),
        "notes": notes.strip() or f"Phiên bản ReviewVideo Pro V2 v{ver}",
        "released_at": datetime.now().isoformat(timespec="seconds"),
        "runtime_update": False,
    }
    manifest_path = OUT_DIR / "latest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"✅ Đã đóng gói ReviewVideo Pro V2 v{ver} ({added} files, {pkg_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"   📦 Gói ZIP  : {pkg_path}")
    print(f"   🧾 Manifest : {manifest_path}")
    print(f"   🔐 SHA-256  : {manifest['sha256']}")
    return pkg_path, manifest_path


def publish_to_github(version: str, notes: str, assets: list[Path], repo: str) -> None:
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError("Chưa cài GitHub CLI (gh). Hãy upload thủ công các file trong release_out/ lên GitHub Releases.")
    ver = version.strip().lstrip("vV")
    tag = f"v{ver}"
    cmd = [
        gh, "release", "create", tag, *[str(a) for a in assets],
        "--repo", repo,
        "--title", f"ReviewVideo Pro V2 {tag}",
        "--notes", notes or f"Bản cập nhật ReviewVideo Pro V2 {tag}",
        "--latest",
    ]
    print(f"🚀 Đang phát hành {tag} lên GitHub ({repo})...")
    subprocess.run(cmd, check=True)
    print(f"✅ Đã phát hành: https://github.com/{repo}/releases/tag/{tag}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Đóng gói & phát hành ReviewVideo Pro V2 lên GitHub Releases")
    parser.add_argument("--version", required=True, help="Số phiên bản mới (VD: 2.0.0)")
    parser.add_argument("--notes", default="", help="Ghi chú thay đổi của bản cập nhật")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Repo GitHub (mặc định: DungAnh1301/ReviewVideoPro_V2)")
    parser.add_argument("--publish", action="store_true", help="Tự phát hành lên GitHub Release bằng gh CLI")
    parser.add_argument("--extra-asset", action="append", default=[], help="File đính kèm thêm khi --publish")
    args = parser.parse_args()
    pkg, manifest = build_release(args.version, args.notes, args.repo)
    if args.publish:
        assets = [pkg, manifest] + [Path(p) for p in args.extra_asset]
        publish_to_github(args.version, args.notes, assets, args.repo)
    else:
        print("\nBước tiếp theo: thêm --publish để tự tạo GitHub Release kèm 2 file trên.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
