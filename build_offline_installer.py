#!/usr/bin/env python3
"""Build a complete offline ZIP for ReviewVideo Pro V2 (new-machine installer).

The bundle includes:
  - app source (clean runtime files, no config/data/cookies/DB)
  - embeddable Python 3.13 runtime + every Python dependency in requirements.txt
    (except the huge NVIDIA CUDA libs -> Whisper runs on CPU in this slim build)
  - FFmpeg + FFprobe in bin/, Deno in system_data/js_engine/ and bin/
  - Windows launcher ReviewVideoPro_V2.exe (PyInstaller)
  - generated version.json (version + github_repo, no secrets)

Output: release_out/ReviewVideoPro_V2_Full_v<version>.zip
Upload that file to the GitHub Release created by build_release.py.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_release  # noqa: E402

BUILD_DIR = ROOT / "build_offline"
CACHE_DIR = BUILD_DIR / "cache"
STAGE_ROOT = BUILD_DIR / "stage"
APP_NAME = "ReviewVideoPro_V2"
APP_VERSION_FILE = "2.0.0"

PY_VERSION = "3.13.1"
PY_EMBED_NAME = f"python-{PY_VERSION}-embed-amd64.zip"
PY_EMBED_URL = f"https://www.python.org/ftp/python/{PY_VERSION}/{PY_EMBED_NAME}"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

INSTALL_GUIDE = """REVIEWVIDEO PRO V2 - HUONG DAN CAI DAT NHANH
==============================================
1. Giai nen toan bo file zip ra mot thu muc (VD: D:\\ReviewVideoPro_V2).
2. Mo thu muc, chay ReviewVideoPro_V2.exe.
3. Lan dau tool tu tao data/ va cau hinh mac dinh.
4. Vao tab "He Thong" de nhap API key, Cookie YouTube, API Sheet (neu dung).
5. Tu dong cap nhat: khi co ban moi tren GitHub Release, tool tu tai,
   kiem tra SHA-256, cap nhat code (giu nguyen config/data/runtime) va
   tu khoi dong lai. Neu dang chay job, tool cho job xong moi cap nhat.

Luu y:
- Goi nay KHONG chua config.json, cookie, API key hay database.
- Ban gop gon khong kem thu vien NVIDIA CUDA (Whisper chay CPU).
- May can Chrome (cho dang YouTube/TikTok), GPM Login / ExpressVPN neu dung.
"""


def _download(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"   (cache) {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
        return dest
    print(f"   Tai: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "ReviewVideoProV2-Builder/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as stream:
        shutil.copyfileobj(response, stream)
    os.replace(tmp, dest)
    return dest


def _run(cmd: list[str], cwd: Path | None = None, env: dict | None = None, timeout: int | None = None) -> None:
    printable = " ".join(str(c) for c in cmd)
    print(f"$ {printable}")
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"Lệnh thất bại (exit {result.returncode}): {printable}")


def _clean_env() -> dict:
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "PIP_REQUIRE_VIRTUALENV"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def _find_ffmpeg_dir() -> Path:
    override = os.environ.get("RVP_FFMPEG_DIR", "").strip()
    candidates = [Path(override)] if override else []
    exe = shutil.which("ffmpeg")
    if exe:
        candidates.append(Path(exe).resolve().parent)
    candidates.append(Path(r"C:\ffmpeg\bin"))
    for candidate in candidates:
        if (candidate / "ffmpeg.exe").is_file() and (candidate / "ffprobe.exe").is_file():
            return candidate
    raise RuntimeError("Không tìm thấy ffmpeg.exe + ffprobe.exe. Đặt biến RVP_FFMPEG_DIR hoặc cài FFmpeg.")


def _find_deno() -> Path:
    candidates = [ROOT / "system_data" / "js_engine" / "deno.exe"]
    exe = shutil.which("deno")
    if exe:
        candidates.append(Path(exe))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("Không tìm thấy deno.exe (system_data/js_engine/deno.exe).")


def _prepare_runtime(stage: Path) -> Path:
    runtime_dir = stage / "runtime" / "python"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    embed_zip = _download(PY_EMBED_URL, CACHE_DIR / PY_EMBED_NAME)
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(runtime_dir)

    pth_files = list(runtime_dir.glob("*._pth"))
    if not pth_files:
        raise RuntimeError("Không tìm thấy file ._pth trong Python embeddable.")
    pth = pth_files[0]
    existing = pth.read_text(encoding="utf-8", errors="ignore").splitlines()
    zip_line = next((ln.strip() for ln in existing if ln.strip().lower().endswith(".zip")), "python313.zip")
    pth.write_text(
        f"{zip_line}\r\n.\r\nLib\\site-packages\r\nimport site\r\n",
        encoding="utf-8",
    )
    python_exe = runtime_dir / "python.exe"
    if not python_exe.is_file():
        raise RuntimeError("Không tìm thấy python.exe sau khi giải nén Python embeddable.")

    get_pip = _download(GET_PIP_URL, CACHE_DIR / "get-pip.py")
    env = _clean_env()
    _run([str(python_exe), str(get_pip), "--no-warn-script-location"], cwd=runtime_dir, env=env, timeout=300)

    # Pin top-level packages to the versions currently installed/tested on this build machine.
    req_lines: list[str] = []
    skipped: list[str] = []
    for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^nvidia-(cublas|cudnn)", line, re.IGNORECASE):
            skipped.append(line)
            continue
        try:
            pinned = f"{line}=={importlib.metadata.version(line)}"
        except importlib.metadata.PackageNotFoundError:
            pinned = line
        req_lines.append(pinned)
    req_path = BUILD_DIR / "requirements-portable.txt"
    req_path.write_text("\n".join(req_lines) + "\n", encoding="utf-8")
    print("   Packages portable:", ", ".join(req_lines))
    if skipped:
        print("   Bỏ qua (gói gọn, không CUDA):", ", ".join(skipped))

    _run(
        [str(python_exe), "-m", "pip", "install", "--no-warn-script-location", "--prefer-binary", "-r", str(req_path)],
        cwd=runtime_dir, env=env, timeout=1800,
    )
    return python_exe


def _build_launcher() -> Path:
    try:
        import PyInstaller  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Cần cài PyInstaller trên máy build: pip install pyinstaller") from exc
    dist = BUILD_DIR / "pyinstaller_dist"
    work = BUILD_DIR / "pyinstaller_work"
    spec = BUILD_DIR / "pyinstaller_spec"
    for folder in (dist, work, spec):
        if folder.exists():
            shutil.rmtree(folder)
    env = _clean_env()
    _run(
        [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--clean", "--onefile", "--windowed",
            "--name", APP_NAME,
            "--icon", str(ROOT / "assets" / "app_icon.ico"),
            "--distpath", str(dist), "--workpath", str(work), "--specpath", str(spec),
            str(ROOT / "launcher_v2_exe.py"),
        ],
        cwd=ROOT, env=env, timeout=600,
    )
    exe = dist / f"{APP_NAME}.exe"
    if not exe.is_file():
        raise RuntimeError("PyInstaller không tạo được ReviewVideoPro_V2.exe.")
    return exe


def _test_stage(stage: Path, python_exe: Path) -> None:
    env = _clean_env()
    env["RVP_NO_UAC"] = "1"
    import_code = (
        "import PySide6, faster_whisper, cv2, yt_dlp, requests, websocket, yaml, edge_tts, "
        "gtts, scenedetect, selenium, PIL, numpy, certifi, curl_cffi, Cryptodome; "
        "print('PORTABLE_IMPORTS_OK')"
    )
    result = subprocess.run(
        [str(python_exe), "-c", import_code], cwd=str(stage), env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    print(result.stdout.strip())
    if result.returncode != 0 or "PORTABLE_IMPORTS_OK" not in result.stdout:
        raise RuntimeError(f"Kiểm tra import thư viện portable thất bại:\n{result.stdout}\n{result.stderr}")

    launcher = stage / f"{APP_NAME}.exe"
    result = subprocess.run(
        [str(launcher), "--self-test"], cwd=str(stage), env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    print(f"   Launcher self-test exit={result.returncode}")
    if result.returncode != 0:
        raise RuntimeError(f"Launcher self-test thất bại:\n{result.stdout}\n{result.stderr}")


def _clean_stage_after_test(stage: Path) -> None:
    data_dir = stage / "data"
    if data_dir.is_dir():
        for child in list(data_dir.iterdir()):
            if child.name in ("__init__.py", "bkt_db.py"):
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
    for name in ("config.json", "version.json.bak", "update_success.json"):
        try:
            (stage / name).unlink()
        except OSError:
            pass
    for cache_profile in (stage / "core" / "hardware_profile.json", stage / "hardware_profile.json"):
        try:
            cache_profile.unlink()
        except OSError:
            pass
    for name in ("temp", "output", "output_v2", "update_download", "update_backup", "update_success.json"):
        target = stage / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            try:
                target.unlink()
            except OSError:
                pass
    system_data = stage / "system_data"
    if system_data.is_dir():
        for child in list(system_data.iterdir()):
            if child.name == "js_engine" and child.is_dir():
                for sub in list(child.iterdir()):
                    if sub.name.lower() != "deno.exe":
                        if sub.is_dir():
                            shutil.rmtree(sub, ignore_errors=True)
                        else:
                            try:
                                sub.unlink()
                            except OSError:
                                pass
            else:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    try:
                        child.unlink()
                    except OSError:
                        pass
    for cache in stage.rglob("__pycache__"):
        if "runtime" in [p.lower() for p in cache.relative_to(stage).parts]:
            continue
        shutil.rmtree(cache, ignore_errors=True)


def _bundle_included(rel: Path) -> bool:
    parts = [p.lower() for p in rel.parts]
    if not parts:
        return False
    first = parts[0]
    posix = rel.as_posix()
    if rel.name.lower() == "hardware_profile.json":
        return False
    if first == "config.json":
        return False
    if first == "data":
        return posix in ("data/__init__.py", "data/bkt_db.py")
    if first in ("temp", "output", "output_v2", "update_download", "update_backup"):
        return False
    if first == "system_data":
        return posix == "system_data/js_engine/deno.exe"
    if first == "bin":
        return posix in ("bin/ffmpeg.exe", "bin/ffprobe.exe", "bin/deno.exe")
    if "__pycache__" in parts and first != "runtime":
        return False
    if rel.suffix.lower() in (".log", ".tmp", ".db", ".db-wal", ".db-shm", ".cookie", ".cookies"):
        return False
    if posix in ("update_success.json", "youtube_cookies.txt", "hardware_profile.json", "v2_settings.json"):
        return False
    return True


def _zip_bundle(stage: Path, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    count = 0
    total_bytes = 0
    print(f"📦 Đang nén bundle: {out_path.name} ...")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        for path in sorted(stage.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(stage)
            if not _bundle_included(rel):
                continue
            zf.write(path, arcname=f"{APP_NAME}/{rel.as_posix()}")
            count += 1
            total_bytes += path.stat().st_size
    print(f"   Đã nén {count} file, dữ liệu gốc {total_bytes / 1024 / 1024:.1f} MB -> zip {out_path.stat().st_size / 1024 / 1024:.1f} MB")
    return out_path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_offline(version: str, repo: str) -> Path:
    ver = version.strip().lstrip("vV")
    if not re.fullmatch(r"\d+(\.\d+){1,3}", ver):
        raise ValueError(f"Phiên bản không hợp lệ: {version!r}")

    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    stage = STAGE_ROOT / APP_NAME
    stage.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Chuẩn bị Python embeddable + thư viện...")
    python_exe = _prepare_runtime(stage)

    print("[2/7] Sao chép source app (không config/data/cookie)...")
    entries = build_release.iter_app_files()
    build_release.validate_entries(entries)
    for arc, source in entries:
        dest = stage / arc
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    (stage / "version.json").write_text(build_release.version_metadata(ver, repo), encoding="utf-8")

    print("[3/7] Sao chép FFmpeg/FFprobe + Deno...")
    ffmpeg_dir = _find_ffmpeg_dir()
    bin_dir = stage / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ffmpeg.exe", "ffprobe.exe"):
        shutil.copy2(ffmpeg_dir / name, bin_dir / name)
    deno_src = _find_deno()
    shutil.copy2(deno_src, bin_dir / "deno.exe")
    deno_dst = stage / "system_data" / "js_engine" / "deno.exe"
    deno_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(deno_src, deno_dst)

    print("[4/7] Build launcher ReviewVideoPro_V2.exe...")
    launcher = _build_launcher()
    shutil.copy2(launcher, stage / f"{APP_NAME}.exe")
    (stage / "HUONG_DAN_CAI_DAT.txt").write_text(INSTALL_GUIDE, encoding="utf-8")

    print("[5/7] Kiểm tra bundle portable (import thư viện + launcher self-test)...")
    _test_stage(stage, python_exe)
    _clean_stage_after_test(stage)

    print("[6/7] Dọn file rác và nén ZIP...")
    out_path = ROOT / "release_out" / f"{APP_NAME}_Full_v{ver}.zip"
    _zip_bundle(stage, out_path)

    size = out_path.stat().st_size
    print("[7/7] Hoàn tất!")
    print(f"✅ Bundle offline: {out_path}")
    print(f"   Dung lượng: {size / 1024 / 1024:.1f} MB")
    print(f"   SHA-256   : {_sha256_file(out_path)}")
    if size >= 2 * 1024 ** 3:
        raise RuntimeError(
            "Bundle vượt quá giới hạn 2GB/asset của GitHub Releases. Cần chia nhỏ hoặc bỏ bớt thành phần."
        )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Đóng gói bản cài đặt offline đầy đủ ReviewVideo Pro V2")
    parser.add_argument("--version", default=APP_VERSION_FILE, help="Phiên bản (VD: 2.0.0)")
    parser.add_argument("--repo", default=build_release.DEFAULT_REPO, help="Repo GitHub cho tự cập nhật")
    args = parser.parse_args()
    build_offline(args.version, args.repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
