"""Lightweight native Windows GUI launcher for ReviewVideo Pro V2 (mirrors V1's proven launcher_exe.py)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _msg_error(title: str, text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
    except Exception:
        pass


def _find_project_root() -> Path | None:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "app_v2.py").is_file():
            return exe_dir
    here = Path(__file__).resolve().parent
    if (here / "app_v2.py").is_file():
        return here
    dev_root = Path(r"E:\ReviewVideoPro_V2")
    if (dev_root / "app_v2.py").is_file():
        return dev_root
    return None


def _resolve_python(root: Path, need_console: bool = False) -> str:
    exe_name = "python.exe" if need_console else "pythonw.exe"
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates = [
        root / "runtime" / "venv" / "Scripts" / exe_name,
        root / "runtime" / "python" / exe_name,
        Path(r"E:\reviewVideo\runtime\venv\Scripts") / exe_name,
        local_app / "Programs" / "Python" / "Python313" / exe_name,
        local_app / "Programs" / "Python" / "Python312" / exe_name,
        local_app / "Programs" / "Python" / "Python311" / exe_name,
        Path(shutil.which("python" if need_console else "pythonw") or ""),
        Path(shutil.which("python") or ""),
    ]
    for c in candidates:
        if not c or not str(c) or not c.is_file():
            continue
        p_str = str(c)
        py_check = p_str[:-5] + ".exe" if p_str.lower().endswith("pythonw.exe") and os.path.isfile(p_str[:-5] + ".exe") else p_str
        try:
            r = subprocess.run(
                [py_check, "-c", "import PySide6"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            if r.returncode == 0:
                return py_check if need_console else p_str
        except Exception:
            continue
    return ""


def main() -> int:
    root = _find_project_root()
    if not root:
        _msg_error("ReviewVideo Pro V2", "Không tìm thấy file app_v2.py cạnh ReviewVideoPro_V2.exe.")
        return 1

    args = sys.argv[1:]
    is_self_test = "--self-test" in args
    py_exe = _resolve_python(root, need_console=is_self_test)
    if not py_exe:
        _msg_error(
            "ReviewVideo Pro V2",
            "Không tìm thấy môi trường Python có cài đặt PySide6 trên máy!",
        )
        return 1

    env = os.environ.copy()
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    user_prof = Path(os.environ.get("USERPROFILE", ""))
    extra_bins = [
        str(root / "bin"),
        str(root / "system_data"),
        r"E:\reviewVideo\system_data",
        str(local_app / "Microsoft" / "WinGet" / "Links"),
        str(user_prof / ".deno" / "bin"),
        r"C:\Program Files\nodejs",
        str(Path(os.environ.get("APPDATA", "")) / "npm"),
    ]
    env["PATH"] = ";".join(extra_bins) + ";" + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"

    cflags = 0x08000000 if os.name == "nt" else 0
    cmd = [py_exe, str(root / "app_v2.py"), *args]
    if is_self_test:
        res = subprocess.run(cmd, cwd=str(root), env=env, creationflags=cflags)
        return int(res.returncode)

    subprocess.Popen(cmd, cwd=str(root), env=env, creationflags=cflags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
