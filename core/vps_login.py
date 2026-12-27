"""Keep one Convitcon login per installation, protected by the current Windows user."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def _dpapi(payload: bytes, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise OSError("Windows DPAPI is unavailable")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    transform = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    transform.argtypes = [
        ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob), ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_Blob),
    ]
    transform.restype = ctypes.c_int
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(payload)
    source = _Blob(len(payload), ctypes.addressof(buffer))
    result = _Blob()
    # CRYPTPROTECT_UI_FORBIDDEN keeps unattended startup free of Windows prompts.
    if not transform(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.memset(result.data, 0, result.size)
        kernel32.LocalFree(result.data)


def save_login(path: Path, username: str, password: str) -> None:
    payload = json.dumps({"username": username, "password": password}).encode("utf-8")
    protected = _dpapi(payload, decrypt=False)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(protected)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_login(path: Path) -> tuple[str, str]:
    data = json.loads(_dpapi(path.read_bytes(), decrypt=True))
    if not isinstance(data, dict) or not all(
        isinstance(data.get(key), str) and data[key].strip() for key in ("username", "password")
    ):
        raise ValueError("Invalid saved Convitcon login")
    return data["username"], data["password"]
