"""Local, reusable backgrounds and transparent frames imported into Review V2."""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from core.config_manager import DATA_DIR


LIBRARY_DIR = (Path(sys.executable).parent / "data" if getattr(sys, "frozen", False) else DATA_DIR) / "canvas_library"
BACKGROUND_GROUP = "Nền của tôi"
_FILENAME = re.compile(r"(bg|frame)_([0-9a-f]{32})_([^/\\:]+)\.png")


def is_background(key: str) -> bool:
    return key.startswith("bg_") and bool(_FILENAME.fullmatch(key))


def asset_label(key: str) -> str:
    match = _FILENAME.fullmatch(key)
    return match.group(3) if match else "Ảnh đã nhập"


def library_files() -> list[str]:
    if not LIBRARY_DIR.is_dir():
        return []
    keys = [p.name for p in LIBRARY_DIR.glob("*.png") if _FILENAME.fullmatch(p.name) and p.is_file()]
    return sorted(keys, key=lambda key: asset_label(key).casefold())


def import_image(source: str | Path) -> str:
    """Copy once by content. Only publish a complete, upright PNG to the gallery."""
    path = Path(source)
    raw = path.read_bytes()
    digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    for existing in LIBRARY_DIR.glob(f"*_{digest}_*.png"):
        if _FILENAME.fullmatch(existing.name) and existing.is_file():
            return existing.name

    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as opened:
        if getattr(opened, "is_animated", False):
            raise ValueError("Hãy chọn ảnh tĩnh.")
        image = ImageOps.exif_transpose(opened).convert("RGBA")
    low, high = image.getchannel("A").getextrema()
    if high == 0:
        raise ValueError("Ảnh trong suốt hoàn toàn.")
    kind = "frame" if low < 255 else "bg"
    if kind == "bg":
        image = image.convert("RGB")
    name = path.stem[:70].strip() or "Ảnh"
    destination = LIBRARY_DIR / f"{kind}_{digest}_{name}.png"
    with tempfile.NamedTemporaryFile(dir=LIBRARY_DIR, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        image.save(temporary, "PNG", compress_level=2)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination.name


def load_image(key: str, width: int, height: int, *, frame: bool = False) -> Image.Image:
    match = _FILENAME.fullmatch(key)
    if not match or match.group(1) != ("frame" if frame else "bg"):
        raise ValueError("Mã ảnh trong thư viện không hợp lệ.")
    try:
        with Image.open(LIBRARY_DIR / key) as image:
            size = (width, height)
            if frame:
                # Keep all four edges, even when the channel uses a different canvas ratio.
                return image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
            return ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.LANCZOS)
    except OSError as exc:
        raise OSError(f"Không đọc được ảnh ‘{asset_label(key)}’. Hãy thêm lại ảnh ở Khung/HDR.") from exc
