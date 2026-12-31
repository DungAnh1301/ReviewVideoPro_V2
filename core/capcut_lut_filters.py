"""Trích & áp dụng bộ lọc màu CapCut PC (LUT 64³) trực tiếp trong ReviewVideoPro V2.

CapCut PC lưu các bộ lọc dạng "AmazingFeature_filter" / "AmazingFeature" trong
`%LOCALAPPDATA%\\CapCut\\User Data\\Cache\\effect\\<effect_id>\\<hash>\\...`
(hoặc trong file zip `*_tmp` cạnh đó nếu ảnh chưa được giải nén).

Mỗi bộ lọc có 1–2 ảnh LUT 512×512 (lưới 8×8 ô, mỗi ô 64×64 → LUT 64³):
  - `backlut.png` / `filter_bg.png`: LUT cho vùng nền (background)
  - `mattinglut.png` / `filter_skin.png`: LUT cho vùng da (CapCut dùng model
    `tt_skin_seg` tách mặt nạ da theo từng khung hình; nếu LUT da ≈ identity
    thì vùng da được giữ nguyên như "Trời trong xanh")

Module đọc trực tiếp ảnh LUT, giải mã thành bảng 64³, nội suy tam tuyến tính
(3D LUT) và mô phỏng lớp bảo vệ da (skin-protect) bằng heuristic màu da theo
YCbCr để blend giữa LUT nền và LUT da. Kết quả được bake vào `.cube` 33³
(qua `core.color_grading`) để FFmpeg `lut3d` render MP4 giống hệt preview.

Cấu hình trong `frame_sub`:
  - `capcut_filter`: effect_id của bộ lọc CapCut (vd "7661910111266409735" = "Trời trong xanh"), rỗng = không dùng
  - `capcut_filter_intensity`: 0..100 (mặc định 100)
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
LUT_OUT_DIR = ROOT_DIR / "data" / "capcut_luts"

LUT_GRID = 64  # CapCut 512×512 = 8×8 tile × 64×64 pixel

# Tên hiển thị dự phòng (lấy thêm từ draft CapCut khi quét được)
_BUILTIN_NAMES: dict[str, str] = {
    "7661910111266409735": "Trời trong xanh",
    "7426678351957332497": "4K",
    "7480476382338813239": "8K",
    "7278664241702244865": "Sống động",
    "7672686089445936391": "Sang trọng nhẹ nhàng",
    "7686007185922460948": "Mềm mại căng mọng",
    "7707492827076267265": "Thu dịu dàng",
    "7551029505054264629": "Đồng cỏ tiên",
    "7697112865588710677": "Berlin lạnh giá",
    "7707404986573131009": "Ánh phong rực rỡ",
    "7714515437823790388": "Lấp lánh sao Bắc Cực",
    "7683022926613974279": "Chữa lành dịu nhẹ",
}
_BUILTIN_ORDER = ["7661910111266409735", "7426678351957332497", "7480476382338813239", "7278664241702244865"]

_BG_PNG_NAMES = ("backlut.png", "filter_bg.png")
_SKIN_PNG_NAMES = ("mattinglut.png", "filter_skin.png")

_LOCK = threading.RLock()
_LUT_PAIR_CACHE: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
_EFFECTIVE_CACHE: dict[str, tuple[np.ndarray, float]] = {}
_INDEX_CACHE: list[dict[str, Any]] | None = None
_FILTER_INDEX_CACHE_PATH = LUT_OUT_DIR / "_filters_index.json"
_BUNDLED_INDEX_CACHE: tuple[int, dict[str, dict[str, Any]]] | None = None
_IDENTITY_CACHE: tuple[np.ndarray, np.ndarray] | None = None


# ---------------------------------------------------------------------------
# Đường dẫn CapCut
# ---------------------------------------------------------------------------
def capcut_effect_cache_dir() -> Path:
    env = os.environ.get("CAPCUT_EFFECT_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "CapCut" / "User Data" / "Cache" / "effect"


def capcut_drafts_dir() -> Path:
    env = os.environ.get("CAPCUT_DRAFTS_DIR", "").strip()
    if env:
        return Path(env)
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft"


# ---------------------------------------------------------------------------
# Quét tên bộ lọc từ draft CapCut (effect_id -> tên hiển thị)
# ---------------------------------------------------------------------------
def _names_cache_path() -> Path:
    return LUT_OUT_DIR / "_draft_filter_names.json"


def _collect_draft_filter_names(obj: Any, out: dict[str, str]) -> None:
    if not isinstance(obj, dict):
        return
    mat = obj.get("materials")
    if not isinstance(mat, dict):
        return
    for e in mat.get("effects") or []:
        if isinstance(e, dict) and e.get("type") == "filter":
            eid = str(e.get("effect_id") or "").strip()
            nm = str(e.get("name") or "").strip()
            if eid and nm and eid not in out:
                out[eid] = nm
    for dr in mat.get("drafts") or []:
        if isinstance(dr, dict):
            _collect_draft_filter_names(dr.get("draft"), out)


def scan_draft_filter_names(refresh: bool = False) -> dict[str, str]:
    """Quét `draft_content.json` của CapCut PC để lấy tên các bộ lọc đã từng dùng.

    Có cache theo (mtime, size) của từng draft để lần sau mở Studio không phải đọc lại.
    """
    names: dict[str, str] = dict(_BUILTIN_NAMES)
    drafts_root = capcut_drafts_dir()
    if not drafts_root.is_dir():
        return names
    cache_path = _names_cache_path()
    file_cache: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                file_cache = raw
        except Exception:
            file_cache = {}
    new_cache: dict[str, Any] = {}
    changed = False
    try:
        entries = list(os.scandir(drafts_root))
    except Exception:
        entries = []
    for ent in entries:
        if not ent.is_dir():
            continue
        dc = os.path.join(ent.path, "draft_content.json")
        if not os.path.isfile(dc):
            continue
        try:
            st = os.stat(dc)
        except Exception:
            continue
        key = str(Path(dc))
        sig = [int(st.st_mtime), int(st.st_size)]
        cached = file_cache.get(key)
        if not refresh and isinstance(cached, dict) and cached.get("sig") == sig and isinstance(cached.get("filters"), dict):
            filt = cached["filters"]
        else:
            filt = {}
            try:
                if st.st_size <= 120 * 1024 * 1024:
                    data = json.loads(Path(dc).read_text(encoding="utf-8", errors="ignore"))
                    _collect_draft_filter_names(data, filt)
            except Exception:
                filt = {}
            changed = True
        new_cache[key] = {"sig": sig, "filters": filt}
        for eid, nm in (filt or {}).items():
            if eid not in _BUILTIN_NAMES:
                names[eid] = nm
    if changed or not cache_path.is_file():
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(new_cache, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return names


# ---------------------------------------------------------------------------
# Trích ảnh LUT từ cache CapCut (thư mục hoặc zip *_tmp)
# ---------------------------------------------------------------------------
def _sharp_factor_from_text(txt: str) -> float:
    # pass0.frag + SeekModeScript có "u_sharpness" → CapCut set u_sharpness = intensity * 0.6
    if "u_sharpness" in txt and "pass0.frag" in txt:
        return 0.6
    return 0.0


_BUNDLE_DIR = LUT_OUT_DIR / "cache"   # ảnh LUT gốc copy kèm tool → sang máy không cài CapCut vẫn dùng được


def _bundled_index() -> dict[str, dict[str, Any]]:
    global _BUNDLED_INDEX_CACHE
    p = _BUNDLE_DIR / "_bundled.json"
    try:
        mt = p.stat().st_mtime_ns if p.is_file() else 0
    except OSError:
        mt = 0
    if _BUNDLED_INDEX_CACHE is not None and _BUNDLED_INDEX_CACHE[0] == mt:
        return _BUNDLED_INDEX_CACHE[1]
    data: dict[str, dict[str, Any]] = {}
    if mt:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except Exception:
            data = {}
    _BUNDLED_INDEX_CACHE = (mt, data)
    return data


def _load_bundled_blobs(effect_id: str) -> tuple[bytes | None, bytes | None, float, str] | None:
    meta = _bundled_index().get(effect_id)
    if not isinstance(meta, dict):
        return None
    d = _BUNDLE_DIR / effect_id
    bg_b = skin_b = None
    try:
        pb = d / "bg.png"
        if pb.is_file():
            bg_b = pb.read_bytes()
        ps = d / "skin.png"
        if ps.is_file():
            skin_b = ps.read_bytes()
    except Exception:
        return None
    if bg_b is None and skin_b is None:
        return None
    return bg_b, skin_b, float(meta.get("sharpen") or 0.0), "bundled"


def _extract_lut_blobs(effect_id: str) -> tuple[bytes | None, bytes | None, float, str]:
    """Lấy ảnh LUT từ cache CapCut; nếu máy không có CapCut thì fallback ảnh LUT gốc đã bundle trong tool."""
    bg_b, skin_b, sharp, src = _extract_from_capcut(effect_id)
    if bg_b is not None or skin_b is not None:
        return bg_b, skin_b, sharp, src
    bundled = _load_bundled_blobs(effect_id)
    if bundled is not None:
        return bundled
    return None, None, 0.0, ""


def bundle_filter(effect_id: str, name: str = "") -> bool:
    """Copy ảnh LUT gốc của 1 bộ lọc CapCut vào `data/capcut_luts/cache/<effect_id>/` để tool tự chứa (portable)."""
    eid = str(effect_id or "").strip()
    if not eid:
        return False
    try:
        bg_b, skin_b, sharp, src = _extract_from_capcut(eid)
    except (OSError, zipfile.BadZipFile):
        return False
    if bg_b is None and skin_b is None:
        return False
    nm = str(name or "").strip() or _BUILTIN_NAMES.get(eid) or ""
    try:
        d = _BUNDLE_DIR / eid
        d.mkdir(parents=True, exist_ok=True)
        if bg_b is not None:
            (d / "bg.png").write_bytes(bg_b)
        if skin_b is not None:
            (d / "skin.png").write_bytes(skin_b)
        idx = _bundled_index()
        idx[eid] = {"name": nm, "sharpen": float(sharp), "has_skin": skin_b is not None, "source": src}
        (_BUNDLE_DIR / "_bundled.json").write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except Exception:
        return False


def bundle_all_filters(refresh: bool = False) -> list[str]:
    """Bundle toàn bộ bộ lọc CapCut trích được vào thư mục tool (để chạy trên máy không có CapCut)."""
    done: list[str] = []
    for f in list_capcut_filters(refresh=refresh):
        if bundle_filter(f["id"], f["name"]):
            done.append(f["id"])
    return done


def _lumi_lut_blob(effect_root: Path) -> tuple[bytes | None, str]:
    """Read the selected LUT in exported lvFilter packs.

    These packs also contain a reusable template LUT under effects/LumiLvFilter.
    Their selected image is under resource/images. Only accept lvFilter packs
    with one unambiguous 64-cubed image in that directory.
    """
    def selected_image(script: bytes, images: list[tuple[str, bytes]]) -> tuple[bytes | None, str]:
        if not re.search(rb"ae_effectType\s*=\s*['\"]lvFilter['\"]", script):
            return None, ""
        valid = [(name, raw) for name, raw in images
                 if _decode_lut64_from_png(_decode_png(raw)) is not None]
        return (valid[0][1], valid[0][0]) if len(valid) == 1 else (None, "")

    for script in sorted(effect_root.glob("*/AmazingFeature/lua/LumiFamily/LumiExportData.lua")):
        images = script.parents[2] / "resource" / "images"
        result = selected_image(script.read_bytes(),
                                [(str(p.relative_to(effect_root)), p.read_bytes())
                                 for p in sorted(images.glob("*.png"))])
        if result[0] is not None:
            return result
    for archive in sorted(effect_root.glob("*_tmp")):
        if not archive.is_file() or not zipfile.is_zipfile(archive):
            continue
        with zipfile.ZipFile(archive) as z:
            paths = {p.filename.lower(): p for p in z.infolist()}
            for name, item in paths.items():
                if not ("/" + name).endswith("/amazingfeature/lua/lumifamily/lumiexportdata.lua"):
                    continue
                if item.file_size > 2 * 1024 * 1024:
                    continue
                image_dir = name.rsplit("/lua/", 1)[0] + "/resource/images/"
                images = [(path, z.read(info)) for path, info in paths.items()
                          if path.rsplit("/", 1)[0] + "/" == image_dir
                          and path.endswith(".png") and info.file_size <= 8 * 1024 * 1024]
                result = selected_image(z.read(item), images)
                if result[0] is not None:
                    return result
    return None, ""


def _extract_from_capcut(effect_id: str) -> tuple[bytes | None, bytes | None, float, str]:
    """Trả về (bg_png_bytes, skin_png_bytes|None, sharpen_factor, nguồn) từ cache CapCut trên máy này."""
    eff_root = capcut_effect_cache_dir() / effect_id
    if not eff_root.is_dir():
        return None, None, 0.0, ""

    found: dict[str, bytes] = {}
    all_txt_parts: list[str] = []
    # 1) Quét thư mục đã giải nén
    for root, dirs, files in os.walk(eff_root):
        dirs[:] = [d for d in dirs if not d.endswith("_tmp")]
        if root.endswith("_tmp"):
            continue
        lower_map = {f.lower(): f for f in files}
        for nm in _BG_PNG_NAMES + _SKIN_PNG_NAMES:
            if nm in lower_map and nm not in found:
                try:
                    fp = os.path.join(root, lower_map[nm])
                    if os.path.getsize(fp) > 0:
                        found[nm] = Path(fp).read_bytes()
                except Exception:
                    pass
        for f in files:
            low = f.lower()
            if low in ("pass0.frag", "seekmodescript.lua"):
                try:
                    fp = os.path.join(root, f)
                    if os.path.getsize(fp) < 512 * 1024:
                        all_txt_parts.append(f + "\n" + Path(fp).read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    pass
    source = "cache-dir"
    # 2) Fallback: đọc từ file zip *_tmp (CapCut tải về nhưng chưa giải nén ảnh)
    if not any(nm in found for nm in _BG_PNG_NAMES) or not any(nm in found for nm in _SKIN_PNG_NAMES):
        try:
            for f in os.listdir(eff_root):
                if not f.endswith("_tmp"):
                    continue
                fp = os.path.join(eff_root, f)
                if not zipfile.is_zipfile(fp):
                    continue
                with zipfile.ZipFile(fp) as z:
                    for zi in z.infolist():
                        bn = os.path.basename(zi.filename).lower()
                        if bn in _BG_PNG_NAMES + _SKIN_PNG_NAMES and bn not in found and zi.file_size > 0:
                            try:
                                found[bn] = z.read(zi)
                                source = f"zip:{f}"
                            except Exception:
                                pass
                        elif bn in ("pass0.frag", "seekmodescript.lua") and zi.file_size < 512 * 1024 and len(all_txt_parts) < 40:
                            try:
                                all_txt_parts.append(zi.filename + "\n" + z.read(zi).decode("utf-8", errors="ignore"))
                            except Exception:
                                pass
        except Exception:
            pass

    bg_bytes = None
    for nm in _BG_PNG_NAMES:
        if nm in found:
            bg_bytes = found[nm]
            break
    skin_bytes = None
    for nm in _SKIN_PNG_NAMES:
        if nm in found:
            skin_bytes = found[nm]
            break
    if bg_bytes is None and skin_bytes is None:
        bg_bytes, selected = _lumi_lut_blob(eff_root)
        if bg_bytes is not None:
            source = f"lvFilter:{selected}"
    sharp = _sharp_factor_from_text("\n".join(all_txt_parts))
    return bg_bytes, skin_bytes, sharp, source


def _decode_png(raw: bytes) -> np.ndarray | None:
    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return im
    except Exception:
        return None


def _decode_lut64_from_png(png_bgr: np.ndarray) -> np.ndarray | None:
    """Giải mã ảnh LUT 512×512 (8×8 ô 64×64) → mảng float32 [64,64,64,3] RGB [0..1], trục [b,g,r]."""
    if png_bgr is None or png_bgr.shape[0] != 512 or png_bgr.shape[1] != 512:
        return None
    rgb = png_bgr[:, :, ::-1].astype(np.float32) / 255.0
    lut = np.empty((LUT_GRID, LUT_GRID, LUT_GRID, 3), dtype=np.float32)
    for k in range(LUT_GRID):
        ty, tx = divmod(k, 8)
        # Trong mỗi ô 64×64: hàng = G, cột = R (đúng theo shader CapCut lm_take_effect_filter)
        lut[k] = rgb[ty * 64:(ty + 1) * 64, tx * 64:(tx + 1) * 64, :]
    return lut


def _identity_grid() -> tuple[np.ndarray, np.ndarray]:
    """(grid_rgb, weight_shape_ones): grid_rgb[b,g,r] = (r/63, g/63, b/63)."""
    global _IDENTITY_CACHE
    if _IDENTITY_CACHE is None:
        vals = np.arange(LUT_GRID, dtype=np.float32) / float(LUT_GRID - 1)
        bb, gg, rr = np.meshgrid(vals, vals, vals, indexing="ij")
        _IDENTITY_CACHE = (np.stack([rr, gg, bb], axis=-1).astype(np.float32), np.ones((LUT_GRID, LUT_GRID, LUT_GRID), dtype=np.float32))
    return _IDENTITY_CACHE


def _load_lut_pair(effect_id: str) -> tuple[np.ndarray, np.ndarray | None, float, str]:
    """Trả về (bg_lut 64³ RGB, skin_lut 64³ RGB|None, sharpen_factor, source)."""
    with _LOCK:
        cached = _LUT_PAIR_CACHE.get(effect_id)
        if cached is not None:
            bg, skin, sharp, src = cached
            return bg, skin, sharp, src
        bg_bytes, skin_bytes, sharp, src = _extract_lut_blobs(effect_id)
        if bg_bytes is None and skin_bytes is None:
            return _identity_grid()[0].copy(), None, 0.0, ""
        # Trường hợp hiếm: chỉ có 1 ảnh (filter chỉ tác động da) → nền = identity
        grid, _ = _identity_grid()
        bg = grid.copy()
        if bg_bytes is not None:
            im = _decode_png(bg_bytes)
            dec = _decode_lut64_from_png(im) if im is not None else None
            if dec is not None:
                bg = dec
        skin = None
        if skin_bytes is not None:
            im2 = _decode_png(skin_bytes)
            dec2 = _decode_lut64_from_png(im2) if im2 is not None else None
            if dec2 is not None:
                skin = dec2
        _LUT_PAIR_CACHE[effect_id] = (bg, skin, float(sharp), src)
        return bg, skin, float(sharp), src


# ---------------------------------------------------------------------------
# Mô phỏng lớp "skin-protect" của CapCut (mask da theo YCbCr)
# ---------------------------------------------------------------------------
def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-6, (e1 - e0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def skin_weight_rgb(rgb: np.ndarray) -> np.ndarray:
    """Trọng số vùng da (0..1) theo màu RGB float [0..1] — xấp xỉ mask tt_skin_seg của CapCut."""
    r = rgb[..., 0] * 255.0
    g = rgb[..., 1] * 255.0
    b = rgb[..., 2] * 255.0
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    w = _smoothstep(72.0, 82.0, cb) * (1.0 - _smoothstep(116.0, 126.0, cb))
    w = w * _smoothstep(132.0, 139.0, cr) * (1.0 - _smoothstep(170.0, 180.0, cr))
    w = w * _smoothstep(40.0, 90.0, y) * _smoothstep(8.0, 24.0, r - g)
    return w.astype(np.float32)


def _effective_lut(effect_id: str) -> tuple[np.ndarray, float]:
    """LUT hiệu dụng 64³ (đã blend nền/da) + sharpen factor cho 1 bộ lọc CapCut."""
    with _LOCK:
        cached = _EFFECTIVE_CACHE.get(effect_id)
        if cached is not None:
            return cached
        bg, skin, sharp, _src = _load_lut_pair(effect_id)
        grid, _ = _identity_grid()
        if skin is None:
            # A single global LUT maps every pixel, including skin colors.
            _EFFECTIVE_CACHE[effect_id] = (bg.copy(), float(sharp))
            return _EFFECTIVE_CACHE[effect_id]
        else:
            # Nếu LUT da gần như identity (vd "Trời trong xanh") → dùng thẳng identity
            if float(np.max(np.abs(skin - grid))) < 0.004:
                skin_eff = grid
            else:
                skin_eff = skin
        w = skin_weight_rgb(grid)
        # Nếu LUT da trùng LUT nền thì khỏi cần mask
        if float(np.max(np.abs(skin_eff - bg))) < 1e-4:
            eff = bg.astype(np.float32, copy=True)
        else:
            eff = (bg * (1.0 - w[..., None]) + skin_eff * w[..., None]).astype(np.float32)
        _EFFECTIVE_CACHE[effect_id] = (eff, float(sharp))
        return eff, float(sharp)


def _lookup_lut(lut: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Nội suy tam tuyến tính LUT 64³ (trục [b,g,r,3] RGB) cho ảnh RGB float [0..1] (H,W,3)."""
    x = np.clip(rgb, 0.0, 1.0).astype(np.float32) * float(LUT_GRID - 1)
    r0 = np.floor(x[..., 0]).astype(np.int32)
    g0 = np.floor(x[..., 1]).astype(np.int32)
    b0 = np.floor(x[..., 2]).astype(np.int32)
    r1 = np.minimum(r0 + 1, LUT_GRID - 1)
    g1 = np.minimum(g0 + 1, LUT_GRID - 1)
    b1 = np.minimum(b0 + 1, LUT_GRID - 1)
    fr = (x[..., 0] - r0)[..., None]
    fg = (x[..., 1] - g0)[..., None]
    fb = (x[..., 2] - b0)[..., None]
    c00 = lut[b0, g0, r0] * (1.0 - fr) + lut[b0, g0, r1] * fr
    c10 = lut[b0, g1, r0] * (1.0 - fr) + lut[b0, g1, r1] * fr
    c01 = lut[b1, g0, r0] * (1.0 - fr) + lut[b1, g0, r1] * fr
    c11 = lut[b1, g1, r0] * (1.0 - fr) + lut[b1, g1, r1] * fr
    return (c00 * (1.0 - fg) + c10 * fg) * (1.0 - fb) + (c01 * (1.0 - fg) + c11 * fg) * fb


# ---------------------------------------------------------------------------
# Danh sách bộ lọc khả dụng
# ---------------------------------------------------------------------------
def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-zÀ-ỹ]+", "_", str(name or "").strip(), flags=re.UNICODE).strip("_")
    return s or "filter"


def _filters_cache_sig(cache_root: Path) -> str:
    """Chữ ký rẻ (chỉ scandir + stat cấp 1) để biết cache CapCut/bundled có đổi không."""
    items: list[str] = []
    try:
        for e in os.scandir(cache_root):
            try:
                if e.is_dir():
                    items.append(f"{e.name}:{e.stat().st_mtime_ns}")
            except OSError:
                continue
    except OSError:
        pass
    items.sort()
    bp = _BUNDLE_DIR / "_bundled.json"
    try:
        bmt = bp.stat().st_mtime_ns if bp.is_file() else 0
    except OSError:
        bmt = 0
    return f"{bmt}|{len(items)}|" + ",".join(items)


def _load_filters_index_cache(sig: str) -> list[dict[str, Any]] | None:
    try:
        if not _FILTER_INDEX_CACHE_PATH.is_file():
            return None
        raw = json.loads(_FILTER_INDEX_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("sig") == sig and isinstance(raw.get("filters"), list):
            return [dict(x) for x in raw["filters"] if isinstance(x, dict)]
    except Exception:
        pass
    return None


def _save_filters_index_cache(sig: str, filters: list[dict[str, Any]]) -> None:
    try:
        _FILTER_INDEX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _FILTER_INDEX_CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps({"sig": sig, "filters": filters}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, _FILTER_INDEX_CACHE_PATH)
    except Exception:
        pass


def list_capcut_filters(refresh: bool = False, only_available: bool = True) -> list[dict[str, Any]]:
    """Liệt kê các bộ lọc CapCut có thể trích LUT từ cache máy này.

    Mỗi item: {"id", "name", "label", "has_skin", "sharpen", "source"}.
    Cache kết quả ra đĩa (theo chữ ký thư mục CapCut) để mở Studio không bị quét lại 250 bộ lọc mỗi lần.
    """
    global _INDEX_CACHE
    with _LOCK:
        if _INDEX_CACHE is not None and not refresh:
            return [dict(x) for x in _INDEX_CACHE]
    cache_root = capcut_effect_cache_dir()
    sig = _filters_cache_sig(cache_root)
    if not refresh:
        cached = _load_filters_index_cache(sig)
        if cached is not None:
            with _LOCK:
                _INDEX_CACHE = [dict(x) for x in cached]
            return [dict(x) for x in cached]
    names = dict(_BUILTIN_NAMES)
    for eid, meta in _bundled_index().items():
        if isinstance(meta, dict) and str(meta.get("name") or "").strip():
            names[eid] = str(meta["name"]).strip()
    for eid, nm in scan_draft_filter_names(refresh=refresh).items():
        if nm:
            names[eid] = nm
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    # Ưu tiên các bộ lọc quen thuộc trước
    ordered_ids: list[str] = [eid for eid in _BUILTIN_ORDER]
    try:
        cand_ids = sorted([d.name for d in os.scandir(cache_root) if d.is_dir()])
    except Exception:
        cand_ids = []
    for eid in cand_ids + sorted(_bundled_index().keys()):
        if eid not in ordered_ids:
            ordered_ids.append(eid)
    for eid in ordered_ids:
        if eid in seen:
            continue
        try:
            bg_b, skin_b, sharp, src = _extract_lut_blobs(eid)
        except Exception:
            continue
        if bg_b is None and skin_b is None:
            continue
        seen.add(eid)
        if not any(_decode_lut64_from_png(_decode_png(raw)) is not None
                   for raw in (bg_b, skin_b) if raw is not None):
            continue
        nm = names.get(eid) or f"CapCut {eid}"
        has_skin = skin_b is not None
        out.append(
            {
                "id": eid,
                "name": nm,
                "label": nm,
                "has_skin": bool(has_skin),
                "sharpen": float(sharp),
                "source": src,
            }
        )
    # Các bộ lọc khác (không nằm trong cache) nếu có tên trong draft → bỏ qua vì không có LUT
    rank = {eid: i for i, eid in enumerate(_BUILTIN_ORDER)}
    out.sort(key=lambda x: (rank.get(x["id"], 999), x["name"].lower()))
    if not only_available:
        pass
    with _LOCK:
        _INDEX_CACHE = [dict(x) for x in out]
    _save_filters_index_cache(sig, out)
    return out


def get_filter_info(effect_id: str) -> dict[str, Any] | None:
    eid = str(effect_id or "").strip()
    if not eid:
        return None
    for f in list_capcut_filters():
        if f["id"] == eid:
            return f
    return None


# ---------------------------------------------------------------------------
# Hook cho color_grading / renderer
# ---------------------------------------------------------------------------
def has_active_capcut_filter(cfg: dict[str, Any] | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if not cfg.get("color_enabled", True):
        return False
    fid = str(cfg.get("capcut_filter") or "").strip()
    if not fid:
        return False
    try:
        inten = int(cfg.get("capcut_filter_intensity", 100) if cfg.get("capcut_filter_intensity") is not None else 100)
    except Exception:
        inten = 100
    return inten > 0


def _cfg_intensity(cfg: dict[str, Any]) -> float:
    try:
        v = cfg.get("capcut_filter_intensity", 100)
        v = 100 if v is None else v
        return max(0.0, min(1.0, float(v) / 100.0))
    except Exception:
        return 1.0


def filter_sharpen_amount(cfg: dict[str, Any] | None, max_dim: int = 1920) -> float:
    """Mức làm nét (unsharp amount, giống pass0.frag của CapCut) cho bộ lọc đang chọn.

    CapCut: u_sharpness = intensity * 0.6 → amount = 4*s*((1-f2)*0.65 + f2*1.2),
    f2 = clip((max(w,h) - 1000) / 2000, 0, 1).
    """
    if not has_active_capcut_filter(cfg):
        return 0.0
    fid = str(cfg.get("capcut_filter") or "").strip()
    try:
        _eff, sharp = _effective_lut(fid)
    except Exception:
        return 0.0
    if sharp <= 0.0:
        return 0.0
    inten = _cfg_intensity(cfg)
    f2 = max(0.0, min(1.0, (float(max_dim) - 1000.0) / 2000.0))
    factor = (1.0 - f2) * 0.65 + f2 * 1.2
    return float(4.0 * (sharp * inten) * factor)


def apply_from_cfg_bgr_float(img_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Áp bộ lọc CapCut lên ảnh BGR float32 [0..1] theo cfg (dùng cho preview & bake LUT)."""
    if not has_active_capcut_filter(cfg):
        return img_bgr
    fid = str(cfg.get("capcut_filter") or "").strip()
    inten = _cfg_intensity(cfg)
    if inten <= 0.0001:
        return img_bgr
    try:
        eff, _sharp = _effective_lut(fid)
    except Exception:
        return img_bgr
    if eff is None:
        return img_bgr
    rgb = img_bgr[..., ::-1]
    mapped = _lookup_lut(eff, rgb)
    out = rgb + (mapped - rgb) * float(inten)
    return np.clip(out[..., ::-1], 0.0, 1.0).astype(np.float32)


def apply_from_cfg_bgr_uint8(frame_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    if frame_bgr is None or frame_bgr.size == 0 or not has_active_capcut_filter(cfg):
        return frame_bgr
    f = frame_bgr.astype(np.float32) / 255.0
    out = apply_from_cfg_bgr_float(f, cfg)
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Xuất file .cube (để xem / dùng ngoài FFmpeg) + CLI
# ---------------------------------------------------------------------------
def write_cube_rgb(lines_rgb: np.ndarray, out_path: str | Path, size: int, title: str = "CapCutFilter") -> str:
    """lines_rgb: mảng (size³, 3) RGB [0..1] theo thứ tự R nhanh → G → B (chuẩn .cube)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    for r_v, g_v, b_v in lines_rgb:
        buf.append(f"{float(r_v):.6f} {float(g_v):.6f} {float(b_v):.6f}")
    p.write_text("\n".join(buf) + "\n", encoding="utf-8")
    return str(p)


def export_filter_cube(effect_id: str, out_path: str | Path, intensity_pct: float = 100.0, size: int = 33) -> str:
    """Bake 1 bộ lọc CapCut (kèm skin-protect + cường độ) ra file .cube 3D LUT chuẩn."""
    eff, _sharp = _effective_lut(str(effect_id).strip())
    grid = np.linspace(0.0, 1.0, int(size), dtype=np.float32)
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb_in = np.stack([rr, gg, bb], axis=-1).reshape(-1, 1, 3).astype(np.float32)
    mapped = _lookup_lut(eff, rgb_in).reshape(-1, 3)
    inten = max(0.0, min(1.0, float(intensity_pct) / 100.0))
    flat_in = rgb_in.reshape(-1, 3)
    out = flat_in + (mapped - flat_in) * inten
    nm = (_BUILTIN_NAMES.get(str(effect_id)) or f"CapCut {effect_id}")
    return write_cube_rgb(np.clip(out, 0.0, 1.0), out_path, int(size), title=f"CapCut_{nm}")


def export_all_cube_files(out_dir: str | Path | None = None, intensity_pct: float = 100.0, size: int = 33) -> list[str]:
    out_dir = Path(out_dir) if out_dir else LUT_OUT_DIR
    paths: list[str] = []
    for f in list_capcut_filters(refresh=False):
        try:
            fn = f"{_slug(f['name'])}_{f['id']}.cube"
            paths.append(export_filter_cube(f["id"], out_dir / fn, intensity_pct=intensity_pct, size=size))
        except Exception:
            continue
    return paths


def clear_runtime_caches() -> None:
    global _INDEX_CACHE
    with _LOCK:
        _INDEX_CACHE = None
        _LUT_PAIR_CACHE.clear()
        _EFFECTIVE_CACHE.clear()


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Trích bộ lọc CapCut PC (LUT 64³) → .cube / danh sách")
    ap.add_argument("--list", action="store_true", help="Liệt kê bộ lọc CapCut trích được")
    ap.add_argument("--refresh", action="store_true", help="Quét lại draft/cache CapCut")
    ap.add_argument("--export-all", action="store_true", help="Xuất toàn bộ .cube vào data/capcut_luts")
    ap.add_argument("--bundle-all", action="store_true", help="Copy ảnh LUT gốc vào data/capcut_luts/cache để tool tự chứa (máy không có CapCut vẫn dùng được)")
    ap.add_argument("--export", nargs=2, metavar=("EFFECT_ID", "OUT_CUBE"), help="Xuất 1 bộ lọc ra file .cube")
    ap.add_argument("--intensity", type=float, default=100.0, help="Cường độ 0..100 (mặc định 100)")
    ap.add_argument("--size", type=int, default=33, help="Kích thước LUT .cube (mặc định 33)")
    args = ap.parse_args()
    if args.refresh:
        clear_runtime_caches()
    if args.export:
        print(export_filter_cube(args.export[0], args.export[1], intensity_pct=args.intensity, size=args.size))
    if args.bundle_all:
        for eid in bundle_all_filters():
            print("bundled", eid)
    if args.export_all:
        for p in export_all_cube_files(intensity_pct=args.intensity, size=args.size):
            print(p)
    if args.list or (not args.export and not args.export_all and not args.bundle_all):
        print(f"CapCut effect cache: {capcut_effect_cache_dir()}")
        for f in list_capcut_filters(refresh=args.refresh):
            print(f"  {f['id']:>20}  {f['name']:<24} skin={'Y' if f['has_skin'] else 'N'} sharp={f['sharpen']:.1f} src={f['source']}")


if __name__ == "__main__":
    _cli()
