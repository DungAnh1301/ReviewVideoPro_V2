"""CapCut-Style HDR, 8-Color HSL & Color Grading Engine for ReviewVideo Pro V2.

Provides:
1. Fast real-time vectorized NumPy/OpenCV preview grading (`apply_color_grading_bgr`):
   - CapCut Smart HDR (local tone mapping + clarity + dynamic range pop)
   - CapCut 8-Color HSL (Red, Orange, Yellow, Green, Cyan, Blue, Purple, Magenta -> Hue / Sat / Lum)
   - Light (Brightness, Contrast, Highlights, Shadows)
   - Color (Saturation, Vibrance, Temp, Tint)
   - Effects (Sharpen, Vignette)
2. 33x33x33 `.cube` 3D LUT generator (`export_3d_lut_cube`) + FFmpeg filter builder (`build_ffmpeg_color_vf`)
   so Phase 2 GPU NVENC MP4 render matches the exact 8-color HSL & HDR preview.
"""

from __future__ import annotations

import copy
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Exact 8 CapCut HSL color dots (OpenCV Hue range is 0..179, i.e. degrees / 2)
HSL_CHANNELS: list[dict[str, Any]] = [
    {"key": "red",     "label": "Đỏ",    "hex": "#EF4444", "center": 0.0,   "half_width": 14.0},
    {"key": "orange",  "label": "Cam",   "hex": "#F97316", "center": 15.0,  "half_width": 14.0},
    {"key": "yellow",  "label": "Vàng",  "hex": "#EAB308", "center": 30.0,  "half_width": 15.0},
    {"key": "green",   "label": "Lá",    "hex": "#22C55E", "center": 58.0,  "half_width": 24.0},
    {"key": "cyan",    "label": "Ngọc",  "hex": "#06B6D4", "center": 90.0,  "half_width": 16.0},
    {"key": "blue",    "label": "Dương", "hex": "#3B82F6", "center": 112.0, "half_width": 20.0},
    {"key": "purple",  "label": "Tím",   "hex": "#A855F7", "center": 138.0, "half_width": 18.0},
    {"key": "magenta", "label": "Hồng",  "hex": "#EC4899", "center": 162.0, "half_width": 16.0},
]


def default_hsl_map() -> dict[str, dict[str, int]]:
    return {ch["key"]: {"h": 0, "s": 0, "l": 0} for ch in HSL_CHANNELS}


DEFAULT_COLOR_GRADING: dict[str, Any] = {
    "color_enabled": True,
    "color_preset": "none",
    "hdr_strength": 0,               # 0..100
    "cg_brightness": 0,              # -50..50
    "cg_contrast": 0,                # -50..50
    "cg_highlights": 0,              # -50..50
    "cg_shadows": 0,                 # -50..50
    "cg_saturation": 0,              # -50..50
    "cg_vibrance": 0,                # -50..50
    "cg_temp": 0,                    # -50..50
    "cg_tint": 0,                    # -50..50
    "cg_sharpen": 0,                 # 0..100
    "cg_vignette": 0,                # 0..100
    # Bo loc CapCut PC goc (LUT trich tu cache CapCut — xem core/capcut_lut_filters.py)
    "capcut_filter": "",             # effect_id CapCut (vd "7661910111266409735" = Trời trong xanh)
    "capcut_filter_intensity": 100,  # 0..100
    "hsl": default_hsl_map(),
}


def _preset_hsl(overrides: dict[str, tuple[int, int, int]]) -> dict[str, dict[str, int]]:
    m = default_hsl_map()
    for k, (h, s, l) in overrides.items():
        if k in m:
            m[k] = {"h": h, "s": s, "l": l}
    return m


COLOR_PRESETS: dict[str, dict[str, Any]] = {
    "none": {
        "label": "Gốc (Không chỉnh)",
        "values": {
            "hdr_strength": 0, "cg_brightness": 0, "cg_contrast": 0,
            "cg_highlights": 0, "cg_shadows": 0, "cg_saturation": 0,
            "cg_vibrance": 0, "cg_temp": 0, "cg_tint": 0,
            "cg_sharpen": 0, "cg_vignette": 0,
            "hsl": default_hsl_map(),
        },
    },
    "capcut_hdr": {
        "label": "✨ CapCut HDR Chuẩn",
        "values": {
            "hdr_strength": 56, "cg_brightness": 4, "cg_contrast": 14,
            "cg_highlights": -16, "cg_shadows": 22, "cg_saturation": 8,
            "cg_vibrance": 16, "cg_temp": 4, "cg_tint": 0,
            "cg_sharpen": 32, "cg_vignette": 0,
            "hsl": _preset_hsl({
                "red":    (0, 18, 6),
                "orange": (0, 10, 10),
                "green":  (6, 22, 8),
                "cyan":   (0, 24, 6),
                "blue":   (-4, 26, -6),
            }),
        },
    },
    "viral_pop": {
        "label": "🔥 HDR Viral TikTok",
        "values": {
            "hdr_strength": 70, "cg_brightness": 6, "cg_contrast": 20,
            "cg_highlights": -14, "cg_shadows": 26, "cg_saturation": 14,
            "cg_vibrance": 20, "cg_temp": 6, "cg_tint": 2,
            "cg_sharpen": 45, "cg_vignette": 0,
            "hsl": _preset_hsl({
                "red":    (0, 28, 8),
                "orange": (-4, 16, 12),
                "yellow": (0, 22, 8),
                "green":  (8, 30, 10),
                "cyan":   (0, 30, 8),
                "blue":   (-6, 32, -8),
            }),
        },
    },
    "cinematic_warm": {
        "label": "🎬 Điện Ảnh Teal & Orange",
        "values": {
            "hdr_strength": 42, "cg_brightness": -2, "cg_contrast": 18,
            "cg_highlights": -20, "cg_shadows": 12, "cg_saturation": 4,
            "cg_vibrance": 12, "cg_temp": 16, "cg_tint": -4,
            "cg_sharpen": 25, "cg_vignette": 0,
            "hsl": _preset_hsl({
                "orange": (-6, 22, 10),
                "yellow": (-18, 12, 0),
                "green":  (-24, -18, -6),
                "cyan":   (-10, 26, 4),
                "blue":   (-18, 22, -10),
            }),
        },
    },
    "crisp_cool": {
        "label": "❄️ Trong Trẻo Mát (HDR)",
        "values": {
            "hdr_strength": 48, "cg_brightness": 6, "cg_contrast": 12,
            "cg_highlights": -10, "cg_shadows": 18, "cg_saturation": 4,
            "cg_vibrance": 16, "cg_temp": -12, "cg_tint": 4,
            "cg_sharpen": 38, "cg_vignette": 0,
            "hsl": _preset_hsl({
                "orange": (0, -6, 14),
                "green":  (12, 18, 6),
                "cyan":   (4, 26, 10),
                "blue":   (0, 28, 6),
            }),
        },
    },
    "dark_moody": {
        "label": "🌑 Phim Tối Kịch Tính",
        "values": {
            "hdr_strength": 48, "cg_brightness": -10, "cg_contrast": 26,
            "cg_highlights": -24, "cg_shadows": -8, "cg_saturation": -8,
            "cg_vibrance": 10, "cg_temp": -6, "cg_tint": -2,
            "cg_sharpen": 35, "cg_vignette": 0,
            "hsl": _preset_hsl({
                "orange": (-4, 14, 6),
                "green":  (-16, -34, -16),
                "blue":   (-8, 18, -18),
            }),
        },
    },
}


def has_active_hsl(cfg: dict[str, Any]) -> bool:
    hsl = cfg.get("hsl")
    if not isinstance(hsl, dict):
        return False
    for ch in hsl.values():
        if isinstance(ch, dict):
            if int(ch.get("h", 0)) != 0 or int(ch.get("s", 0)) != 0 or int(ch.get("l", 0)) != 0:
                return True
    return False


def has_active_grading(cfg: dict[str, Any]) -> bool:
    if not cfg.get("color_enabled", True):
        return False
    for k in (
        "hdr_strength", "cg_brightness", "cg_contrast", "cg_highlights", "cg_shadows",
        "cg_saturation", "cg_vibrance", "cg_temp", "cg_tint", "cg_sharpen", "cg_vignette",
    ):
        if int(cfg.get(k, 0)) != 0:
            return True
    if has_active_hsl(cfg):
        return True
    if str(cfg.get("capcut_filter") or "").strip():
        try:
            if int(cfg.get("capcut_filter_intensity", 100) if cfg.get("capcut_filter_intensity") is not None else 100) > 0:
                return True
        except Exception:
            return True
    return False


def _apply_hsl_8color_float(img_bgr: np.ndarray, hsl_cfg: dict[str, Any]) -> np.ndarray:
    """Fast vectorized CapCut 8-Color HSL adjustment on float32 BGR [0..1] image."""
    active: list[tuple[float, float, float, float, float]] = []
    for ch in HSL_CHANNELS:
        vals = hsl_cfg.get(ch["key"])
        if not isinstance(vals, dict):
            continue
        dh = max(-100, min(100, int(vals.get("h", 0))))
        ds = max(-100, min(100, int(vals.get("s", 0))))
        dl = max(-100, min(100, int(vals.get("l", 0))))
        if dh != 0 or ds != 0 or dl != 0:
            active.append((ch["center"], ch["half_width"], dh / 100.0, ds / 100.0, dl / 100.0))
    if not active:
        return img_bgr

    # OpenCV cvtColor float32 BGR [0..1] -> HSV (H: 0..360, S: 0..1, V: 0..1)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_deg = hsv[:, :, 0]
    s_val = hsv[:, :, 1]
    v_val = hsv[:, :, 2]

    # Soft chroma gate so neutral grays/whites/blacks aren't tinted by hue shifts
    chroma_gate = np.clip(s_val * 4.5, 0.0, 1.0)

    h_shift = np.zeros_like(h_deg)
    s_scale = np.ones_like(s_val)
    v_shift = np.zeros_like(v_val)

    for center_cv, hw_cv, dh, ds, dl in active:
        c_deg = center_cv * 2.0
        hw_deg = hw_cv * 2.0
        diff = np.abs(h_deg - c_deg)
        diff = np.minimum(diff, 360.0 - diff)
        # Smooth cosine falloff weight in [0..1]
        t = np.clip(diff / max(1.0, hw_deg), 0.0, 1.0)
        w = (0.5 * (1.0 + np.cos(t * np.pi))) * chroma_gate
        if abs(dh) > 0.001:
            h_shift += w * (dh * 32.0)  # up to +-32 degrees shift like CapCut HSL
        if abs(ds) > 0.001:
            s_scale += w * (ds * 0.85)
        if abs(dl) > 0.001:
            v_shift += w * (dl * 0.30)

    hsv[:, :, 0] = np.mod(h_deg + h_shift, 360.0)
    hsv[:, :, 1] = np.clip(s_val * np.maximum(0.0, s_scale), 0.0, 1.0)
    hsv[:, :, 2] = np.clip(v_val + v_shift, 0.0, 1.0)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0.0, 1.0)


def apply_color_grading_bgr(frame_bgr: np.ndarray, cfg: dict[str, Any], *, skip_spatial: bool = False) -> np.ndarray:
    """Apply CapCut-style HDR + 8-Color HSL + Light + Color + Sharpen + Vignette to a BGR uint8 frame."""
    if frame_bgr is None or frame_bgr.size == 0 or not has_active_grading(cfg):
        return frame_bgr

    img = frame_bgr.astype(np.float32) * (1.0 / 255.0)

    hdr = max(0, min(100, int(cfg.get("hdr_strength", 0)))) / 100.0
    brightness = max(-50, min(50, int(cfg.get("cg_brightness", 0)))) / 100.0
    contrast = max(-50, min(50, int(cfg.get("cg_contrast", 0)))) / 50.0
    highlights = max(-50, min(50, int(cfg.get("cg_highlights", 0)))) / 50.0
    shadows = max(-50, min(50, int(cfg.get("cg_shadows", 0)))) / 50.0
    saturation = max(-50, min(50, int(cfg.get("cg_saturation", 0)))) / 50.0
    vibrance = max(-50, min(50, int(cfg.get("cg_vibrance", 0)))) / 50.0
    temp = max(-50, min(50, int(cfg.get("cg_temp", 0)))) / 50.0
    tint = max(-50, min(50, int(cfg.get("cg_tint", 0)))) / 50.0
    sharpen = max(0, min(100, int(cfg.get("cg_sharpen", 0)))) / 100.0
    vignette = max(0, min(100, int(cfg.get("cg_vignette", 0)))) / 100.0

    # 1. CapCut Smart HDR (Local Tone Mapping + Dynamic Range Recovery + Clarity)
    if hdr > 0.001:
        luma = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
        shadow_lift = np.power(np.clip(1.0 - luma, 0.0, 1.0), 2.0) * (0.28 * hdr)
        hi_compress = np.power(np.clip(luma, 0.0, 1.0), 2.4) * (-0.16 * hdr)
        if not skip_spatial:
            blur_luma = cv2.GaussianBlur(luma, (0, 0), sigmaX=18.0)
            clarity = (luma - blur_luma) * (0.65 * hdr)
        else:
            clarity = 0.0
        luma_delta = shadow_lift + hi_compress + clarity
        img = np.clip(img + luma_delta[:, :, None], 0.0, 1.0)
        mean_c = np.mean(img, axis=2, keepdims=True)
        img = np.clip(mean_c + (img - mean_c) * (1.0 + 0.18 * hdr), 0.0, 1.0)

    # 2. Highlights & Shadows
    if abs(highlights) > 0.001 or abs(shadows) > 0.001:
        luma = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
        delta = np.zeros_like(luma)
        if abs(shadows) > 0.001:
            delta += np.power(np.clip(1.0 - luma, 0.0, 1.0), 1.8) * (shadows * 0.32)
        if abs(highlights) > 0.001:
            delta += np.power(np.clip(luma, 0.0, 1.0), 1.8) * (highlights * 0.28)
        img = np.clip(img + delta[:, :, None], 0.0, 1.0)

    # 3. Brightness & Contrast
    if abs(brightness) > 0.001:
        img = np.clip(img + brightness * 0.45, 0.0, 1.0)
    if abs(contrast) > 0.001:
        c_factor = 1.0 + contrast * 0.65
        img = np.clip((img - 0.5) * c_factor + 0.5, 0.0, 1.0)

    # 4. Temperature & Tint
    if abs(temp) > 0.001:
        img[:, :, 2] = np.clip(img[:, :, 2] * (1.0 + temp * 0.16), 0.0, 1.0)
        img[:, :, 0] = np.clip(img[:, :, 0] * (1.0 - temp * 0.16), 0.0, 1.0)
    if abs(tint) > 0.001:
        img[:, :, 1] = np.clip(img[:, :, 1] * (1.0 - tint * 0.12), 0.0, 1.0)
        img[:, :, 2] = np.clip(img[:, :, 2] * (1.0 + tint * 0.06), 0.0, 1.0)
        img[:, :, 0] = np.clip(img[:, :, 0] * (1.0 + tint * 0.06), 0.0, 1.0)

    # 5. Global Saturation & Smart Vibrance
    if abs(saturation) > 0.001 or abs(vibrance) > 0.001:
        luma = (0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2])[:, :, None]
        if abs(saturation) > 0.001:
            img = np.clip(luma + (img - luma) * max(0.0, 1.0 + saturation * 0.85), 0.0, 1.0)
        if abs(vibrance) > 0.001:
            cur_sat = np.max(img, axis=2, keepdims=True) - np.min(img, axis=2, keepdims=True)
            img = np.clip(luma + (img - luma) * (1.0 + vibrance * 0.75 * (1.0 - cur_sat)), 0.0, 1.0)

    # 6. CapCut 8-Color HSL Channel Grading
    hsl_cfg = cfg.get("hsl")
    if isinstance(hsl_cfg, dict) and has_active_hsl(cfg):
        img = _apply_hsl_8color_float(img, hsl_cfg)

    # 7. Spatial effects (Sharpen + Vignette)
    if not skip_spatial:
        if sharpen > 0.001:
            blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
            img = np.clip(img + (img - blurred) * (sharpen * 1.15), 0.0, 1.0)
        if vignette > 0.001:
            mask = _get_vignette_mask(img.shape[0], img.shape[1], vignette)
            img = img * mask[:, :, None]

    # Bộ lọc CapCut PC gốc (LUT trích từ cache CapCut) — áp dụng sau cùng như track Filter của CapCut
    if str(cfg.get("capcut_filter") or "").strip():
        try:
            from core import capcut_lut_filters
            img = capcut_lut_filters.apply_from_cfg_bgr_float(img, cfg)
        except Exception:
            pass

    # 7b. Pass làm nét của bộ lọc CapCut (4K/8K/Sống động... — pass0.frag u_sharpness = intensity*0.6)
    # Chạy SAU LUT để khớp thứ tự chuỗi FFmpeg render (lut3d → unsharp → vignette → unsharp filter)
    if not skip_spatial and str(cfg.get("capcut_filter") or "").strip():
        try:
            from core import capcut_lut_filters
            f_amt = capcut_lut_filters.filter_sharpen_amount(
                cfg, max_dim=max(int(cfg.get("canvas_width") or 1080), int(cfg.get("canvas_height") or 1920))
            )
        except Exception:
            f_amt = 0.0
        if f_amt > 0.02:
            f_amt = min(2.5, float(f_amt))
            k = np.array(
                [[0.0, -f_amt * 0.25, 0.0], [-f_amt * 0.25, 1.0 + f_amt, -f_amt * 0.25], [0.0, -f_amt * 0.25, 0.0]],
                dtype=np.float32,
            )
            img = np.clip(cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)

    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Fast real-time preview path (CapCut-like 30fps): bake toàn bộ chỉnh màu (HDR
# không gian + HSL + Light/Color + LUT CapCut) thành 1 bảng tra 128³ uint8
# cache theo cfg → mỗi khung hình chỉ còn 1 lần fancy-index (~3-5ms/640x360),
# thay vì nội suy tam tuyến tính 64³ từng pixel (~200ms/khung).
# ---------------------------------------------------------------------------
_FAST_LUT_BITS = 7
_FAST_LUT_N = 1 << _FAST_LUT_BITS          # 128 mức / kênh (sai số <= 1/255)
_FAST_LUT_SHIFT = 8 - _FAST_LUT_BITS
_FAST_LUT_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_FAST_LUT_CACHE_MAX = 10
_VIGNETTE_MASK_CACHE: "OrderedDict[tuple[int, int, int], np.ndarray]" = OrderedDict()

_PREVIEW_COLOR_KEYS = (
    "color_enabled", "hdr_strength", "cg_brightness", "cg_contrast", "cg_highlights", "cg_shadows",
    "cg_saturation", "cg_vibrance", "cg_temp", "cg_tint", "hsl", "capcut_filter", "capcut_filter_intensity",
)


def _preview_color_key(cfg: dict[str, Any]) -> str:
    payload = {k: cfg.get(k) for k in _PREVIEW_COLOR_KEYS}
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _resample_grid_to_fast_table(grid_bgr: np.ndarray) -> np.ndarray:
    """Nội suy tam tuyến tính bảng màu [G,G,G,3] (trục b,g,r; kênh BGR float 0..1) → bảng phẳng 128³ uint8 BGR.

    Dùng 3 lần nhân ma trận BLAS với ma trận nội suy tuyến tính M (128×G) — nhanh gấp ~2x so với fancy-index.
    """
    g_n = grid_bgr.shape[0]
    n = _FAST_LUT_N
    pos = np.linspace(0.0, g_n - 1, n, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, g_n - 1)
    f = (pos - i0).astype(np.float32)
    m = np.zeros((n, g_n), dtype=np.float32)
    rows = np.arange(n)
    np.add.at(m, (rows, i0), 1.0 - f)
    np.add.at(m, (rows, i1), f)
    mt = np.ascontiguousarray(m.T)
    # Trục R (axis 2)
    x1 = np.ascontiguousarray(grid_bgr.transpose(0, 1, 3, 2)).reshape(g_n * g_n * 3, g_n)
    a = (x1 @ mt).reshape(g_n, g_n, 3, n).transpose(0, 1, 3, 2)
    # Trục G (axis 1)
    x2 = np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(g_n * 3 * n, g_n)
    b = (x2 @ mt).reshape(g_n, 3, n, n).transpose(0, 3, 2, 1)
    # Trục B (axis 0)
    x3 = np.ascontiguousarray(b.transpose(1, 2, 3, 0)).reshape(n * n * 3, g_n)
    t = (x3 @ mt).reshape(n, n, 3, n).transpose(3, 0, 1, 2)
    t = np.clip(t * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(t).reshape(-1, 3)


def _build_fast_preview_table(cfg: dict[str, Any]) -> np.ndarray:
    size = 33
    grid = np.linspace(0.0, 255.0, size, dtype=np.float32)
    b_idx, g_idx, r_idx = np.meshgrid(grid, grid, grid, indexing="ij")
    bgr = np.stack([b_idx.ravel(), g_idx.ravel(), r_idx.ravel()], axis=1).reshape(1, -1, 3).astype(np.uint8)
    # skip_spatial=True = giống hệt bước bake `export_3d_lut_cube` của bản render FFmpeg
    graded = apply_color_grading_bgr(bgr, cfg, skip_spatial=True).reshape(size, size, size, 3).astype(np.float32) / 255.0
    return _resample_grid_to_fast_table(graded)


def _get_fast_preview_table(cfg: dict[str, Any]) -> np.ndarray:
    key = _preview_color_key(cfg)
    table = _FAST_LUT_CACHE.get(key)
    if table is not None:
        _FAST_LUT_CACHE.move_to_end(key)
        return table
    table = _build_fast_preview_table(cfg)
    _FAST_LUT_CACHE[key] = table
    while len(_FAST_LUT_CACHE) > _FAST_LUT_CACHE_MAX:
        _FAST_LUT_CACHE.popitem(last=False)
    return table


def _get_vignette_mask(h: int, w: int, vignette: float) -> np.ndarray:
    key = (int(h), int(w), int(round(vignette * 100)))
    mask = _VIGNETTE_MASK_CACHE.get(key)
    if mask is not None:
        return mask
    yy, xx = np.ogrid[:h, :w]
    ny = (yy - h * 0.5) / max(1.0, h * 0.5)
    nx = (xx - w * 0.5) / max(1.0, w * 0.5)
    mask = np.clip(1.0 - (nx * nx + ny * ny) * (0.42 * vignette), 0.18, 1.0).astype(np.float32)
    _VIGNETTE_MASK_CACHE[key] = mask
    while len(_VIGNETTE_MASK_CACHE) > 16:
        _VIGNETTE_MASK_CACHE.popitem(last=False)
    return mask


def clear_preview_caches() -> None:
    _FAST_LUT_CACHE.clear()
    _VIGNETTE_MASK_CACHE.clear()


def apply_color_grading_preview_bgr(frame_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Bản preview siêu nhanh (dùng cho Studio): cùng công thức với bản render FFmpeg nhưng tra bảng cache 128³."""
    if frame_bgr is None or frame_bgr.size == 0 or not has_active_grading(cfg):
        return frame_bgr
    table = _get_fast_preview_table(cfg)
    q = frame_bgr >> _FAST_LUT_SHIFT
    idx = (q[..., 0].astype(np.int32) << (2 * _FAST_LUT_BITS)) | (q[..., 1].astype(np.int32) << _FAST_LUT_BITS) | q[..., 2]
    out = table[idx]  # uint8 BGR (bảng đã lưu sẵn theo thứ tự BGR)

    sharpen = max(0, min(100, int(cfg.get("cg_sharpen", 0) or 0))) / 100.0
    vignette = max(0, min(100, int(cfg.get("cg_vignette", 0) or 0))) / 100.0
    f_amt = 0.0
    if str(cfg.get("capcut_filter") or "").strip():
        try:
            from core import capcut_lut_filters
            f_amt = float(capcut_lut_filters.filter_sharpen_amount(
                cfg, max_dim=max(int(cfg.get("canvas_width") or 1080), int(cfg.get("canvas_height") or 1920))
            ))
        except Exception:
            f_amt = 0.0
    if sharpen <= 0.001 and f_amt <= 0.02 and vignette <= 0.001:
        return out

    img = out.astype(np.float32) * (1.0 / 255.0)
    if sharpen > 0.001:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
        img = np.clip(img + (img - blurred) * (sharpen * 1.15), 0.0, 1.0)
    if f_amt > 0.02:
        f_amt = min(2.5, f_amt)
        k = np.array(
            [[0.0, -f_amt * 0.25, 0.0], [-f_amt * 0.25, 1.0 + f_amt, -f_amt * 0.25], [0.0, -f_amt * 0.25, 0.0]],
            dtype=np.float32,
        )
        img = np.clip(cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
    if vignette > 0.001:
        img = img * _get_vignette_mask(img.shape[0], img.shape[1], vignette)[:, :, None]
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


def export_3d_lut_cube(cfg: dict[str, Any], out_path: str | Path, size: int = 33) -> str:
    """Bake exact HDR tone + Light + Color + 8-Color HSL into a standard `.cube` 3D LUT for FFmpeg `lut3d`."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 255.0, size, dtype=np.float32)
    # .cube order: R fastest, then G, then B
    b_idx, g_idx, r_idx = np.meshgrid(grid, grid, grid, indexing="ij")
    bgr = np.stack([b_idx.ravel(), g_idx.ravel(), r_idx.ravel()], axis=1).reshape(1, -1, 3).astype(np.uint8)
    graded = apply_color_grading_bgr(bgr, cfg, skip_spatial=True).reshape(-1, 3).astype(np.float32) / 255.0
    # Convert BGR -> RGB lines
    lines = [
        'TITLE "ReviewVideoProV2_CapCutHDR"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for b_v, g_v, r_v in graded:
        lines.append(f"{r_v:.6f} {g_v:.6f} {b_v:.6f}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def build_ffmpeg_color_vf(cfg: dict[str, Any], lut_cube_path: str | Path | None = None) -> str:
    """Build FFmpeg video filter chain matching exact CapCut HDR + 8-Color HSL preview."""
    if not has_active_grading(cfg):
        return ""

    hdr = max(0, min(100, int(cfg.get("hdr_strength", 0)))) / 100.0
    sharpen = max(0, min(100, int(cfg.get("cg_sharpen", 0)))) / 100.0
    vignette = max(0, min(100, int(cfg.get("cg_vignette", 0)))) / 100.0

    filters: list[str] = []
    if lut_cube_path is not None:
        cube_file = export_3d_lut_cube(cfg, lut_cube_path, size=33)
        esc = cube_file.replace("\\", "/").replace(":", "\\:")
        filters.append(f"lut3d='{esc}'")
    else:
        brightness = max(-50, min(50, int(cfg.get("cg_brightness", 0)))) / 100.0
        contrast = max(-50, min(50, int(cfg.get("cg_contrast", 0)))) / 50.0
        highlights = max(-50, min(50, int(cfg.get("cg_highlights", 0)))) / 50.0
        shadows = max(-50, min(50, int(cfg.get("cg_shadows", 0)))) / 50.0
        saturation = max(-50, min(50, int(cfg.get("cg_saturation", 0)))) / 50.0
        vibrance = max(-50, min(50, int(cfg.get("cg_vibrance", 0)))) / 50.0
        temp = max(-50, min(50, int(cfg.get("cg_temp", 0)))) / 50.0
        tint = max(-50, min(50, int(cfg.get("cg_tint", 0)))) / 50.0
        eq_b = round(brightness * 0.35 + hdr * 0.02, 3)
        eq_c = round(1.0 + contrast * 0.55 + hdr * 0.12, 3)
        eq_s = round(max(0.0, 1.0 + saturation * 0.80 + vibrance * 0.35 + hdr * 0.16), 3)
        eq_g = round(max(0.5, min(1.8, 1.0 + shadows * 0.14 - highlights * 0.08 + hdr * 0.06)), 3)
        if any(abs(v - d) > 0.005 for v, d in ((eq_b, 0.0), (eq_c, 1.0), (eq_s, 1.0), (eq_g, 1.0))):
            filters.append(f"eq=brightness={eq_b}:contrast={eq_c}:saturation={eq_s}:gamma={eq_g}")
        if abs(temp) > 0.01 or abs(tint) > 0.01:
            rm = round(temp * 0.14 + tint * 0.05, 3)
            gm = round(-tint * 0.11, 3)
            bm = round(-temp * 0.14 + tint * 0.05, 3)
            filters.append(f"colorbalance=rm={rm}:gm={gm}:bm={bm}")

    us_amt = round(min(2.0, sharpen * 1.15 + hdr * 0.45), 3)
    if us_amt > 0.02:
        filters.append(f"unsharp=5:5:{us_amt}:3:3:0.0")
    if vignette > 0.02:
        filters.append(f"vignette=angle={round(0.25 + vignette * 0.65, 3)}")

    return ",".join(filters)
