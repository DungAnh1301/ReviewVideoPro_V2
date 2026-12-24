"""CapCut-Style Canvas Background Engine for ReviewVideo Pro V2.

Supports all 4 CapCut Canvas (Nền) modes:
1. `blur`  — Live Gaussian-blurred source video frame (4 preset levels + custom strength 4..80)
2. `color` — Solid color (with quick CapCut color swatches + custom picker)
3. `style` — 12 built-in high-res aesthetic CapCut-style procedural templates (rendered to BGR/PNG)
4. `image` — Custom user background image (.jpg/.png/.webp)

Works identically for both real-time Studio preview (scaled fast) and Phase 2 FFmpeg GPU NVENC export (1080x1920).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


CANVAS_STYLES: list[dict[str, str]] = [
    {"key": "neon_purple",   "label": "💜 Tím Neon",       "swatch": "#7C3AED"},
    {"key": "sunset_glow",   "label": "🌅 Hoàng Hôn",      "swatch": "#F97316"},
    {"key": "ocean_deep",    "label": "🌊 Đại Dương",      "swatch": "#0284C7"},
    {"key": "gold_luxury",   "label": "✨ Vàng Đen",       "swatch": "#CA8A04"},
    {"key": "pastel_dream",  "label": "🌸 Pastel Mơ",      "swatch": "#F472B6"},
    {"key": "dark_grid",     "label": "🕸️ Lưới Tech",      "swatch": "#1E293B"},
    {"key": "marble_white",  "label": "🤍 Đá Marble",      "swatch": "#E2E8F0"},
    {"key": "paper_cream",   "label": "📜 Giấy Vintage",   "swatch": "#FDE68A"},
    {"key": "bokeh_warm",    "label": "💡 Bokeh Ấm",       "swatch": "#EA580C"},
    {"key": "emerald_aura",  "label": "💎 Ngọc Lục Bảo",   "swatch": "#10B981"},
    {"key": "crimson_stage", "label": "🎭 Đỏ Sân Khấu",    "swatch": "#DC2626"},
    {"key": "vaporwave",     "label": "🌆 Vaporwave",      "swatch": "#EC4899"},
]

QUICK_BG_COLORS: list[tuple[str, str]] = [
    ("Đen", "#000000"),
    ("Trắng", "#FFFFFF"),
    ("Than", "#111827"),
    ("Xanh đêm", "#0F172A"),
    ("Đỏ đô", "#450A0A"),
    ("Tím than", "#2E1065"),
    ("Kem", "#FEF3C7"),
    ("Hồng phấn", "#FCE7F3"),
    ("Xanh mint", "#D1FAE5"),
    ("Xanh trời", "#DBEAFE"),
]


def _hex_to_bgr(hx: str) -> tuple[int, int, int]:
    c = (hx or "#000000").strip().lstrip("#")
    if len(c) != 6:
        c = "000000"
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (b, g, r)


def _linear_grad(w: int, h: int, c1_hex: str, c2_hex: str, vertical: bool = True, c3_hex: str | None = None) -> np.ndarray:
    c1 = np.array(_hex_to_bgr(c1_hex), dtype=np.float32)
    c2 = np.array(_hex_to_bgr(c2_hex), dtype=np.float32)
    t = np.linspace(0.0, 1.0, h if vertical else w, dtype=np.float32)
    if c3_hex:
        c3 = np.array(_hex_to_bgr(c3_hex), dtype=np.float32)
        hi = t <= 0.5
        out_1d = np.empty((len(t), 3), dtype=np.float32)
        t1 = (t[hi] * 2.0)[:, None]
        t2 = ((t[~hi] - 0.5) * 2.0)[:, None]
        out_1d[hi] = c1 * (1.0 - t1) + c2 * t1
        out_1d[~hi] = c2 * (1.0 - t2) + c3 * t2
    else:
        out_1d = c1 * (1.0 - t[:, None]) + c2 * t[:, None]
    if vertical:
        img = np.repeat(out_1d[:, None, :], w, axis=1)
    else:
        img = np.repeat(out_1d[None, :, :], h, axis=0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _add_glow_orbs(img: np.ndarray, orbs: list[tuple[float, float, float, str, float]]) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    yy, xx = np.ogrid[:h, :w]
    for cx_f, cy_f, rad_f, hx, alpha in orbs:
        cx, cy = w * cx_f, h * cy_f
        rad = max(8.0, min(w, h) * rad_f)
        dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (rad * rad)
        mask = np.exp(-dist2 * 1.8).astype(np.float32) * alpha
        col = np.array(_hex_to_bgr(hx), dtype=np.float32)
        out = out * (1.0 - mask[:, :, None]) + col * mask[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


@lru_cache(maxsize=48)
def render_style_background_bgr(style_key: str, width: int = 360, height: int = 640) -> np.ndarray:
    """Generate a deterministic CapCut-style canvas background image (BGR uint8)."""
    w, h = max(32, int(width)), max(32, int(height))
    key = str(style_key or "neon_purple")

    if key == "neon_purple":
        img = _linear_grad(w, h, "#0F0728", "#3B0764", True, "#090D1F")
        img = _add_glow_orbs(img, [(0.18, 0.16, 0.55, "#A855F7", 0.55), (0.84, 0.82, 0.60, "#06B6D4", 0.45)])
    elif key == "sunset_glow":
        img = _linear_grad(w, h, "#451A03", "#EA580C", True, "#831843")
        img = _add_glow_orbs(img, [(0.50, 0.22, 0.65, "#FACC15", 0.42), (0.20, 0.85, 0.55, "#F43F5E", 0.40)])
    elif key == "ocean_deep":
        img = _linear_grad(w, h, "#082F49", "#0369A1", True, "#042F2E")
        img = _add_glow_orbs(img, [(0.80, 0.18, 0.55, "#38BDF8", 0.45), (0.25, 0.78, 0.55, "#2DD4BF", 0.38)])
    elif key == "gold_luxury":
        img = _linear_grad(w, h, "#09090B", "#1C1917", True, "#09090B")
        img = _add_glow_orbs(img, [(0.15, 0.15, 0.45, "#EAB308", 0.35), (0.85, 0.85, 0.50, "#F59E0B", 0.32), (0.5, 0.5, 0.6, "#78350F", 0.25)])
    elif key == "pastel_dream":
        img = _linear_grad(w, h, "#FBCFE8", "#DDD6FE", True, "#BAE6FD")
        img = _add_glow_orbs(img, [(0.2, 0.2, 0.5, "#FDE68A", 0.45), (0.8, 0.75, 0.5, "#A7F3D0", 0.40)])
    elif key == "dark_grid":
        img = _linear_grad(w, h, "#020617", "#0F172A", True, "#020617")
        step = max(16, int(min(w, h) / 14))
        for x in range(0, w, step):
            cv2.line(img, (x, 0), (x, h), (45, 35, 25), 1)
        for y in range(0, h, step):
            cv2.line(img, (0, y), (w, y), (45, 35, 25), 1)
        img = _add_glow_orbs(img, [(0.5, 0.15, 0.5, "#38BDF8", 0.28), (0.5, 0.88, 0.5, "#6366F1", 0.28)])
    elif key == "marble_white":
        img = _linear_grad(w, h, "#F8FAFC", "#E2E8F0", True, "#F1F5F9")
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 14, (h // 4, w // 4)).astype(np.float32)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        vein = np.abs(np.sin(np.linspace(0, 9.0, h)[:, None] + noise * 0.08))
        vein_mask = (1.0 - np.power(vein, 0.22)) * 45.0
        img = np.clip(img.astype(np.float32) - vein_mask[:, :, None], 160, 255).astype(np.uint8)
    elif key == "paper_cream":
        img = _linear_grad(w, h, "#FEF3C7", "#FDE68A", True, "#F5D0A9")
        rng = np.random.default_rng(7)
        grain = rng.normal(0, 8.0, (h, w, 1)).astype(np.float32)
        img = np.clip(img.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    elif key == "bokeh_warm":
        img = _linear_grad(w, h, "#1C0A00", "#431407", True, "#0C0A09")
        rng = np.random.default_rng(99)
        overlay = img.copy()
        for _ in range(28):
            bx, by = int(rng.integers(0, w)), int(rng.integers(0, h))
            br = int(rng.integers(max(6, w // 28), max(14, w // 8)))
            col = _hex_to_bgr(str(rng.choice(["#FBBF24", "#FB923C", "#FEF08A", "#F472B6"])))
            cv2.circle(overlay, (bx, by), br, col, -1)
        overlay = cv2.GaussianBlur(overlay, (0, 0), sigmaX=max(4.0, w / 45.0))
        img = cv2.addWeighted(img, 0.55, overlay, 0.65, 0)
    elif key == "emerald_aura":
        img = _linear_grad(w, h, "#022C22", "#065F46", True, "#042F2E")
        img = _add_glow_orbs(img, [(0.25, 0.20, 0.55, "#34D399", 0.40), (0.78, 0.80, 0.55, "#0EA5E9", 0.35)])
    elif key == "crimson_stage":
        img = _linear_grad(w, h, "#18040A", "#7F1D1D", True, "#09090B")
        img = _add_glow_orbs(img, [(0.50, 0.14, 0.65, "#EF4444", 0.42), (0.50, 0.90, 0.50, "#F97316", 0.30)])
    else:  # vaporwave
        img = _linear_grad(w, h, "#1E1B4B", "#9D174D", True, "#0C4A6E")
        img = _add_glow_orbs(img, [(0.20, 0.25, 0.55, "#F472B6", 0.45), (0.82, 0.72, 0.55, "#22D3EE", 0.45)])

    return img


def render_live_blur_bgr(src_bgr: np.ndarray, out_w: int, out_h: int, strength: int = 24) -> np.ndarray:
    """Render a real CapCut-style Gaussian blurred background from the live video frame."""
    if src_bgr is None or src_bgr.size == 0:
        return render_style_background_bgr("ocean_deep", out_w, out_h)
    sh, sw = src_bgr.shape[:2]
    # Center-crop source to fill out_w x out_h without distortion
    scale = max(out_w / max(1.0, float(sw)), out_h / max(1.0, float(sh)))
    nw, nh = max(out_w, int(round(sw * scale))), max(out_h, int(round(sh * scale)))
    # Downsample first for ultra-fast smooth Gaussian blur (CapCut style!)
    # Work ở ~110px cạnh ngắn: nền đã blurred nên không thấy khác biệt (~0.4/255) mà nhanh gấp ~4x cho preview real-time
    work_scale = min(1.0, 110.0 / max(1.0, float(min(nw, nh))))
    ww, wh = max(16, int(round(nw * work_scale))), max(16, int(round(nh * work_scale)))
    resized = cv2.resize(src_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    cw, ch = max(8, int(round(out_w * work_scale))), max(8, int(round(out_h * work_scale)))
    x0 = max(0, (ww - cw) // 2)
    y0 = max(0, (wh - ch) // 2)
    cropped = resized[y0 : y0 + ch, x0 : x0 + cw]
    sigma = max(1.5, (max(4, min(80, int(strength))) / 2.2) * work_scale * 2.2)
    blurred = cv2.GaussianBlur(cropped, (0, 0), sigmaX=sigma)
    # Slight darkening (like CapCut blur canvas) so foreground pops
    blurred = np.clip(blurred.astype(np.float32) * 0.82, 0, 255).astype(np.uint8)
    return cv2.resize(blurred, (max(16, int(out_w)), max(16, int(out_h))), interpolation=cv2.INTER_LINEAR)


def export_canvas_bg_png(cfg: dict[str, Any], out_path: str | Path) -> str:
    """Export the configured Style or Custom Image background to a full-res PNG for Phase 2 FFmpeg render."""
    w = int(cfg.get("canvas_width", 1080))
    h = int(cfg.get("canvas_height", 1920))
    mode = str(cfg.get("bg_mode") or "blur")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if mode == "style":
        bgr = render_style_background_bgr(str(cfg.get("bg_style") or "neon_purple"), w, h)
        cv2.imwrite(str(p), bgr)
        return str(p)
    if mode == "image":
        src_p = str(cfg.get("bg_image_path") or "")
        if src_p and os.path.isfile(src_p):
            data = np.fromfile(src_p, dtype=np.uint8)
            raw = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None
            if raw is not None:
                sh, sw = raw.shape[:2]
                sc = max(w / max(1.0, float(sw)), h / max(1.0, float(sh)))
                nw, nh = max(w, int(round(sw * sc))), max(h, int(round(sh * sc)))
                rs = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_CUBIC)
                x0, y0 = max(0, (nw - w) // 2), max(0, (nh - h) // 2)
                cv2.imwrite(str(p), rs[y0 : y0 + h, x0 : x0 + w])
                return str(p)
    return ""
