"""ReviewVideo Pro V2 — Direct GPU NVENC Frame + 8-Color HSL HDR + Title + Karaoke Sub MP4 Renderer.

Produces ready-to-upload TikTok/YouTube MP4 parts directly (NO CapCut PC required!):
- Canvas aspect ratios: 9:16, 3:4, 4:3, 4:5, 1:1, 16:9
- All 5 CapCut Canvas background modes: blur (live Gaussian), style (12 presets), image, color, black
- Exact AutoTT/CapCut Crop + Independent X/Y Scale + Offset framing
- Real 33x33x33 3D LUT (.cube) export from `core.color_grading` (Smart HDR + 8-Color HSL + Sharpen + Vignette)
- High-DPI Pillow Title Pill overlay (no separate Part badge)
- Word-level Karaoke `.ass` subtitle burn with exact BGR `&H00BBGGRR` colors & bounce scale
- GPU `hevc_nvenc` (HEVC Main hvc1 chuẩn CapCut 1080p ~7.1 Mbps) / auto-fallback `libx265` with `BELOW_NORMAL_PRIORITY_CLASS`
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from core import cancel_manager, canvas_backgrounds, capcut_lut_filters, color_grading, hardware_manager

logger = logging.getLogger("V2FrameSubRenderer")

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
BELOW_NORMAL_PRIORITY = 0x00004000 if os.name == "nt" else 0
FFMPEG_FLAGS = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY

# Font Title Pill CapCut PC gốc của người dùng (assets/fonts):
# - Metropolis Medium (`en.ttf`): font Title Pill CapCut
_BUNDLED_FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
_TITLE_FONT_PATH = _BUNDLED_FONT_DIR / "Metropolis-Medium.ttf"
_CAPCUT_TITLE_FONT_NAMES = ("Metropolis-Medium.ttf", "Metropolis.ttf")


def _hex_to_ass_bgr(hex_color: str, alpha_hex: str = "00") -> str:
    """Convert `#RRGGBB` to ASS `&HAABBGGRR`."""
    s = str(hex_color or "#FFFFFF").strip().lstrip("#")
    if len(s) != 6:
        s = "FFFFFF"
    rr, gg, bb = s[0:2], s[2:4], s[4:6]
    return f"&H{alpha_hex}{bb}{gg}{rr}".upper()


def _ff_escape(path: str | Path) -> str:
    s = str(Path(path).resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _probe_video_info(video_path: str | Path) -> tuple[int, int, float]:
    """Return `(width, height, duration_sec)` using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=20)
        if res.returncode == 0:
            data = json.loads(res.stdout or "{}")
            st = (data.get("streams") or [{}])[0]
            w = int(st.get("width") or 1920)
            h = int(st.get("height") or 1080)
            dur = float((data.get("format") or {}).get("duration") or 0.0)
            return w, h, dur
    except Exception:
        pass
    return 1920, 1080, 0.0


CAPCUT_LIMITER_FILTER = (
    "acompressor=threshold=0.089:ratio=5:attack=20:release=250,"
    "asoftclip=type=tanh,"
    "alimiter=level_in=1:level_out=0.95:limit=0.95:attack=5:release=50"
)


def _strip_part_suffix(text: str) -> str:
    """Bỏ 'Part N' / 'Phần N' đã có sẵn trong tiêu đề để tránh hiện Part 2 lần."""
    s = str(text or "")
    s = re.sub(r"(?i)\s*[-–—|:]?\s*\b(?:part|phần|tập)\s*\d+\b", "", s)
    return re.sub(r"\s+", " ", s).strip(" -–—|:")


def format_part_badge(part_fmt: str, idx: int) -> str:
    """Chuẩn 100% AutoTT (video_renderer.py:44-55): 'Part' -> 'Part 1', 'part' -> 'part1', 'Phần' -> 'Phần 1', '#' -> '#1'."""
    raw = str(part_fmt or "").strip()
    if not raw:
        return f"Part {idx}"
    m_num = re.match(r"^(.*?)(\d+)$", raw)
    if m_num:
        return f"{m_num.group(1)}{idx}"
    if raw in ("#", "P", "p", "part"):
        return f"{raw}{idx}"
    return f"{raw} {idx}"


def _metropolis_supports_text(text: str) -> bool:
    """Metropolis Medium (en.ttf CapCut) chỉ có Latin + dấu câu Âu/Mỹ; tránh fallback nhầm sang Segoe UI."""
    for ch in str(text or ""):
        cp = ord(ch)
        if cp < 128:
            continue
        if 0xA0 <= cp <= 0x17F:
            continue
        if cp in (0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x20AC, 0x2212):
            continue
        return False
    return True


def _normalize_title_punctuation(text: str) -> str:
    """Đưa dấu câu fullwidth (thường gặp do AI/nhập liệu) về ASCII để font Metropolis hiển thị đúng."""
    trans = str.maketrans({
        "？": "?", "！": "!", "，": ",", "：": ":", "；": ";",
        "（": "(", "）": ")", "［": "[", "］": "]", "　": " ",
    })
    return str(text or "").translate(trans)


def _pick_multinational_font(text: str, country_code: str, font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Chuẩn 100% AutoTT (video_renderer.py:259-285): tự chọn font đa quốc gia (Việt/Anh/Nhật/Hàn/Trung/Thái/Nga/Ả Rập) không bao giờ lỗi dấu hay ô vuông."""
    fonts_dir = Path(r"C:\Windows\Fonts")
    cc = (country_code or "US").strip().upper()
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", text) or cc in ("JP", "CN", "TW", "ZH"):
        candidates = ["YuGothB.ttc", "msgothic.ttc", "msyhbd.ttc"]
    elif re.search(r"[\uac00-\ud7af]", text) or cc == "KR":
        candidates = ["malgunbd.ttf", "malgun.ttf"]
    elif re.search(r"[\u0e00-\u0e7f]", text) or cc == "TH":
        candidates = ["leelawdb.ttf", "tahomabd.ttf"]
    elif re.search(r"[\u0600-\u06ff]", text) or cc in ("SA", "PK", "AE"):
        candidates = ["tahomabd.ttf", "arialbd.ttf", "segoeui.ttf"]
    elif re.search(r"[\u0400-\u04ff]", text) or cc in ("RU", "UA"):
        candidates = ["seguibl.ttf", "segoeuib.ttf", "arialbd.ttf"]
    elif re.search(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵąęśćżźńł]", text, re.I) or cc in ("VN", "VI", "PL", "BL"):
        candidates = ["segoeuib.ttf", "seguisb.ttf", "arialbd.ttf"]
    else:
        # CapCut title pill dùng Metropolis Medium (en.ttf): hỗ trợ Latin mở rộng + dấu câu thông minh.
        if _TITLE_FONT_PATH.is_file() and _metropolis_supports_text(text):
            try:
                return ImageFont.truetype(str(_TITLE_FONT_PATH), max(14, int(font_size)))
            except Exception:
                pass
        candidates = ["segoeuib.ttf", "seguisb.ttf", "arialbd.ttf", "ariblk.ttf"]
    candidates.extend(["segoeuib.ttf", "arialbd.ttf", "tahomabd.ttf"])
    sz = max(14, int(font_size))
    for fname in candidates:
        p = fonts_dir / fname
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), sz)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_balanced_two_lines(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: int) -> list[str]:
    """Chuẩn 100% AutoTT (video_renderer.py:288-322): chia đều 2 hàng cân đối độ rộng thẩm mỹ mẫu Mỹ."""
    clean = " ".join(text.split()).strip()
    if not clean:
        return []
    bb = font.getbbox(clean)
    if (bb[2] - bb[0]) <= max_w:
        return [clean]
    words = clean.split(" ")
    if len(words) >= 2:
        best_pair = None
        best_diff = 10**9
        for i in range(1, len(words)):
            l1 = " ".join(words[:i])
            l2 = " ".join(words[i:])
            w1 = font.getbbox(l1)[2] - font.getbbox(l1)[0]
            w2 = font.getbbox(l2)[2] - font.getbbox(l2)[0]
            if w1 <= max_w and w2 <= max_w:
                diff = abs(w1 - w2)
                if diff < best_diff:
                    best_diff = diff
                    best_pair = [l1, l2]
        if best_pair:
            return best_pair
    return []


def _wrap_text_by_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: int,
) -> list[str]:
    """Word-wrap text using REAL measured pixel widths via `draw.textbbox()` so text NEVER overflows."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bw = draw.textbbox((0, 0), cand, font=font)[2]
        if bw <= max_width_px:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _hex_to_rgba(hx: str, alpha: int = 242) -> tuple[int, int, int, int]:
    s = str(hx or "#056ED9").strip().lstrip("#")
    if len(s) != 6:
        s = "056ED9"
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), alpha
    except Exception:
        return 5, 110, 217, alpha


def render_title_overlay_png(
    title_text: str,
    frame_cfg: dict[str, Any],
    out_png: str | Path,
    part_label: str = "",
    country_code: str = "US",
) -> str | None:
    """Render crisp transparent Title Card + AutoTT Part Badge PNG (supports AutoTT sharp_sync, rounded_custom, white_pill, dark_pill, shadow_text)."""
    clean_title = _normalize_title_punctuation(re.sub(r"\s*#\S+", "", str(title_text or "")).strip())
    show_title = bool(clean_title) and bool(frame_cfg.get("show_part_header", True))
    clean_part = str(part_label or "").strip()
    show_part = bool(clean_part) and bool(frame_cfg.get("show_part_badge", True))
    if not show_title and not show_part:
        return None

    cw = int(frame_cfg.get("canvas_width") or 1080)
    ch = int(frame_cfg.get("canvas_height") or 1920)
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = cw // 2
    style = str(frame_cfg.get("part_header_style") or "white_pill").strip().lower()
    is_sharp = (style == "sharp_sync")

    if show_title:
        fsize = max(22, min(96, int(frame_cfg.get("part_header_font_size") or 48)))
        y_pct = max(4.0, min(88.0, float(frame_cfg.get("part_header_y_pct") or 12.0)))
        is_white = (style == "white_pill")
        if is_sharp:
            max_text_w = cw - 148
        elif is_white:
            max_text_w = int(cw * 0.845)
        else:
            max_text_w = int(cw * 0.82)
        # CapCut title pill wraps greedy theo bề rộng tối đa (không chia đôi cân đối kiểu AutoTT).
        while True:
            font = _pick_multinational_font(clean_title, country_code, fsize)
            bold = max(1, round(fsize * 0.026)) if frame_cfg.get("part_header_bold", False) else 0
            lines = _wrap_text_by_pixels(draw, clean_title, font, max_text_w - 2 * bold)
            widest = max((font.getbbox(ln)[2] - font.getbbox(ln)[0] for ln in lines), default=0)
            if (len(lines) <= 3 and widest <= max_text_w) or fsize <= 20:
                break
            fsize -= 3
        lines = lines[:3]
        if lines:
            metrics = []
            max_lw = 0
            for ln in lines:
                bb = font.getbbox(ln, stroke_width=bold)
                lw, lh = bb[2] - bb[0], bb[3] - bb[1]
                metrics.append((ln, lw, lh, bb[0], bb[1]))
                max_lw = max(max_lw, lw)

            if is_sharp:
                line_gap = 14
                pad_x = 44
                pad_y = 24
            elif is_white:
                # Đo từ export CapCut PC thật (1080×1440): pill 968px, pad ~30px, bo góc ~30px.
                line_gap = max(10, int(fsize * 0.30))
                pad_x = max(24, int(fsize * 0.52))
                pad_y = max(16, int(fsize * 0.52))
            else:
                line_gap = max(8, int(fsize * 0.24))
                pad_x = max(26, int(fsize * 0.62))
                pad_y = max(15, int(fsize * 0.40))
            text_h = sum(m[2] for m in metrics) + line_gap * (len(metrics) - 1)
            min_card_w = int(cw * 0.86) if is_sharp else 0
            box_w = min(cw - 56, max(min_card_w, max_lw + pad_x * 2))
            box_h = text_h + pad_y * 2
            cy = int(ch * (y_pct / 100.0))
            x0 = max(24, cx - box_w // 2)
            y0 = max(16, min(ch - box_h - 16, cy - box_h // 2))
            x1 = x0 + box_w
            y1 = y0 + box_h
            if is_sharp:
                rad = 0
            elif is_white:
                rad = max(18, int(fsize * 0.52))
            else:
                rad = max(16, int(fsize * 0.36))

            stroke_fill = None
            if style in ("sharp_sync", "rounded_custom"):
                bg_rgba = _hex_to_rgba(str(frame_cfg.get("part_header_bg_color") or "#056ED9"), 255 if is_sharp else 248)
                fg_rgba = _hex_to_rgba(str(frame_cfg.get("part_header_text_color") or "#FFFFFF"), 255)
                if abs(bg_rgba[0] - fg_rgba[0]) + abs(bg_rgba[1] - fg_rgba[1]) + abs(bg_rgba[2] - fg_rgba[2]) < 25:
                    lum = 0.299 * bg_rgba[0] + 0.587 * bg_rgba[1] + 0.114 * bg_rgba[2]
                    fg_rgba = (15, 23, 42, 255) if lum > 150 else (255, 255, 255, 255)
                if rad > 0:
                    draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=bg_rgba)
                else:
                    draw.rectangle([x0, y0, x1, y1], fill=bg_rgba)
                txt_fill = fg_rgba
            elif style == "white_pill":
                rad_wp = max(20, int(fsize * 0.44))
                draw.rounded_rectangle([x0, y0, x1, y1], radius=rad_wp, fill=(255, 255, 255, 255))
                txt_fill = (0, 0, 0, 255)
            elif style == "dark_pill":
                draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=(15, 23, 42, 228), outline=(148, 163, 184, 160), width=2)
                txt_fill = (255, 255, 255, 255)
            else:
                txt_fill = _hex_to_rgba(str(frame_cfg.get("part_header_text_color") or "#FFFFFF"), 255)
                stroke_fill = (0, 0, 0, 255)

            cur_y = y0 + pad_y
            for ln, lw, lh, ox, oy in metrics:
                lx = x0 + (box_w - lw) // 2 - ox
                if stroke_fill:
                    draw.text((lx, cur_y - oy), ln, font=font, fill=txt_fill, stroke_width=max(3, fsize // 11) + bold, stroke_fill=stroke_fill)
                if bold or not stroke_fill:
                    draw.text((lx, cur_y - oy), ln, font=font, fill=txt_fill, stroke_width=bold, stroke_fill=txt_fill)
                cur_y += lh + line_gap

    if show_part:
        p_fsize = max(24, min(110, int(frame_cfg.get("part_badge_font_size") or (68 if is_sharp else 56))))
        p_ypct = max(5.0, min(94.0, float(frame_cfg.get("part_badge_y_pct") or 85.0)))
        p_bg = _hex_to_rgba(str(frame_cfg.get("part_badge_bg_color") or "#056ED9"), 255 if is_sharp else 242)
        p_fg = _hex_to_rgba(str(frame_cfg.get("part_badge_text_color") or "#FFFFFF"), 255)
        if abs(p_bg[0] - p_fg[0]) + abs(p_bg[1] - p_fg[1]) + abs(p_bg[2] - p_fg[2]) < 25:
            lum = 0.299 * p_bg[0] + 0.587 * p_bg[1] + 0.114 * p_bg[2]
            p_fg = (15, 23, 42, 255) if lum > 150 else (255, 255, 255, 255)
        p_font = _pick_multinational_font(clean_part, country_code, p_fsize)
        pb = p_font.getbbox(clean_part)
        pw, ph = pb[2] - pb[0], pb[3] - pb[1]
        ppad_x = 46 if is_sharp else max(28, int(p_fsize * 0.55))
        ppad_y = 24 if is_sharp else max(13, int(p_fsize * 0.30))
        pbox_w = min(cw - 48, pw + ppad_x * 2)
        pbox_h = ph + ppad_y * 2
        pcy = int(ch * (p_ypct / 100.0))
        px0 = max(24, cx - pbox_w // 2)
        py0 = max(16, min(ch - pbox_h - 16, pcy - pbox_h // 2))
        if is_sharp:
            draw.rectangle([px0, py0, px0 + pbox_w, py0 + pbox_h], fill=p_bg)
        else:
            prad = max(12, int(p_fsize * 0.26))
            draw.rounded_rectangle([px0, py0, px0 + pbox_w, py0 + pbox_h], radius=prad, fill=p_bg)
        draw.text((px0 + (pbox_w - pw) // 2 - pb[0], py0 + ppad_y - pb[1]), clean_part, font=p_font, fill=p_fg)

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), "PNG")
    return str(out_path)


def _parse_srt_to_cues(srt_path: str | Path) -> list[dict[str, Any]]:
    p = Path(srt_path)
    if not p.is_file():
        return []
    raw = p.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    blocks = re.split(r"\r?\n\r?\n+", raw)
    cues: list[dict[str, Any]] = []
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        text_start = 0
        for i, ln in enumerate(lines[:3]):
            m = ts_re.search(ln)
            if m:
                text_start = i + 1
                break
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = [int(x) for x in m.groups()]
        st = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        ed = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        txt = " ".join(lines[text_start:]).strip()
        if txt and ed > st:
            cues.append({"start": st, "end": ed, "text": txt})
    return cues


def build_karaoke_ass(
    cues: list[dict[str, Any]],
    frame_cfg: dict[str, Any],
    out_ass: str | Path,
    clip_start: float = 0.0,
    clip_end: float | None = None,
) -> str | None:
    """Generate CapCut-style word-pop Karaoke `.ass` subtitle file (exact BGR hex colors)."""
    if not bool(frame_cfg.get("sub_enabled", True)) or not cues:
        return None

    cw = int(frame_cfg.get("canvas_width") or 1080)
    ch = int(frame_cfg.get("canvas_height") or 1920)
    font_name = str(frame_cfg.get("sub_font") or "Arial Black").strip()
    font_size = max(24, min(160, int(frame_cfg.get("sub_font_size") or 88)))
    # Chuẩn 1:1 WYSIWYG giữa Qt QFont.setPixelSize(px) và libass Windows GDI cell height (tmHeight ≈ 1.42 × pixel size)
    ass_font_size = max(32, int(round(font_size * 1.42)))
    words_per_line = max(1, min(6, int(frame_cfg.get("sub_words_per_line") or 2)))
    text_bgr = _hex_to_ass_bgr(str(frame_cfg.get("sub_text_color") or "#FFFFFF"))
    active_bgr = _hex_to_ass_bgr(str(frame_cfg.get("sub_active_color") or "#FFE600"))
    outline_bgr = _hex_to_ass_bgr(str(frame_cfg.get("sub_outline_color") or "#000000"))
    outline_w = max(0, min(14, int(frame_cfg.get("sub_outline_width") or 4)))
    ass_outline_w = round(outline_w * 1.35, 1)
    shadow_d = 4 if bool(frame_cfg.get("sub_shadow", True)) else 0
    sub_y_pct = max(10.0, min(94.0, float(frame_cfg.get("sub_y_pct") or 76.0)))
    pop_scale = max(100, min(145, int(frame_cfg.get("sub_pop_scale_pct") or 118)))

    # Alignment=2 (bottom-center) with MarginV mapped directly from `sub_y_pct` (center-baseline aligned with preview)
    margin_v = max(20, int(round(ch * (1.0 - sub_y_pct / 100.0) - font_size * 0.42)))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {cw}\n"
        f"PlayResY: {ch}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{ass_font_size},{text_bgr},{active_bgr},{outline_bgr},&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{ass_outline_w},{shadow_d},2,48,48,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    # Flatten into word-timed tokens inside `[clip_start, clip_end]`
    word_tokens: list[tuple[float, float, str]] = []
    for c in cues:
        cs = float(c.get("start") or 0.0)
        ce = float(c.get("end") or 0.0)
        if clip_end is not None and cs >= clip_end:
            continue
        if ce <= clip_start:
            continue
        words_meta = c.get("words")
        if isinstance(words_meta, list) and words_meta:
            for w in words_meta:
                ws = float(w.get("start") or cs)
                we = float(w.get("end") or ce)
                wt = str(w.get("word") or w.get("text") or "").strip()
                if not wt:
                    continue
                if clip_end is not None and ws >= clip_end:
                    continue
                if we <= clip_start:
                    continue
                word_tokens.append((max(0.0, ws - clip_start), max(0.05, min(ce if clip_end is None else clip_end, we) - clip_start), wt))
        else:
            raw_words = [w for w in str(c.get("text") or "").split() if w.strip()]
            if not raw_words:
                continue
            rs = max(clip_start, cs)
            re_t = min(clip_end, ce) if clip_end is not None else ce
            span = max(0.08, re_t - rs)
            step = span / len(raw_words)
            for idx, wt in enumerate(raw_words):
                ws = (rs + idx * step) - clip_start
                we = (rs + (idx + 1) * step) - clip_start
                word_tokens.append((max(0.0, ws), max(ws + 0.04, we), wt))

    if not word_tokens:
        return None

    # Group into chunks of `words_per_line` and emit per-word highlight events (only shrink if genuinely wider than canvas!)
    safe_line_w = max(360.0, float(cw - 96))
    ev_lines: list[str] = []
    for i in range(0, len(word_tokens), words_per_line):
        grp = word_tokens[i : i + words_per_line]
        full_str = " ".join(w[2] for w in grp)
        est_px = len(full_str) * float(font_size) * 0.56
        base_scale = min(100, max(68, int(round((safe_line_w / max(1.0, est_px)) * 100.0))))
        eff_pop = min(pop_scale, int(round(base_scale * (float(pop_scale) / 100.0))))
        scale_prefix = f"\\fscx{base_scale}\\fscy{base_scale}" if base_scale < 100 else ""
        for active_idx, (ws, we, _) in enumerate(grp):
            parts_txt: list[str] = []
            for j, (_, _, wt) in enumerate(grp):
                safe_w = wt.replace("{", "").replace("}", "").replace("\\", "")
                if j == active_idx:
                    if eff_pop > base_scale + 2:
                        parts_txt.append(
                            f"{{\\c{active_bgr}\\fscx{eff_pop}\\fscy{eff_pop}\\t(0,90,\\fscx{base_scale}\\fscy{base_scale})}}{safe_w}{{\\r{scale_prefix}}}"
                        )
                    else:
                        parts_txt.append(f"{{\\c{active_bgr}{scale_prefix}}}{safe_w}{{\\r{scale_prefix}}}")
                else:
                    parts_txt.append(f"{{{scale_prefix}}}{safe_w}" if scale_prefix else safe_w)
            ev_lines.append(
                f"Dialogue: 0,{_fmt_ass_time(ws)},{_fmt_ass_time(we)},Default,,0,0,0,,{' '.join(parts_txt)}"
            )

    out_path = Path(out_ass)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(ev_lines) + "\n", encoding="utf-8")
    return str(out_path)


# Hồ sơ xuất chuẩn CapCut PC 1080p30 — đo trực tiếp từ file CapCut gốc của user:
# - 37 file 3:4   1080×1440: HEVC Main hvc1, 30fps, video 6837–7280 kbps (TB 7105)
# - 64 file 9:16  1080×1920: HEVC Main hvc1, 30fps, video 6617–7670 kbps (TB 7186)
# Cả hai tỉ lệ đều ghi cùng tag `bitrate=10200000`, audio AAC LC 44.1kHz stereo ~192 kbps,
# yuv420p bt709 / tv. Bitrate CapCut là theo tier 1080p30 (không chia theo số pixel / tỉ lệ),
# nên mọi tỉ lệ 1080p30 (3:4, 9:16, 4:3, 4:5, 1:1, 16:9) dùng chung mức dưới đây.
CAPCUT_VIDEO_BITRATE = "7.1M"
CAPCUT_VIDEO_MAXRATE = "10.2M"
CAPCUT_VIDEO_BUFSIZE = "14.2M"
CAPCUT_AUDIO_BITRATE = "192k"
CAPCUT_AUDIO_SAMPLE_RATE = "44100"
CAPCUT_COLOR_FILTER = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
CAPCUT_COLOR_ARGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]

_HEVC_BY_HW = {
    "h264_nvenc": "hevc_nvenc",
    "hevc_nvenc": "hevc_nvenc",
    "h264_qsv": "hevc_qsv",
    "hevc_qsv": "hevc_qsv",
    "h264_amf": "hevc_amf",
    "hevc_amf": "hevc_amf",
}
_HEVC_AVAIL_CACHE: dict[str, bool] = {}


def _hevc_encoder_available(name: str) -> bool:
    """Kiểm tra nhanh encoder HEVC phần cứng có chạy được trên máy không (có cache)."""
    if name in _HEVC_AVAIL_CACHE:
        return _HEVC_AVAIL_CACHE[name]
    opts = {
        "hevc_nvenc": ["-preset", "p4", "-b:v", "1M"],
        "hevc_qsv": ["-preset", "veryfast", "-b:v", "1M"],
        "hevc_amf": ["-quality", "balanced", "-b:v", "1M"],
    }.get(name, ["-b:v", "1M"])
    try:
        ok = bool(hardware_manager.test_encoder_with_options(name, opts))
    except Exception:
        ok = False
    _HEVC_AVAIL_CACHE[name] = ok
    return ok


def _capcut_rate_args() -> list[str]:
    """Bitrate tier 1080p30 của CapCut: target 7.1 Mbps, maxrate 10.2 Mbps (tag CapCut = 10200000).

    Đo thực tế CapCut cho cùng kết quả dù 3:4 (1080×1440) hay 9:16 (1080×1920):
    video ~7.1–7.2 Mbps, nên áp dụng chung cho mọi tỉ lệ trong tier 1080p30.
    """
    return ["-b:v", CAPCUT_VIDEO_BITRATE, "-maxrate", CAPCUT_VIDEO_MAXRATE, "-bufsize", CAPCUT_VIDEO_BUFSIZE]


def _libx265_args() -> list[str]:
    """Fallback CPU: libx265 cùng hồ sơ HEVC Main hvc1 / bt709 / ~7.1 Mbps như CapCut."""
    return [
        "-c:v", "libx265", "-preset", "veryfast", *_capcut_rate_args(),
        "-profile:v", "main", "-tag:v", "hvc1", *CAPCUT_COLOR_ARGS,
        "-pix_fmt", "yuv420p", "-x265-params", "log-level=error",
    ]


def _gpu_encoder_args() -> tuple[str, list[str]]:
    hw = hardware_manager.get_hardware_profile() or {}
    hw_enc = str(hw.get("encoder") or "libx264").strip()
    hevc_enc = _HEVC_BY_HW.get(hw_enc, "")
    rate_args = _capcut_rate_args()
    if hevc_enc and _hevc_encoder_available(hevc_enc):
        if hevc_enc == "hevc_nvenc":
            return hevc_enc, [
                "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", *rate_args,
                "-profile:v", "main", "-tag:v", "hvc1", *CAPCUT_COLOR_ARGS, "-pix_fmt", "yuv420p",
            ]
        if hevc_enc == "hevc_qsv":
            return hevc_enc, [
                "-c:v", "hevc_qsv", "-preset", "veryfast", *rate_args,
                "-profile:v", "main", "-tag:v", "hvc1", *CAPCUT_COLOR_ARGS, "-pix_fmt", "yuv420p",
            ]
        if hevc_enc == "hevc_amf":
            return hevc_enc, [
                "-c:v", "hevc_amf", "-quality", "balanced", *rate_args,
                "-profile:v", "main", "-tag:v", "hvc1", *CAPCUT_COLOR_ARGS, "-pix_fmt", "yuv420p",
            ]
    # Không có HEVC phần cứng → CPU libx265 vẫn xuất đúng chuẩn HEVC Main hvc1 như CapCut.
    return "libx265", _libx265_args()


def _compute_output_size(cw: int, ch: int, frame_cfg: dict[str, Any] | None = None) -> tuple[int, int]:
    """Chuẩn xuất CapCut 1080p: cạnh ngắn = 1080, cạnh dài tối đa 1920, giữ đúng tỉ lệ khung.

    - 9:16 1080×1920 → 1080×1920
    - 3:4  1440×1920 → 1080×1440
    - 4:3  1440×1080 → 1440×1080
    - 4:5  1080×1350 → 1080×1350
    - 1:1  1080×1080 → 1080×1080
    - 16:9 1920×1080 → 1920×1080
    - 4K   3840×2160 → 1920×1080
    Overlay/title/sub vẫn render ở canvas gốc rồi scale toàn khung ở bước cuối,
    nên bố cục không bị lệch. Có thể override bằng `max_output_width` / `max_output_height`.
    """
    cfg = frame_cfg or {}
    try:
        max_w = int(cfg.get("max_output_width") or 1080)
    except (TypeError, ValueError):
        max_w = 1080
    try:
        max_h = int(cfg.get("max_output_height") or 1920)
    except (TypeError, ValueError):
        max_h = 1920
    cw = max(2, int(cw))
    ch = max(2, int(ch))
    short_cap = max(2, min(max_w, max_h))
    long_cap = max(2, max(max_w, max_h))
    short_side = min(cw, ch)
    long_side = max(cw, ch)
    scale = min(1.0, short_cap / short_side, long_cap / long_side)
    if scale >= 1.0:
        return cw, ch
    out_w = max(2, int(round(cw * scale)) // 2 * 2)
    out_h = max(2, int(round(ch * scale)) // 2 * 2)
    return out_w, out_h


def _exec_cancelable_ffmpeg(cmd: list[str], timeout_sec: int) -> tuple[int, str]:
    cancel_manager.check_cancelled()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=FFMPEG_FLAGS,
    )
    cancel_manager.register_proc(proc)
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
        cancel_manager.check_cancelled()
        return int(proc.returncode or 0), (err_s or out_s or "")
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    finally:
        cancel_manager.unregister_proc(proc)


def _run_ffmpeg_with_fallback(cmd_gpu: list[str], cmd_cpu: list[str], label: str) -> None:
    rc, err1 = _exec_cancelable_ffmpeg(cmd_gpu, timeout_sec=900)
    if rc == 0:
        return
    if cmd_cpu != cmd_gpu:
        logger.warning("⚠️ [%s] GPU encoder lỗi (code %d) → Tự chuyển sang CPU libx265 (HEVC)...", label, rc)
        rc2, err2 = _exec_cancelable_ffmpeg(cmd_cpu, timeout_sec=1200)
        if rc2 == 0:
            return
        raise RuntimeError(f"[{label}] FFmpeg lỗi cả GPU lẫn CPU: {err2[-600:]}")
    raise RuntimeError(f"[{label}] FFmpeg lỗi (code {rc}): {err1[-600:]}")


MIN_BKT_PART_SEC: float = 70.0  # Chuẩn 100% Review V1 (part_splitter.py DEFAULT_MIN_PART_SEC = 70.0s = 1p10s/Part sau speed!)
MIN_BKT_UPLOAD_SEC: float = 60.5  # Chốt chặn sinh tử chống mất BKT (< 1 phút tuyệt đối không cắt lẻ / không đăng!)


def compute_split_ranges(
    total_dur: float,
    split_parts: int,
    cues: list[dict[str, Any]] | None = None,
    speed: float = 1.0,
    min_part_sec: float = MIN_BKT_PART_SEC,
) -> list[tuple[float, float]]:
    """Chia `[0, total_dur]` chuẩn 100% Review V1 (`part_splitter.py`):
    - Tính trên thời lượng thành phẩm SAU KHI ÁP `speed`.
    - BẮT BUỘC mỗi Part >= `min_part_sec` (mặc định 70.0s = 1 phút 10 giây).
    - Nếu tổng video không đủ `2 × 70s = 140s` (VD: 1p42s), TỰ ĐỘNG GIỮ NGUYÊN 1 PART (không bao giờ cắt rớt dưới 1 phút!).
    """
    n = int(split_parts or 0)
    eff_speed = max(0.5, min(2.0, float(speed or 1.0)))
    out_total = total_dur / eff_speed
    floor_out = max(61.0, float(min_part_sec or MIN_BKT_PART_SEC))
    floor_raw = floor_out * eff_speed
    max_by_dur = max(1, int(out_total // floor_out))

    if n <= 1:
        return [(0.0, total_dur)]
    if max_by_dur < 2:
        logger.warning(
            "⚠️ [Bảo Vệ BKT >= 1p10s] Thành phẩm dài %.1fs (< %.0fs = 2 × %.0fs) — tự động giữ nguyên 1 Part (%.1fs) chuẩn Review V1, tuyệt đối không cắt dưới 1 phút!",
            out_total,
            floor_out * 2.0,
            floor_out,
            out_total,
        )
        return [(0.0, total_dur)]

    eff_n = min(n, max_by_dur)
    if eff_n < n:
        logger.info(
            "✂️ [Bảo Vệ BKT >= 1p10s] Hạ số Part từ %d xuống %d để đảm bảo mỗi Part >= %.0fs (sau speed %.2fx, tổng %.1fs).",
            n,
            eff_n,
            floor_out,
            eff_speed,
            out_total,
        )

    cue_ends = sorted({float(c.get("end") or 0.0) for c in (cues or []) if 2.0 < float(c.get("end") or 0.0) < total_dur - 2.0})
    cuts: list[float] = [0.0]
    for k in range(1, eff_n):
        ideal = total_dur * (k / eff_n)
        rem_parts = eff_n - k
        prev_cut = cuts[-1]
        min_here = prev_cut + floor_raw
        max_here = total_dur - rem_parts * floor_raw
        if cue_ends and max_here >= min_here:
            feasible = [t for t in cue_ends if min_here <= t <= max_here]
            if feasible:
                cand = min(feasible, key=lambda t: abs(t - ideal))
                if abs(cand - ideal) <= min(20.0, total_dur / (eff_n * 2.2)):
                    cuts.append(round(cand, 3))
                    continue
        clamped_ideal = min(max(ideal, min_here), max(min_here, max_here))
        cuts.append(round(clamped_ideal, 3))
    cuts.append(round(total_dur, 3))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] >= 1.0]


def _find_nearest_silence_cut(src_path: str | Path, target_t: float, window_sec: float = 4.0) -> float:
    """Use fast ffmpeg silencedetect in `[target_t - window, target_t + window]` to snap cut into a natural pause (~0.25s)."""
    t_lo = max(0.0, target_t - window_sec)
    span = window_sec * 2.0
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats",
                "-ss", f"{t_lo:.3f}", "-t", f"{span:.3f}",
                "-i", str(src_path),
                "-vn", "-af", "silencedetect=noise=-32dB:d=0.22",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
            creationflags=CREATE_NO_WINDOW, timeout=12,
        )
        txt = res.stderr or ""
        starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", txt)]
        ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", txt)]
        mids: list[float] = []
        for i, s_rel in enumerate(starts):
            e_rel = ends[i] if i < len(ends) else (s_rel + 0.25)
            mids.append(t_lo + (s_rel + e_rel) * 0.5)
        if mids:
            return min(mids, key=lambda x: abs(x - target_t))
    except Exception:
        pass
    return target_t


def compute_fast_chop_ranges(
    total_dur: float,
    split_parts: int,
    trim_start_sec: float = 5.0,
    trim_end_sec: float = 10.0,
    src_path: str | Path = "",
    speed: float = 1.0,
    min_part_sec: float = MIN_BKT_PART_SEC,
) -> list[tuple[float, float]]:
    """Compute clean `[t0, t1]` Part ranges for Fast Chop (0-AI mode) with strict BKT >= 70s/Part floor after speed."""
    if total_dur <= 1.0:
        return [(0.0, max(0.5, total_dur))]
    eff_speed = max(0.5, min(2.0, float(speed or 1.0)))
    floor_out = max(61.0, float(min_part_sec or MIN_BKT_PART_SEC))
    floor_raw = floor_out * eff_speed

    ts = max(0.0, float(trim_start_sec or 0.0))
    te = max(0.0, float(trim_end_sec or 0.0))
    # Không cắt đầu/đuôi lố làm video rớt dưới 1p05s nếu video gốc vốn đủ dài
    if total_dur >= 63.0 * eff_speed and (total_dur - ts - te) < 63.0 * eff_speed:
        spare = max(0.0, total_dur - 63.0 * eff_speed)
        scale = spare / max(0.1, ts + te)
        ts *= scale
        te *= scale
    elif ts + te >= total_dur - 12.0:
        max_trim = max(0.0, total_dur * 0.20)
        scale = max_trim / max(0.1, ts + te)
        ts *= scale
        te *= scale
    body_start = ts
    body_end = max(body_start + 5.0, total_dur - te)
    body_dur = body_end - body_start
    out_body_dur = body_dur / eff_speed
    max_by_dur = max(1, int(out_body_dur // floor_out))

    req_n = int(split_parts or 0)
    if req_n <= 0:
        # Auto BKT-safe split: ~78s/part sau speed, khóa cứng mỗi Part >= 70s
        n_parts = max(1, min(max_by_dur, int(round(out_body_dur / 78.0))))
    else:
        if req_n >= 2 and max_by_dur < req_n:
            logger.warning(
                "⚠️ [Băm Nhanh — Bảo Vệ BKT >= 1p10s] Hạ từ %d Part xuống %d Part (tổng sau speed %.1fs) để không có Part nào < %.0fs!",
                req_n,
                max_by_dur,
                out_body_dur,
                floor_out,
            )
        n_parts = max(1, min(12, req_n, max_by_dur))

    if n_parts <= 1 or max_by_dur < 2:
        return [(round(body_start, 3), round(body_end, 3))]

    step = body_dur / n_parts
    cuts = [body_start]
    for i in range(1, n_parts):
        ideal = body_start + step * i
        rem_parts = n_parts - i
        min_here = cuts[-1] + floor_raw
        max_here = body_end - rem_parts * floor_raw
        if src_path and os.path.isfile(str(src_path)) and max_here >= min_here:
            snapped = _find_nearest_silence_cut(src_path, ideal, window_sec=min(4.0, step * 0.25))
            if min_here <= snapped <= max_here:
                cuts.append(snapped)
                continue
        cuts.append(min(max(ideal, min_here), max(min_here, max_here)))
    cuts.append(body_end)
    return [(round(cuts[i], 3), round(cuts[i + 1], 3)) for i in range(len(cuts) - 1)]


def _sanitize_mp4_filename(title: str, hashtags: str, part_idx: int, total_parts: int) -> str:
    """Đặt tên file MP4 chuẩn Review V1 + AutoTT (video_renderer.py:560, 633): tự lọc bỏ 'Part N' cũ trong tiêu đề trước khi gắn `- Part idx`."""
    t = re.sub(r'[\\/:*?"<>|\r\n]+', " ", str(title or "")).strip()
    if total_parts > 1:
        t = re.sub(r"(?i)\bpart\s*\d+\b", "", t).strip(" -|—")
    t = re.sub(r"\s+", " ", t).strip(" .")
    h_raw = str(hashtags or "").strip()
    if h_raw.startswith("[") and h_raw.endswith("]"):
        found = re.findall(r"#[^\s'\",\]\[]+", h_raw)
        h_raw = " ".join(found)
    h = re.sub(r'[\\/:*?"<>|\r\n]+', " ", h_raw).strip()
    h = re.sub(r"\s+", " ", h)
    p_tag = f" - Part {part_idx}" if total_parts > 1 else ""
    base = f"{t}{p_tag}" if t else (f"Part {part_idx}" if total_parts > 1 else "Video_Final")
    if h and len(base) + 1 + len(h) <= 155:
        full = f"{base} {h}"
    else:
        full = base[:155].strip(" .")
    return f"{full}.mp4"


def _axis_scale_pct(frame_cfg: dict[str, Any], axis: str) -> float:
    """Lấy % scale theo từng trục X/Y độc lập như CapCut (có fallback `video_zoom_pct` cho config cũ)."""
    sx_raw = frame_cfg.get("video_scale_x_pct")
    sy_raw = frame_cfg.get("video_scale_y_pct")
    zoom_raw = frame_cfg.get("video_zoom_pct")
    zoom_custom = zoom_raw not in (None, "", 100, 100.0)
    both_default = sx_raw in (None, "", 100, 100.0) and sy_raw in (None, "", 100, 100.0)
    if both_default and zoom_custom:
        raw = zoom_raw
    else:
        raw = sx_raw if axis == "x" else sy_raw
        if raw in (None, ""):
            raw = zoom_raw if zoom_raw not in (None, "") else 100.0
    try:
        pct = float(raw)
    except (TypeError, ValueError):
        pct = 100.0
    if pct != pct or pct in (float("inf"), float("-inf")):
        pct = 100.0
    return max(40.0, min(400.0, pct))


def _compute_video_layout(
    cw: int,
    ch: int,
    src_w: int,
    src_h: int,
    frame_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Tính khung video trên canvas: fit-inside gốc + scale X/Y độc lập (chuẩn CapCut) + crop/offset."""
    cl = max(0.0, min(0.45, float(frame_cfg.get("crop_left_pct") or 0) / 100.0))
    cr = max(0.0, min(0.45, float(frame_cfg.get("crop_right_pct") or 0) / 100.0))
    ct = max(0.0, min(0.45, float(frame_cfg.get("crop_top_pct") or 0) / 100.0))
    cb = max(0.0, min(0.45, float(frame_cfg.get("crop_bottom_pct") or 0) / 100.0))

    cropped_w = max(2, int(round(src_w * (1.0 - cl - cr))))
    cropped_h = max(2, int(round(src_h * (1.0 - ct - cb))))
    crop_x = int(round(src_w * cl))
    crop_y = int(round(src_h * ct))

    sx = _axis_scale_pct(frame_cfg, "x") / 100.0
    sy = _axis_scale_pct(frame_cfg, "y") / 100.0
    off_x = float(frame_cfg.get("video_offset_x_pct") or 0.0) / 100.0
    off_y = float(frame_cfg.get("video_offset_y_pct") or 0.0) / 100.0

    # Base fit = FIT INSIDE canvas (CapCut/AutoTT 100% scale) — đồng nhất với Studio `_base_video_size()`.
    src_ar = float(src_w) / max(1.0, float(src_h))
    if (float(cw) / max(1.0, float(ch))) >= src_ar:
        base_h = float(ch)
        base_w = base_h * src_ar
    else:
        base_w = float(cw)
        base_h = base_w / src_ar
    full_w = base_w * sx
    full_h = base_h * sy
    # Crop kiểu CapCut: cắt bớt cạnh của video đã scale (KHÔNG zoom lại phần còn lại vào fg_w/fg_h cũ)
    fg_w = max(2, int(round(full_w * (1.0 - cl - cr))) // 2 * 2)
    fg_h = max(2, int(round(full_h * (1.0 - ct - cb))) // 2 * 2)
    ov_x = int(round((cw - full_w) / 2.0 + cl * full_w + cw * off_x))
    ov_y = int(round((ch - full_h) / 2.0 + ct * full_h + ch * off_y))
    return {
        "cl": cl, "cr": cr, "ct": ct, "cb": cb,
        "cropped_w": cropped_w, "cropped_h": cropped_h, "crop_x": crop_x, "crop_y": crop_y,
        "sx": sx, "sy": sy,
        "base_w": base_w, "base_h": base_h, "full_w": full_w, "full_h": full_h,
        "fg_w": fg_w, "fg_h": fg_h, "ov_x": ov_x, "ov_y": ov_y,
    }


def render_v2_final_parts(
    source_mp4: str | Path,
    output_dir: str | Path,
    frame_cfg: dict[str, Any],
    title_text: str = "",
    hashtags_text: str = "",
    srt_path: str | Path | None = None,
    word_cues: list[dict[str, Any]] | None = None,
    split_parts: int = 0,
    job_id: int = 0,
    account_id: int = 0,
    work_dir: str | Path | None = None,
    on_part_ready: Any = None,
    custom_ranges: list[tuple[float, float]] | None = None,
    speed: float = 1.0,
    mirror: bool = False,
    volume_pct: float = 100.0,
) -> dict[str, Any]:
    """Render source master MP4 into TikTok-ready framed/graded/subtitled MP4 parts via GPU NVENC.

    Returns dict with `output_dir`, `parts` (list of MP4 paths), `caption_file`, `manifest_file`, `encoder`.
    """
    src = Path(source_mp4).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy file video master: {src}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(work_dir).resolve() if work_dir else (out_dir / "_v2_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    src_w, src_h, total_dur = _probe_video_info(src)
    if total_dur <= 0.1:
        raise RuntimeError(f"Không đo được thời lượng video master: {src}")

    cw = int(frame_cfg.get("canvas_width") or 1080)
    ch = int(frame_cfg.get("canvas_height") or 1920)
    # Xuất gọn 1080p30: canvas 1440×1920 (3:4) → 1080×1440; 4K → 1080p. Overlay vẫn vẽ ở canvas gốc.
    out_w, out_h = _compute_output_size(cw, ch, frame_cfg)
    bg_mode = str(frame_cfg.get("bg_mode") or "blur").strip().lower()
    bg_blur = max(4, min(80, int(frame_cfg.get("bg_blur_strength") or 24)))
    bg_color = str(frame_cfg.get("bg_color") or "#0B0F17").strip().lstrip("#")
    if len(bg_color) != 6:
        bg_color = "0B0F17"

    turns = int(frame_cfg.get("video_quarter_turns") or 0) % 4
    if turns % 2:
        src_w, src_h = src_h, src_w
    layout = _compute_video_layout(cw, ch, src_w, src_h, frame_cfg)
    cl, cr, ct, cb = layout["cl"], layout["cr"], layout["ct"], layout["cb"]
    cropped_w, cropped_h = layout["cropped_w"], layout["cropped_h"]
    crop_x, crop_y = layout["crop_x"], layout["crop_y"]
    sx, sy = layout["sx"], layout["sy"]
    full_w, full_h = layout["full_w"], layout["full_h"]
    fg_w, fg_h = layout["fg_w"], layout["fg_h"]
    ov_x, ov_y = layout["ov_x"], layout["ov_y"]

    # Optional 33x33x33 3D LUT (.cube) for Smart HDR + 8-Color HSL
    lut_path = ""
    if color_grading.has_active_grading(frame_cfg):
        lut_path = color_grading.export_3d_lut_cube(frame_cfg, tmp_dir / "v2_grade.cube", size=33)

    # Optional static Canvas background PNG (`style` or `image`)
    bg_png = ""
    if bg_mode in ("style", "image"):
        bg_png = canvas_backgrounds.export_canvas_bg_png(frame_cfg, tmp_dir / "v2_canvas_bg.png")

    # Optional static Title Pill PNG (re-rendered per part if Part Badge is enabled!)
    show_part_badge = bool(frame_cfg.get("show_part_badge", True))
    layout_combined = str(frame_cfg.get("part_layout_mode") or "combined").strip().lower() == "combined"
    part_fmt = str(frame_cfg.get("part_badge_fmt") or "Part ")

    # Load cues for Karaoke `.ass` & smart part splitting (enforcing >= 70.0s/Part AFTER speed!)
    eff_speed = max(0.5, min(2.0, float(speed or 1.0)))
    eff_vol = max(0.1, min(10.0, float(volume_pct or 100.0) / 100.0))
    need_speed = abs(eff_speed - 1.0) > 0.01
    need_vol = abs(eff_vol - 1.0) > 0.02

    cues = list(word_cues) if word_cues else (_parse_srt_to_cues(srt_path) if srt_path else [])
    if custom_ranges:
        cand_ranges = list(custom_ranges)
        if len(cand_ranges) > 1 and any(((b - a) / eff_speed) < MIN_BKT_UPLOAD_SEC for a, b in cand_ranges):
            logger.warning("⚠️ [Bảo Vệ BKT] Phát hiện custom_ranges có đoạn < 60.5s → Tự gộp lại theo sàn 70s/Part chuẩn V1!")
            ranges = compute_split_ranges(total_dur, split_parts or len(cand_ranges), cues=cues, speed=eff_speed)
        else:
            ranges = cand_ranges
    else:
        ranges = compute_split_ranges(total_dur, split_parts, cues=cues, speed=eff_speed)

    multi_part = len(ranges) > 1
    base_title_parts = _strip_part_suffix(title_text) if multi_part else title_text
    # Tách rời: Part badge có bật thì không dùng chung PNG tiêu đề (mỗi Part vẽ tiêu đề + badge riêng).
    # Gộp: Part nằm trong tiêu đề nên tiêu đề luôn vẽ riêng theo từng Part.
    shared_title_png = None if (show_part_badge or layout_combined) else render_title_overlay_png(
        base_title_parts, frame_cfg, tmp_dir / "v2_title.png"
    )

    enc_name, enc_args = _gpu_encoder_args()
    cpu_args = _libx265_args()

    # 0. Chốt Caption (Title + Hashtag) + manifest.json NGAY TRƯỚC khi render Part 1:
    #    - Uploader AutoTT nhận caption ngay khi Part 1 xong, kể cả khi app bị đứt giữa chừng.
    #    - Giữ lại `uploaded_parts` do luồng upload ghi vào (chống đăng trùng khi chạy tiếp).
    full_caption = f"{str(title_text or '').strip()} {str(hashtags_text or '').strip()}".strip()
    cap_file = out_dir / "caption.txt"
    cap_file.write_text(full_caption + "\n", encoding="utf-8")
    man_file = out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if man_file.is_file():
        try:
            prev_man = json.loads(man_file.read_text(encoding="utf-8"))
            if isinstance(prev_man, dict) and int(prev_man.get("job_id") or 0) == int(job_id or 0):
                manifest = prev_man
        except Exception:
            manifest = {}
    manifest.update(
        {
            "job_id": int(job_id),
            "account_id": int(account_id),
            "title": str(title_text or "").strip(),
            "hashtags": str(hashtags_text or "").strip(),
            "caption": full_caption,
            "total_parts": len(ranges),
            "encoder": enc_name,
            "parts": list(manifest.get("parts") or []),
        }
    )
    tmp_man0 = out_dir / "manifest.render.tmp"
    tmp_man0.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_man0, man_file)

    logger.info(
        "🎬 [V2 GPU Render] Xuất %d Part (%dx%d%s | BG=%s | LUT=%s | Speed=%.2fx | Mirror=%s | Encoder=%s)...",
        len(ranges),
        cw,
        ch,
        (f" → {out_w}x{out_h}" if (out_w, out_h) != (cw, ch) else ""),
        bg_mode, "ON" if lut_path else "OFF", eff_speed, "ON" if mirror else "OFF", enc_name,
    )

    rendered_parts: list[str] = []
    for p_idx, (t0, t1) in enumerate(ranges, start=1):
        part_dur = max(0.5, t1 - t0)
        out_dur = part_dur / eff_speed
        part_name = _sanitize_mp4_filename(title_text, hashtags_text, p_idx, len(ranges))
        part_mp4 = out_dir / part_name
        if layout_combined:
            # Chế độ Gộp: Part nằm cuối hộp tiêu đề (Title - Part N), không vẽ hộp Part riêng.
            # `show_part_badge` đóng vai trò bật/tắt chữ Part trong tiêu đề.
            p_lbl = format_part_badge(part_fmt, p_idx) if (show_part_badge and multi_part) else ""
            t_comb = f"{base_title_parts} - {p_lbl}".strip(" -") if p_lbl else base_title_parts
            title_png = render_title_overlay_png(t_comb, frame_cfg, tmp_dir / f"v2_title_p{p_idx}.png")
        elif show_part_badge and multi_part:
            p_lbl = format_part_badge(part_fmt, p_idx)
            title_png = render_title_overlay_png(base_title_parts, frame_cfg, tmp_dir / f"v2_title_p{p_idx}.png", part_label=p_lbl)
        else:
            title_png = shared_title_png or render_title_overlay_png(base_title_parts, frame_cfg, tmp_dir / f"v2_title_p{p_idx}.png")
        # Scale cue timestamps when speed != 1.0 so Karaoke subs stay 100% synced
        part_cues = cues
        if need_speed and cues:
            scaled_cues = []
            for c in cues:
                cs = float(c.get("start") or 0.0)
                ce = float(c.get("end") or 0.0)
                if ce <= t0 or cs >= t1:
                    continue
                nc = dict(c)
                nc["start"] = t0 + (cs - t0) / eff_speed
                nc["end"] = t0 + (ce - t0) / eff_speed
                if isinstance(c.get("words"), list):
                    nc["words"] = [
                        {**w, "start": t0 + (float(w.get("start") or cs) - t0) / eff_speed, "end": t0 + (float(w.get("end") or ce) - t0) / eff_speed}
                        for w in c["words"]
                    ]
                scaled_cues.append(nc)
            part_cues = scaled_cues
        part_ass = build_karaoke_ass(part_cues, frame_cfg, tmp_dir / f"part_{p_idx}.ass", clip_start=t0, clip_end=(t0 + out_dur if need_speed else t1))

        inputs = ["-ss", f"{t0:.3f}", "-t", f"{part_dur:.3f}", "-i", str(src)]
        next_in = 1
        bg_in_idx = -1
        title_in_idx = -1
        if bg_png and os.path.isfile(bg_png):
            inputs += ["-loop", "1", "-t", f"{out_dur:.3f}", "-i", bg_png]
            bg_in_idx = next_in
            next_in += 1
        if title_png and os.path.isfile(title_png):
            inputs += ["-loop", "1", "-t", f"{out_dur:.3f}", "-i", title_png]
            title_in_idx = next_in
            next_in += 1

        fc_parts: list[str] = []
        v_src_lbl = "0:v"
        if need_speed or mirror or turns:
            pre_v: list[str] = []
            if turns:
                pre_v.append(("", "transpose=clock", "hflip,vflip", "transpose=cclock")[turns])
            if mirror:
                pre_v.append("hflip")
            if need_speed:
                pre_v.append(f"setpts=PTS/{eff_speed:.4f}")
            fc_parts.append(f"[0:v]{','.join(pre_v)}[vsrc]")
            v_src_lbl = "vsrc"

        # 1. Background stream [bg] — Chuẩn 100% AutoTT (video_renderer.py:687-695): downscale 1/6 + boxblur tăng tốc GPU gấp 36x!
        if bg_mode == "blur":
            fc_parts.append(f"[{v_src_lbl}]split=2[blur_src][fg_src]")
            v_src_lbl = "fg_src"
            bw = max(160, (cw // 6) // 2 * 2)
            bh = max(160, (ch // 6) // 2 * 2)
            b_rad = max(2, min(18, int(round(bg_blur / 4.0))))
            fc_parts.append(
                f"[blur_src]scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
                f"crop={bw}:{bh},boxblur={b_rad}:2,scale={cw}:{ch}:flags=bilinear,eq=brightness=-0.07[bg]"
            )
        elif bg_in_idx >= 0:
            fc_parts.append(f"[{bg_in_idx}:v]scale={cw}:{ch}:flags=lanczos,setsar=1[bg]")
        else:
            c_hex = "000000" if bg_mode == "black" else bg_color
            fc_parts.append(f"color=c=0x{c_hex}:s={cw}x{ch}:r=30:d={out_dur:.3f}[bg]")

        # 2. Foreground stream [fg] with Crop -> Scale + setsar=1 (BẮT BUỘC setsar=1 để không bị méo elip đen ở 4 góc!) -> 3D LUT HDR/HSL
        fg_chain = [f"crop={cropped_w}:{cropped_h}:{crop_x}:{crop_y}", f"scale={fg_w}:{fg_h}:flags=lanczos,setsar=1"]
        if lut_path:
            fg_chain.append(f"lut3d='{_ff_escape(lut_path)}'")
        color_enabled = frame_cfg.get("color_enabled", True)
        sharpen = int(frame_cfg.get("cg_sharpen") or 0) if color_enabled else 0
        if sharpen > 0:
            amt = min(1.5, sharpen / 75.0)
            fg_chain.append(f"unsharp=5:5:{amt:.2f}:5:5:0.0")
        vignette = int(frame_cfg.get("cg_vignette") or 0) if color_enabled else 0
        if vignette > 2:
            ang = 0.05 + (vignette / 100.0) * 0.35
            fg_chain.append(f"vignette=angle={ang:.3f}")
        # Pass làm nét riêng của bộ lọc CapCut PC gốc (4K/8K/Sống động... = pass0.frag u_sharpness*intensity)
        try:
            cap_amt = capcut_lut_filters.filter_sharpen_amount(frame_cfg, max_dim=max(cw, ch))
        except Exception:
            cap_amt = 0.0
        if cap_amt > 0.03:
            fg_chain.append(f"unsharp=5:5:{min(2.2, cap_amt):.2f}:5:5:0.0")
        fc_parts.append(f"[{v_src_lbl}]{','.join(fg_chain)}[fg]")

        # 3. Composite [bg] + [fg]
        fc_parts.append(f"[bg][fg]overlay={ov_x}:{ov_y}:shortest=1[comp0]")
        cur_lbl = "comp0"

        # 4. Title Pill overlay
        if title_in_idx >= 0:
            fc_parts.append(f"[{cur_lbl}][{title_in_idx}:v]overlay=0:0:shortest=1[comp1]")
            cur_lbl = "comp1"

        # 5. Karaoke `.ass` subtitle burn
        if part_ass and os.path.isfile(part_ass):
            fc_parts.append(f"[{cur_lbl}]ass='{_ff_escape(part_ass)}'[vout]")
            cur_lbl = "vout"

        # 5b. Hạ toàn khung về độ phân giải xuất (tối đa 1080×1920) — overlay/sub giữ nguyên bố cục.
        if (out_w, out_h) != (cw, ch):
            fc_parts.append(f"[{cur_lbl}]scale={out_w}:{out_h}:flags=lanczos,setsar=1[vscaled]")
            cur_lbl = "vscaled"

        # 5c. Gắn thẻ màu bt709 / tv range giống CapCut để player & TikTok nhận đúng màu.
        fc_parts.append(f"[{cur_lbl}]setsar=1,{CAPCUT_COLOR_FILTER}[vcolor]")
        cur_lbl = "vcolor"

        # 6. Optional audio speed + CapCut 20dB anti-clipping limiter chain (AutoTT audio_capcut.py)
        a_map = "0:a?"
        if need_speed or need_vol:
            a_chain: list[str] = []
            if need_speed:
                a_chain.append(f"atempo={eff_speed:.4f}")
            if need_vol:
                a_chain.append(f"volume={eff_vol:.3f}")
                a_chain.append(CAPCUT_LIMITER_FILTER)
            fc_parts.append(f"[0:a]{','.join(a_chain)}[aout]")
            a_map = "[aout]"

        fc_str = ";".join(fc_parts)
        base_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            *inputs,
            "-filter_complex", fc_str,
            "-map", f"[{cur_lbl}]",
            "-map", a_map,
        ]
        # Đuôi file giống CapCut: AAC LC 44.1kHz stereo ~192 kbps, 30fps, faststart.
        tail_args = [
            "-c:a", "aac", "-b:a", CAPCUT_AUDIO_BITRATE, "-ar", CAPCUT_AUDIO_SAMPLE_RATE, "-ac", "2",
            "-r", "30", "-movflags", "+faststart", str(part_mp4),
        ]
        _run_ffmpeg_with_fallback(
            base_cmd + enc_args + tail_args,
            base_cmd + cpu_args + tail_args,
            label=f"v2_render_p{p_idx}",
        )
        if not part_mp4.is_file() or part_mp4.stat().st_size < 10_000:
            raise RuntimeError(f"Xuất Part #{p_idx} ra file rỗng: {part_mp4}")
        rendered_parts.append(str(part_mp4))
        if callable(on_part_ready):
            try:
                on_part_ready(p_idx, len(ranges), str(part_mp4))
            except Exception as cb_exc:
                logger.warning("⚠️ [V2 GPU Render] on_part_ready callback lỗi: %s", cb_exc)

    # Merge final render results into manifest.json — TUYỆT ĐỐI không ghi đè `uploaded_parts`
    # mà luồng upload AutoTT đã kịp ghi trong lúc GPU đang render Part 2, 3...
    manifest["parts"] = rendered_parts
    manifest["total_parts"] = len(ranges)
    manifest["encoder"] = enc_name
    try:
        if man_file.is_file():
            latest = json.loads(man_file.read_text(encoding="utf-8"))
            if isinstance(latest, dict) and int(latest.get("job_id") or 0) == int(job_id or 0):
                # Giữ lại mọi dấu vết uploader đã ghi trong lúc GPU đang render (kể cả mốc thời gian đăng).
                for k in ("uploaded_parts", "uploaded_parts_at", "uploaded_at", "first_uploaded_at"):
                    if latest.get(k):
                        manifest[k] = latest[k]
    except Exception:
        pass
    tmp_man = out_dir / "manifest.render.tmp"
    tmp_man.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_man, man_file)
    logger.info("✅ [V2 GPU Render] Hoàn tất %d Part tại: %s", len(rendered_parts), out_dir)
    return {
        "output_dir": str(out_dir),
        "parts": rendered_parts,
        "caption_file": str(cap_file),
        "manifest_file": str(man_file),
        "encoder": enc_name,
    }
