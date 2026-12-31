"""ReviewVideo Pro V2 — Direct GPU NVENC Frame + 8-Color HSL HDR + Title + Karaoke Sub MP4 Renderer.

Produces ready-to-upload TikTok/YouTube MP4 parts directly (NO CapCut PC required!):
- Canvas aspect ratios: 9:16, 3:4, 4:3, 4:5, 1:1, 16:9
- Canvas backgrounds (blur, patterns, image, color, black) and transparent frames
- Exact AutoTT/CapCut Crop + Independent X/Y Scale + Offset framing
- Real 33x33x33 3D LUT (.cube) export from `core.color_grading` (Smart HDR + 8-Color HSL + Sharpen + Vignette)
- High-DPI Pillow Title Pill overlay (no separate Part badge)
- Word-level Karaoke `.ass` subtitle burn with exact BGR `&H00BBGGRR` colors & bounce scale
- GPU `hevc_nvenc` (HEVC Main hvc1 chuẩn CapCut 1080p ~7.1 Mbps) / auto-fallback `libx265` with `BELOW_NORMAL_PRIORITY_CLASS`
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import textwrap
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from core import cancel_manager, canvas_backgrounds, canvas_library, capcut_lut_filters, capcut_text_animations, capcut_text_styles, color_grading, hardware_manager

from review_engine.review_features import CURRENT_MODE, analysis_enabled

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


def _probe_video_info(video_path: str | Path, *, video_only: bool = False) -> tuple[int, int, float]:
    """Return `(width, height, duration_sec)` using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,duration:format=duration",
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
            timing = st if video_only else data.get("format") or {}
            dur = float(timing.get("duration") or 0.0)
            return w, h, dur
    except Exception:
        pass
    return 1920, 1080, 0.0


CAPCUT_LIMITER_FILTER = (
    "acompressor=threshold=0.089:ratio=5:attack=20:release=250,"
    "asoftclip=type=tanh,"
    "alimiter=level_in=1:level_out=0.95:limit=0.95:attack=5:release=50"
)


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
    if re.search(r"[\u4e00-\u9fff\u3000-\u30ff\uff01-\uff60]", text) or cc in ("JP", "CN", "TW", "ZH"):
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
    words = re.findall(r"\s*\S+", text.strip())
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = cur + w
        bw = draw.textbbox((0, 0), cand, font=font)[2]
        if bw <= max_width_px:
            cur = cand
        else:
            lines.append(cur)
            cur = w.lstrip()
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


def title_header_colors(frame_cfg: dict[str, Any]) -> tuple[str, str]:
    """Resolve saved title colors while retaining the original preset defaults."""
    background = str(frame_cfg.get("part_header_bg_color") or "#056ED9").strip().upper()
    foreground = str(frame_cfg.get("part_header_text_color") or "#FFFFFF").strip().upper()
    style = str(frame_cfg.get("part_header_style") or "white_pill").strip().lower()
    # Older installations stored the AutoTT palette even for fixed-color pills.
    # An explicit choice distinguishes that same palette from the old defaults.
    if not frame_cfg.get("part_header_custom_colors") and (background, foreground) == ("#056ED9", "#FFFFFF"):
        presets = {"white_pill": ("#FFFFFF", "#000000"), "dark_pill": ("#0F172A", "#FFFFFF")}
        return presets.get(style, (background, foreground))
    return background, foreground


def render_title_overlay_png(
    title_text: str,
    frame_cfg: dict[str, Any],
    out_png: str | Path,
    part_label: str = "",
    country_code: str = "US",
    *,
    combined_part_label: str = "",
    source_title: bool = False,
) -> str | None:
    """Render crisp transparent Title Card + AutoTT Part Badge PNG (supports AutoTT sharp_sync, rounded_custom, white_pill, dark_pill, shadow_text)."""
    clean_title = str(title_text or "").strip()
    if not source_title:
        # Legacy callers pass a complete caption. V2 supplies its tags separately.
        clean_title = _normalize_title_punctuation(re.sub(r"(?:\s+#[^\W\d]\w*)+$", "", clean_title))
    combined_part = _normalize_title_punctuation(str(combined_part_label or "").strip())
    if combined_part and frame_cfg.get("show_part_badge", True):
        clean_title = f"{clean_title} - {combined_part}" if clean_title else combined_part
    show_title = bool(clean_title) and bool(frame_cfg.get("show_part_header", True))
    clean_part = str(part_label or "").strip()
    show_part = bool(clean_part) and bool(frame_cfg.get("show_part_badge", True))
    frame_key = str(frame_cfg.get("frame_overlay") or "")
    if not show_title and not show_part and not frame_key:
        return None

    cw = int(frame_cfg.get("canvas_width") or 1080)
    ch = int(frame_cfg.get("canvas_height") or 1920)
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = cw // 2
    style = str(frame_cfg.get("part_header_style") or "white_pill").strip().lower()
    title_background, title_foreground = title_header_colors(frame_cfg)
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
        if source_title and widest > max_text_w:
            # A title without spaces (e.g. Japanese) can still exceed one line
            # at the minimum font size. Keep every character inside the card.
            wrapped = []
            for line in lines:
                chunk = ""
                for char in line:
                    if chunk and font.getlength(chunk + char) + 2 * bold > max_text_w:
                        wrapped.append(chunk)
                        chunk = ""
                    chunk += char
                wrapped.append(chunk)
            lines = wrapped
        if not source_title:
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
                bg_rgba = _hex_to_rgba(title_background, 255 if is_sharp else 248)
                fg_rgba = _hex_to_rgba(title_foreground, 255)
                if rad > 0:
                    draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=bg_rgba)
                else:
                    draw.rectangle([x0, y0, x1, y1], fill=bg_rgba)
                txt_fill = fg_rgba
            elif style == "white_pill":
                rad_wp = max(20, int(fsize * 0.44))
                draw.rounded_rectangle([x0, y0, x1, y1], radius=rad_wp, fill=_hex_to_rgba(title_background, 255))
                txt_fill = _hex_to_rgba(title_foreground, 255)
            elif style == "dark_pill":
                draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=_hex_to_rgba(title_background, 228), outline=(148, 163, 184, 160), width=2)
                txt_fill = _hex_to_rgba(title_foreground, 255)
            else:
                txt_fill = _hex_to_rgba(title_foreground, 255)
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

    if frame_key:
        # Reuse the static overlay stream so the border sits between video and text.
        frame = canvas_library.load_image(frame_key, cw, ch, frame=True)
        img = Image.alpha_composite(frame, img)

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


def review_karaoke_cues(srt_path, whisper, segments, speed):
    """Keep the narrated script, using Whisper only for timing on the final MP4 clock."""
    if (not srt_path or not whisper or not segments or speed <= 0 or
            any(seg.get('kind') != 'beat' or seg.get('has_embedded_audio') for seg in segments)):
        return whisper
    script = _parse_srt_to_cues(srt_path)
    if not script:
        return whisper
    from review_engine.action_story_voice import _align_beat, _audio_words

    # The SRT subdivides each beat by character count. Align whole beats so those
    # approximate sentence boundaries cannot steal words from the next line.
    spoken = list(_audio_words(whisper))
    result = []
    cursor, index = 0., 0
    for number, seg in enumerate(segments, 1):
        cancel_manager.check_cancelled()
        cursor += float(seg['duration_sec']) / speed
        first = index
        while index < len(script) and (script[index]['start'] + script[index]['end']) / 2 < cursor:
            index += 1
        rows = script[first:index]
        if not rows:
            continue
        beat = dict(beat_id=number, narration=' '.join(row['text'] for row in rows),
                    timeline_start=rows[0]['start'], timeline_end=rows[-1]['end'])
        try:
            cue = _align_beat(beat, spoken, 1.)
        except ValueError:
            result.extend(rows)
            continue
        # Two script words may share a single ASR token. The renderer discards
        # zero-length words, so retain the SRT timing for that beat instead.
        if any(w['end'] - w['start'] < .02 for w in cue['words']):
            result.extend(rows)
        else:
            result.append(cue)
    result.extend(script[index:])
    return result


def _cue_word_times(cue: dict[str, Any]) -> list[tuple[float, float, str]]:
    """Read Whisper/CapCut offsets (ms) or editor timestamps (seconds) without mutating the draft."""
    start, end = float(cue['start']), float(cue['end'])
    if end <= start or not (math.isfinite(start) and math.isfinite(end)):
        return []
    words = cue.get('words') or cue.get('frag_words')
    timed = []
    try:
        if isinstance(words, dict):
            rows = zip(words['start_time'], words['end_time'], words['text'], strict=True)
            raw = ((start + float(a) / 1000, start + float(b) / 1000, t) for a, b, t in rows)
        elif isinstance(words, list):
            raw = ((float(w['start']), float(w['end']), w.get('word') or w.get('text'))
                   if 'start' in w else (start + float(w['start_time']) / 1000,
                                         start + float(w['end_time']) / 1000, w.get('text')) for w in words)
        else:
            raw = ()
        for a, b, text in raw:
            text = str(text or '').strip()
            if not text:
                continue
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError('Invalid word timing')
            a, b = max(start, a), min(end, b)
            if b > a:
                timed.append((a, b, text))
    except (TypeError, AttributeError, KeyError, ValueError, OverflowError):
        timed.clear()
    if timed:
        return timed
    # Allocate once across the entire SRT cue, before any part boundary or speed change.
    tokens = str(cue.get('text') or '').split()
    step = (end - start) / max(1, len(tokens))
    return [(start + i * step, start + (i + 1) * step, token) for i, token in enumerate(tokens)]


def _fmt_review_ass_time(sec: float) -> str:
    seconds, cs = divmod(round(max(0.0, float(sec)) * 100), 100)
    minutes, s = divmod(seconds, 60)
    h, m = divmod(minutes, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _legacy_karaoke_groups(cues, words_per_line, clip_start, clip_end):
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
    return [word_tokens[i:i + words_per_line] for i in range(0, len(word_tokens), words_per_line)]


def _review_karaoke_groups(cues, words_per_line, clip_start, clip_end, speed):
    # Clip in source seconds. Convert to playback time exactly once, relative to each part.
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError('Invalid subtitle playback speed')
    limit = clip_end if clip_end is not None else math.inf
    groups: list[list[tuple[float, float, str]]] = []
    for c in cues:
        if float(c.get('end') or 0) <= clip_start or float(c.get('start') or 0) >= limit:
            continue
        group = []
        for a, b, text in _cue_word_times(c):
            ws = (max(a, clip_start) - clip_start) / speed
            we = (min(b, limit) - clip_start) / speed
            if we <= ws or _fmt_review_ass_time(ws) == _fmt_review_ass_time(we):
                continue
            if not group or len(group) >= words_per_line or ws - group[-1][1] >= 0.35:
                group = []
                groups.append(group)
            group.append((ws, we, text))
    return groups


def _capcut_word_animation_events(groups, frame_cfg, shadows, fmt, limit=math.inf):
    """Animate independently anchored words using the imported caption profile."""
    cw = int(frame_cfg.get("canvas_width") or 1080)
    ch = int(frame_cfg.get("canvas_height") or 1920)
    size = max(24, min(160, int(frame_cfg.get("sub_font_size") or 88)))
    family = str(frame_cfg.get("sub_font") or "Arial Black")
    filenames = {"Arial Black": "ariblk.ttf", "Impact": "impact.ttf",
                 "Segoe UI Black": "seguibl.ttf", "Tahoma": "tahomabd.ttf",
                 "Montserrat": "Montserrat-Bold.otf", "Verdana": "verdanab.ttf"}
    filename = filenames.get(family, family)
    roots = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", _BUNDLED_FONT_DIR,
             Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"]
    path = capcut_text_styles.font_path(frame_cfg) or next((root / filename for root in roots if (root / filename).is_file()), Path(filename))
    try:
        font = ImageFont.truetype(str(path), size)
    except OSError:
        font = _pick_multinational_font(" ".join(w[2] for g in groups for w in g), "US", size)

    y = ch * max(10.0, min(94.0, float(frame_cfg.get("sub_y_pct") or 76.0))) / 100
    pop_scale = capcut_text_animations.peak_scale(frame_cfg)
    active_color = _hex_to_ass_bgr(str(frame_cfg.get("sub_active_color") or "#1FFFDB"))
    resting_color = _hex_to_ass_bgr(str(frame_cfg.get("sub_text_color") or "#FFFFFF"))
    layers = [{"name": f"CCShadow{i}", **s} for i, s in enumerate(shadows)]
    layers.append({"name": "Default", "dx": 0, "dy": 0, "alpha": 1.0})
    events = []
    for group in groups:
        words = [w[2].replace("{", "").replace("}", "").replace("\\", "") for w in group]
        if frame_cfg.get("sub_uppercase", False):
            words = [word.upper() for word in words]
        widths = [font.getlength(word) for word in words]
        safe_width = cw - 96 - 2 * float(frame_cfg.get("sub_outline_width", 4)) * 1.35 * pop_scale
        centers, fit = capcut_text_animations.word_layout(widths, font.getlength(" "), safe_width, pop_scale)
        end = min(limit, max(w[1] for w in group))
        for (start, word_end, _), word, center in zip(group, words, centers):
            visible_start = max(0.0, start)
            visible_end = min(end, word_end)
            duration = max(0.001, word_end - start)
            visible_duration = max(0.0, visible_end - visible_start)
            duration_ms = max(1, round(visible_duration * 1000))
            samples = max(1, min(60, math.ceil(visible_duration * 30)))
            initial_scale, initial_opacity = capcut_text_animations.word_transform(frame_cfg, (visible_start - start) / duration)
            for layer, style in enumerate(layers):
                name = style["name"]
                active = _hex_to_ass_bgr(style["color"]) if "color" in style else active_color
                resting = _hex_to_ass_bgr(style["color"]) if "color" in style else resting_color
                position = f"\\an5\\q2\\pos({cw / 2 + center + style['dx']:.2f},{y + style['dy']:.2f})"
                if style.get("blur", 0):
                    position += f"\\blur{style['blur']:.3f}"
                initial_alpha = round(255 * (1 - initial_opacity * style["alpha"]))
                transform = f"\\c{active}\\alpha&H{initial_alpha:02X}&\\fscx{initial_scale * fit * 100:.3f}\\fscy{initial_scale * fit * 100:.3f}"
                for sample in range(1, samples + 1):
                    progress = (visible_start - start + visible_duration * sample / samples) / duration
                    scale, opacity = capcut_text_animations.word_transform(frame_cfg, progress)
                    a = round(255 * (1 - opacity * style["alpha"]))
                    t0 = round(duration_ms * (sample - 1) / samples)
                    t1 = round(duration_ms * sample / samples)
                    transform += (f"\\t({t0},{t1},\\fscx{scale * fit * 100:.3f}"
                                  f"\\fscy{scale * fit * 100:.3f}\\alpha&H{a:02X}&)")
                if round(visible_start * 100) < round(visible_end * 100):
                    events.append(f"Dialogue: {layer},{fmt(visible_start)},{fmt(visible_end)},{name},,0,0,0,,{{{position}{transform}}}{word}")
                hold_start = max(0.0, word_end)
                if round(hold_start * 100) < round(end * 100):
                    alpha = round(255 * (1 - style["alpha"]))
                    hold = f"\\c{resting}\\alpha&H{alpha:02X}&\\fscx{fit * 100:.3f}\\fscy{fit * 100:.3f}"
                    events.append(f"Dialogue: {layer},{fmt(hold_start)},{fmt(end)},{name},,0,0,0,,{{{position}{hold}}}{word}")
    return events


def build_karaoke_ass(
    cues: list[dict[str, Any]],
    frame_cfg: dict[str, Any],
    out_ass: str | Path,
    clip_start: float = 0.0,
    clip_end: float | None = None,
    speed: float = 1.0,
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
    imported_font = capcut_text_styles.font_path(frame_cfg)
    bold = -1
    if imported_font is not None:
        ass_font_size = sum(ImageFont.truetype(str(imported_font), font_size).getmetrics())
        bold = 0
    words_per_line = max(1, min(6, int(frame_cfg.get("sub_words_per_line") or 2)))
    text_bgr = _hex_to_ass_bgr(str(frame_cfg.get("sub_text_color") or "#FFFFFF"))
    active_bgr = _hex_to_ass_bgr(str(frame_cfg.get("sub_active_color") or "#FFE600"))
    outline_bgr = _hex_to_ass_bgr(str(frame_cfg.get("sub_outline_color") or "#000000"))
    outline_value = frame_cfg.get("sub_outline_width", 4)
    outline_w = max(0, min(24, int(4 if outline_value is None else outline_value)))
    ass_outline_w = round(outline_w * 1.35, 1)
    imported_style = capcut_text_styles.get_style(str(frame_cfg.get("sub_capcut_style") or ""))
    shadows = capcut_text_styles.shadow_layers(frame_cfg)
    shadow_d = 4 if bool(frame_cfg.get("sub_shadow", True)) and imported_style is None else 0
    sub_y_pct = max(10.0, min(94.0, float(frame_cfg.get("sub_y_pct") or 76.0)))
    pop_scale = max(100, min(145, int(frame_cfg.get("sub_pop_scale_pct") or 118)))

    # Alignment=2 (bottom-center) with MarginV mapped directly from `sub_y_pct` (center-baseline aligned with preview)
    margin_v = max(20, int(round(ch * (1.0 - sub_y_pct / 100.0) - font_size * 0.42)))
    shadow_styles = []
    for index, shadow in enumerate(shadows):
        alpha = f"{round(255 * (1 - shadow['alpha'])):02X}"
        color = _hex_to_ass_bgr(shadow["color"], alpha)
        shadow_styles.append(
            f"Style: CCShadow{index},{font_name},{ass_font_size},{color},{color},{color},{color},"
            f"{bold},0,0,0,100,100,0,0,1,{shadow.get('outline', 0):.3f},0,2,48,48,{margin_v},1\n"
        )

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
        f"{bold},0,0,0,100,100,0,0,1,{ass_outline_w},{shadow_d},2,48,48,{margin_v},1\n"
        f"{''.join(shadow_styles)}\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    animation = capcut_text_animations.get_animation(str(frame_cfg.get("sub_capcut_animation") or ""))
    if animation is not None:
        words_per_line = animation.get("words_per_page") or words_per_line
        groups = _review_karaoke_groups(cues, words_per_line, 0, None, speed)
        offset = clip_start / speed
        limit = clip_end / speed if clip_end is not None else math.inf
        groups = [[(a - offset, b - offset, word) for a, b, word in group]
                  for group in groups if group[-1][1] > offset and group[0][0] < limit]
        fmt = _fmt_review_ass_time
    elif analysis_enabled('review'):
        groups = _review_karaoke_groups(cues, words_per_line, clip_start, clip_end, speed)
        fmt = _fmt_review_ass_time
    else:
        groups = _legacy_karaoke_groups(cues, words_per_line, clip_start, clip_end)
        fmt = _fmt_ass_time
    if not groups:
        return None

    if animation is not None:
        limit = (clip_end - clip_start) / speed if clip_end is not None else math.inf
        events = _capcut_word_animation_events(groups, frame_cfg, shadows, fmt, limit)
        path = Path(out_ass)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
        return str(path)

    safe_line_w = max(360.0, float(cw - 96))
    ev_lines: list[str] = []
    for grp in groups:
        full_str = " ".join(w[2] for w in grp)
        est_px = len(full_str) * float(font_size) * 0.56
        base_scale = min(100, max(68, int(round((safe_line_w / max(1.0, est_px)) * 100.0))))
        eff_pop = min(pop_scale, int(round(base_scale * (float(pop_scale) / 100.0))))
        scale_prefix = f"\\fscx{base_scale}\\fscy{base_scale}" if base_scale < 100 else ""
        for active_idx, (ws, we, _) in enumerate(grp):
            parts_txt: list[str] = []
            for j, (_, _, wt) in enumerate(grp):
                if frame_cfg.get("sub_uppercase", False):
                    wt = wt.upper()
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
            line_text = ' '.join(parts_txt)
            for index, shadow in enumerate(shadows):
                name = f"CCShadow{index}"
                shadow_text = line_text.replace("\\c" + active_bgr, "\\c" + _hex_to_ass_bgr(shadow["color"]))
                shadow_text = shadow_text.replace("\\r", "\\r" + name)
                blur = f"\\blur{shadow['blur']:.3f}" if shadow.get("blur", 0) else ""
                position = f"{{\\pos({cw / 2 + shadow['dx']:.2f},{ch - margin_v + shadow['dy']:.2f}){blur}}}"
                ev_lines.append(f"Dialogue: {index},{fmt(ws)},{fmt(we)},{name},,0,0,0,,{position}{shadow_text}")
            ev_lines.append(f"Dialogue: {len(shadows)},{fmt(ws)},{fmt(we)},Default,,0,0,0,,{line_text}")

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
        proc.communicate()
        raise
    finally:
        cancel_manager.unregister_proc(proc)


def _try_cuda_part(cmd: list[str], size: tuple[int, int], duration: float, index: int) -> bool:
    """Keep a failed or cancelled CUDA attempt out of the uploader's *.mp4 scan."""
    target = Path(cmd[-1])
    with TemporaryDirectory(dir=target.parent, prefix=".cuda_") as folder:
        staged = Path(folder) / "part.mp4"
        try:
            rc, error = _exec_cancelable_ffmpeg([*cmd[:-1], str(staged)], timeout_sec=900)
        except subprocess.TimeoutExpired:
            rc, error = -1, "Quá thời gian render CUDA"
        cancel_manager.check_cancelled()
        if rc == 0 and staged.is_file() and staged.stat().st_size >= 10_000:
            # Container duration can mask truncated video when the audio is intact.
            w, h, seconds = _probe_video_info(staged, video_only=True)
            if (w, h) == size and abs(seconds - duration) <= 0.25:
                cancel_manager.check_cancelled()
                staged.replace(target)
                return True
            error = f"Video {w}x{h}, {seconds:.2f}s, dự kiến {size[0]}x{size[1]}, {duration:.2f}s"
        logger.warning("[Băm Nhanh] Part %d bỏ tăng tốc CUDA, thử lại bằng NVENC thường. %s",
                       index, error.strip()[-350:] or "Thiếu file video hợp lệ.")
        return False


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


def _find_nearest_silence_cut(
    src_path: str | Path,
    target_t: float,
    window_sec: float = 4.0,
    *,
    min_cut_sec: float | None = None,
    max_cut_sec: float | None = None,
    cues: list[dict[str, Any]] | None = None,
) -> float:
    """Find a local audio pause, favoring sentence endings within the permitted cut range."""
    t_lo = max(0.0, target_t - window_sec, min_cut_sec or 0.0)
    t_hi = min(target_t + window_sec, max_cut_sec if max_cut_sec is not None else float("inf"))
    fallback = min(max(target_t, t_lo), t_hi)
    span = t_hi - t_lo
    if span <= 0:
        return fallback

    sentence_ends: list[float] = []
    ordered_cues = sorted(cues or [], key=lambda cue: float(cue.get("start") or 0.0))
    for index, cue in enumerate(ordered_cues):
        end = float(cue.get("end") or 0.0)
        following = ordered_cues[index + 1] if index + 1 < len(ordered_cues) else None
        gap = max(0.0, float(following.get("start") or 0.0) - end) if following else 0.0
        text = str(cue.get("text") or "").strip()
        if re.search(r"[.!?…。！？][\"'”’)}\]]*$", text) or gap >= 0.3:
            boundary = end + min(gap, 0.6) * 0.5
            if t_lo <= boundary <= t_hi:
                sentence_ends.append(boundary)

    cancel_manager.check_cancelled()
    silence_spans: list[tuple[float, float]] = []
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats",
                "-ss", f"{t_lo:.3f}", "-t", f"{span:.3f}",
                "-i", str(src_path),
                "-vn", "-af", "aresample=8000,silencedetect=noise=-32dB:d=0.22",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
            creationflags=CREATE_NO_WINDOW, timeout=12,
        )
        if res.returncode == 0:
            active_start = None
            for event, value in re.findall(r"silence_(start|end):\s*([0-9.]+)", res.stderr or ""):
                timestamp = min(t_hi, max(t_lo, t_lo + float(value)))
                if event == "start":
                    active_start = timestamp
                elif active_start is not None:
                    if timestamp > active_start:
                        silence_spans.append((active_start, timestamp))
                    active_start = None
            if active_start is not None and active_start < t_hi:
                silence_spans.append((active_start, t_hi))
    except Exception:
        pass
    cancel_manager.check_cancelled()
    candidates: list[tuple[float, float]] = []
    for start, end in silence_spans:
        midpoint = (start + end) * 0.5
        # Long quiet regions can contain the balanced target itself.
        cut = target_t if start + 0.05 <= target_t <= end - 0.05 else midpoint
        score = abs(cut - target_t) / max(window_sec, 0.001)
        if any(start - 0.3 <= boundary <= end + 0.3 for boundary in sentence_ends):
            score -= 0.2
        candidates.append((score, cut))
    if candidates:
        return min(candidates)[1]
    if sentence_ends:
        return min(sentence_ends, key=lambda value: abs(value - target_t))
    return fallback


def compute_fast_chop_ranges(
    total_dur: float,
    split_parts: int,
    trim_start_sec: float = 5.0,
    trim_end_sec: float = 10.0,
    src_path: str | Path = "",
    speed: float = 1.0,
    min_part_sec: float = MIN_BKT_PART_SEC,
    cues: list[dict[str, Any]] | None = None,
) -> list[tuple[float, float]]:
    """Keep cuts near equal-duration targets and fit local pauses above the output-duration floor."""
    if total_dur <= 1.0:
        return [(0.0, max(0.5, total_dur))]
    eff_speed = max(0.5, min(2.0, float(speed or 1.0)))
    # A small frame margin keeps multipart outputs strictly above 70s after rounding.
    floor_out = max(61.0, float(min_part_sec or MIN_BKT_PART_SEC)) + 0.1
    floor_raw = floor_out * eff_speed

    ts = max(0.0, float(trim_start_sec or 0.0))
    te = max(0.0, float(trim_end_sec or 0.0))
    # Preserve a usable single Part when the requested trims would make it too short.
    minimum_body = min(total_dur, floor_raw)
    if total_dur >= 63.0 * eff_speed and (total_dur - ts - te) < minimum_body:
        spare = max(0.0, total_dur - minimum_body)
        scale = spare / max(0.1, ts + te)
        ts *= scale
        te *= scale
    elif ts + te >= total_dur - 12.0:
        max_trim = max(0.0, total_dur * 0.20)
        scale = max_trim / max(0.1, ts + te)
        ts *= scale
        te *= scale
    body_start = ts
    body_end = min(total_dur, max(body_start + 0.5, total_dur - te))
    body_dur = body_end - body_start
    out_body_dur = body_dur / eff_speed
    max_by_dur = max(1, math.floor(out_body_dur / floor_out + 1e-9))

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
    # Each target stays anchored to the original equal grid, avoiding accumulated drift.
    window = min(30.0 * eff_speed, step * 0.15)
    cuts = [body_start]
    for i in range(1, n_parts):
        ideal = body_start + step * i
        rem_parts = n_parts - i
        min_here = max(cuts[-1] + floor_raw, ideal - window)
        max_here = min(body_end - rem_parts * floor_raw, ideal + window)
        if src_path and os.path.isfile(str(src_path)) and max_here >= min_here:
            snapped = _find_nearest_silence_cut(
                src_path, ideal, window_sec=window,
                min_cut_sec=min_here, max_cut_sec=max_here, cues=cues,
            )
            if min_here <= snapped <= max_here:
                cuts.append(snapped)
                continue
        cuts.append(min(max(ideal, min_here), max(min_here, max_here)))
    cuts.append(body_end)
    return [(round(cuts[i], 3), round(cuts[i + 1], 3)) for i in range(len(cuts) - 1)]


def _sanitize_mp4_filename(title: str, hashtags: str, part_idx: int, total_parts: int) -> str:
    """Keep complete hashtag tokens and the Part suffix within the filename budget."""
    t = re.sub(r'[\x00-\x1f\\/:*?"<>|]+', " ", str(title or "")).strip()
    t = re.sub(r"\s+", " ", t).strip(" .")
    h_raw = str(hashtags or "").strip()
    if h_raw.startswith("[") and h_raw.endswith("]"):
        found = re.findall(r"#[^\s'\",\]\[]+", h_raw)
        h_raw = " ".join(found)
    h = re.sub(r'[\x00-\x1f\\/:*?"<>|]+', " ", h_raw).strip()
    h = re.sub(r"\s+", " ", h)
    p_tag = f" - Part {part_idx}" if total_parts > 1 else ""
    min_title_units = len(t[0].encode("utf-16-le")) // 2 if t else 0
    if not t:
        t = f"Part {part_idx}" if total_parts > 1 else "Video_Final"
        p_tag = ""
        min_title_units = len(t)
    # Windows measures filenames in UTF-16 units. Reserve the title and Part
    # before fitting whole tags, then use the remaining space for the title.
    tag_budget = 155 - len(p_tag) - min_title_units
    kept_tags = []
    for tag in h.split():
        tag_units = len(tag.encode("utf-16-le")) // 2
        if tag_units + 1 <= tag_budget:
            kept_tags.append(tag)
            tag_budget -= tag_units + 1
    tag_suffix = " " + " ".join(kept_tags) if kept_tags else ""
    title_budget = 155 - len(p_tag) - len(tag_suffix.encode("utf-16-le")) // 2
    short_title = t.encode("utf-16-le")[:title_budget * 2].decode("utf-16-le", errors="ignore").rstrip(" .")
    full = f"{short_title}{p_tag}{tag_suffix}"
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


@dataclass
class FrameAssets:
    """Static frame files for one job. Titles are generated lazily unless explicitly warmed up."""

    frame_cfg: dict[str, Any]
    tmp_dir: Path
    bg_mode: str
    lut_path: str
    bg_png: str
    _title_key: tuple[str, int] | None = field(default=None, init=False)
    _titles: dict[int, str | None] = field(default_factory=dict, init=False)

    def matches(self, frame_cfg: dict[str, Any]) -> bool:
        return self.frame_cfg == frame_cfg and all(
            not path or os.path.isfile(path) for path in (self.lut_path, self.bg_png)
        )

    def prepare_title(self, title_text: str, total_parts: int) -> None:
        """Prepare title PNGs while Fast Chop downloads the original video."""
        for index in range(1, total_parts + 1):
            cancel_manager.check_cancelled()
            self.title_for_part(title_text, total_parts, index)

    def title_for_part(self, title_text: str, total_parts: int, index: int) -> str | None:
        # Metadata can change on a retry, or a short source can collapse to a single Part.
        key = (title_text, total_parts)
        if key != self._title_key:
            self._titles.clear()
            self._title_key = key

        cfg = self.frame_cfg
        numbered = total_parts > 1 and cfg.get("show_part_badge", True)
        slot = index if numbered else 0
        if slot in self._titles:
            cached = self._titles[slot]
            if not cached or os.path.isfile(cached):
                return cached

        label = format_part_badge(cfg.get("part_badge_fmt") or "Part ", index) if numbered else ""
        combined = str(cfg.get("part_layout_mode") or "combined").strip().lower() == "combined"
        filename = f"v2_title_p{index}.png" if numbered else "v2_title.png"
        path = render_title_overlay_png(
            title_text, cfg, self.tmp_dir / filename, source_title=True,
            part_label="" if combined else label, combined_part_label=label if combined else "",
        )
        self._titles[slot] = path
        return path


def prepare_frame_assets(frame_cfg: dict[str, Any], tmp_dir: Path) -> FrameAssets:
    """Build the original canvas and grading files independently of source video I/O."""
    cfg = deepcopy(frame_cfg)
    tmp_dir = Path(tmp_dir).resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    bg_mode = str(cfg.get("bg_mode") or "blur").strip().lower()
    lut_path = ""
    if color_grading.has_active_grading(cfg):
        lut_path = color_grading.export_3d_lut_cube(cfg, tmp_dir / "v2_grade.cube", size=33)
    bg_png = ""
    if bg_mode in ("style", "image"):
        bg_png = canvas_backgrounds.export_canvas_bg_png(cfg, tmp_dir / "v2_canvas_bg.png")
    return FrameAssets(cfg, tmp_dir, bg_mode, lut_path, bg_png)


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
    action_manifest: dict[str, Any] | None = None,
    action_expected_sec: float | None = None,
    action_visual_check: Any = None,
    prepared_assets: FrameAssets | None = None,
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
    assets = prepared_assets
    if assets is None or not assets.matches(frame_cfg):
        assets = prepare_frame_assets(frame_cfg, tmp_dir)
    bg_mode, bg_png, lut_path = assets.bg_mode, assets.bg_png, assets.lut_path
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

    # Load cues for Karaoke `.ass` & smart part splitting (enforcing >= 70.0s/Part AFTER speed!)
    eff_speed = max(0.5, min(2.0, float(speed or 1.0)))
    eff_vol = max(0.1, min(10.0, float(volume_pct or 100.0) / 100.0))
    review = analysis_enabled('review')
    need_speed = abs(eff_speed - 1.0) >= 0.00005 if review else abs(eff_speed - 1.0) > 0.01
    need_vol = abs(eff_vol - 1.0) > 0.02

    # Ignore even cached words and sidecars from a previous Fast Chop configuration.
    cues = []
    fast_chop = CURRENT_MODE.get() == "fast_chop" and action_manifest is None
    if not fast_chop:
        if word_cues:
            cues = list(word_cues)
        elif srt_path:
            cues = _parse_srt_to_cues(srt_path)
    if action_manifest is not None:
        if speed != 1.0 or mirror or volume_pct != 100.0 or custom_ranges or split_parts:
            raise ValueError("Bản Action Story AI đã khóa tốc độ, âm lượng và từng Part.")
        if action_expected_sec is None or action_expected_sec <= 90:
            raise ValueError("Giọng Action Story AI phải dài hơn 90 giây sau tốc độ.")
        ranges = [(0.0, total_dur)]
    elif custom_ranges:
        cand_ranges = list(custom_ranges)
        if len(cand_ranges) > 1 and any(((b - a) / eff_speed) < MIN_BKT_UPLOAD_SEC for a, b in cand_ranges):
            logger.warning("⚠️ [Bảo Vệ BKT] Phát hiện custom_ranges có đoạn < 60.5s → Tự gộp lại theo sàn 70s/Part chuẩn V1!")
            ranges = compute_split_ranges(total_dur, split_parts or len(cand_ranges), cues=cues, speed=eff_speed)
        else:
            ranges = cand_ranges
    else:
        ranges = compute_split_ranges(total_dur, split_parts, cues=cues, speed=eff_speed)

    total_parts = action_manifest['total_parts'] if action_manifest is not None else len(ranges)
    first_index = len(action_manifest['parts']) + 1 if action_manifest is not None else 1

    enc_name, enc_args = _gpu_encoder_args()
    cpu_args = _libx265_args()
    # A source crop or a rotation must happen before scaling in source coordinates.
    use_cuda = fast_chop and enc_name == "hevc_nvenc" and not any((turns, cl, cr, ct, cb))

    # 0. Chốt Caption (Title + Hashtag) + manifest.json NGAY TRƯỚC khi render Part 1:
    #    - Uploader AutoTT nhận caption ngay khi Part 1 xong, kể cả khi app bị đứt giữa chừng.
    #    - Giữ lại `uploaded_parts` do luồng upload ghi vào (chống đăng trùng khi chạy tiếp).
    full_caption = f"{str(title_text or '').strip()} {str(hashtags_text or '').strip()}".strip()
    cap_file = out_dir / "caption.txt"
    if action_manifest is None:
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
    if action_manifest is None:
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

    use_scene = bool(cues and frame_cfg.get("sub_enabled", True) and capcut_text_styles.scene_style(frame_cfg))

    def prepare_part(p_idx: int, t0: float, t1: float, out_dur: float, *, cuda: bool):
        part_dur = max(0.5, t1 - t0)
        part_name = _sanitize_mp4_filename(title_text, hashtags_text, p_idx, total_parts)
        part_mp4 = (tmp_dir / f'story_check_{p_idx}.mp4' if action_manifest is not None else out_dir / part_name)
        title_png = assets.title_for_part(title_text, total_parts, p_idx)
        # Only legacy ASS needs scaled cues. Scene captions use the original timeline.
        part_cues = cues
        if not use_scene and not review and need_speed and cues:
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
        scene_overlay, scene_top = "", 0
        part_ass = ""
        if use_scene:
            from core.capcut_caption_scene import render_overlay

            scene_overlay, scene_top = render_overlay(
                cues, frame_cfg, tmp_dir / f"part_{p_idx}_caption.mov", t0, t1, eff_speed,
            )
        elif part_cues and frame_cfg.get("sub_enabled", True):
            part_ass = build_karaoke_ass(
                part_cues, frame_cfg, tmp_dir / f"part_{p_idx}.ass", clip_start=t0,
                clip_end=t0 + out_dur if need_speed and not review else t1,
                speed=eff_speed if review else 1.0,
            )

        inputs = []
        if cuda:
            inputs += ["-init_hw_device", "cuda=nv:0", "-filter_hw_device", "nv",
                       "-hwaccel", "cuda", "-hwaccel_device", "nv", "-hwaccel_output_format", "cuda",
                       "-extra_hw_frames", "8"]
        inputs += ["-ss", f"{t0:.3f}", "-t", f"{part_dur:.3f}", "-i", str(src)]
        # Decode static PNGs once. A 30 fps background keeps the video on its own frame grid.
        image_args = ["-framerate", "30"] if fast_chop else ["-loop", "1", "-t", f"{out_dur:.3f}"]
        next_in = 1
        bg_in_idx = -1
        title_in_idx = -1
        scene_in_idx = -1
        if bg_png and os.path.isfile(bg_png):
            inputs += [*image_args, "-i", bg_png]
            bg_in_idx = next_in
            next_in += 1
        if title_png and os.path.isfile(title_png):
            inputs += [*image_args, "-i", title_png]
            title_in_idx = next_in
            next_in += 1
        if scene_overlay:
            inputs += ["-i", scene_overlay]
            scene_in_idx = next_in
            next_in += 1

        fc_parts: list[str] = []
        pre_v: list[str] = []
        if turns:
            pre_v.append(("", "transpose=clock", "hflip,vflip", "transpose=cclock")[turns])
        if mirror and not cuda:
            pre_v.append("hflip")
        if need_speed:
            pre_v.append(f"setpts=PTS/{eff_speed:.4f}")
        # Fill a fractional initial timestamp gap with the first video frame.
        # Keep later timestamps aligned with audio and subtitle timing.
        pre_v.append("fps=30:start_time=0")
        fc_parts.append(f"[0:v]{','.join(pre_v)}[vsrc]")
        v_src_lbl = "vsrc"

        # 1. Background stream [bg], calibrated with the Studio's live blur.
        upload = ",format=yuv420p,hwupload" if cuda else ""
        if bg_mode == "blur":
            fc_parts.append(f"[{v_src_lbl}]split=2[blur_src][fg_src]")
            v_src_lbl = "fg_src"
            blur = canvas_backgrounds.blur_ffmpeg_filter(cw, ch, bg_blur)
            if cuda:
                flip = "hflip," if mirror else ""
                blur = f"hwdownload,format=nv12,format=yuv420p,{flip}{blur}"
            fc_parts.append(f"[blur_src]{blur}{upload}[bg]")
        elif bg_in_idx >= 0:
            bg = f"[{bg_in_idx}:v]scale={cw}:{ch}:flags=lanczos,setsar=1"
            if fast_chop:
                cache = upload or ",format=yuv420p"
                bg += f"{cache},loop=loop=-1:size=1:start=0,trim=duration={out_dur:.3f}"
            fc_parts.append(f"{bg}[bg]")
        else:
            c_hex = "000000" if bg_mode == "black" else bg_color
            fc_parts.append(f"color=c=0x{c_hex}:s={cw}x{ch}:r=30:d={out_dur:.3f}{upload}[bg]")

        # 2. Foreground stream [fg] with Crop -> Scale + setsar=1 (BẮT BUỘC setsar=1 để không bị méo elip đen ở 4 góc!) -> 3D LUT HDR/HSL
        effects = []
        if cuda and mirror:
            effects.append("hflip")
        if lut_path:
            if cuda:
                # FFmpeg can vectorize LUT interpolation on planar float RGB.
                effects.append("format=gbrpf32le")
            effects.append(f"lut3d='{_ff_escape(lut_path)}'")
        color_enabled = frame_cfg.get("color_enabled", True)
        sharpen = int(frame_cfg.get("cg_sharpen") or 0) if color_enabled else 0
        if sharpen > 0:
            amt = min(1.5, sharpen / 75.0)
            effects.append(f"unsharp=5:5:{amt:.2f}:5:5:0.0")
        vignette = int(frame_cfg.get("cg_vignette") or 0) if color_enabled else 0
        if vignette > 2:
            ang = 0.05 + (vignette / 100.0) * 0.35
            effects.append(f"vignette=angle={ang:.3f}")
        # Pass làm nét riêng của bộ lọc CapCut PC gốc (4K/8K/Sống động... = pass0.frag u_sharpness*intensity)
        try:
            cap_amt = capcut_lut_filters.filter_sharpen_amount(frame_cfg, max_dim=max(cw, ch))
        except Exception:
            cap_amt = 0.0
        if cap_amt > 0.03:
            effects.append(f"unsharp=5:5:{min(2.2, cap_amt):.2f}:5:5:0.0")
        if cuda:
            fg_chain = [f"scale_cuda={fg_w}:{fg_h}:interp_algo=lanczos:format=yuv420p", "setsar=1"]
            if effects:
                fg_chain += ["hwdownload", "format=yuv420p", *effects, "format=yuv420p", "hwupload"]
        else:
            fg_chain = [f"crop={cropped_w}:{cropped_h}:{crop_x}:{crop_y}",
                        f"scale={fg_w}:{fg_h}:flags=lanczos", "setsar=1", *effects]
        fc_parts.append(f"[{v_src_lbl}]{','.join(fg_chain)}[fg]")

        # 3. Composite [bg] + [fg]
        # Match the software overlay's 4:2:0 chroma alignment, including negative offsets.
        overlay = "overlay_cuda" if cuda else "overlay"
        x, y = (ov_x & ~1, ov_y & ~1) if cuda else (ov_x, ov_y)
        fc_parts.append(f"[bg][fg]{overlay}={x}:{y}:shortest=1[comp0]")
        cur_lbl = "comp0"

        # 4. Title Pill overlay
        if title_in_idx >= 0:
            title_label = f"{title_in_idx}:v"
            if cuda:
                fc_parts.append(f"[{title_label}]format=yuva420p,hwupload[title]")
                title_label = "title"
            end_rule = "eof_action=repeat" if fast_chop else "shortest=1"
            fc_parts.append(f"[{cur_lbl}][{title_label}]{overlay}=0:0:{end_rule}[comp1]")
            cur_lbl = "comp1"

        # 5. Karaoke `.ass` subtitle burn
        if part_ass and os.path.isfile(part_ass):
            subtitle_fonts = capcut_text_styles.font_path(frame_cfg)
            font_option = f":fontsdir='{_ff_escape(subtitle_fonts.parent)}'" if subtitle_fonts is not None else ""
            fc_parts.append(f"[{cur_lbl}]ass='{_ff_escape(part_ass)}'{font_option}[vout]")
            cur_lbl = "vout"
        if scene_in_idx >= 0:
            fc_parts.append(f"[{cur_lbl}][{scene_in_idx}:v]overlay=0:{scene_top}:eof_action=pass[vscene]")
            cur_lbl = "vscene"

        # 5b. Hạ toàn khung về độ phân giải xuất (tối đa 1080×1920) — overlay/sub giữ nguyên bố cục.
        if (out_w, out_h) != (cw, ch):
            scale = (f"scale_cuda={out_w}:{out_h}:interp_algo=lanczos" if cuda
                     else f"scale={out_w}:{out_h}:flags=lanczos")
            fc_parts.append(f"[{cur_lbl}]{scale},setsar=1[vscaled]")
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
            "-r", "30", *(["-t", f"{out_dur:.6f}"] if scene_overlay else []),
            "-movflags", "+faststart", str(part_mp4),
        ]
        return part_mp4, part_name, base_cmd, tail_args

    rendered_parts: list[str] = []
    for offset, (t0, t1) in enumerate(ranges):
        p_idx = first_index + offset
        cancel_manager.check_cancelled()
        started = time.monotonic()
        # Fast Chop can plan cuts from YouTube's rounded duration before the MP4 arrives.
        if fast_chop:
            t1 = min(t1, total_dur)
        playback_speed = eff_speed if need_speed or not fast_chop else 1.0
        duration = max(0.5, t1 - t0) / playback_speed
        if use_cuda:
            logger.info("⚡ [Băm Nhanh] Part %d/%d · NVDEC → CUDA (scale, ghép khung) → NVENC", p_idx, total_parts)
            part_mp4, part_name, base_cmd, tail = prepare_part(p_idx, t0, t1, duration, cuda=True)
            cuda_args = enc_args.copy()
            cuda_args[cuda_args.index("-pix_fmt") + 1] = "cuda"
            use_cuda = _try_cuda_part(base_cmd + cuda_args + tail, (out_w, out_h), duration, p_idx)
        if not use_cuda:
            part_mp4, part_name, base_cmd, tail = prepare_part(p_idx, t0, t1, duration, cuda=False)
            _run_ffmpeg_with_fallback(base_cmd + enc_args + tail, base_cmd + cpu_args + tail, label=f"v2_render_p{p_idx}")
        if not part_mp4.is_file() or part_mp4.stat().st_size < 10_000:
            raise RuntimeError(f"Xuất Part #{p_idx} ra file rỗng: {part_mp4}")
        if fast_chop:
            elapsed = max(0.001, time.monotonic() - started)
            logger.info("⏱ [Băm Nhanh] Part %d/%d · %s · %.1fs · %.2fx · ~%.0f FPS",
                        p_idx, total_parts, "CUDA + NVENC" if use_cuda else "Render thường",
                        elapsed, duration / elapsed, 30 * duration / elapsed)
        if action_manifest is not None:
            from core.action_story_output import store_action_part, verify_action_mp4

            qa = verify_action_mp4(part_mp4, action_expected_sec)
            if action_visual_check is not None:
                qa['framing'] = action_visual_check(part_mp4)
            # Only reviewed files appear alongside the series manifest and captions.
            part_mp4 = part_mp4.replace(out_dir / part_name)
            action_manifest['encoder'] = enc_name
            store_action_part(out_dir, action_manifest, p_idx, part_mp4, action_expected_sec,
                              title_text, hashtags_text, qa)
            if callable(on_part_ready):
                on_part_ready(p_idx, total_parts, str(part_mp4))
            return {"output_dir": str(out_dir), "parts": [str(part_mp4)], "caption_file": str(cap_file),
                    "manifest_file": str(man_file), "encoder": enc_name, "qa": qa}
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
