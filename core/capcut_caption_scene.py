"""Shared raster subtitle scenes for Studio preview and the normal V2 export."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
from bisect import bisect_right
from collections import OrderedDict
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

from core import cancel_manager, capcut_text_styles

logger = logging.getLogger(__name__)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _rgb(values) -> tuple[int, int, int]:
    return tuple(round(_clamp(float(v)) * 255) for v in values[:3])


def _hex_color(value: str) -> list[float]:
    value = value.lstrip("#")
    return [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def _asset(relative: str) -> Path:
    path = (capcut_text_styles.LIBRARY_DIR / relative).resolve()
    if not path.is_relative_to(capcut_text_styles.LIBRARY_DIR.resolve()) or not path.is_file():
        raise FileNotFoundError(f"Thiếu tài nguyên phụ đề {relative}")
    return path


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    modified = Path(path).stat().st_mtime_ns
    return _load_font(path, size, modified)


@lru_cache(maxsize=64)
def _load_font(path: str, size: int, modified: int) -> ImageFont.FreeTypeFont:
    # Pillow retains a Windows file handle when given the path directly.
    from io import BytesIO
    return ImageFont.truetype(BytesIO(Path(path).read_bytes()), size)


def _image(path: str) -> Image.Image:
    return _load_image(str(_asset(path)), _asset(path).stat().st_mtime_ns)


@lru_cache(maxsize=128)
def _load_image(path: str, modified: int) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGBA")


def _emoji_data(path: str) -> dict[str, Any]:
    asset = _asset(path)
    return _load_emoji_data(str(asset), asset.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load_emoji_data(path: str, modified: int) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_keyframes(frames: list[dict[str, Any]], time: float) -> float:
    """Sample LSAnim cubic handles in their native time and value coordinates."""
    if time <= frames[0]["t"]:
        return float(frames[0]["v"])
    for left, right in zip(frames, frames[1:]):
        if time > right["t"]:
            continue
        span = max(1e-9, right["t"] - left["t"])
        progress = (time - left["t"]) / span
        if left.get("it") != "cubic":
            return left["v"] + (right["v"] - left["v"]) * progress
        x1 = _clamp(float(left.get("vto", span / 3)) / span)
        x2 = _clamp(1 + float(right.get("vti", -span / 3)) / span)
        low, high = 0.0, 1.0
        for _ in range(22):
            p = (low + high) / 2
            x = 3 * (1 - p) ** 2 * p * x1 + 3 * (1 - p) * p * p * x2 + p ** 3
            if x < progress:
                low = p
            else:
                high = p
        p = (low + high) / 2
        return ((1 - p) ** 3 * left["v"] + 3 * (1 - p) ** 2 * p * left.get("vo", left["v"]) +
                3 * (1 - p) * p * p * right.get("vi", right["v"]) + p ** 3 * right["v"])
    return float(frames[-1]["v"])


def word_state(motion: dict[str, Any], start: float, end: float, time: float, pop: float = 1) -> dict[str, Any]:
    """Keep timing on the source clock so a cut resumes the same animation phase."""
    progress = _clamp((time - start) / max(1e-6, end - start))
    future, active = time < start, start <= time < end
    result = {"scale": 1.0, "alpha": 1.0, "color": None, "active": active, "progress": progress}
    mode = motion["mode"]
    if mode in ("word_reveal", "word_fade", "word_pop", "word_soft_fade") and future:
        result["alpha"] = 0.0
    if mode == "word_elastic" and active:
        wave = 0.0 if progress == 1 else math.exp(-motion.get("decay", 7) * progress) * math.sin(
            (progress - motion.get("phase", 0.075)) * 2 * math.pi / motion.get("period", 0.3))
        result["scale"] = 1 + ((-1 if progress == 0 else wave) * pop)
    elif mode == "word_pop" and active:
        eased = math.sin(progress * math.pi / 2)
        result.update(scale=1 + (motion.get("scale_from", 1.3) - 1) * (1 - eased) * pop, alpha=eased)
    elif mode == "word_fade" and active:
        result["alpha"] = progress
    elif mode == "word_soft_fade" and active:
        keys = motion["keyframes"]
        result.update(alpha=sample_keyframes(keys["alpha"]["motionKeyFrameInfo"], progress * 3),
                      scale=sample_keyframes(keys["scale"]["x"]["motionKeyFrameInfo"], progress * 3))
    if mode == "word_highlight" and motion.get("reveal") and future:
        result["alpha"] = 0.0
    if mode == "word_highlight" and motion.get("fade") and active:
        result["alpha"] = progress
    if active:
        result["color"] = motion.get("active_color")
    elif future:
        result["color"] = motion.get("before_color")
    else:
        result["color"] = motion.get("active_color") if motion.get("keep_color") else motion.get("after_color")
    return result


def _paint_content(content: dict[str, Any], size: tuple[int, int]) -> Image.Image:
    width, height = size
    kind = content.get("render_type", "solid")
    if kind == "gradient":
        gradient = content["gradient"]
        angle = math.radians(float(gradient.get("angle", 90)))
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xx /= max(1, width - 1)
        yy /= max(1, height - 1)
        projection = xx * math.cos(angle) + yy * math.sin(angle)
        projection = (projection - projection.min()) / max(1e-6, float(np.ptp(projection)))
        colors = gradient["color"]
        stops = gradient.get("percent") or np.linspace(0, 1, len(colors))
        alphas = gradient.get("alpha") or [1] * len(colors)
        pixels = np.empty((height, width, 4), dtype=np.uint8)
        for channel in range(3):
            pixels[:, :, channel] = np.interp(projection, stops, [v[channel] * 255 for v in colors]).astype(np.uint8)
        pixels[:, :, 3] = np.interp(projection, stops, [v * 255 for v in alphas]).astype(np.uint8)
        return Image.fromarray(pixels)
    if kind == "texture":
        texture = content["texture"]
        image = _image(texture["path"]).copy()
        flip = texture.get("flip", [False, False])
        if flip[0]:
            image = ImageOps.mirror(image)
        if flip[1]:
            image = ImageOps.flip(image)
        tile_height = max(8, round(height * float(texture.get("scale", 1))))
        image = image.resize((max(1, round(image.width * tile_height / image.height)), tile_height), Image.Resampling.LANCZOS)
        side = math.ceil(math.hypot(width, height)) + 2 * max(image.size)
        result = Image.new("RGBA", (side, side))
        for y in range(0, side, image.height):
            for x in range(0, side, image.width):
                result.alpha_composite(image, (x, y))
        result = result.rotate(float(texture.get("angle", 0)), resample=Image.Resampling.BICUBIC)
        left, top = (side - width) // 2, (side - height) // 2
        return result.crop((left, top, left + width, top + height))
    solid = content.get("solid", {})
    return Image.new("RGBA", size, (*_rgb(solid.get("color", [1, 1, 1])), round(255 * _clamp(float(solid.get("alpha", 1))))))


def _layer(canvas: Image.Image, mask: Image.Image, part: dict[str, Any]) -> None:
    if not part.get("enable", True):
        return
    bounds = mask.getbbox()
    if bounds is None:
        return
    paint = _paint_content(part["content"], (bounds[2] - bounds[0], bounds[3] - bounds[1]))
    content = Image.new("RGBA", canvas.size)
    content.paste(paint, bounds[:2])
    alpha = ImageChops.multiply(mask, content.getchannel("A"))
    opacity = _clamp(float(part.get("alpha", 1)))
    if opacity != 1:
        alpha = alpha.point(lambda v: round(v * opacity))
    content.putalpha(alpha)
    canvas.alpha_composite(content)


def _font_path(style: dict[str, Any], cfg: dict[str, Any]) -> str:
    if cfg.get("sub_font") == style.get("font_family"):
        return str(_asset(style["font_file"]))
    # Resolve a font chosen through the existing Studio font selector.
    family = str(cfg.get("sub_font") or style["font_family"])
    imported = next((record for record in capcut_text_styles.list_styles() if record.get("font_family") == family), None)
    if imported:
        return str(_asset(imported["font_file"]))
    names = {"Arial Black": "ariblk.ttf", "Impact": "impact.ttf", "Segoe UI Black": "seguibl.ttf",
             "Tahoma": "tahomabd.ttf", "Montserrat": "Montserrat-Bold.otf", "Verdana": "verdanab.ttf"}
    filename = names.get(family, family)
    roots = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
             Path(__file__).resolve().parents[1] / "assets/fonts",
             Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"]
    path = next((root / filename for root in roots if (root / filename).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Không tìm thấy font {family}")
    return str(path)


def _sprite(text: str, style: dict[str, Any], cfg: dict[str, Any], font_size: int, color=None) -> tuple[Image.Image, float]:
    font = _font(_font_path(style, cfg), font_size)
    spacing = float(style.get("letter_spacing", 0)) * font_size
    advance = font.getlength(text) + max(0, len(text) - 1) * spacing
    ascent, descent = font.getmetrics()
    shadows = style.get("shadows", []) if cfg.get("sub_shadow", True) else []
    strokes = [part for part in style.get("strokes", []) if part.get("enable", True)]
    base_outline = float(strokes[0].get("width", 0)) * float(cfg.get("sub_font_size", 88)) / 1.35 if strokes else 0
    requested_outline = float(cfg.get("sub_outline_width", round(base_outline)))
    outline_factor = requested_outline / max(1, round(base_outline)) if base_outline else 0
    pad = font_size * 0.3
    for part in shadows + strokes:
        offset = part.get("offset", [0, 0])
        blur = max(float(part.get("diffuse", 0)), float(part.get("feather", 0))) * font_size
        pad = max(pad, blur * 3 + float(part.get("distance", 0)) * font_size / 100 +
                  max(abs(float(v)) * font_size for v in offset) + float(part.get("width", 0)) * font_size)
    pad = math.ceil(pad + font_size * 0.1)
    dimensions = (max(1, math.ceil(advance) + 2 * pad), ascent + descent + 2 * pad)
    bold = max(1, round(font_size * 0.008)) if style.get("bold") else 0
    def mask_for(stroke: float = 0) -> Image.Image:
        mask = Image.new("L", dimensions)
        draw = ImageDraw.Draw(mask)
        x = float(pad)
        if spacing:
            for char in text:
                draw.text((x, pad + ascent), char, font=font, anchor="ls", fill=255, stroke_width=round(stroke) + bold)
                x += font.getlength(char) + spacing
        else:
            draw.text((x, pad + ascent), text, font=font, anchor="ls", fill=255, stroke_width=round(stroke) + bold)
        if style.get("italic"):
            mask = mask.transform(mask.size, Image.Transform.AFFINE, (1, 0.17, -0.17 * dimensions[1] / 2, 0, 1, 0), Image.Resampling.BICUBIC)
        return mask
    base_mask = mask_for()
    canvas = Image.new("RGBA", dimensions)
    glow = style.get("glow", {})
    if cfg.get("sub_shadow", True) and glow.get("enabled"):
        blur = base_mask.filter(ImageFilter.GaussianBlur(font_size * max(0.02, float(glow.get("range", 0.1)))))
        _layer(canvas, blur, {"alpha": glow.get("strength", 0.1), "content": {"solid": {"color": glow.get("color", [1, 1, 1])}}})
    for part in reversed(shadows):
        if not part.get("enable", True):
            continue
        shadow_stroke = max((float(s.get("width", 0)) for s in part.get("strokes", [])), default=0) * font_size
        mask = mask_for(shadow_stroke) if shadow_stroke else base_mask.copy()
        blur = max(float(part.get("diffuse", 0)), float(part.get("feather", 0))) * font_size
        if blur > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(blur))
        if "offset" in part:
            dx, dy = [float(v) * font_size for v in part["offset"]]
        else:
            angle = math.radians(float(part.get("angle", 0)))
            distance = float(part.get("distance", 0)) * font_size / 100
            dx, dy = -math.cos(angle) * distance, -math.sin(angle) * distance
        shifted = Image.new("L", dimensions)
        shifted.paste(mask, (round(dx), round(dy)))
        _layer(canvas, shifted, part)
    for part in reversed(strokes):
        width = float(part["width"]) * font_size * outline_factor
        if width <= 0:
            continue
        outline = copy.deepcopy(part)
        default = capcut_text_styles.representative_color(part["content"])
        if cfg.get("sub_outline_color", default).upper() != default.upper():
            outline["content"] = {"solid": {"color": _hex_color(cfg["sub_outline_color"])}}
        _layer(canvas, mask_for(width), outline)
    fill = copy.deepcopy(style["fill"])
    if color is not None:
        fill["content"] = {"solid": {"color": color}}
    _layer(canvas, base_mask, fill)
    if style.get("global_alpha", 1) != 1:
        canvas.putalpha(canvas.getchannel("A").point(lambda v: round(v * style["global_alpha"])))
    return canvas, advance


def _collage_pages(words, motion):
    """Use the source letter-count limits and its three page layout cases."""
    if len(words) <= 3:
        return [(words, 0 if len(words) <= 2 else 1, [0] * len(words))]
    result = []
    cursor = 0
    total_letters = sum(len(word[2]) for word in words)
    while cursor < len(words):
        remaining = len(words) - cursor
        if remaining <= 4:
            case = 0 if remaining <= 2 else 1
            result.append((words[cursor:], case, [0] * remaining))
            break
        pattern_index = len(result) % len(motion["page_patterns"])
        pattern = motion["page_patterns"][pattern_index]
        case = motion["page_cases"][pattern_index]
        page, row_numbers = [], []
        for row_number, limit in enumerate(pattern):
            count, last_remaining = 0, 1000
            while cursor < len(words) and count < limit:
                size = max(1, len(words[cursor][2]))
                if last_remaining / size < 0.1:
                    break
                page.append(words[cursor])
                row_numbers.append(row_number)
                cursor += 1
                count += size
                if count >= total_letters / 2:
                    break
                last_remaining = limit - count
        result.append((page, case, row_numbers))
    return result


class CaptionScene:
    def __init__(self, cfg: dict[str, Any], cues: list[dict[str, Any]]):
        from core.v2_frame_sub_renderer import _cue_word_times

        self.cfg = copy.deepcopy(cfg)
        self.record = capcut_text_styles.scene_style(cfg)
        if self.record is None:
            raise ValueError("Chưa chọn mẫu phụ đề scene.")
        self.style = self.record["style"]
        self.motion = self.record["caption_scene"]["motion"]
        self.mode = self.motion["mode"]
        self.size = max(24, min(160, int(cfg.get("sub_font_size") or 88)))
        self.width = int(cfg.get("canvas_width") or 1080)
        self.height = int(cfg.get("canvas_height") or 1920)
        self.center_y = max(10, min(94, float(cfg.get("sub_y_pct") or 76))) * self.height / 100
        self.pages = []
        self._collage_cases = []
        self._collage_rows = []
        self._sprites = OrderedDict()
        self._layouts = {}
        count = int(self.motion.get("words_per_page") or cfg.get("sub_words_per_line") or 3)
        count = max(1, min(24, count))
        for cue in cues:
            page = []
            raw_words = cue.get("words")
            flags = {round(float(w["start"]), 6): bool(w.get("is_keyword") or w.get("keyword"))
                     for w in raw_words if isinstance(w, dict) and "start" in w} if isinstance(raw_words, list) else {}
            timed_words = []
            for start, end, text in _cue_word_times(cue):
                if cfg.get("sub_uppercase", False):
                    text = text.upper()
                timed_words.append((start, end, text, flags.get(round(start, 6), False)))
            if self.mode == "collage":
                for words, case, row_numbers in _collage_pages(timed_words, self.motion):
                    if words:
                        self.pages.append(words)
                        self._collage_cases.append(case)
                        self._collage_rows.append(row_numbers)
                continue
            for start, end, text, keyword in timed_words:
                if not page or len(page) >= count or start - page[-1][1] >= 0.35:
                    page = []
                    self.pages.append(page)
                page.append((start, end, text, keyword))
        if self.mode == "collage":
            ordered = sorted(zip(self.pages, self._collage_cases, self._collage_rows), key=lambda item: item[0][0][0])
            self.pages = [item[0] for item in ordered]
            self._collage_cases = [item[1] for item in ordered]
            self._collage_rows = [item[2] for item in ordered]
        else:
            self.pages.sort(key=lambda page: page[0][0])
        self._intervals = []
        for index, page in enumerate(self.pages):
            start, end = page[0][0], page[-1][1]
            if self.mode == "page_wipe":
                ratio = self.motion.get("overlap", 0.12)
                previous = self.pages[index - 1] if index else None
                following = self.pages[index + 1] if index + 1 < len(self.pages) else None
                if previous and start - previous[-1][1] < 0.35:
                    start -= (previous[-1][1] - previous[0][0]) * ratio
                if following and following[0][0] - end < 0.35:
                    end += (following[-1][1] - following[0][0]) * ratio
            self._intervals.append((start, end, index))
        self._intervals.sort()
        self._starts = [item[0] for item in self._intervals]
        self._max_ends = []
        for start, end, index in self._intervals:
            self._max_ends.append(max(end, self._max_ends[-1] if self._max_ends else end))

    def _word_sprite(self, text: str, color=None, keyword=False, font_size=None):
        style = self.record["caption_scene"].get("keyword_style", self.style) if keyword else self.style
        if keyword and style.get("uppercase"):
            text = text.upper()
        size = round((font_size or self.size) * (float(style.get("size_scale", 1)) if keyword else 1))
        default = capcut_text_styles.representative_color(self.style["fill"]["content"])
        custom = str(self.cfg.get("sub_text_color") or default)
        if color is None and custom.upper() != default.upper():
            color = _hex_color(custom)
        key = (text, tuple(color) if color is not None else None, keyword, size)
        if key not in self._sprites:
            font_cfg = self.cfg
            if keyword and style.get("font_family") != self.style.get("font_family"):
                font_cfg = dict(self.cfg, sub_font=style["font_family"])
            self._sprites[key] = _sprite(text, style, font_cfg, size, color)
            if len(self._sprites) > 128:
                self._sprites.popitem(last=False)
        self._sprites.move_to_end(key)
        return self._sprites[key]

    def _layout(self, index):
        if index in self._layouts:
            return self._layouts[index]
        page = self.pages[index]
        widths = [self._word_sprite(w[2], keyword=w[3])[1] for w in page]
        font = _font(_font_path(self.style, self.cfg), self.size)
        space = font.getlength(" ")
        per_line = max(1, int(self.motion.get("words_per_line") or len(page)))
        rows = [list(range(a, min(a + per_line, len(page)))) for a in range(0, len(page), per_line)]
        if self.mode == "collage":
            row_numbers = self._collage_rows[index]
            rows = [[i for i, row in enumerate(row_numbers) if row == number] for number in sorted(set(row_numbers))]
        max_width = max(sum(widths[i] for i in row) + space * max(0, len(row) - 1) for row in rows)
        peak = 1.4 if self.mode in ("word_elastic", "word_pop") else 1.08
        fit = min(1.0, (self.width - 96) / max(1, max_width * peak))
        positions = []
        for row_number, row in enumerate(rows):
            total = sum(widths[i] for i in row) + space * max(0, len(row) - 1)
            x = -total / 2
            for i in row:
                y = (row_number - (len(rows) - 1) / 2) * self.size * (1.25 + float(self.style.get("line_spacing", 0)))
                positions.append(((x + widths[i] / 2) * fit, y * fit))
                x += widths[i] + space
        if self.mode == "collage" and self._collage_cases[index] == 1:
            # Source scatter arrays for three or fewer words on a line.
            x_offsets = [-3.7, 2, 3.7] if len(page) <= 3 else [-2.5, 0, 1, 2.5, 3]
            y_offsets = [-1.6, 5.6, 0.7] if len(page) <= 3 else [-1.6, 5.6, -0.6, 0.7, 0]
            ratio = self.width / self.height
            aspect_scale = max(0.1, 1 + (1 - ratio) * (1 if ratio <= 1 else 0.4))
            adjusted = [(x / fit + self.size * x_offsets[i % len(x_offsets)] / aspect_scale,
                         y / fit - self.size * y_offsets[i % len(y_offsets)]) for i, (x, y) in enumerate(positions)]
            extent = max(abs(x) + widths[i] / 2 for i, (x, y) in enumerate(adjusted))
            fit = min(fit, (self.width - 96) / max(1, 2 * extent))
            positions = [(x * fit, y * fit) for x, y in adjusted]
        half_height = max(self._word_sprite(word[2], keyword=word[3])[0].height / 2 for word in page) * fit * peak
        upper = min(y for x, y in positions) - half_height
        lower = max(y for x, y in positions) + half_height
        vertical_fit = min(1, max(1, self.center_y - 16) / max(1, -upper),
                           max(1, self.height - self.center_y - 16) / max(1, lower))
        if vertical_fit < 1:
            positions = [(x * vertical_fit, y * vertical_fit) for x, y in positions]
            fit *= vertical_fit
        result = positions, fit
        self._layouts[index] = result
        return result

    def _paste(self, target, sprite, x, y, scale=1.0, alpha=1.0):
        if scale <= 0.001 or alpha <= 0:
            return
        if abs(scale - 1) > 0.0001:
            sprite = sprite.resize((max(1, round(sprite.width * scale)), max(1, round(sprite.height * scale))), Image.Resampling.LANCZOS)
        if alpha < 1:
            sprite = sprite.copy()
            sprite.putalpha(sprite.getchannel("A").point(lambda v: round(v * _clamp(alpha))))
        target.alpha_composite(sprite, (round(x - sprite.width / 2), round(y - sprite.height / 2)))

    def _characters(self, target, page, positions, fit, time, center_y):
        text = " ".join(w[2] for w in page)
        duration = max(0.001, page[-1][1] - page[0][0])
        progress = _clamp((time - page[0][0]) / duration)
        total = len(text)
        weights = self.motion.get("slow_weights" if duration / max(1, total) >= 0.15 else "weights", [1])
        weights = [weights[i % len(weights)] for i in range(total)]
        normalizer = sum(weights)
        cursor_progress = progress * 1.2
        cursor_x, cursor_y = self.width / 2, center_y
        cursor_alpha = 1.0
        consumed, char_index = 0.0, 0
        for word, (x, y) in zip(page, positions):
            font = _font(_font_path(self.style, self.cfg), self.size)
            spacing = float(self.style.get("letter_spacing", 0)) * self.size
            advance = self._word_sprite(word[2], keyword=word[3])[1]
            left = self.width / 2 + x - advance * fit / 2
            for k, char in enumerate(word[2]):
                if self.mode == "typewriter_cursor":
                    weight = weights[char_index] / normalizer
                    local_progress = (cursor_progress - consumed) / max(1e-6, weight)
                    alpha = float(local_progress >= 0.9)
                    if 0 <= local_progress < 1 and weight >= 0.24 / duration:
                        cursor_alpha = 1 if local_progress < 0.5 or local_progress > 0.9 else _clamp((0.85 - local_progress) / 0.25)
                    consumed += weight
                else:
                    start = char_index / max(1, total) * (1 - self.motion.get("reveal_span", 0.15))
                    alpha = _clamp((progress - start) / self.motion.get("reveal_span", 0.15))
                prefix = font.getlength(word[2][:k]) + k * spacing
                char_width = font.getlength(char)
                cx = left + (prefix + char_width / 2) * fit
                self._paste(target, self._word_sprite(char, keyword=word[3])[0], cx, center_y + y, fit, alpha)
                if alpha > 0:
                    cursor_x, cursor_y = cx + char_width * fit / 2, center_y + y
                char_index += 1
            char_index += 1
            if char_index <= total:
                consumed += weights[min(char_index - 1, total - 1)] / normalizer
        if self.mode == "typewriter_cursor":
            cursor = _image(self.motion["cursor_file"])
            scale = self.size * 0.7 / max(cursor.size) * fit
            fade = min(1, max(0, (1 - progress) / 0.06))
            self._paste(target, cursor, cursor_x + self.size * 0.1, cursor_y, scale, cursor_alpha * fade)

    def _emoji(self, target, page, time, center_y, fit):
        data = _emoji_data(self.motion["emoji_map"])
        words = [w[2].lower().strip(".,!?;:") for w in page]
        emoji = None
        for count in range(len(words), 0, -1):
            mapping = data["words"].get(str(count), {})
            for start in range(len(words) - count + 1):
                candidates = mapping.get(" ".join(words[start:start + count]), [])
                emoji = next((value for value in candidates if value in data["assets"]), None)
                if emoji:
                    break
            if emoji:
                break
        if emoji:
            sprite = _image(data["assets"][emoji])
            p = _clamp((time - page[0][0]) / max(0.001, page[-1][1] - page[0][0]))
            scale = self.size * 1.4 / max(sprite.size) * fit * (0.8 + 0.2 * math.sin(min(1, p * 4) * math.pi / 2))
            self._paste(target, sprite, self.width / 2, center_y - self.size * 1.5 * fit, scale)

    def _page(self, index: int, time: float, top: int, height: int) -> Image.Image:
        target = Image.new("RGBA", (self.width, height))
        page = self.pages[index]
        positions, fit = self._layout(index)
        center_y = self.center_y - top
        if self.mode in ("character_reveal", "typewriter_cursor"):
            self._characters(target, page, positions, fit, time, center_y)
            return target
        pop_default = 37 if self.mode == "word_elastic" else 30
        pop = (float(self.cfg.get("sub_pop_scale_pct", 100 + pop_default)) - 100) / pop_default
        for word_number, (word, (x, y)) in enumerate(zip(page, positions)):
            state = word_state(self.motion, word[0], word[1], time, pop)
            color = state["color"]
            if state["active"] and self.motion.get("active_color"):
                default_active = capcut_text_styles.representative_color({"solid": {"color": self.motion["active_color"]}})
                color = _hex_color(self.cfg.get("sub_active_color") or default_active)
                keyword_style = self.record["caption_scene"].get("keyword_style") if word[3] else None
                if keyword_style and self.motion.get("color_if_white"):
                    keyword_rgb = keyword_style["fill"]["content"].get("solid", {}).get("color", [1, 1, 1])
                    if any(float(v) <= 0.95 for v in keyword_rgb[:3]):
                        color = None
            if self.mode == "word_box" and state["active"]:
                p = state["progress"]
                x1, y1, x2, y2 = self.motion.get("box_bezier", [0.2, 0.68, 0.76, 1.2])
                bezier = sample_keyframes([{"t": 0, "v": 0, "it": "cubic", "vto": x1, "vo": y1},
                                           {"t": 1, "v": 1, "vi": y2, "vti": x2 - 1}], min(p, 1 - p) * 2)
                low, high = self.motion.get("box_scale", [0.95, 1.01])
                box_scale = low + (high - low) * bezier
                width = self._word_sprite(word[2], keyword=word[3])[1] * fit * box_scale + self.size * 0.24
                half_height = self.size * 0.6 * fit * box_scale
                box = Image.new("RGBA", target.size)
                draw = ImageDraw.Draw(box)
                alpha = round(255 * min(math.sin(p * math.pi) * 2, 1))
                draw.rounded_rectangle((self.width / 2 + x - width / 2, center_y + y - half_height,
                                        self.width / 2 + x + width / 2, center_y + y + half_height),
                                       radius=self.size * 0.08, fill=(*_rgb(self.motion["box_color"]), alpha))
                target.alpha_composite(box)
            if self.mode == "collage":
                case = self._collage_cases[index]
                if case == 2 and time < word[0]:
                    continue
                tracks = self.motion.get("jitter_points", {})
                if tracks and case != 0:
                    track = tracks[str((word_number * 7 + len(word[2])) % len(tracks) + 1)]
                    point = track[min(len(track) - 1, math.floor((time % 1) * 5))]
                    x += (point[0] - 400) * 0.5 * fit
                    y -= (point[1] - 400) * 0.3 * fit
                color = [0.92, 0.92, 0.92] if case == 0 else [0.078, 0.078, 0.078]
                sprite, advance = self._word_sprite(word[2], color, word[3])
                paper = Image.new("RGBA", sprite.size)
                paper_files = self.motion["paper_files"]
                paper_index = math.floor(word_number + word[1] * 1234) % 6
                texture = _image(paper_files[paper_index]).copy()
                if case == 0:
                    channels = texture.split()
                    texture = Image.merge("RGBA", tuple(channel.point(lambda value: round(value * 0.1)) for channel in channels[:3]) + (channels[3],))
                texture = texture.resize((max(1, round(advance * 1.35)), round(self.size * 1.5)), Image.Resampling.LANCZOS)
                paper.alpha_composite(texture, (round((paper.width - texture.width) / 2), round((paper.height - texture.height) / 2)))
                paper.alpha_composite(sprite)
                sprite = paper
            else:
                sprite = self._word_sprite(word[2], color, word[3])[0]
            self._paste(target, sprite, self.width / 2 + x, center_y + y, fit * max(0, state["scale"]), state["alpha"])
        if self.motion.get("emoji"):
            self._emoji(target, page, time, center_y, fit)
        return target

    def frame(self, time: float, top: int = 0, height: int | None = None) -> Image.Image:
        height = self.height if height is None else height
        canvas = Image.new("RGBA", (self.width, height))
        if not self.cfg.get("sub_enabled", True):
            return canvas
        first = bisect_right(self._max_ends, time)
        last = bisect_right(self._starts, time)
        for interval_start, interval_end, index in self._intervals[first:last]:
            page = self.pages[index]
            start, end = page[0][0], page[-1][1]
            if self.mode != "page_wipe":
                if start <= time < end:
                    canvas.alpha_composite(self._page(index, time, top, height))
                continue
            previous = self.pages[index - 1] if index else None
            following = self.pages[index + 1] if index + 1 < len(self.pages) else None
            ratio = self.motion.get("overlap", 0.12)
            enter = (previous[-1][1] - previous[0][0]) * ratio if previous and start - previous[-1][1] < 0.35 else 0
            leave = (following[-1][1] - following[0][0]) * ratio if following and following[0][0] - end < 0.35 else 0
            if not start - enter <= time < end + leave:
                continue
            layer = self._page(index, time, top, height)
            bbox = layer.getbbox()
            if bbox is None:
                continue
            upper, lower = bbox[1], bbox[3]
            if time < start + (end - start) * ratio:
                p = _clamp((time - start + enter) / max(0.001, enter + (end - start) * ratio))
                boundary = upper + (lower - upper) * p
                yy = np.arange(height)[:, None]
                mask = np.repeat(np.clip((boundary - yy) / max(1, (lower - upper) * 0.1), 0, 1), self.width, axis=1)
            elif time > end - (end - start) * ratio:
                p = _clamp((time - end + (end - start) * ratio) / max(0.001, leave + (end - start) * ratio))
                boundary = upper + (lower - upper) * p
                yy = np.arange(height)[:, None]
                mask = np.repeat(np.clip((yy - boundary) / max(1, (lower - upper) * 0.1), 0, 1), self.width, axis=1)
            else:
                mask = None
            if mask is not None:
                layer.putalpha(ImageChops.multiply(layer.getchannel("A"), Image.fromarray((mask * 255).astype(np.uint8))))
            canvas.alpha_composite(layer)
        return canvas

    def overlay_region(self) -> tuple[int, int]:
        max_lines = int(self.motion.get("max_lines", 1))
        half = self.size * (2.1 + max(0, max_lines - 1) * 0.7)
        if self.motion.get("emoji"):
            half = max(half, self.size * 3)
        if self.mode == "collage":
            half = max(half, self.size * 7)
        keyword = self.record["caption_scene"].get("keyword_style", {})
        half = max(half, self.size * float(keyword.get("size_scale", 1)) * 1.7)
        for part in self.style.get("shadows", []):
            blur = max(float(part.get("diffuse", 0)), float(part.get("feather", 0)))
            half = max(half, self.size * (1.5 + blur * 3 + float(part.get("distance", 0)) / 100))
        top = max(0, math.floor(self.center_y - half))
        bottom = min(self.height, math.ceil(self.center_y + half))
        return top, max(1, bottom - top)


class OverlayStopEvent(threading.Event):
    """Stop only the lookahead encoder, including a worker blocked writing its pipe."""

    def __init__(self):
        super().__init__()
        self.process: subprocess.Popen | None = None

    def set(self) -> None:
        super().set()
        process = self.process
        if process is not None and process.poll() is None:
            with suppress(OSError):
                process.terminate()


def render_overlay(cues: list[dict[str, Any]], cfg: dict[str, Any], output: str | Path,
                   clip_start: float, clip_end: float, speed: float = 1.0, fps: int = 30,
                   *, stop_event: threading.Event | None = None) -> tuple[str, int]:
    def check_stop() -> None:
        cancel_manager.check_cancelled()
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Đã dừng chuẩn bị phụ đề cho Part kế tiếp.")

    check_stop()
    if not math.isfinite(speed) or speed <= 0 or clip_end <= clip_start:
        raise ValueError("Thời gian hoặc tốc độ phụ đề không hợp lệ.")
    scene = CaptionScene(cfg, cues)
    logger.info("Caption %s | motion=%s | font=%s | font_file=%s | source_range=%.3f..%.3f | speed=%.3f",
                scene.record["id"], scene.mode, scene.style["font_family"], _font_path(scene.style, cfg),
                clip_start, clip_end, speed)
    top, height = scene.overlay_region()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(suffix=".mov", dir=output.parent)
    os.close(handle)
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgba", "-s", f"{scene.width}x{height}", "-r", str(fps), "-i", "pipe:0",
               "-an", "-c:v", "qtrle", "-pix_fmt", "argb", "-threads", "2", temporary]
    process = None
    try:
        with tempfile.TemporaryFile() as errors:
            check_stop()
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            cancel_manager.register_proc(process)
            if isinstance(stop_event, OverlayStopEvent):
                stop_event.process = process
            try:
                for index in range(math.ceil((clip_end - clip_start) / speed * fps)):
                    check_stop()
                    frame = scene.frame(clip_start + index / fps * speed, top, height)
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
            except InterruptedError:
                raise
            except OSError as exc:
                # Stop may close the pipe while Python is writing or flushing a frame.
                check_stop()
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(detail or str(exc)) from exc
            code = process.wait()
            check_stop()
            if code != 0:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(detail or f"FFmpeg phụ đề lỗi (code {code}).")
        check_stop()
        os.replace(temporary, output)
    finally:
        if isinstance(stop_event, OverlayStopEvent):
            stop_event.process = None
        if process is not None:
            cancel_manager.unregister_proc(process)
            if process.poll() is None:
                with suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdin and not process.stdin.closed:
                with suppress(OSError):
                    process.stdin.close()
        Path(temporary).unlink(missing_ok=True)
    return str(output), top
