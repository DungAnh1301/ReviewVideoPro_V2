"""Import local CapCut subtitle styling, fonts and supported caption templates."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any
from PIL import ImageFont

from core.config_manager import DATA_DIR
from core.capcut_text_animations import apply_animation, get_animation, import_elastic_animation

LIBRARY_DIR = (Path(sys.executable).parent / "data" if getattr(sys, "frozen", False) else DATA_DIR) / "capcut_text_styles"


def _solid_hex(content: dict[str, Any]) -> str:
    if content.get("render_type") != "solid":
        raise ValueError("Mẫu này cần bộ dựng gradient hoặc texture.")
    rgb = content["solid"]["color"]
    return "#" + "".join(f"{round(max(0.0, min(1.0, float(v))) * 255):02X}" for v in rgb[:3])


def representative_color(content: dict[str, Any]) -> str:
    kind = content.get("render_type", "solid")
    if kind == "gradient":
        rgb = content["gradient"]["color"][0]
    else:
        rgb = content.get("solid", {}).get("color", [1, 1, 1])
    return _solid_hex({"render_type": "solid", "solid": {"color": rgb}})


def scene_style(cfg: dict[str, Any]) -> dict[str, Any] | None:
    record = get_style(str(cfg.get("sub_capcut_style") or ""))
    return record if record and record.get("caption_scene") else None


def _validate_style(style: dict[str, Any], allow_soft_shadow: bool = False) -> None:
    _solid_hex(style["fill"]["content"])
    strokes = [s for s in style.get("strokes", []) if s.get("enable", True)]
    if len(strokes) > 1 or style.get("inner_shadows"):
        raise ValueError("Mẫu này cần bộ dựng nhiều lớp viền hoặc bóng trong.")
    for part in strokes + [s for s in style.get("shadows", []) if s.get("enable", True)]:
        _solid_hex(part["content"])
        if part.get("feather", 0) or (part.get("diffuse", 0) and not allow_soft_shadow):
            raise ValueError("Mẫu này cần bộ dựng bóng mềm.")


def _save_style(record: dict[str, Any]) -> str:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    target = LIBRARY_DIR / f"{record['id']}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    _load_style.cache_clear()
    return record["id"]


def import_style(source: str | Path, label: str) -> str:
    source = Path(source)
    key = source.parent.parent.name
    if not key.isdecimal():
        raise ValueError("Thiếu ID mẫu CapCut.")
    style = json.loads(source.read_text(encoding="utf-8"))
    _validate_style(style)
    return _save_style({"id": key, "label": label, "source": "CapCut TextStyle", "style": style})


def import_caption_template(source: str | Path, text_material: dict[str, Any], label: str) -> str:
    """Import the applied template's normalized style, actual font and elastic motion."""
    source = Path(source)
    key = source.parent.parent.name
    template = json.loads(source.read_text(encoding="utf-8-sig"))
    children = template.get("children", [])
    if not key.isdecimal() or len(children) != 1 or children[0].get("type") != "text":
        raise ValueError("Mẫu này cần bộ dựng nhiều thành phần.")
    animations = children[0].get("anims", [])
    styles = json.loads(text_material["content"])["styles"]
    if len(animations) != 1 or animations[0].get("anim_type") != "caption" or len(styles) != 1:
        raise ValueError("Mẫu này cần bộ dựng nhiều chuyển động hoặc nhiều kiểu chữ.")
    style = styles[0]
    _validate_style(style, allow_soft_shadow=True)
    font_info = style["font"]
    font_key = str(font_info["id"])
    font_source = Path(font_info["path"])
    animation_key = str(animations[0]["anim_resource_id"])
    if not font_key.isdecimal() or not animation_key.isdecimal():
        raise ValueError("Thiếu ID font hoặc animation của mẫu.")
    family = ImageFont.truetype(str(font_source), 100).getname()[0]
    if any(c in family for c in (",", "\n", "\r")):
        raise ValueError("Tên font không tương thích phụ đề ASS.")
    motion_source = next((source.parent.parent.parent / animation_key).glob("*/TextAnim.lua"), None)
    if motion_source is None:
        raise ValueError("Chưa tìm thấy animation đã tải của mẫu.")
    import_elastic_animation(motion_source, "CapCut · Nảy từng từ (LA)")
    fonts_dir = LIBRARY_DIR / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    font_target = fonts_dir / f"{font_key}{font_source.suffix.lower()}"
    if not font_target.is_file() or font_target.read_bytes() != font_source.read_bytes():
        temporary = font_target.with_suffix(".tmp")
        shutil.copyfile(font_source, temporary)
        os.replace(temporary, font_target)
    font_info["path"] = font_target.relative_to(LIBRARY_DIR).as_posix()
    return _save_style({
        "id": key, "label": label, "source": "CapCut caption template",
        "style": style, "font_family": family, "font_file": font_info["path"],
        "uppercase": children[0].get("text_params", {}).get("capital") == "upper",
        "animation_id": animation_key, "shadow_includes_outline": True,
    })


def font_path(cfg: dict[str, Any]) -> Path | None:
    record = get_style(str(cfg.get("sub_capcut_style") or ""))
    if record is None or record.get("font_family") != cfg.get("sub_font") or not record.get("font_file"):
        return None
    path = (LIBRARY_DIR / record["font_file"]).resolve()
    return path if path.is_relative_to(LIBRARY_DIR.resolve()) and path.is_file() else None


@lru_cache(maxsize=16)
def _load_style(path: str, modified: int) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_style(key: str) -> dict[str, Any] | None:
    if not str(key).isdecimal():
        return None
    path = LIBRARY_DIR / f"{key}.json"
    try:
        return _load_style(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


def list_styles() -> list[dict[str, Any]]:
    styles = [get_style(path.stem) for path in sorted(LIBRARY_DIR.glob("*.json"))]
    return [style for style in styles if style is not None]


def apply_style(cfg: dict[str, Any], key: str) -> None:
    record = get_style(key)
    if record is None:
        raise ValueError("Không tìm thấy mẫu phụ đề đã nhập.")
    style = record["style"]
    color = representative_color(style["fill"]["content"])
    strokes = [s for s in style.get("strokes", []) if s.get("enable", True)]
    stroke = strokes[0] if strokes else None
    outline_width = 0
    if stroke:
        outline_width = round(float(stroke["width"]) * int(cfg.get("sub_font_size", 88)) / 1.35)
    animated = get_animation(str(cfg.get("sub_capcut_animation") or "")) is not None
    cfg.update(
        sub_capcut_style=key,
        sub_text_color=color,
        sub_active_color=cfg.get("sub_active_color", color) if animated else color,
        sub_pop_scale_pct=cfg.get("sub_pop_scale_pct", 130) if animated else 100,
        sub_enabled=True,
        sub_outline_color=representative_color(stroke["content"]) if stroke else "#000000",
        sub_outline_width=outline_width,
        sub_shadow=any(s.get("enable", True) for s in style.get("shadows", [])),
        sub_uppercase=bool(record.get("uppercase", False)),
    )
    if record.get("font_family"):
        cfg["sub_font"] = record["font_family"]
    if record.get("animation_id"):
        apply_animation(cfg, record["animation_id"])
    if record.get("caption_scene"):
        motion = record["caption_scene"]["motion"]
        params = record["caption_scene"].get("params", {})
        active = motion.get("active_color")
        rgb = style["fill"]["content"].get("solid", {}).get("color", [1, 1, 1])
        if motion.get("color_if_white") and any(float(value) <= 0.95 for value in rgb[:3]):
            active = None
        cfg.update(sub_capcut_animation="", sub_text_color=color,
                   sub_active_color=representative_color({"solid": {"color": active}}) if active else color,
                   sub_pop_scale_pct=137 if motion["mode"] == "word_elastic" else (130 if motion["mode"] == "word_pop" else 100),
                   sub_words_per_line=int(motion.get("words_per_page") or params.get("max_units_per_line") or 3))
        if motion.get("adaptive_pages"):
            cfg["sub_words_per_line"] = 0


def shadow_layers(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    record = get_style(str(cfg.get("sub_capcut_style") or ""))
    if record is None or record.get("caption_scene") or not cfg.get("sub_shadow", True):
        return []
    size = max(24, min(160, int(cfg.get("sub_font_size") or 88)))
    layers = []
    for shadow in record["style"].get("shadows", []):
        if not shadow.get("enable", True):
            continue
        angle = math.radians(float(shadow.get("angle", 0)))
        distance = float(shadow.get("distance", 0)) * size / 100.0
        layers.append({"color": _solid_hex(shadow["content"]),
                       "alpha": max(0.0, min(1.0, float(shadow.get("alpha", 1)))),
                       "dx": -math.cos(angle) * distance,
                       "dy": -math.sin(angle) * distance,
                       "blur": max(0.0, float(shadow.get("diffuse", 0))) * size,
                       "outline": float(cfg.get("sub_outline_width", 4)) * 1.35 if record.get("shadow_includes_outline") else 0.0})
    return layers
