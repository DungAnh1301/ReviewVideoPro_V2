"""Persist a supported downloaded caption animation as renderer-independent data."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.config_manager import DATA_DIR

LIBRARY_DIR = (Path(sys.executable).parent / "data" if getattr(sys, "frozen", False) else DATA_DIR) / "capcut_text_animations"


def _save_animation(record: dict[str, Any]) -> str:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    target = LIBRARY_DIR / f"{record['id']}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    _load_animation.cache_clear()
    return record["id"]


def import_elastic_animation(source: str | Path, label: str) -> str:
    """Import the one-word elastic scale expression in the downloaded caption."""
    source = Path(source)
    key = source.parent.parent.name
    script = re.sub(r"--[^\n]*", "", source.read_text(encoding="utf-8-sig"))
    curve = re.search(r"math.exp\(-([\d.]+) \* t\) \* ([\d.]+) \* math.sin\(\(t - ([\d.]+)\) \* \(2.0\*math.pi\) / ([\d.]+)\) \+ 1.0", script)
    signatures = ("self.c_module:splitPage().wordCountPerPageLimit(1)",
                  "self.trans.localScale = Amaz.Vector3f(scale,scale,1)",
                  "local scale = funcEaseAction3(_p,0,1)")
    if not key.isdecimal() or not curve or not all(s in script for s in signatures):
        raise ValueError("Không nhận diện được animation nảy từng từ của mẫu.")
    decay, amplitude, phase, period = map(float, curve.groups())
    if not (0 < decay <= 50 and 0 < amplitude <= 2 and 0 <= phase <= 1 and 0.05 <= period <= 2):
        raise ValueError("Thông số đường chuyển động không hợp lệ.")
    peak = max(1 + math.exp(-decay * i / 2000) * amplitude *
               math.sin((i / 2000 - phase) * 2 * math.pi / period) for i in range(1, 2000))
    return _save_animation({
        "id": key, "label": label, "source": "CapCut caption animation",
        "source_path": str(source), "profile": "word_elastic", "words_per_page": 1,
        "decay": decay, "amplitude": amplitude, "phase": phase, "period": period,
        "scale_from": 0.0, "scale_to": 1.0, "peak_scale": peak,
        "default_pop_scale_pct": round(peak * 100),
    })


def import_word_pop_animation(source: str | Path, label: str) -> str:
    """Read the supported sine-out word-pop profile without executing its Lua."""
    source = Path(source)
    key = source.parent.parent.name
    script = source.read_text(encoding="utf-8-sig")
    script = re.sub(r"--[^\n]*", "", script)
    scale = re.search(r"local scale = mix\(\s*([\d.]+),\s*1,\s*sineOut\(_p\)\)", script)
    color = re.search(r"letterColorRGBA = Amaz.Color\(([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*1\)", script)
    signatures = ("local alpha = sineOut(_p)", "local alpha = 0", "local scale = 0",
                  "math.sin(math.pi * t * .5)", "local afterReadWordFunc",
                  "letterColorRGBA = Amaz.Color(1, 1, 1, 1)")
    if not key.isdecimal() or not scale or not color or not all(s in script for s in signatures):
        raise ValueError("Animation này cần bộ dựng chuyển động khác.")
    rgb = [float(v) for v in color.groups()]
    scale_from = float(scale.group(1))
    if not 1 <= scale_from <= 1.4 or not all(0 <= v <= 1 for v in rgb):
        raise ValueError("Thông số animation nằm ngoài phạm vi hỗ trợ.")
    record = {
        "id": key, "label": label, "source": "CapCut caption animation",
        "source_path": str(source), "profile": "word_pop_sine_out",
        "scale_from": scale_from, "scale_to": 1.0, "easing": "sine_out",
        "before_opacity": 0.0, "after_opacity": 1.0,
        "active_color": "#" + "".join(f"{round(v * 255):02X}" for v in rgb),
        "after_color": "#FFFFFF",
    }
    return _save_animation(record)


@lru_cache(maxsize=16)
def _load_animation(path: str, modified: int) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_animation(key: str) -> dict[str, Any] | None:
    if not str(key).isdecimal():
        return None
    path = LIBRARY_DIR / f"{key}.json"
    try:
        data = _load_animation(str(path), path.stat().st_mtime_ns)
        return data if isinstance(data, dict) and data.get("profile") in ("word_pop_sine_out", "word_elastic") else None
    except (OSError, ValueError):
        return None


def list_animations() -> list[dict[str, Any]]:
    animations = [get_animation(path.stem) for path in sorted(LIBRARY_DIR.glob("*.json"))]
    return [animation for animation in animations if animation is not None]


def apply_animation(cfg: dict[str, Any], key: str) -> None:
    animation = get_animation(key)
    if animation is None:
        raise ValueError("Không tìm thấy animation đã nhập.")
    if animation["profile"] == "word_elastic":
        cfg.update(sub_capcut_animation=key, sub_enabled=True, sub_words_per_line=1,
                   sub_pop_scale_pct=animation["default_pop_scale_pct"],
                   sub_active_color=cfg.get("sub_text_color") or "#FFFFFF")
    else:
        cfg.update(sub_capcut_animation=key, sub_enabled=True,
                   sub_pop_scale_pct=round(animation["scale_from"] * 100),
                   sub_text_color=animation["after_color"], sub_active_color=animation["active_color"])


def word_transform(cfg: dict[str, Any], progress: float) -> tuple[float, float]:
    """Return local scale and opacity shared by the Qt preview and ASS export."""
    progress = max(0.0, min(1.0, float(progress)))
    animation = get_animation(str(cfg.get("sub_capcut_animation") or ""))
    if animation and animation["profile"] == "word_elastic":
        requested = max(100, min(140, int(cfg.get("sub_pop_scale_pct", animation["default_pop_scale_pct"]))))
        amount = (requested - 100) / max(1, animation["default_pop_scale_pct"] - 100)
        wave = 0.0
        if progress not in (0, 1):
            wave = (math.exp(-animation["decay"] * progress) * animation["amplitude"] *
                    math.sin((progress - animation["phase"]) * 2 * math.pi / animation["period"]))
        scale = 0.0 if progress == 0 else 1.0 + wave
        return max(0.0, 1.0 + (scale - 1.0) * amount), 1.0
    eased = math.sin(progress * math.pi / 2)
    start = max(100, min(140, int(cfg.get("sub_pop_scale_pct", 130)))) / 100.0
    return start + (1.0 - start) * eased, eased


def peak_scale(cfg: dict[str, Any]) -> float:
    animation = get_animation(str(cfg.get("sub_capcut_animation") or ""))
    if animation and animation["profile"] == "word_elastic":
        requested = max(100, min(140, int(cfg.get("sub_pop_scale_pct", animation["default_pop_scale_pct"]))))
        amount = (requested - 100) / max(1, animation["default_pop_scale_pct"] - 100)
        return 1.0 + (animation["peak_scale"] - 1.0) * amount
    return word_transform(cfg, 0)[0]


def word_layout(widths: list[float], space: float, safe_width: float, pop_scale: float) -> tuple[list[float], float]:
    """Keep word centers fixed while later words reveal and the current word scales."""
    total = sum(widths) + space * max(0, len(widths) - 1)
    centers = []
    cursor = -total / 2
    for width in widths:
        centers.append(cursor + width / 2)
        cursor += width + space
    extent = max((abs(x) + width * pop_scale / 2 for x, width in zip(centers, widths)), default=1.0)
    fit = min(1.0, max(1.0, safe_width) / max(1.0, 2 * extent))
    return [center * fit for center in centers], fit
