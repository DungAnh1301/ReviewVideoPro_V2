"""Inventory downloaded caption templates and persist self-contained local presets."""

from __future__ import annotations

import configparser
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import ImageFont

from core import capcut_text_styles

IMPORTER_VERSION = 2
RESOURCE_SUFFIXES = {".json", ".lua", ".lsanim", ".ttf", ".otf", ".png", ".jpg", ".webp", ".frag"}

TEMPLATE_NAMES = {
    "7331662565052927238": "Chữ đậm nảy đàn hồi",
    "7331662882624605445": "Đổi từng từ · bóng đổ",
    "7331663008172707077": "Hiện từ · nhấn vàng",
    "7331663590962777349": "Hiện dần từng từ trắng",
    "7331663629957254406": "Nảy từng từ · viền đen",
    "7344132890856262918": "Hiện mềm từng chữ",
    "7361202598768168198": "Phóng to và hiện từng từ",
    "7363057893693836550": "Chuyển trang từ trên xuống",
    "7374933279826316550": "Từng từ gradient hồng",
    "7403878703081458950": "Cụm ba từ · viền đen",
    "7530639354805505341": "Ghép chữ đen trắng",
    "7535380131951430929": "Nhấn từng từ vàng",
    "7535384484510797073": "Khung tím theo từ",
    "7535434348087004433": "Đánh máy và con trỏ",
    "7545950676686212353": "Hiện từ · vàng tươi",
    "7547393369660460304": "Đọc đến đâu giữ màu đến đó",
    "7576446622083665153": "LA đen viền vàng",
    "7594693641612922113": "Hồng nhạt hiện mềm",
    "7611425841234464001": "Nhấn từ kèm emoji",
    "7618126478428998928": "Nảy chữ texture xám",
}


def capcut_user_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "CapCut/User Data"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _catalog_items(value: Any):
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "id" in item and "title" in item:
                yield item
            stack.extend(v for v in item.values() if isinstance(v, (dict, list)))
        elif isinstance(item, list):
            stack.extend(item)


def read_catalog(user_dir: Path, template_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Read caption metadata only, using the latest cached response for each ID."""
    catalog: dict[str, dict[str, Any]] = {}
    for database in (user_dir / "Cache/ressdk_db").glob("*/rp.db"):
        try:
            with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5) as connection:
                rows = connection.execute(
                    "SELECT response_body, timestamp FROM http_cache WHERE url LIKE ? OR url LIKE ?",
                    ("%text-template%", "%subtitle-template%"),
                )
                for body, timestamp in rows:
                    if not any(key in body for key in template_ids):
                        continue
                    data = json.loads(body)
                    epoch = int(data.get("systime") or 0)
                    for item in _catalog_items(data):
                        key = str(item["id"])
                        if key not in template_ids:
                            continue
                        previous = catalog.get(key, {})
                        if (epoch, str(timestamp)) < (previous.get("epoch", 0), previous.get("timestamp", "")):
                            continue
                        catalog[key] = {
                            "title": item["title"], "favorite": item.get("has_favorited"),
                            "epoch": epoch, "timestamp": str(timestamp),
                        }
        except (sqlite3.Error, ValueError, OSError, TypeError):
            continue
    return catalog


def resolve_dependencies(source: Path) -> dict[str, Path]:
    """Resolve public resource IDs through CapCut's local dependency aliases."""
    resources: dict[str, Path] = {}
    dependency_file = source.parent / "depends"
    if dependency_file.is_file():
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(dependency_file, encoding="utf-8-sig")
        if parser.has_section("dependency"):
            section = parser["dependency"]
            for index in range(1, int(section.get("size", 0)) + 1):
                key = section.get(f"{index}\\id", "")
                path = section.get(f"{index}\\path", "")
                if key and path:
                    resources[key] = Path(path)
    extra_file = source.parent / "extra.json"
    extra = _read_json(extra_file) if extra_file.is_file() else {}
    for dependency in extra.get("depend_resource_list", []):
        key = str(dependency["resource_id"])
        if key not in resources:
            candidates = list((source.parent.parent.parent / key).glob("*/config.json"))
            if candidates:
                resources[key] = max(candidates, key=lambda p: p.stat().st_mtime_ns).parent
    for dependency in extra.get("local_resource_list", []):
        resources[str(dependency["resource_id"])] = source.parent / dependency["resource_path"]
    return resources


def _fingerprint(source: Path, dependencies: dict[str, Path]) -> str:
    digest = hashlib.sha256()
    digest.update(str(IMPORTER_VERSION).encode())
    digest.update(source.read_bytes())
    for key, root in sorted(dependencies.items()):
        digest.update(key.encode())
        for path in sorted(root.rglob("*")) if root.is_dir() else []:
            if path.is_file() and path.suffix.lower() in RESOURCE_SUFFIXES and "test" not in path.relative_to(root).parts:
                digest.update(path.relative_to(root).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def scan_templates(user_dir: str | Path | None = None) -> list[dict[str, Any]]:
    user_dir = Path(user_dir) if user_dir else capcut_user_dir()
    sources: dict[str, Path] = {}
    for source in (user_dir / "Cache/effect").glob("*/*/content.json"):
        try:
            if _read_json(source).get("type") == "ScriptTemplate":
                key = source.parent.parent.name
                if key not in sources or source.stat().st_mtime_ns > sources[key].stat().st_mtime_ns:
                    sources[key] = source
        except (ValueError, OSError):
            continue
    catalog = read_catalog(user_dir, set(sources))
    result = []
    for key, source in sorted(sources.items()):
        dependencies = resolve_dependencies(source)
        result.append({
            "id": key, "source": str(source), "metadata": catalog.get(key, {}),
            "dependencies": {key: str(path) for key, path in dependencies.items()},
            "missing": [key for key, path in dependencies.items() if not path.is_dir()],
            "fingerprint": _fingerprint(source, dependencies),
        })
    return result


def _tuple(text: str, name: str, default: tuple) -> tuple:
    match = re.search(rf"(?:^|\s){re.escape(name)}=\(([^)]+)\)", text)
    return tuple(float(v) for v in match[1].split(",")) if match else default


def _number(text: str, name: str, default: float) -> float:
    match = re.search(rf"(?:^|\s){re.escape(name)}=([-+\d.eE]+)", text)
    return float(match[1]) if match else default


def _solid(rgb: tuple | list) -> dict[str, Any]:
    return {"render_type": "solid", "solid": {"color": list(rgb[:3]), "alpha": rgb[3] if len(rgb) > 3 else 1}}


def _copy_asset(path: Path, key: str, category: str) -> str:
    if not path.is_file():
        raise ValueError(f"Thiếu tài nguyên {key} ({path.name}).")
    relative = Path(category) / f"{key}{path.suffix.lower()}"
    target = capcut_text_styles.LIBRARY_DIR / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.read_bytes() != path.read_bytes():
        # Keep assets referenced by an in-flight renderer immutable during an update.
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        relative = Path(category) / f"{key}_{digest}{path.suffix.lower()}"
        target = capcut_text_styles.LIBRARY_DIR / relative
    if not target.is_file() or target.read_bytes() != path.read_bytes():
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(path, temporary)
        os.replace(temporary, target)
    return relative.as_posix()


def _copy_textures(style: dict[str, Any], resource_dir: Path, template_id: str) -> None:
    for part in [style.get("fill", {})] + style.get("strokes", []) + style.get("shadows", []) + style.get("inner_shadows", []):
        content = part.get("content", {})
        texture = content.get("texture", {})
        if texture.get("path") and content.get("render_type") == "texture":
            source = resource_dir / Path(texture["path"]).name
            texture["path"] = _copy_asset(source, f"{template_id}_{source.stem}", "caption_assets")


def parse_text_style(child: dict[str, Any], dependencies: dict[str, Path], template_id: str) -> dict[str, Any]:
    params = child.get("text_params", {})
    rich = params.get("richText", "")
    style: dict[str, Any] = {"fill": {"content": _solid((1, 1, 1, 1))}, "strokes": [], "shadows": []}
    explicit_color = None
    effect_style = None
    inline_strokes, inline_shadows = [], []
    for match in re.finditer(r"<([^/][^>]*)>", rich):
        tag = match[1]
        name = re.split(r"[\s=]", tag, maxsplit=1)[0]
        if name == "effectStyle":
            identity = re.search(r'id="([^"]+)"', tag)
            key = identity[1] if identity else ""
            resource = dependencies.get(key)
            if resource is None or not (resource / "effectStyle.json").is_file():
                raise ValueError(f"Thiếu kiểu chữ {key}.")
            effect_style = _read_json(resource / "effectStyle.json")
            _copy_textures(effect_style, resource, template_id)
        elif name == "font":
            identity = re.search(r'id="([^"]+)"', tag)
            key = identity[1] if identity else ""
            resource = dependencies.get(key)
            fonts = sorted(resource.glob("*.ttf")) + sorted(resource.glob("*.otf")) if resource else []
            if not fonts:
                raise ValueError(f"Thiếu font {key}.")
            style["font_file"] = _copy_asset(fonts[0], key, "fonts")
            style["font_family"] = ImageFont.truetype(str(fonts[0]), 100).getname()[0]
            style["font_id"] = key
        elif name == "color":
            explicit_color = _tuple("color" + tag[len(name):], "color", (1, 1, 1, 1))
        elif name == "outline":
            color = _tuple(tag, "color", (0, 0, 0, 1))
            inline_strokes.append({"content": _solid(color), "alpha": 1, "width": _number(tag, "width", 0.04)})
        elif name == "shadow":
            color = _tuple(tag, "color", (0, 0, 0, 1))
            x, y = _tuple(tag, "offset", (0, 0))
            inline_shadows.append({"content": _solid(color), "alpha": 1,
                                      "offset": [x, -y], "diffuse": _number(tag, "diffuse", _number(tag, "smooth", 0))})
    if effect_style is not None:
        for key in ("fill", "strokes", "shadows", "inner_shadows"):
            if key in effect_style:
                style[key] = copy.deepcopy(effect_style[key])
    if explicit_color is not None and (effect_style is None or "<useLetterColor>" in rich or
                                       effect_style.get("fill", {}).get("content", {}).get("render_type") == "solid"):
        style["fill"] = {"content": _solid(explicit_color)}
    if inline_strokes:
        style["strokes"] = inline_strokes
    if inline_shadows:
        style["shadows"] = inline_shadows
    style.update(uppercase=params.get("capital") == "upper", bold="<b>" in rich, italic="<i>" in rich,
                 letter_spacing=float(params.get("letterSpacing") or 0), line_spacing=float(params.get("lineSpacing") or 0),
                 global_alpha=float(params.get("globalAlpha", 1)),
                 glow={"enabled": bool(params.get("bloomId")), "color": params.get("bloomColor", [1, 1, 1, 1]),
                       "strength": float(params.get("bloomStrength", 0)), "range": float(params.get("bloomRange", 0))})
    if "font_file" not in style:
        raise ValueError("Mẫu chưa có tham chiếu font dùng để dựng chữ.")
    return style


def _motion(child: dict[str, Any], dependencies: dict[str, Path]) -> dict[str, Any]:
    animations = child.get("anims") or []
    params = child.get("caption_params", {})
    if not animations:
        return {"mode": "page_static", "words_per_page": int(params.get("max_units_per_line") or 3)}
    if len(animations) != 1:
        raise ValueError("Mẫu cần phối hợp nhiều animation, còn cần bổ sung bộ dựng.")
    key = str(animations[0]["anim_resource_id"])
    root = dependencies.get(key)
    if root is None or not root.is_dir():
        raise ValueError(f"Thiếu animation {key}.")
    source = root / "TextAnim.lua"
    script = source.read_text(encoding="utf-8-sig") if source.is_file() else ""
    script = re.sub(r"--\[\[.*?\]\]", "", script, flags=re.S)
    script = re.sub(r"--[^\n]*", "", script)
    count = re.search(r"wordCountPerPageLimit\((\d+)\)", script)
    result: dict[str, Any] = {"resource_id": key, "words_per_page": int(count[1]) if count else 0}
    line_count = re.search(r"LineCountLimit\((\d+),\s*(\d+)\)", script)
    if line_count:
        result.update(words_per_line=int(line_count[1]), max_lines=int(line_count[2]),
                      words_per_page=int(line_count[1]) * int(line_count[2]))
    if "math.exp(-7.0 * t)" in script and "funcEaseAction3" in script:
        result.update(mode="word_elastic", words_per_page=1, decay=7.0, phase=0.075, period=0.3)
    elif "local scale = mix(1.30, 1, sineOut(_p))" in script:
        result.update(mode="word_pop", active_color=[0.12, 1, 0.86], scale_from=1.3, color_if_white=True, after_color=[1, 1, 1])
    elif "local duration = 0.15" in script and "letter.instanceColor" in script:
        result.update(mode="character_reveal", reveal_span=0.15)
    elif "fadeMask" in script and "self.timeRange" in script:
        result.update(mode="page_wipe", words_per_page=3, overlap=0.12)
    elif "boxAlpha" in script and "boxScale" in script:
        result.update(mode="word_box", words_per_page=4, box_color=[121 / 255, 14 / 255, 231 / 255],
                      box_bezier=[0.2, 0.68, 0.76, 1.2], box_scale=[0.95, 1.01])
    elif "text2Emoji" in script:
        result.update(mode="word_highlight", words_per_page=3, active_color=[1, 1, 0], emoji=True,
                      color_if_white=True, before_color=[1, 1, 1], after_color=[1, 1, 1])
    elif "caseArray" in script and "customWordLineCountLimit" in script:
        result.update(mode="collage", words_per_page=0, adaptive_pages=True,
                      page_patterns=[[1], [10, 10], [8], [10, 10]], page_cases=[0, 2, 1, 2])
        result["paper_files"] = [_copy_asset(root / "image" / name, key + "_" + Path(name).stem, "caption_assets")
                                 for name in ["aa_01.png", "aa_02.png", "aa_03.png", "aa_04.png",
                                              "aa_05.png", "aa_06.png", "aa_07.png", "aa_8.png"]]
        ae = (root / "modules/AEData.lua").read_text(encoding="utf-8-sig")
        points = {}
        for match in re.finditer(r'\["ADBE_Position_(\d+)_0"\]\s*=\s*\{', ae):
            depth, end = 1, match.end()
            while depth and end < len(ae):
                depth += (ae[end] == "{") - (ae[end] == "}")
                end += 1
            literal = ae[match.end() - 1:end].replace("{", "[").replace("}", "]")
            rows = ast.literal_eval(literal)
            points[match[1]] = [row[2][0][:2] for row in rows] + [rows[-1][2][1][:2]]
        result["jitter_points"] = points
    elif "Amaz.Color(1,1,0" in script:
        before = script.split("local readingWordFunc")[0]
        after = script.split("local afterReadWordFunc")[-1].split("local pages")[0]
        result.update(mode="word_highlight", active_color=[1, 1, 0], color_if_white="isWhite" in script,
                      reveal="instanceColor" in before and re.search(r"Color\([^)]*,\s*0\)", before) is not None,
                      fade="curInsColor.b, _p" in script, keep_color="Amaz.Color(1,1,0" in after)
        if "Amaz.Color(1, 1, 1" in before:
            result["before_color"] = [1, 1, 1]
        if "Amaz.Color(1, 1, 1" in after:
            result["after_color"] = [1, 1, 1]
    elif "curInsColor.b, _p" in script:
        result.update(mode="word_fade")
    elif "i <= index + length" in script:
        result.update(mode="word_reveal")
    elif result["words_per_page"] == 1 and "local readingPageFunc" in script:
        result.update(mode="word_swap")
    elif "random_tween_time" in script and "getCharPt" in script:
        weights = re.search(r"self.random_tween_time = \{([^}]+)\}", script)
        slow_weights = re.search(r"self.random_tween_time1 = \{([^}]+)\}", script)
        result.update(mode="typewriter_cursor", weights=[float(v) for v in weights[1].split(",")],
                      slow_weights=[float(v) for v in slow_weights[1].split(",")])
        result["cursor_file"] = _copy_asset(root / "kiss.png", key + "_cursor", "caption_assets")
    elif (root / "studioAnim.lsanim").is_file():
        config = _read_json(root / "studioAnim.lsanim")
        entries = config.get("caption_anim_config", {}).get("text_anims", [])
        if any(entry.get("encrypt") for entry in entries):
            raise ValueError("Tài nguyên animation chưa có dữ liệu đọc trực tiếp được.")
        animation = _read_json(root / entries[0]["studio_animation_path"])
        selectors = animation["studio_anim_params"]["selectors"]
        result.update(mode="word_soft_fade", words_per_page=5, keyframes=selectors[0]["base_attrs"],
                      duration_padding=config.get("caption_params", {}).get("duration_padding", [0, 0]))
    else:
        raise ValueError(f"Animation {key} cần bổ sung quy luật dựng chuyển động.")
    if result.get("emoji"):
        mapping = _read_json(root / "emojiMaps/emoji_en_v6.json")
        paths = _read_json(root / "emojiMaps/emoji_pwd.json")
        assets = {}
        for emoji, relative in paths.items():
            asset = root / relative
            if asset.is_file():
                assets[emoji] = _copy_asset(asset, "emoji_" + asset.stem, "caption_assets/emoji")
        emoji_data = {"words": mapping, "assets": assets}
        digest = hashlib.sha256(json.dumps(emoji_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        relative = Path("caption_assets") / (key + "_emoji_" + digest + ".json")
        if not (capcut_text_styles.LIBRARY_DIR / relative).is_file():
            _atomic_json(capcut_text_styles.LIBRARY_DIR / relative, emoji_data)
        result["emoji_map"] = relative.as_posix()
    return result


def _keyword_style(params: dict[str, Any], dependencies: dict[str, Path], template_id: str, base: dict[str, Any]) -> dict[str, Any] | None:
    raw = params.get("keyword_rich_text")
    if not raw:
        return None
    entry = copy.deepcopy(json.loads(raw)["styles"][0])
    result = copy.deepcopy(base)
    effect_id = str(entry.get("effectStyle", {}).get("id") or "")
    if effect_id:
        resource = dependencies.get(effect_id)
        if resource is None or not (resource / "effectStyle.json").is_file():
            raise ValueError(f"Thiếu kiểu chữ từ khóa {effect_id}.")
        effect = _read_json(resource / "effectStyle.json")
        _copy_textures(effect, resource, template_id + "_keyword")
        result.update({k: effect[k] for k in ("fill", "strokes", "shadows", "inner_shadows") if k in effect})
    for key in ("fill", "strokes", "shadows", "bold", "italic"):
        if key in entry:
            result[key] = entry[key]
    font_id = str(entry.get("font", {}).get("id") or "")
    if font_id and font_id != base.get("font_id"):
        resource = dependencies.get(font_id)
        fonts = list(resource.glob("*.ttf")) + list(resource.glob("*.otf")) if resource else []
        if not fonts:
            raise ValueError(f"Thiếu font từ khóa {font_id}.")
        result.update(font_file=_copy_asset(fonts[0], font_id, "fonts"), font_id=font_id,
                      font_family=ImageFont.truetype(str(fonts[0]), 100).getname()[0])
    result["uppercase"] = params.get("keyword_capital") == "upper"
    result["size_scale"] = float(params.get("keyword_supersize") or 1)
    return result


def _asset_hashes(record: dict[str, Any]) -> dict[str, str]:
    assets = {}
    def visit(value):
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and value.startswith(("fonts/", "caption_assets/")):
            path = capcut_text_styles.LIBRARY_DIR / value
            if not path.is_file():
                raise ValueError(f"Thiếu tài nguyên thư viện {value}.")
            assets[value] = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.suffix == ".json":
                visit(_read_json(path))
    visit(record)
    return assets


def _assets_intact(record: dict[str, Any]) -> bool:
    expected = record.get("asset_hashes")
    if not expected:
        return False
    try:
        return all((capcut_text_styles.LIBRARY_DIR / path).is_file() and
                   hashlib.sha256((capcut_text_styles.LIBRARY_DIR / path).read_bytes()).hexdigest() == digest
                   for path, digest in expected.items())
    except OSError:
        return False


def import_template(item: dict[str, Any]) -> dict[str, Any]:
    source = Path(item["source"])
    template = _read_json(source)
    dependencies = {key: Path(path) for key, path in item["dependencies"].items()}
    elements = template.get("sub_template_info", {}).get("elements") or [template]
    if len(elements) != 1 or len(elements[0].get("children", [])) != 1:
        raise ValueError("Template nhiều biến thể cần bổ sung cách áp dụng theo thứ tự.")
    child = elements[0]["children"][0]
    style = parse_text_style(child, dependencies, item["id"])
    motion = _motion(child, dependencies)
    title = TEMPLATE_NAMES.get(item["id"]) or item.get("metadata", {}).get("title") or item["id"]
    record = {
        "id": item["id"], "label": f"CapCut · {title} · {item['id']}",
        "original_title": item.get("metadata", {}).get("title"),
        "source": "CapCut caption template", "style": style,
        "font_family": style["font_family"], "font_file": style["font_file"],
        "uppercase": style["uppercase"],
        "caption_scene": {"version": 1, "motion": motion, "params": child.get("caption_params", {})},
        "dependency_ids": sorted(dependencies),
        "source_fingerprint": item["fingerprint"], "importer_version": IMPORTER_VERSION,
    }
    caption = record["caption_scene"]["params"]
    keyword = _keyword_style(caption, dependencies, item["id"], style)
    if keyword:
        record["caption_scene"]["keyword_style"] = keyword
    caption.pop("keyword_rich_text", None)
    # These shader effects have documented raster approximations in this renderer.
    limitations = []
    if motion["mode"] == "collage":
        limitations.append("Dùng ảnh giấy và dữ liệu vị trí AE nguồn. Thứ tự chọn trang, seed ngẫu nhiên và phép ghép shader còn gần đúng.")
    if motion["mode"] == "page_wipe":
        limitations.append("Mặt nạ chuyển trang theo chiều dọc và overlap 12%. Biến dạng mép shader còn gần đúng.")
    if motion.get("emoji"):
        limitations.append("Dùng từ điển và ảnh emoji đã tải. Cách chọn emoji và chuyển động sticker được dựng lại.")
    if motion["mode"] == "typewriter_cursor":
        limitations.append("Dùng nhịp gõ và sprite con trỏ nguồn. Tỷ lệ con trỏ được căn theo font của bộ dựng mới.")
    if motion["mode"] == "word_soft_fade":
        limitations.append("Dùng keyframe và cubic LSAnim nguồn, chuẩn hóa theo thời lượng từng từ. Cách phân bố padding còn cần đối chiếu bản xuất CapCut.")
    if style.get("glow", {}).get("enabled"):
        limitations.append("Bloom dựng bằng lớp Gaussian theo thông số nguồn.")
    if keyword:
        limitations.append("Kiểu từ khóa dùng nhãn is_keyword/keyword trong word timing. Dữ liệu demo hiện có chưa có nhãn từ khóa tự động của CapCut.")
        if caption.get("keyword_isolation") not in (None, "none"):
            limitations.append("Kiểu và cỡ chữ từ khóa đã nhập. Cách tự tách dòng từ khóa của CapCut còn cần bổ sung.")
    if not motion.get("words_per_page") and not motion.get("adaptive_pages"):
        limitations.append("Phân trang mặc định của CaptionModule được ánh xạ sang ô Từ / nhịp trong Studio.")
    record["limitations"] = limitations
    record["asset_hashes"] = _asset_hashes(record)
    capcut_text_styles._save_style(record)
    return record


@contextmanager
def _import_lock():
    capcut_text_styles.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    with (capcut_text_styles.LIBRARY_DIR / "import.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Một lượt nhập mẫu phụ đề khác đang chạy. Vui lòng đợi lượt đó hoàn thành.") from None
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def import_selected(items: list[dict[str, Any]], template_ids: set[str], *, refresh: bool = False) -> dict[str, Any]:
    with _import_lock():
        return _import_selected(items, template_ids, refresh=refresh)


def _import_selected(items: list[dict[str, Any]], template_ids: set[str], *, refresh: bool = False) -> dict[str, Any]:
    path = capcut_text_styles.LIBRARY_DIR / "import_manifest.json"
    manifest = _read_json(path) if path.is_file() else {"version": 1, "templates": {}}
    results = []
    for item in items:
        if item["id"] not in template_ids:
            continue
        previous = manifest["templates"].get(item["id"], {})
        existing = capcut_text_styles.get_style(item["id"])
        if existing and existing.get("animation_id") and not previous and not existing.get("caption_scene"):
            # Adopt the already working normalized template without changing its renderer.
            existing = copy.deepcopy(existing)
            existing.update(source_fingerprint=item["fingerprint"], dependency_ids=sorted(item["dependencies"]),
                            importer_version=IMPORTER_VERSION, limitations=[])
            existing["asset_hashes"] = _asset_hashes(existing)
            capcut_text_styles._save_style(existing)
            previous = {"fingerprint": item["fingerprint"], "status": "existing"}
            manifest["templates"][item["id"]] = {"id": item["id"], "status": "existing",
                "fingerprint": item["fingerprint"], "source": item["source"], "dependencies": item["dependencies"],
                "label": existing["label"], "limitations": []}
            _atomic_json(path, manifest)
        if existing and previous.get("fingerprint") == item["fingerprint"] and _assets_intact(existing) and (not refresh or existing.get("animation_id")):
            completed = previous.get("status") in ("validated", "existing")
            results.append({"id": item["id"], "status": "skipped" if completed else "pending_validation",
                            "label": existing["label"]})
            continue
        try:
            record = import_template(item)
            status = "updated" if existing else "imported"
            result = {"id": item["id"], "status": status, "label": record["label"], "limitations": record["limitations"]}
        except (ValueError, OSError, KeyError, IndexError, TypeError, SyntaxError) as error:
            result = {"id": item["id"], "status": "needs_attention", "reason": str(error)}
        manifest["templates"][item["id"]] = {**result, "fingerprint": item["fingerprint"],
                                                   "source": item["source"], "dependencies": item["dependencies"]}
        results.append(result)
        _atomic_json(path, manifest)
    return {"results": results, "manifest": str(path)}


def mark_validated(key: str, demo: str | Path, checks: dict[str, Any]) -> None:
    with _import_lock():
        _mark_validated(key, demo, checks)


def _mark_validated(key: str, demo: str | Path, checks: dict[str, Any]) -> None:
    path = capcut_text_styles.LIBRARY_DIR / "import_manifest.json"
    manifest = _read_json(path)
    record = manifest["templates"][key]
    record.update(status="validated", demo=str(Path(demo).resolve()), checks=checks)
    _atomic_json(path, manifest)
