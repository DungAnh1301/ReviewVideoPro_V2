"""Original, deterministic artwork for the Studio's pattern gallery."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw


PATTERN_GROUPS = {
    "Minh họa": [
        ("daisies", "Cúc trắng"), ("clouds", "Mây và trăng"), ("cherries", "Anh đào"),
        ("lemons", "Vườn chanh"), ("stardust", "Sao nhỏ"), ("sprinkles", "Kẹo sắc màu"),
        ("hearts", "Trái tim"), ("tulips", "Tulip hồng"), ("oranges", "Cam mùa hè"),
        ("leaves", "Lá nhiệt đới"), ("strawberries", "Dâu tây"), ("balloons", "Bóng bay"),
    ],
    "Hình học": [
        ("sunburst", "Tia nắng"), ("seigaiha", "Sóng Nhật"), ("art_deco", "Quạt ánh kim"),
        ("emerald_tile", "Gạch ngọc"), ("terrazzo", "Đá mài"), ("retro_check", "Ô lượn sóng"),
        ("polka", "Chấm bi"), ("checkerboard", "Bàn cờ"), ("chevron", "Zigzag"),
        ("honeycomb", "Tổ ong"), ("arches", "Vòm cầu vồng"), ("pinstripe", "Sọc thanh lịch"),
    ],
    "Vải và giấy": [
        ("tartan", "Caro be"), ("gingham", "Caro xanh"), ("argyle", "Len quả trám"),
        ("linen", "Vải lanh"), ("notebook", "Giấy ô ly"), ("carbon", "Sợi carbon"),
        ("kraft", "Giấy kraft"), ("denim", "Vải denim"), ("tweed", "Vải dệt"),
        ("concrete", "Bê tông"), ("brushed_metal", "Kim loại xước"), ("newsprint", "Giấy báo"),
    ],
    "Ánh sáng": [
        ("festoon", "Dây đèn"), ("ruby_lights", "Đốm đỏ"), ("constellations", "Chòm sao"),
        ("aurora", "Cực quang"), ("neon_ribbons", "Dải neon"), ("pearl", "Ngọc trai"),
        ("velvet_red", "Nhung đỏ"), ("blue_mist", "Sương xanh"), ("rose_gold", "Vàng hồng"),
        ("silver_silk", "Lụa bạc"), ("hologram", "Ánh đa sắc"), ("gold_sparks", "Bụi vàng"),
    ],
}
PATTERN_CATEGORY = {key: group for group, patterns in PATTERN_GROUPS.items() for key, _ in patterns}


def _star(draw, x, y, radius, color, points=4):
    angles = [i * math.pi / points for i in range(points * 2)]
    outer = [(radius if i % 2 == 0 else radius * 0.35) for i in range(points * 2)]
    draw.polygon([(x + r * math.sin(a), y - r * math.cos(a)) for a, r in zip(angles, outer)], color)


def _illustration(key: str) -> Image.Image:
    palette = {
        "daisies": "#88A895", "clouds": "#7685D8", "cherries": "#FDE1D9",
        "lemons": "#1F6766", "stardust": "#B8A4E2", "sprinkles": "#FF7869",
        "hearts": "#F9D6DD", "tulips": "#F8EAD7", "oranges": "#F7C67D",
        "leaves": "#D8E6CD", "strawberries": "#FFF0DE", "balloons": "#B5D9ED",
    }
    tile = Image.new("RGB", (768, 768), palette[key])
    draw = ImageDraw.Draw(tile)
    rng = np.random.default_rng(917)
    # The staggered motifs cross an edge on alternate rows, so paint the wrap as well.
    for row in range(4):
        for col in range(4):
            cx = col * 192 + (96 if row % 2 else 0)
            cy = row * 192 + 96
            angle = rng.random() * math.pi
            for x in (cx, cx + 768) if cx == 0 else (cx,):
                y = cy
                if key == "daisies":
                    for i in range(8):
                        a = i * math.pi / 4 + angle
                        px, py = x + math.cos(a) * 35, y + math.sin(a) * 35
                        draw.ellipse((px - 19, py - 19, px + 19, py + 19), "#FFFAE9")
                    draw.ellipse((x - 20, y - 20, x + 20, y + 20), "#F6BB46")
                elif key == "clouds":
                    if (row + col) % 3 == 0:
                        draw.ellipse((x - 53, y - 53, x + 53, y + 53), "#FFE8A5")
                        draw.ellipse((x - 18, y - 72, x + 70, y + 16), palette[key])
                        _star(draw, x + 39, y - 30, 24, "#FFF0B8")
                    else:
                        for dx, dy, r in ((-43, 13, 25), (36, 6, 32), (-7, -5, 43)):
                            draw.ellipse((x + dx - r, y + dy - r, x + dx + r, y + dy + r), "#FFF4F2")
                        draw.rounded_rectangle((x - 59, y + 7, x + 60, y + 38), 15, "#FFF4F2")
                elif key == "cherries":
                    draw.line([(x - 37, y + 22), (x + 5, y - 53), (x + 36, y + 12)], "#42674C", width=7)
                    draw.polygon([(x, y - 49), (x + 24, y - 70), (x + 67, y - 64), (x + 40, y - 44)], "#448764")
                    for dx, dy in ((-34, 32), (35, 23)):
                        draw.ellipse((x + dx - 31, y + dy - 31, x + dx + 31, y + dy + 31), "#D23849")
                        draw.arc((x + dx - 20, y + dy - 20, x + dx + 20, y + dy + 20), 194, 258, "#FFA7A2", 7)
                elif key in ("lemons", "oranges"):
                    peel, flesh = ("#FFF5A5", "#FFBE31") if key == "lemons" else ("#FFE5A6", "#EE791E")
                    draw.ellipse((x - 57, y - 39, x + 57, y + 53), peel)
                    for a in range(0, 360, 45):
                        draw.pieslice((x - 49, y - 32, x + 49, y + 46), a + 3, a + 40, flesh)
                    draw.polygon([(x + 12, y - 27), (x + 29, y - 58), (x + 72, y - 61), (x + 52, y - 35)], "#91C66D")
                elif key == "hearts":
                    color = "#CF485F" if (row + col) % 2 else "#E88094"
                    draw.ellipse((x - 51, y - 43, x + 7, y + 15), color)
                    draw.ellipse((x - 7, y - 43, x + 51, y + 15), color)
                    draw.polygon([(x - 50, y - 5), (x, y + 57), (x + 50, y - 5)], color)
                elif key == "tulips":
                    draw.line((x, y - 8, x, y + 69), "#538358", width=7)
                    draw.ellipse((x - 40, y + 16, x, y + 40), "#80A96D")
                    draw.ellipse((x, y + 35, x + 40, y + 59), "#538358")
                    draw.pieslice((x - 41, y - 77, x + 41, y + 8), 0, 180, "#DA6381")
                    draw.polygon([(x - 41, y - 34), (x - 31, y - 66), (x - 13, y - 37),
                                  (x, y - 70), (x + 16, y - 37), (x + 35, y - 65), (x + 41, y - 34)], "#DA6381")
                elif key == "leaves":
                    draw.ellipse((x - 39, y - 64, x + 39, y + 40), "#32745C")
                    draw.line((x, y - 43, x, y + 68), "#D8E6CD", width=4)
                    for offset in (-28, -5, 18):
                        draw.line((x - 38, y + offset - 15, x - 9, y + offset), palette[key], width=7)
                        draw.line((x + 38, y + offset - 15, x + 9, y + offset), palette[key], width=7)
                elif key == "strawberries":
                    draw.ellipse((x - 44, y - 36, x + 44, y + 42), "#D84D55")
                    draw.polygon([(x - 39, y + 15), (x, y + 65), (x + 39, y + 15)], "#D84D55")
                    _star(draw, x, y - 30, 42, "#5F8958", 5)
                    for dx, dy in ((-21, -3), (13, 5), (-8, 25), (9, 43)):
                        draw.ellipse((x + dx, y + dy, x + dx + 5, y + dy + 8), "#FFDC88")
                elif key == "balloons":
                    color = ("#ED8E86", "#F6CD78", "#8B9BD3")[(row + col) % 3]
                    draw.arc((x - 10, y + 18, x + 18, y + 79), 90, 265, "#6F8197", 3)
                    draw.ellipse((x - 35, y - 58, x + 35, y + 30), color)
                    draw.polygon([(x, y + 26), (x - 8, y + 38), (x + 8, y + 38)], color)
                    draw.arc((x - 25, y - 46, x + 16, y + 11), 190, 248, "#FFF8E7", 5)
                elif key == "stardust":
                    _star(draw, x, y, 57, ("#FFE29A", "#FFE8EE", "#FDF9FF")[(row + col) % 3], 5)
                    _star(draw, x + 56, y - 54, 16, "#FFFEF3")
                else:
                    if (col + row) % 2:
                        draw.arc((x - 53, y - 42, x + 46, y + 46), 10, 172, "#FFE08A", 19)
                    else:
                        draw.line([(x - 49, y + 21), (x - 15, y - 18), (x + 16, y + 16), (x + 52, y - 20)],
                                  "#FFF3C4", width=16, joint="curve")
                    draw.ellipse((x + 43, y - 64, x + 71, y - 36), "#AB315D")
            _star(draw, cx + 78, cy + 70, 12, "#FFFAE8")
    return tile


def _geometry(key: str) -> Image.Image:
    tile = Image.new("RGB", (768, 768), "#B62026" if key == "seigaiha" else "#152537")
    draw = ImageDraw.Draw(tile)
    if key in ("polka", "checkerboard", "chevron", "honeycomb", "arches", "pinstripe"):
        tile.paste("#F5E8CE", (0, 0, 768, 768))
        for row in range(-1, 9):
            for col in range(-1, 9):
                x, y = col * 96, row * 96
                if key == "polka":
                    x += 48 if row % 2 else 0
                    draw.ellipse((x - 17, y - 17, x + 17, y + 17), "#223D50")
                elif key == "checkerboard":
                    if (row + col) % 2:
                        draw.rectangle((x, y, x + 95, y + 95), "#48796A")
                elif key == "chevron":
                    draw.line([(x, y + 36), (x + 48, y), (x + 96, y + 36)], "#B86B56", width=22, joint="curve")
                elif key == "honeycomb":
                    cx = x + (48 if row % 2 else 0)
                    points = [(cx + 54 * math.sin(a * math.pi / 3), y + 54 * math.cos(a * math.pi / 3)) for a in range(6)]
                    draw.polygon(points, fill="#172C39", outline="#BD9D63", width=3)
                elif key == "arches":
                    for radius, color in ((45, "#BA6953"), (32, "#DCAB77"), (19, "#718C70")):
                        draw.arc((x + 48 - radius, y + 48 - radius, x + 48 + radius, y + 48 + radius), 180, 360, color, 9)
                else:
                    draw.line((x, y, x, y + 96), "#436355", 5)
                    draw.line((x + 12, y, x + 12, y + 96), "#99AB8A", 2)
        return tile
    if key in ("seigaiha", "art_deco"):
        waves = key == "seigaiha"
        spacing = 128 if waves else 192
        for row in range(-2, 768 // (spacing // 2) + 2):
            y = row * spacing // 2
            for x in range(-spacing + (row % 2) * spacing // 2, 768 + spacing, spacing):
                r = int(spacing / math.sqrt(2))
                fill, line = ("#BF282B", "#ED5941") if waves else ("#122435", "#C6A373")
                draw.ellipse((x - r, y - r, x + r, y + r), fill, line, 5 if waves else 3)
                if waves:
                    for radius in (70, 50, 30, 10):
                        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=line, width=6)
                else:
                    for a in range(-45, 46, 9):
                        angle = math.radians(a)
                        draw.line((x, y, x + r * math.sin(angle), y - r * math.cos(angle)), line, 2)
        return tile
    if key == "terrazzo":
        tile.paste("#F0E7D6", (0, 0, 768, 768))
        rng = np.random.default_rng(218)
        colors = ["#D5785D", "#265752", "#DEA848", "#E3B4A6", "#90A194", "#EDD2AD"]
        for y in range(32, 768, 64):
            for x in range(32, 768, 64):
                radius = rng.uniform(6, 27)
                a = rng.uniform(0, math.pi)
                vertices = [(x + math.sin(a + t) * radius, y + math.cos(a + t) * radius)
                            for t in (0, 1.1, 2.7, 4.2)]
                draw.polygon(vertices, colors[int(rng.integers(len(colors)))])
        return tile
    if key == "emerald_tile":
        for row in range(10):
            for col in range(10):
                x, y = col * 96, row * 96
                if (row + col) % 2 == 0:
                    for r, color in ((96, "#255953"), (83, "#173D3C"), (75, "#337169"), (64, "#184642"), (18, "#C7AD75")):
                        draw.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], color)
        return tile
    raise KeyError(key)


@lru_cache(maxsize=6)
def _tile_bgr(key: str) -> np.ndarray:
    if PATTERN_CATEGORY[key] == "Minh họa":
        tile = _illustration(key)
    elif key == "retro_check":
        y, x = np.ogrid[:768, :768]
        col = (x + 29 * np.sin(y * math.pi / 192)) // 96
        row = (y + 29 * np.sin(x * math.pi / 192)) // 96
        tile = Image.fromarray(np.where(((col + row) % 2)[..., None], [228, 133, 108], [255, 222, 173]).astype(np.uint8))
    elif PATTERN_CATEGORY[key] == "Hình học":
        tile = _geometry(key)
    else:
        tile = _textile(key)
    return cv2.cvtColor(np.asarray(tile), cv2.COLOR_RGB2BGR)


def _textile(key: str) -> Image.Image:
    y, x = np.ogrid[:768, :768]
    if key in ("kraft", "denim", "tweed", "concrete", "brushed_metal", "newsprint"):
        rng = np.random.default_rng(213)
        grain = rng.normal(0, 3, (768, 768))
        if key == "denim":
            tone = 7 * np.sin((x + y * 2) * math.pi / 8) + grain
            rgb = tone[..., None] + [43, 74, 104]
        elif key == "tweed":
            tone = (x % 12 < 3) * 21 + (y % 16 < 4) * 20 + grain
            rgb = tone[..., None] + [139, 131, 111]
        elif key == "brushed_metal":
            tone = rng.normal(0, 8, (768, 1)) + 18 * np.sin(x * math.pi / 768) + grain
            rgb = tone[..., None] + [150, 160, 169]
        elif key == "concrete":
            noise = rng.normal(0, 1, (24, 24)).astype(np.float32)
            tone = cv2.resize(noise, (768, 768), interpolation=cv2.INTER_CUBIC) * 9 + grain
            rgb = tone[..., None] + [169, 168, 159]
        else:
            base = [199, 157, 109] if key == "kraft" else [229, 219, 197]
            rgb = grain[..., None] + base
        tile = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        if key == "newsprint":
            draw = ImageDraw.Draw(tile)
            for top in range(15, 768, 24):
                for left in range(18, 768, 192):
                    end = left + int(rng.integers(100, 158))
                    draw.line((left, top, end, top), "#81786B", width=3)
        return tile
    if key in ("tartan", "gingham"):
        if key == "tartan":
            stripe = np.arange(768) % 256
            density = np.where(stripe < 60, 0.27, 0.0)
            density[(stripe % 128 < 5) | (abs(stripe - 70) < 4)] = 0.42
            paper, ink = (255, 232, 192), (83, 38, 27)
        else:
            density = (np.arange(768) % 128 < 64) * 0.4
            paper, ink = (247, 248, 236), (46, 106, 163)
        cover = (density[:, None] + density[None, :])[..., None]
        rgb = (1 - cover) * paper + cover * ink
    elif key == "argyle":
        a, b = (x * 2 + y) % 384, (x * 2 - y) % 384
        palette = np.array([[87, 32, 36], [125, 49, 52], [171, 79, 65]])
        rgb = palette[(a // 192) + (b // 192)]
        rgb[(abs(a % 192 - 96) < 3) | (abs(b % 192 - 96) < 3)] = [228, 171, 118]
    elif key == "notebook":
        rgb = np.full((768, 768, 3), [249, 246, 232], np.uint8)
        rgb[::48, :] = rgb[:, ::48] = [150, 181, 193]
        rgb[::192, :] = rgb[:, ::192] = [118, 165, 181]
    elif key == "carbon":
        weave = ((x // 24 + y // 24) % 2) == 0
        strand = np.where(weave, x % 24, y % 24)
        tone = 15 + 19 * np.sin(math.pi * strand / 24) + 3 * (strand % 3)
        rgb = tone[..., None] + [0, 3, 8]
    else:  # Linen with uneven threads and fine paper grain.
        rng = np.random.default_rng(12)
        fiber = rng.normal(0, 6, (768, 1)) + rng.normal(0, 6, (1, 768)) + rng.normal(0, 5, (768, 768))
        rgb = fiber[..., None] + [215, 170, 112]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _light_field(key: str, w: int, h: int) -> np.ndarray:
    """Compose the lights in normalized canvas coordinates; colors here are RGB."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    if key in ("velvet_red", "blue_mist", "rose_gold", "silver_silk", "hologram", "gold_sparks"):
        wave = (np.cos(14 * x + 2 * np.sin(5 * y)) + 1) / 2
        glow = np.exp(-5 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
        if key == "velvet_red":
            return [44, 5, 15] + wave[..., None] * [98, 15, 26]
        if key == "blue_mist":
            mist = np.sin(6 * x + 2 * y) * np.cos(5 * y - x) * 0.5 + 0.5
            return [13, 40, 65] + mist[..., None] * [64, 107, 123]
        if key == "rose_gold":
            return [175, 107, 99] + (0.5 * wave + 0.5 * glow)[..., None] * [76, 105, 81]
        if key == "silver_silk":
            return [113, 126, 145] + wave[..., None] * [112, 106, 98]
        if key == "hologram":
            phase = 9 * x + 7 * y + np.sin(8 * y - 3 * x)
            return [181, 205, 219] + np.sin(phase[..., None] + [0, 2.1, 4.2]) * [60, 44, 34]
        rng = np.random.default_rng(75)
        sparkle = (rng.random((h, w)) > 0.997).astype(np.float32)
        sparkle = cv2.GaussianBlur(sparkle, (0, 0), 0.6) * 10
        return [25, 16, 12] + glow[..., None] * [42, 28, 7] + sparkle[..., None] * [194, 146, 59]
    if key == "sunburst":
        angle = np.arctan2((y - 0.48) * h, (x - 0.5) * w)
        rays = np.where(np.sin(angle * 18) > 0, 1.0, 0.0).astype(np.float32)
        glow = 1 - np.hypot(x - 0.5, y - 0.48)
        return [181, 44, 13] + rays[..., None] * [39, 25, 5] + glow[..., None] * [44, 42, 15]
    if key == "pearl":
        phase = 5 * x + 6 * y + 2.2 * np.cos(5 * x - 4 * y)
        ribbons = np.sin(phase[..., None] + [0, 2.1, 3.5])
        return [211, 208, 229] + ribbons * [36, 30, 25] + np.cos(phase * 2)[..., None] * 18
    if key == "aurora":
        arc = y + 0.15 * np.sin(x * 4.5 + y * 5) + 0.11 * x
        glow = np.exp(-19 * (arc - 0.32) ** 2) + np.exp(-24 * (arc - 0.92) ** 2)
        haze = np.cos(5 * x + 2 * y) * 0.5 + 0.5
        return [18, 19, 69] + glow[..., None] * [12, 167, 107] + haze[..., None] * [94, 6, 82]

    colors = {"festoon": (10, 46, 44), "constellations": (15, 28, 73),
              "ruby_lights": (61, 5, 13), "neon_ribbons": (14, 10, 46)}
    img = Image.new("RGB", (w, h), colors[key])
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(418)
    unit = min(w, h)
    if key == "ruby_lights":
        layers = np.asarray(img).copy()
        for radius, blur in ((0.09, 0.022), (0.05, 0.009), (0.024, 0.003)):
            lights = np.zeros_like(layers)
            for _ in range(36):
                center = int(rng.random() * w), int(rng.random() * h)
                red = int(rng.integers(55, 170))
                cv2.circle(lights, center, int(radius * unit * rng.uniform(0.4, 1.0)), (red, red // 5, 12), -1)
            layers = cv2.add(layers, cv2.GaussianBlur(lights, (0, 0), unit * blur))
        return layers
    if key == "neon_ribbons":
        for start, color in ((0.15, "#CA5BFF"), (0.76, "#42E6F5")):
            for i in range(9):
                line = start + 0.12 * np.sin(5 * x[0] + i * 0.12 + start * 6) + i * 0.009
                draw.line([(px, float(py) * h) for px, py in enumerate(line)], color, max(1, unit // 360))
    elif key == "festoon":
        for baseline, curve in ((0.03, 0.11), (0.16, -0.09), (0.80, 0.12), (0.97, -0.09)):
            points = [(int(t * w), int((baseline + curve * math.sin(t * math.pi)) * h))
                      for t in np.linspace(0, 1, 17)]
            draw.line(points, "#9B7F50", max(1, unit // 300))
            for px, py in points[1::2]:
                r = unit * rng.uniform(0.010, 0.021)
                draw.ellipse((px - r, py - r, px + r, py + r), "#FFB445")
                draw.ellipse((px - r / 2, py - r / 2, px + r / 2, py + r / 2), "#FFFCCA")
    else:  # Constellations
        for _ in range(7):
            origin = rng.uniform(0.05, 0.95, 2)
            stars = (origin + rng.uniform(-0.14, 0.14, (6, 2))) * [w, h]
            draw.line([tuple(star) for star in stars], "#6478AD", max(1, unit // 440))
            for px, py in stars:
                _star(draw, px, py, unit * rng.uniform(0.009, 0.022), "#FFE8AE")
    if key != "neon_ribbons":
        for _ in range(180):
            px, py = rng.random() * w, rng.random() * h
            r = rng.uniform(0.001, 0.004) * unit
            draw.ellipse((px - r, py - r, px + r, py + r), "#FFF5D4")
    rgb = np.asarray(img)
    halo = cv2.GaussianBlur(rgb, (0, 0), unit * 0.013)
    return cv2.addWeighted(rgb, 1.0, halo, 0.9, -10)


def render_pattern_bgr(key: str, width: int, height: int) -> np.ndarray:
    if key == "sunburst" or PATTERN_CATEGORY[key] == "Ánh sáng":
        # Use the same reference resolution on small previews and large exports.
        ratio = 576 / min(width, height)
        rgb = _light_field(key, round(width * ratio), round(height * ratio))
        bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA if ratio > 1 else cv2.INTER_CUBIC)

    tile = _tile_bgr(key)
    side = round(min(width, height) * 0.80)
    tile = cv2.resize(tile, (side, side), interpolation=cv2.INTER_AREA if side < len(tile) else cv2.INTER_CUBIC)
    return cv2.repeat(tile, math.ceil(height / side), math.ceil(width / side))[:height, :width].copy()
