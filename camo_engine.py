from __future__ import annotations

import colorsys
import math
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

RGB = Tuple[int, int, int]
AUTO_PALETTE = "Match pattern"

# Each style assigns ink roles to its matching palette by position.
PATTERN_PALETTES = {
    "Blob / Organic": "Woodland Classic",
    "Woodland": "Woodland 4-Color",
    "Tiger Stripe": "Tiger Olive",
    "Spray Paint": "Olive Drab",
    "Digital": "Digital Woodland",
    "Flecktarn": "Fleck 5-Color",
    "Splinter": "Splinter 31",
    "Topographic": "Blue Gray Urban",
    "Rain Streak": "Strichtarn Rain",
    "Brush Stroke": "Brushstroke Khaki",
}

PALETTES: Dict[str, List[RGB]] = {
    "Woodland 4-Color": [(74, 87, 53), (102, 72, 48), (34, 33, 29), (172, 155, 112)],
    "Tiger Olive": [(89, 104, 60), (108, 77, 45), (30, 32, 24), (198, 181, 129)],
    "Digital Woodland": [(93, 91, 56), (47, 51, 39), (172, 151, 107), (112, 85, 59)],
    "Fleck 5-Color": [(82, 98, 56), (51, 65, 42), (119, 65, 45), (33, 36, 30), (148, 145, 91)],
    "Splinter 31": [(118, 76, 52), (76, 97, 64), (177, 167, 128)],
    "Brushstroke Khaki": [(65, 79, 43), (113, 70, 41), (169, 153, 101)],
    "Woodland Classic": [(72, 82, 45), (45, 60, 35), (111, 91, 58), (41, 33, 25), (148, 140, 100)],
    "M81-ish Woodland": [(82, 93, 50), (35, 55, 34), (104, 82, 52), (30, 28, 23), (161, 147, 104)],
    "Desert 3-Color": [(190, 169, 119), (148, 121, 78), (103, 77, 47), (221, 205, 163), (68, 55, 39)],
    "Urban Concrete": [(62, 64, 63), (94, 96, 94), (139, 140, 135), (34, 35, 35), (188, 188, 181)],
    "Snow / Alpine": [(223, 226, 219), (175, 186, 181), (116, 128, 126), (67, 72, 73), (245, 244, 238)],
    "Olive Drab": [(104, 112, 65), (78, 88, 52), (132, 131, 82), (74, 56, 37), (44, 51, 34)],
    "Flecktarn Classic": [(73, 83, 45), (58, 67, 38), (119, 92, 52), (74, 47, 35), (31, 35, 26), (139, 130, 83)],
    "Tiger Jungle": [(69, 86, 44), (43, 64, 34), (28, 34, 25), (124, 105, 62), (95, 70, 44)],
    "Splinter Buntfarben": [(151, 148, 102), (68, 92, 61), (92, 68, 45), (43, 57, 43), (191, 181, 128)],
    "Strichtarn Rain": [(145, 149, 105), (117, 119, 85), (92, 74, 52), (62, 64, 44), (171, 169, 125)],
    "Black / Night": [(13, 15, 16), (31, 34, 35), (59, 62, 62), (84, 88, 85), (9, 10, 11)],
    "Navy / Blue": [(11, 31, 56), (21, 53, 92), (42, 83, 127), (8, 18, 32), (85, 119, 151)],
    "Sky Blue": [(135, 178, 202), (93, 139, 170), (188, 209, 216), (54, 89, 118), (222, 230, 229)],
    "Blue Gray Urban": [(38, 53, 67), (72, 88, 103), (110, 124, 133), (23, 31, 40), (159, 167, 169)],
    "Coastal Blue": [(33, 72, 88), (68, 116, 128), (140, 169, 166), (22, 42, 51), (191, 201, 190)],
    "Arctic Blue": [(203, 221, 226), (151, 184, 201), (93, 125, 150), (58, 78, 101), (232, 239, 239)],
}

PATTERNS = [
    "Blob / Organic",
    "Woodland",
    "Tiger Stripe",
    "Spray Paint",
    "Digital",
    "Flecktarn",
    "Splinter",
    "Topographic",
    "Rain Streak",
    "Brush Stroke",
]

DEFAULT_CUSTOM_COLORS: List[RGB] = [
    (78, 88, 52), (42, 51, 32), (111, 91, 58), (30, 27, 21), (150, 140, 95), (92, 74, 52)
]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1: RGB, c2: RGB, t: float) -> RGB:
    return tuple(int(clamp(lerp(c1[i], c2[i], t), 0, 255)) for i in range(3))  # type: ignore[return-value]


def adjust_color(c: RGB, amount: float) -> RGB:
    # amount > 0 lightens, < 0 darkens
    if amount >= 0:
        return mix(c, (255, 255, 255), amount)
    return mix(c, (0, 0, 0), -amount)


def hsv_jitter(c: RGB, rng: random.Random, strength: int) -> RGB:
    if strength <= 0:
        return c
    h, s, v = colorsys.rgb_to_hsv(c[0] / 255, c[1] / 255, c[2] / 255)
    amt = strength / 100.0
    h = (h + rng.uniform(-0.035, 0.035) * amt) % 1.0
    s = clamp(s + rng.uniform(-0.18, 0.18) * amt, 0.0, 1.0)
    v = clamp(v + rng.uniform(-0.18, 0.18) * amt, 0.0, 1.0)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def palette_name(settings: Dict) -> str:
    name = settings.get("palette", AUTO_PALETTE)
    if name == AUTO_PALETTE:
        return PATTERN_PALETTES.get(settings.get("pattern"), "Woodland Classic")
    return name


def palette_from_settings(settings: Dict) -> List[RGB]:
    name = palette_name(settings)
    if name == "Custom Slots":
        colors = []
        raw = settings.get("custom_colors", DEFAULT_CUSTOM_COLORS)
        enabled = settings.get("custom_enabled", [True] * len(raw))
        for c, on in zip(raw, enabled):
            if on:
                colors.append(tuple(int(x) for x in c[:3]))
        if len(colors) < 2:
            colors = PALETTES["Woodland Classic"].copy()
    else:
        colors = PALETTES.get(name, PALETTES["Woodland Classic"]).copy()

    if settings.get("invert_palette"):
        colors = list(reversed(colors))
    if settings.get("shuffle_palette"):
        rng = random.Random(int(settings.get("seed", 1)) + 911)
        rng.shuffle(colors)
    return colors


def field(size, rng, seamless, nx, ny=None, octaves=1, persistence=0.5):
    """Smooth noise in tile coordinates, with roughly unit standard deviation."""
    random_grid = np.random.default_rng(rng.getrandbits(64))
    result = np.zeros((size, size), np.float32)
    variance = 0.0
    for octave in range(octaves):
        w = max(2, round(nx * 2**octave))
        h = max(2, round((ny or nx) * 2**octave))
        grid = random_grid.standard_normal((h, w), dtype=np.float32)
        # Resize exactly one period. Bicubic interpolation needs neighbors
        # beyond both ends, even when the first and last samples differ.
        pad = max(2, math.ceil(2 * max(w, h) / size))
        grid = np.pad(grid, pad, mode="wrap" if seamless else "edge")
        layer = Image.fromarray(grid).resize(
            (size, size), Image.Resampling.BICUBIC, box=(pad, pad, pad + w, pad + h)
        )
        weight = persistence ** octave
        result += np.asarray(layer) * weight
        variance += weight * weight
    return result / (0.82 * math.sqrt(variance))


def warp(img, rng, seamless, cells, amount, detail):
    """Bend all printed layers together so adjacent edges stay registered."""
    size = img.width
    indices = []
    for axis in (1, 0):
        offset = field(size, rng, seamless, cells, octaves=4, persistence=0.35 + 0.2 * detail)
        offset *= amount * size
        coord = np.arange(size, dtype=np.float32)
        offset += coord if axis == 1 else coord[:, None]
        index = np.rint(offset).astype(np.int32)
        indices.append(index % size if seamless else np.clip(index, 0, size - 1))
    x, y = indices
    return Image.fromarray(np.asarray(img)[y, x])


def draw_wrapped(draw, size, seamless, kind, points, **kwargs):
    """Round once, then translate only copies that intersect the canvas."""
    if kind == "ellipse":
        x0, y0, x1, y1 = map(round, points)
    else:
        points = [(round(x), round(y)) for x, y in points]
        xs, ys = zip(*points)
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    margin = kwargs.get("width", 1)

    def offsets(lo, hi):
        if not seamless:
            return (0,)
        return range(-((hi + margin) // size) * size, size - lo + margin, size)

    for dx in offsets(x0, x1):
        for dy in offsets(y0, y1):
            if kind == "ellipse":
                draw.ellipse((x0+dx, y0+dy, x1+dx, y1+dy), **kwargs)
            else:
                getattr(draw, kind)([(x+dx, y+dy) for x, y in points], **kwargs)


def blur(img, radius, seamless):
    pad = math.ceil(3 * radius)
    filt = ImageFilter.GaussianBlur(radius)
    if not seamless:
        return img.filter(filt)
    border = [(pad, pad), (pad, pad)]
    if img.mode == "RGB":
        border.append((0, 0))
    padded = Image.fromarray(np.pad(np.asarray(img), border, mode="wrap"))
    return padded.filter(filt).crop((pad, pad, pad + img.width, pad + img.height))


def add_grain(img, rng, strength, texture):
    if strength <= 0:
        return img
    size = img.width
    generator = np.random.default_rng(rng.getrandbits(64))
    noise = generator.standard_normal((size, size), dtype=np.float32)
    noise *= strength * (0.15 + texture / 200)
    rgb = np.asarray(img).astype(np.int16)
    rgb += np.rint(noise).astype(np.int16)[:, :, None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def indexed(indices, colors):
    return Image.fromarray(np.asarray(colors, dtype=np.uint8)[indices])


def apply_seam_refinement(img: Image.Image, amount: int) -> Image.Image:
    """Optional offset-blend finishing pass for seamless textures.

    The primary seamless work happens during generation: periodic noise and wrapped
    drawing primitives. This pass is a conservative safety net for patterns or
    filters that still leave an edge scar. It uses the classic half-tile offset
    workflow so the original edges are repaired in the center of the image, then
    shifted back.
    """
    if amount <= 0:
        return img
    w, h = img.size
    band = int(clamp(w * (0.01 + amount / 850.0), 10, w * 0.16))
    shifted = ImageChops.offset(img, w // 2, h // 2).convert("RGB")
    arr = np.asarray(shifted).astype(np.float32)
    out = arr.copy()
    cx, cy = w // 2, h // 2

    # Blend across the vertical seam at center using pixels just beyond the band.
    x0, x1 = max(0, cx - band), min(w, cx + band)
    if x1 > x0 + 2:
        left_edge = arr[:, max(0, x0 - 1):max(1, x0), :]
        right_edge = arr[:, min(w - 1, x1):min(w, x1 + 1), :]
        width = x1 - x0
        ramp = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
        bridge = left_edge * (1 - ramp) + right_edge * ramp
        strength = min(0.88, amount / 100.0)
        out[:, x0:x1, :] = out[:, x0:x1, :] * (1 - strength) + bridge * strength

    # Blend across the horizontal seam at center.
    arr2 = out.copy()
    y0, y1 = max(0, cy - band), min(h, cy + band)
    if y1 > y0 + 2:
        top_edge = arr2[max(0, y0 - 1):max(1, y0), :, :]
        bottom_edge = arr2[min(h - 1, y1):min(h, y1 + 1), :, :]
        height = y1 - y0
        ramp = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
        bridge = top_edge * (1 - ramp) + bottom_edge * ramp
        strength = min(0.88, amount / 100.0)
        out[y0:y1, :, :] = out[y0:y1, :, :] * (1 - strength) + bridge * strength

    repaired = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
    repaired = ImageChops.offset(repaired, -(w // 2), -(h // 2))
    return repaired

def generate_blob(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    scale = lerp(18, 3, settings["feature_scale"] / 100)
    coverage = settings["coverage"] / 100
    detail = settings["fine_detail"] / 100
    breakup = settings["shape_breakup"] / 100
    seamless = settings["seamless"]
    # Independent fields avoid the nested rings of a single quantized height map.
    labels = np.zeros((size, size), np.uint8)
    best = np.full((size, size), -np.inf, np.float32)
    for i in range(len(colors)):
        score = field(size, rng, seamless, scale, octaves=2 + round(3 * detail),
                      persistence=0.22 + 0.36 * breakup)
        if i == len(colors) - 1:
            score += 2.4 * (0.55 - coverage)
        elif i == 0:
            score += settings["contrast"] / 65 - 0.75
        labels[score > best] = i
        np.maximum(score, best, out=best)
    return warp(indexed(labels, colors), rng, seamless, scale, 0.14 / scale, detail)


def generate_woodland(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    """Broad interlocking patches with a narrower, branching key print."""
    seamless = settings["seamless"]
    scale = lerp(10, 3.2, settings["feature_scale"] / 100)
    breakup = settings["shape_breakup"] / 100
    coverage = settings["coverage"] / 100
    outline = settings["fine_detail"] / 100
    contrast = settings["contrast"] / 100
    labels = np.full((size, size), len(colors) - 1, np.uint8)
    for i in range(len(colors) - 2):
        patch = field(size, rng, seamless, scale, scale * 1.75,
                      octaves=4, persistence=0.24 + 0.22 * breakup)
        threshold = -0.27 + 0.54 * i + 1.5 * (0.64 - coverage)
        labels[patch > threshold] = i
    # Pinch the dark ink into long, forked islands. Some follow the
    # boundary of the previous screen, others cross straight through it.
    ink = field(size, rng, seamless, scale * 1.05, scale * 3.8, 4, 0.25 + 0.2 * breakup)
    if len(colors) > 2:
        ink += outline * np.maximum(0, 1 - np.abs(patch - threshold) * 3)
    else:
        ink += 0.45 * outline + 1.6 * (coverage - 0.48)
    labels[ink > 1.63 - contrast * 0.85 - coverage * 0.22] = len(colors) - 2
    return warp(indexed(labels, colors), rng, seamless, scale * 1.2,
                (0.075 + 0.13 * breakup) / scale, breakup * 0.52)


def generate_tiger(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    """Print tapered, forked bands with a broken light selvage."""
    seamless = settings["seamless"]
    thickness = size * lerp(0.009, 0.058, settings["stripe_thickness"] / 100)
    spacing = lerp(0.045, 0.15, settings["stripe_spacing"] / 100)
    flow = settings["stripe_flow"] / 100
    breakup = settings["shape_breakup"] / 100
    detail = settings["fine_detail"] / 100
    angle = math.radians(settings["angle"])
    img = Image.new("RGB", (size, size), colors[0])
    draw = ImageDraw.Draw(img)
    # Ground, brown secondary bands, dark ink, and light registration marks.
    dark = colors[min(2, len(colors) - 1)]
    light = colors[3] if len(colors) > 3 else colors[0]
    for secondary in (True, False):
        if secondary and len(colors) == 2:
            continue
        count = round((3.2 + 1.3 * breakup) / spacing)
        for i in range(count):
            cx = rng.random() * size
            cy = (i + rng.uniform(-0.45, 0.45)) * size / count
            length = size * rng.uniform(0.25, 0.61) * (1 - 0.46 * breakup)
            width = thickness * rng.uniform(0.5, 1.5) * (1.4 if secondary else 1)
            a = angle + rng.uniform(-0.13, 0.13)
            ca, sa = math.cos(a), math.sin(a)
            phase = rng.uniform(0, math.tau)
            side = rng.choice((-1, 1))
            color = rng.choice([colors[1], *colors[4:]]) if secondary else dark

            def point(u, offset):
                x = (u - 0.5) * length
                y = offset + width * flow * math.sin(6 * u + phase)
                return cx + ca*x - sa*y, cy + sa*x + ca*y

            def band(start, end, breadth, shift, fork, fill):
                upper, lower = [], []
                for j in range(25):
                    t = j / 24
                    u = lerp(start, end, t)
                    radius = width * breadth * math.sin(math.pi*t) ** 0.65
                    radius *= 1 + 0.26 * math.sin(15*u + phase) + rng.uniform(-0.2, 0.2) * detail
                    offset = width * (shift + fork * t)
                    upper.append(point(u, offset - radius))
                    lower.append(point(u, offset + radius))
                draw_wrapped(draw, size, seamless, "polygon", upper + lower[::-1], fill=fill)

            if not secondary and len(colors) > 3 and rng.random() < 0.78:
                band(-0.03, 1.02, 0.48, side * 0.23, 0, light)
            band(0, 1, 0.5, 0, 0, color)
            if rng.random() < breakup:
                band(0.32, rng.uniform(0.87, 1.12), 0.18, 0, -side * 0.73, color)
            if rng.random() < detail:
                band(0.1, 0.5, 0.1, side * 0.86, -side * 0.24, color)
    return warp(img, rng, seamless, 10, 0.004 + flow * 0.014, detail)


def generate_digital(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    # The cell grid belongs to the tile. Resizing the complete grid avoids
    # partial modules at the repeat boundary and preserves the preview layout.
    modules = round(256 * 2 ** (-settings["digital_granularity"] / 36))
    scale = lerp(16, 4, settings["feature_scale"] / 100)
    breakup = settings["shape_breakup"] / 100
    coverage = settings["coverage"] / 100
    steps = min(len(colors), 2 + round((len(colors) - 2) * settings["contrast"] / 65))
    inks = [colors[round(i * (len(colors) - 1) / (steps - 1))] for i in range(steps)]
    best = np.full((modules, modules), -np.inf, np.float32)
    labels = np.zeros(best.shape, np.uint8)
    generator = np.random.default_rng(rng.getrandbits(64))
    for i in range(steps):
        score = field(modules, rng, settings["seamless"], scale, scale * 1.25, 3, 0.54)
        for width, height, strength in [(4, 3, 0.73), (2, 2, 0.58), (1, 1, 0.44)]:
            grid = generator.standard_normal((round(modules / height), round(modules / width)), dtype=np.float32)
            blocks = Image.fromarray(grid).resize(score.shape, Image.Resampling.NEAREST)
            score += np.asarray(blocks) * breakup * strength
        if i == 0:
            score += 0.38
        if i == steps - 1:
            score += 2.8 * (0.62 - coverage)
        labels[score > best] = i
        np.maximum(score, best, out=best)
    return indexed(labels, inks).resize((size, size), Image.Resampling.NEAREST)


def generate_flecktarn(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    """Build each screen from merging round flecks and smaller satellites."""
    seamless = settings["seamless"]
    radius = lerp(0.0045, 0.017, settings["fleck_scale"] / 100)
    density = settings["fleck_scatter"] / 100
    coverage = settings["coverage"] / 100
    balance = settings["contrast"] / 100
    detail = settings["fine_detail"] / 100
    img = Image.new("RGB", (size, size), colors[-1])
    draw = ImageDraw.Draw(img)
    for i, color in enumerate(colors[:-1]):
        # Sample a coarse, resolution-independent ink field. A dense core
        # gives way to isolated dots around the perimeter of each patch.
        noise = field(192, rng, seamless, 7, 9, 3, 0.54)
        threshold = (0.78 - coverage) * 1.8 + i * 0.48 - 0.28
        threshold -= (balance - 0.5) * i * 0.45
        attempts = int((0.36 + 0.72 * density) / (radius * radius))
        for _ in range(attempts):
            x, y = rng.random(), rng.random()
            pressure = noise[int(192 * y), int(192 * x)] - threshold
            if pressure < rng.uniform(-0.58, 0.34):
                continue
            r = size * radius * rng.uniform(0.5, 1.24)
            cx, cy = x * size, y * size
            draw_wrapped(draw, size, seamless, "ellipse", (cx-r, cy-r, cx+r, cy+r), fill=color)
            if rng.random() < detail:
                dx, dy = rng.gauss(0, r * 1.65), rng.gauss(0, r * 1.65)
                sr = r * rng.uniform(0.2, 0.53)
                draw_wrapped(draw, size, seamless, "ellipse",
                             (cx+dx-sr, cy+dy-sr, cx+dx+sr, cy+dy+sr), fill=color)
    return img


def generate_spray(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    seamless = settings["seamless"]
    coverage = settings["coverage"] / 100
    length = size * lerp(0.13, 0.64, settings["stroke_length"] / 100)
    width = size * lerp(0.025, 0.16, settings["stroke_width"] / 100)
    overspray = settings["overspray"] / 100
    spatter = settings["fine_detail"] / 100
    img = Image.new("RGB", (size, size), colors[-1])
    # Build a soft mask per ink. The haze of one pass must not erase
    # solid paint already deposited by another pass.
    for color in colors[:-1]:
        mask = Image.new("L", (size, size))
        draw = ImageDraw.Draw(mask)
        particles = []
        for _ in range(round((8 + 68 * coverage) / (len(colors) - 1))):
            cx, cy = rng.random() * size, rng.random() * size
            angle = math.radians(settings["angle"] + rng.uniform(-37, 37))
            ca, sa = math.cos(angle), math.sin(angle)
            span = length * rng.uniform(0.52, 1.3)
            diameter = width * rng.uniform(0.57, 1.56)
            bend = diameter * rng.uniform(-0.6, 0.6)

            def point(t, offset):
                x = (t - 0.5) * span
                y = offset + bend * math.sin(t * math.pi)
                return cx + ca*x - sa*y, cy + sa*x + ca*y

            path = [point(j / 12, 0) for j in range(13)]
            draw_wrapped(draw, size, seamless, "line", path, width=max(1, round(diameter)),
                         fill=rng.randint(185, 255), joint="curve")
            for _ in range(round(320 * spatter)):
                x, y = point(rng.random(), rng.gauss(0, diameter * 0.73))
                r = size * rng.uniform(0.0003, 0.002)
                particles.append((x-r, y-r, x+r, y+r))

        mask = blur(mask, width * (0.03 + 0.37 * overspray), seamless)
        img.paste(color, (0, 0, size, size), mask)
        paint = ImageDraw.Draw(img, "RGBA")
        for dot in particles:
            draw_wrapped(paint, size, seamless, "ellipse", dot, fill=color + (126,))
    return img


def rain_marks(img, rng, seamless, color, amount, length, width, variation, wear):
    """Stagger short vertical dashes with a different phase in every column."""
    size = img.width
    draw = ImageDraw.Draw(img, "RGBA")
    columns = round(54 + 108 * amount)
    rows = round(13 + 18 * amount)
    for col in range(columns):
        phase = rng.random()
        lean = rng.uniform(-0.08, 0.08) * variation
        for row in range(rows):
            if rng.random() > 0.57 + 0.41 * amount:
                continue
            x = (col + 0.5 + rng.uniform(-0.65, 0.65) * variation) * size / columns
            y = (row + phase + rng.uniform(-0.5, 0.5) * variation) * size / rows
            h = length * size * rng.uniform(0.72, 1.18)
            dx = h * (lean + rng.uniform(-0.07, 0.07) * variation)
            thickness = max(1, round(width * size * rng.uniform(0.82, 1.16)))
            alpha = round(230 * (1 - wear * rng.uniform(0.15, 0.95)))
            segments = [(0, 0.44), (0.58, 1)] if rng.random() < wear * 0.38 else [(0, 1)]
            for start, end in segments:
                points = [(x + t*dx, y + t*h) for t in (start, end)]
                draw_wrapped(draw, size, seamless, "line", points, fill=color + (alpha,), width=thickness)


def generate_rain_streak(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    seamless = settings["seamless"]
    scale = lerp(19, 4, settings["feature_scale"] / 100)
    tone = field(size, rng, seamless, scale, octaves=3)
    base = np.array(colors[-1], dtype=np.float32)
    img = Image.fromarray(np.clip(base + 3 * tone[:, :, None], 0, 255).astype(np.uint8))
    rain_marks(img, rng, seamless, colors[min(2, len(colors) - 2)],
               settings["streak_presence"] / 100,
               lerp(0.009, 0.052, settings["stripe_spacing"] / 100),
               lerp(0.00075, 0.0046, settings["stripe_thickness"] / 100),
               settings["stripe_flow"] / 100, settings["fine_detail"] / 100)
    return img


def generate_splinter(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    """Interlock broad, notched polygons, then print a fine rain screen."""
    seamless = settings["seamless"]
    coverage = settings["coverage"] / 100
    breakup = settings["shape_breakup"] / 100
    scale = lerp(0.065, 0.205, settings["feature_scale"] / 100)
    img = Image.new("RGB", (size, size), colors[-1])
    draw = ImageDraw.Draw(img)
    count = round((0.12 + coverage * 0.68) / scale**2)
    for i in range(count):
        cx, cy = rng.random() * size, rng.random() * size
        color = colors[i % (len(colors) - 1)]
        angle = math.radians(settings["angle"] + rng.choice((-32, 0, 36, 75)) + rng.uniform(-9, 9))
        ca, sa = math.cos(angle), math.sin(angle)
        width = scale * size * rng.uniform(0.62, 1.27)
        length = width * rng.uniform(1.25, 2.75)
        # Walk forward along one edge and back along the other. Offset
        # notches form acute inside corners without crossing the polygon.
        points = []
        for side in (1, -1):
            steps = 2 + round(breakup * rng.randint(2, 5))
            for j in range(steps + 1):
                u = (j + rng.uniform(-0.36, 0.36)) / steps
                x = side * (u - 0.5) * length
                y = side * width * rng.uniform(0.26, 0.72)
                if j % 2 and j < steps:
                    y *= 1 - 0.9 * breakup
                points.append((cx + ca*x - sa*y, cy + sa*x + ca*y))
        draw_wrapped(draw, size, seamless, "polygon", points, fill=color)
        # Attach a few smaller triangular splinters to the main print.
        if rng.random() < breakup:
            tip = rng.randrange(len(points))
            x, y = points[tip]
            bx, by = points[tip - 1]
            shard = [(x, y), (lerp(x, bx, 0.36), lerp(y, by, 0.36)),
                     (x + 0.46 * (x-cx), y + 0.46 * (y-cy))]
            draw_wrapped(draw, size, seamless, "polygon", shard, fill=color)
    amount = settings["streak_presence"] / 100
    if settings.get("rain_overprint", True) and amount > 0:
        rain_marks(img, rng, seamless, adjust_color(colors[min(1, len(colors)-2)], -0.32),
                   amount, 0.024, 0.0012, 0.58, 0.54)
    return img


def generate_topographic(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    seamless = settings["seamless"]
    scale = lerp(10, 2.5, settings["feature_scale"] / 100)
    detail = settings["fine_detail"] / 100
    spacing = settings["stroke_length"] / 100
    weight = settings["stroke_width"] / 100
    elevation = field(size, rng, seamless, scale, octaves=5, persistence=0.23 + 0.23 * detail)
    elevation *= lerp(5.5, 1.1, spacing)
    # Convert height differences into distances in pixels. This keeps
    # contours continuous and of similar width on hills and flat areas.
    slope = np.hypot((np.roll(elevation, 1, 0) - np.roll(elevation, -1, 0)) / 2,
                     (np.roll(elevation, 1, 1) - np.roll(elevation, -1, 1)) / 2)
    level = np.rint(elevation)
    distance = np.abs(elevation - level) / np.maximum(slope, 1e-6)
    half_width = size * (0.00032 + 0.002 * weight)
    line = np.clip(half_width * (1 + 0.6 * (level % 5 == 0)) + 0.5 - distance, 0, 1)
    bands = np.floor(elevation / 5 + 0.5) + (len(colors) - 1) // 2
    labels = np.clip(bands, 0, len(colors) - 1).astype(np.uint8)
    img = indexed(labels, colors)
    strength = settings["contrast"] / 100
    ink = adjust_color(colors[0], -0.54)
    img.paste(ink, (0, 0, size, size), Image.fromarray((line * (95 + 160 * strength)).astype(np.uint8)))
    return img


def generate_brush(settings: Dict, size: int, rng: random.Random, colors: List[RGB]) -> Image.Image:
    """Lay down curved swaths made of parallel bristles with uneven tips."""
    seamless = settings["seamless"]
    count = round(9 + 55 * settings["coverage"] / 100)
    length = size * lerp(0.12, 0.67, settings["stroke_length"] / 100)
    width = size * lerp(0.028, 0.23, settings["stroke_width"] / 100)
    spread = lerp(85, 12, settings["stripe_flow"] / 100)
    texture = settings["fine_detail"] / 100
    img = Image.new("RGB", (size, size), colors[-1])
    draw = ImageDraw.Draw(img, "RGBA")
    for i in range(count):
        color = colors[i % (len(colors) - 1)]
        cx, cy = rng.random() * size, rng.random() * size
        a = math.radians(settings["angle"] + rng.uniform(-spread, spread))
        ca, sa = math.cos(a), math.sin(a)
        span = length * rng.uniform(0.65, 1.4)
        breadth = width * rng.uniform(0.5, 1.45)
        bow = rng.uniform(-0.6, 0.6) * breadth
        # Let the center of each stroke carry solid pigment. Keep gaps
        # between individual bristles at the edges and dry end of a stroke.
        center = []
        for k in range(13):
            t = 0.07 + k / 16
            x = (t - 0.5) * span
            y = bow * math.sin(math.pi * t)
            center.append((cx + ca*x - sa*y, cy + sa*x + ca*y))
        draw_wrapped(draw, size, seamless, "line", center, fill=color + (175,),
                     width=max(1, round(breadth * 0.67)), joint="curve")
        for j in range(64):
            offset = (j / 63 - 0.5) * breadth
            start = texture * rng.uniform(-0.06, 0.13)
            end = 1 + texture * rng.uniform(-0.38, 0.16)
            pressure = rng.uniform(0.35, 1.0)
            path = []
            for k in range(17):
                t = lerp(start, end, k / 16)
                x = (t - 0.5) * span
                y = bow * math.sin(math.pi * t) + offset * (1.13 - 0.49 * t)
                path.append((cx + ca*x - sa*y, cy + sa*x + ca*y))
            alpha = round(220 * (1 - texture * (1 - pressure)))
            draw_wrapped(draw, size, seamless, "line", path, fill=color + (alpha,),
                         width=max(1, round(breadth / 34 * (1 - texture + texture * pressure))),
                         joint="curve")
    return img


GENERATORS = {
    "Blob / Organic": generate_blob,
    "Woodland": generate_woodland,
    "Tiger Stripe": generate_tiger,
    "Spray Paint": generate_spray,
    "Digital": generate_digital,
    "Flecktarn": generate_flecktarn,
    "Splinter": generate_splinter,
    "Topographic": generate_topographic,
    "Rain Streak": generate_rain_streak,
    "Brush Stroke": generate_brush,
}



PATTERN_UI_DEFAULTS: Dict[str, Dict[str, int | bool]] = {
    "Blob / Organic": {
        "blob_scale": 52, "blob_coverage": 62, "blob_detail": 45,
        "blob_contrast": 50, "blob_edge_character": 15, "blob_breakup": 70,
    },
    "Woodland": {
        "woodland_patch_scale": 54, "woodland_layer_coverage": 64, "woodland_edge_breakup": 72,
        "woodland_contrast": 52, "woodland_outline_presence": 35, "woodland_edge_character": 16,
    },
    "Tiger Stripe": {
        "tiger_band_width": 48, "tiger_band_spacing": 36, "tiger_band_flow": 28,
        "tiger_breakup": 76, "tiger_edge_texture": 42, "tiger_angle": 0,
    },
    "Spray Paint": {
        "spray_pass_coverage": 58, "spray_stroke_length": 62, "spray_stroke_width": 40,
        "spray_overspray": 48, "spray_nozzle_spatter": 22, "spray_angle": 0,
    },
    "Digital": {
        "digital_module_size": 38, "digital_macro_scale": 46, "digital_cluster_coverage": 60,
        "digital_micro_breakup": 54, "digital_palette_steps": 50, "digital_edge_character": 5,
    },
    "Flecktarn": {
        "flecktarn_fleck_size": 44, "flecktarn_fleck_density": 82, "flecktarn_cluster_pressure": 78,
        "flecktarn_layer_balance": 58, "flecktarn_speckle": 70, "flecktarn_print_softness": 14,
    },
    "Splinter": {
        "splinter_shard_scale": 56, "splinter_shard_coverage": 78, "splinter_chip_breakup": 60,
        "splinter_angle_bias": 12, "splinter_rain_marks": 42, "splinter_edge_character": 5,
    },
    "Topographic": {
        "topographic_field_scale": 52, "topographic_line_spacing": 48, "topographic_line_weight": 26,
        "topographic_detail": 54, "topographic_contrast": 50, "topographic_angle": 0,
    },
    "Rain Streak": {
        "rain_field_tone_scale": 45, "rain_mark_amount": 68, "rain_mark_length": 34,
        "rain_mark_thickness": 22, "rain_column_variation": 42, "rain_print_wear": 36,
    },
    "Brush Stroke": {
        "brush_stroke_coverage": 58, "brush_stroke_length": 62, "brush_stroke_width": 48,
        "brush_directional_flow": 24, "brush_edge_texture": 50, "brush_angle": 0,
    },
}


def settings_for_pattern(settings: Dict) -> Dict:
    """Translate the visible per-pattern UI controls into the generator's shared core knobs."""
    s = dict(settings)
    pattern = str(s.get("pattern", "Blob / Organic"))
    defaults = PATTERN_UI_DEFAULTS.get(pattern, {})

    def v(key: str, fallback_key: str | None = None, fallback: int = 50) -> int:
        if key in s:
            return int(s[key])
        if key in defaults:
            return int(defaults[key])
        if fallback_key and fallback_key in s:
            return int(s[fallback_key])
        return fallback

    if pattern == "Blob / Organic":
        s.update({
            "feature_scale": v("blob_scale", "feature_scale", 52),
            "coverage": v("blob_coverage", "coverage", 62),
            "fine_detail": v("blob_detail", "fine_detail", 45),
            "contrast": v("blob_contrast", "contrast", 50),
            "edge_softness": v("blob_edge_character", "edge_softness", 15),
            "shape_breakup": v("blob_breakup", "shape_breakup", 70),
        })
    elif pattern == "Woodland":
        s.update({
            "feature_scale": v("woodland_patch_scale", "feature_scale", 54),
            "coverage": v("woodland_layer_coverage", "coverage", 64),
            "shape_breakup": v("woodland_edge_breakup", "shape_breakup", 72),
            "contrast": v("woodland_contrast", "contrast", 52),
            "fine_detail": v("woodland_outline_presence", "fine_detail", 35),
            "edge_softness": v("woodland_edge_character", "edge_softness", 16),
        })
    elif pattern == "Tiger Stripe":
        s.update({
            "stripe_thickness": v("tiger_band_width", "stripe_thickness", 48),
            "stripe_spacing": v("tiger_band_spacing", "stripe_spacing", 36),
            "stripe_flow": v("tiger_band_flow", "stripe_flow", 28),
            "shape_breakup": v("tiger_breakup", "shape_breakup", 76),
            "fine_detail": v("tiger_edge_texture", "fine_detail", 42),
            "angle": v("tiger_angle", "angle", 0),
            "coverage": 68,
        })
    elif pattern == "Spray Paint":
        s.update({
            "coverage": v("spray_pass_coverage", "coverage", 58),
            "stroke_length": v("spray_stroke_length", "stroke_length", 62),
            "stroke_width": v("spray_stroke_width", "stroke_width", 40),
            "overspray": v("spray_overspray", "fine_texture", 48),
            "fine_detail": v("spray_nozzle_spatter", "fine_detail", 22),
            "angle": v("spray_angle", "angle", 0),
        })
    elif pattern == "Digital":
        s.update({
            "digital_granularity": v("digital_module_size", "digital_granularity", 38),
            "feature_scale": v("digital_macro_scale", "feature_scale", 46),
            "coverage": v("digital_cluster_coverage", "coverage", 60),
            "shape_breakup": v("digital_micro_breakup", "shape_breakup", 54),
            "contrast": v("digital_palette_steps", "contrast", 50),
            "edge_softness": v("digital_edge_character", "edge_softness", 5),
        })
    elif pattern == "Flecktarn":
        s.update({
            "fleck_scale": v("flecktarn_fleck_size", "fleck_scale", 44),
            "fleck_scatter": v("flecktarn_fleck_density", "fleck_scatter", 82),
            "coverage": v("flecktarn_cluster_pressure", "coverage", 78),
            "contrast": v("flecktarn_layer_balance", "contrast", 58),
            "fine_detail": v("flecktarn_speckle", "fine_detail", 70),
            "edge_softness": v("flecktarn_print_softness", "edge_softness", 14),
        })
    elif pattern == "Splinter":
        s.update({
            "feature_scale": v("splinter_shard_scale", "feature_scale", 56),
            "coverage": v("splinter_shard_coverage", "coverage", 78),
            "shape_breakup": v("splinter_chip_breakup", "shape_breakup", 60),
            "angle": v("splinter_angle_bias", "angle", 12),
            "streak_presence": v("splinter_rain_marks", "streak_presence", 42),
            "edge_softness": v("splinter_edge_character", "edge_softness", 5),
        })
    elif pattern == "Topographic":
        s.update({
            "feature_scale": v("topographic_field_scale", "feature_scale", 52),
            "stroke_length": v("topographic_line_spacing", "stroke_length", 48),
            "stroke_width": v("topographic_line_weight", "stroke_width", 26),
            "fine_detail": v("topographic_detail", "fine_detail", 54),
            "contrast": v("topographic_contrast", "contrast", 50),
            "angle": v("topographic_angle", "angle", 0),
        })
    elif pattern == "Rain Streak":
        s.update({
            "feature_scale": v("rain_field_tone_scale", "feature_scale", 45),
            "streak_presence": v("rain_mark_amount", "streak_presence", 68),
            "stripe_spacing": v("rain_mark_length", "stripe_spacing", 34),
            "stripe_thickness": v("rain_mark_thickness", "stripe_thickness", 22),
            "stripe_flow": v("rain_column_variation", "stripe_flow", 42),
            "fine_detail": v("rain_print_wear", "fine_detail", 36),
        })
    elif pattern == "Brush Stroke":
        s.update({
            "coverage": v("brush_stroke_coverage", "coverage", 58),
            "stroke_length": v("brush_stroke_length", "stroke_length", 62),
            "stroke_width": v("brush_stroke_width", "stroke_width", 48),
            "stripe_flow": v("brush_directional_flow", "stripe_flow", 24),
            "fine_detail": v("brush_edge_texture", "fine_detail", 50),
            "angle": v("brush_angle", "angle", 0),
        })
    return s


def default_settings() -> Dict:
    return {
        "pattern": "Rain Streak",
        "palette": AUTO_PALETTE,
        "seed": 104729,
        "feature_scale": 52,
        "coverage": 72,
        "fine_detail": 45,
        "contrast": 50,
        "edge_softness": 15,
        "shape_breakup": 70,
        "stripe_thickness": 45,
        "stripe_spacing": 42,
        "stripe_flow": 28,
        "digital_granularity": 38,
        "fleck_scale": 44,
        "fleck_scatter": 82,
        "stroke_length": 52,
        "stroke_width": 42,
        "streak_presence": 66,
        "fine_texture": 38,
        "grit": 8,
        "color_jitter": 5,
        "angle": 0,
        "seamless": True,
        "seam_refinement": 0,
        "invert_palette": False,
        "shuffle_palette": False,
        "texture_grain": True,
        "rain_overprint": True,
        "smooth_preview": True,
        "live_preview": True,
        # Per-pattern UI controls. These keep the visible panels independent while
        # the generator receives translated core parameters internally.
        **{key: value for group in PATTERN_UI_DEFAULTS.values() for key, value in group.items()},
        "custom_colors": DEFAULT_CUSTOM_COLORS.copy(),
        "custom_enabled": [True, True, True, True, True, True],
    }


def generate_camo(settings: Dict, size: int = 2048) -> Image.Image:
    s = default_settings()
    s.update(settings or {})
    s = settings_for_pattern(s)
    size = int(size)
    rng = random.Random(int(s.get("seed", 1)))
    colors = palette_from_settings(s)
    # Ink variation must not consume the layout RNG or move the design.
    ink_rng = random.Random(rng.getrandbits(64))
    colors = [hsv_jitter(c, ink_rng, int(s["color_jitter"])) for c in colors]
    gen = GENERATORS.get(s["pattern"], generate_blob)
    # Thin strokes round up to a whole pixel at preview size. Render these
    # screens at export scale so a one-pixel mark keeps its visual weight.
    fine_print = gen in (generate_brush, generate_splinter, generate_rain_streak, generate_flecktarn)
    work_size = max(2048, size) if fine_print else size
    img = gen(s, work_size, rng, colors)
    if work_size != size:
        img = img.resize((size, size), Image.Resampling.BOX)
    if s["texture_grain"]:
        img = add_grain(img, rng, int(s["grit"]), int(s["fine_texture"]))
    radius = (s["edge_softness"] / 100) ** 2 * size / 550
    if radius >= 0.25:
        img = blur(img, radius, s["seamless"])
    # Directional styles apply their angle while drawing, including at the edges.
    if s["seamless"]:
        img = apply_seam_refinement(img, int(s["seam_refinement"]))
    return img


def save_camo(path: str, settings: Dict, size: int = 2048) -> None:
    img = generate_camo(settings, size=size)
    if path.lower().endswith(('.jpg', '.jpeg')):
        img.save(path, quality=95, subsampling=0)
    else:
        img.save(path)
