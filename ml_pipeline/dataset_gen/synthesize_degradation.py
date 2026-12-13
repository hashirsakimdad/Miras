"""Synthetic degradation generator for PConv U-Net training data.

Produces ``(Degraded_Tile, Damage_Mask, Clean_Ground_Truth)`` triplets of size 256x256:

* ``clean/``    binary ground truth, ``uint8`` (0 ink / 255 paper)
* ``degraded/`` aged colour photo of the same tile (BGR ``uint8``)
* ``mask/``     damage mask saved as 0 / 255 (load and divide by 255 -> 1 = damaged)

Clean text is rendered from Urdu Nastaʿlīq fonts (raqm shaping) or cropped from real clean
line images via ``--clean-dir`` (CLE / Hugging Face Urdu OCR datasets).

Only destructive damage (holes, torn borders, opaque ink blots) enters the mask. Stains,
ink fading and bleed-through leave strokes recoverable and are handled by Stage 1 cleanup.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_SIZE = 256
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

URDU_WORDS = [
    "محمد",
    "احمد",
    "علی",
    "حسین",
    "اسلم",
    "اکرم",
    "غلام",
    "رسول",
    "نواز",
    "بشیر",
    "نذیر",
    "رشید",
    "خان",
    "بی بی",
    "فاطمہ",
    "زینب",
    "عبداللہ",
    "شریف",
    "یوسف",
    "حنیف",
    "ولد",
    "بنت",
    "زوجہ",
    "قوم",
    "ساکن",
    "موضع",
    "خسرہ",
    "کھیوٹ",
    "کھتونی",
    "انتقال",
    "وراثت",
    "حصہ",
    "کنال",
    "مرلہ",
    "سرسائی",
    "جمع بندی",
    "مالک",
    "مزارع",
    "رقبہ",
    "نمبر",
    "بقدر",
    "تحصیل",
    "ضلع",
    "پٹواری",
    "حلقہ",
    "جٹ",
    "آرائیں",
    "راجپوت",
    "اعوان",
    "گجر",
]
URDU_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
SHARE_FRACTIONS = ["1/2", "1/3", "1/4", "1/6", "1/8", "3/8", "2/3", "3/4", "5/12"]
HEIGHT_REFERENCE = "کھیوٹ محمد"
TEXT_HEIGHT_RANGE = (18, 32)

FONT_NAME_HINTS = ("nastaliq", "nastaleeq", "nastalique", "urdtype", "urdu")
FONT_DIRS = [
    Path(__file__).resolve().parents[1] / "assets" / "fonts",
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".fonts",
    Path("/Library/Fonts"),
]


@dataclass(frozen=True)
class SynthConfig:
    out_dir: Path
    seed: int = 1234
    tile_size: int = TILE_SIZE
    min_mask_ratio: float = 0.02
    max_mask_ratio: float = 0.30
    font_paths: tuple[str, ...] = ()
    clean_paths: tuple[str, ...] = ()
    texture_paths: tuple[str, ...] = ()
    text_height_range: tuple[int, int] = TEXT_HEIGHT_RANGE


@dataclass(frozen=True)
class Triplet:
    degraded: np.ndarray
    mask: np.ndarray
    clean: np.ndarray


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


def perlin_noise(shape: tuple[int, int], res: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Classic 2D gradient (Perlin) noise, roughly in [-0.7, 0.7]."""
    h, w = shape
    ry, rx = res
    ys = np.linspace(0, ry, h, endpoint=False)
    xs = np.linspace(0, rx, w, endpoint=False)
    y0 = ys.astype(int)[:, None]
    x0 = xs.astype(int)[None, :]
    fy = (ys - ys.astype(int))[:, None]
    fx = (xs - xs.astype(int))[None, :]

    angles = rng.uniform(0, 2 * np.pi, (ry + 1, rx + 1))
    grad_y, grad_x = np.sin(angles), np.cos(angles)

    def corner(dy: int, dx: int) -> np.ndarray:
        return grad_y[y0 + dy, x0 + dx] * (fy - dy) + grad_x[y0 + dy, x0 + dx] * (fx - dx)

    def fade(t: np.ndarray) -> np.ndarray:
        return t * t * t * (t * (t * 6 - 15) + 10)

    u, v = fade(fx), fade(fy)
    top = corner(0, 0) * (1 - u) + corner(0, 1) * u
    bottom = corner(1, 0) * (1 - u) + corner(1, 1) * u
    return top * (1 - v) + bottom * v


def fractal_noise(shape: tuple[int, int], base_res: int, octaves: int, rng: np.random.Generator) -> np.ndarray:
    noise = np.zeros(shape, dtype=np.float64)
    amplitude, total = 1.0, 0.0
    for octave in range(octaves):
        res = base_res * 2**octave
        noise += amplitude * perlin_noise(shape, (res, res), rng)
        total += amplitude
        amplitude *= 0.5
    return noise / total


# ---------------------------------------------------------------------------
# Clean ground truth
# ---------------------------------------------------------------------------


def discover_urdu_fonts(extra: Sequence[str] = ()) -> list[str]:
    fonts = [str(Path(p)) for p in extra if Path(p).is_file()]
    env_font = os.environ.get("MIRAS_URDU_FONT")
    if env_font and Path(env_font).is_file():
        fonts.append(env_font)
    for directory in FONT_DIRS:
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.suffix.lower() in {".ttf", ".otf"} and any(h in path.name.lower() for h in FONT_NAME_HINTS):
                fonts.append(str(path))
    return sorted(set(fonts))


@lru_cache(maxsize=64)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)


def random_token(rng: np.random.Generator) -> str:
    roll = rng.random()
    if roll < 0.7:
        return str(rng.choice(URDU_WORDS))
    if roll < 0.85:
        return str(rng.choice(SHARE_FRACTIONS)).translate(URDU_DIGITS)
    return str(int(rng.integers(1, 2500))).translate(URDU_DIGITS)


def _text_width(text: str, font: ImageFont.FreeTypeFont) -> int:
    left, _, right, _ = font.getbbox(text, direction="rtl", language="ur")
    return right - left


def random_line(rng: np.random.Generator, font: ImageFont.FreeTypeFont, max_width: int) -> str:
    words: list[str] = []
    for _ in range(12):
        candidate = " ".join([*words, random_token(rng)])
        if _text_width(candidate, font) > max_width:
            break
        words = candidate.split(" ")
    return " ".join(words) or random_token(rng)


@lru_cache(maxsize=16)
def _height_per_point(path: str) -> float:
    """Ink height of a reference word per font point; Nastaʿlīq fonts differ by ~2x at equal size."""
    font = _load_font(path, 100)
    _, top, _, bottom = font.getbbox(HEIGHT_REFERENCE, direction="rtl", language="ur")
    return (bottom - top) / 100.0


def render_text_tile(
    rng: np.random.Generator,
    font_paths: Sequence[str],
    size: int = TILE_SIZE,
    text_height_range: tuple[int, int] = TEXT_HEIGHT_RANGE,
) -> np.ndarray:
    """Anti-aliased grayscale Urdu tile (0 ink / 255 paper) with optional Jamabandi rules."""
    canvas = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(canvas)
    font_path = str(rng.choice(list(font_paths)))
    text_height = int(rng.integers(*text_height_range))
    font = _load_font(font_path, max(8, round(text_height / _height_per_point(font_path))))
    margin = int(rng.integers(6, 18))
    line_height = int(text_height * rng.uniform(1.3, 1.8))

    y = int(rng.integers(-text_height // 2, margin + 1))
    while y < size:
        line = random_line(rng, font, size - 2 * margin)
        style = {"font": font, "anchor": "ra", "direction": "rtl", "language": "ur"}
        overhang = draw.textbbox((size - margin, y), line, **style)[2] - (size - margin)
        draw.text((size - margin - max(0, overhang), y), line, fill=int(rng.integers(0, 40)), **style)
        y += line_height

    if rng.random() < 0.5:
        rule_width = int(rng.integers(1, 3))
        for x in rng.integers(20, size - 20, size=int(rng.integers(1, 3))):
            draw.line([(int(x), 0), (int(x), size)], fill=20, width=rule_width)
        if rng.random() < 0.6:
            for row in range(line_height, size, line_height):
                draw.line([(0, row - text_height // 4), (size, row - text_height // 4)], fill=20, width=rule_width)
    return np.asarray(canvas, dtype=np.uint8)


def _load_clean_ink(path: str) -> np.ndarray | None:
    """Real scan -> black ink on pure white (Otsu), so scanner grey and paper tone never count as ink."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return None
    _, ink = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(ink == 0) > 0.5:  # white text on dark background
        ink = 255 - ink
    return ink


def crop_clean_image(rng: np.random.Generator, clean_paths: Sequence[str], size: int = TILE_SIZE) -> np.ndarray:
    """A tile built from real clean Urdu images (handwritten lines such as UNHD / PUCIT, or pages).

    Line images are much shorter than a tile, so several random lines are stacked top to bottom like a register
    page, each scaled to a 45-95 px line height. Taller images (pages) are randomly cropped instead.
    """
    paths = list(clean_paths)
    tile = np.full((size, size), 255, dtype=np.uint8)
    y = int(rng.integers(0, 16))
    for _ in range(12):
        if y >= size - 20:
            break
        ink = _load_clean_ink(rng.choice(paths))
        if ink is None:
            continue
        h, w = ink.shape
        if h >= size:  # a page or block: random crop, done
            cy, cx = int(rng.integers(0, h - size + 1)), int(rng.integers(0, max(1, w - size + 1)))
            crop = ink[cy : cy + size, cx : cx + size]
            tile[: crop.shape[0], : crop.shape[1]] = crop
            return tile
        target_h = int(rng.integers(45, 96))
        scale = target_h / h
        line = cv2.resize(ink, (max(1, int(w * scale)), target_h), interpolation=cv2.INTER_AREA)
        line = np.where(line < 128, 0, 255).astype(np.uint8)
        lw = line.shape[1]
        if lw > size:
            cx = int(rng.integers(0, lw - size + 1))
            line, x = line[:, cx : cx + size], 0
        else:
            x = int(rng.integers(0, size - lw + 1))
        rows = min(target_h, size - y)
        region = tile[y : y + rows, x : x + line.shape[1]]
        np.minimum(region, line[:rows], out=region)
        y += target_h + int(rng.integers(2, 18))
    return tile


def binarize_ground_truth(gray: np.ndarray) -> np.ndarray:
    return np.where(gray < 128, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Aged paper and recoverable degradations
# ---------------------------------------------------------------------------


def aged_paper(rng: np.random.Generator, size: int, texture_paths: Sequence[str] = ()) -> np.ndarray:
    if texture_paths:
        texture = cv2.imread(str(rng.choice(list(texture_paths))), cv2.IMREAD_COLOR)
        if texture is not None and min(texture.shape[:2]) >= size:
            y = int(rng.integers(0, texture.shape[0] - size + 1))
            x = int(rng.integers(0, texture.shape[1] - size + 1))
            return texture[y : y + size, x : x + size].astype(np.float64)

    base = np.array([rng.uniform(140, 200), rng.uniform(180, 225), rng.uniform(205, 245)])
    blotch = fractal_noise((size, size), int(rng.integers(2, 5)), 4, rng)
    grain = rng.normal(0, rng.uniform(2, 6), (size, size))
    shade = 1.0 + 0.12 * blotch + grain / 255.0
    return np.clip(base[None, None, :] * shade[..., None], 0, 255)


def soft_region(rng: np.random.Generator, size: int, coverage: float) -> np.ndarray:
    """Smooth [0, 1] map that is high over roughly ``coverage`` of the tile."""
    noise = fractal_noise((size, size), int(rng.integers(1, 4)), 3, rng)
    threshold = np.quantile(noise, 1 - coverage)
    return np.clip((noise - threshold) / 0.15, 0, 1)


def ink_alpha(clean_gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ink opacity with localized fading (iron-gall loss) and blur."""
    alpha = (255.0 - clean_gray.astype(np.float64)) / 255.0
    fade_region = soft_region(rng, clean_gray.shape[0], rng.uniform(0.1, 0.5))
    alpha *= 1.0 - rng.uniform(0.3, 0.75) * fade_region
    blur_sigma = rng.uniform(0.6, 1.6)
    blurred = cv2.GaussianBlur(alpha, (0, 0), blur_sigma)
    blur_region = soft_region(rng, clean_gray.shape[0], rng.uniform(0.1, 0.4))
    return alpha * (1 - blur_region) + blurred * blur_region


def apply_stains(page: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = page.shape[0]
    for _ in range(int(rng.integers(0, 4))):
        stain_color = np.array([rng.uniform(40, 90), rng.uniform(80, 130), rng.uniform(120, 170)])
        region = soft_region(rng, size, rng.uniform(0.05, 0.35))
        ring = np.clip(cv2.Laplacian(region, cv2.CV_64F, ksize=5) * -0.5, 0, 1)
        strength = rng.uniform(0.15, 0.45)
        stained = cv2.addWeighted(
            page, 1 - strength, np.broadcast_to(stain_color, page.shape).astype(np.float64), strength, 0
        )
        weight = np.clip(region + ring, 0, 1)[..., None]
        page = page * (1 - weight) + stained * weight
    return page


def composite_ink(paper: np.ndarray, alpha: np.ndarray, ink_color: np.ndarray) -> np.ndarray:
    return paper * (1 - alpha[..., None]) + ink_color[None, None, :] * alpha[..., None]


# ---------------------------------------------------------------------------
# Destructive damage (goes into the mask)
# ---------------------------------------------------------------------------


def organic_hole(rng: np.random.Generator, size: int) -> np.ndarray:
    cy, cx = rng.uniform(0, size, 2)
    radius = rng.uniform(size * 0.05, size * 0.22)
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / radius
    field = (1 - dist) + 0.8 * fractal_noise((size, size), int(rng.integers(3, 7)), 3, rng)
    return (field > 0.35).astype(np.uint8)


def torn_border(rng: np.random.Generator, size: int) -> np.ndarray:
    steps = 32
    depth = rng.uniform(size * 0.05, size * 0.25) + np.cumsum(rng.normal(0, size * 0.015, steps + 1))
    depth = np.clip(depth, 2, size * 0.4)
    along = np.linspace(0, size, steps + 1)
    jagged = np.stack([along, depth], axis=1)
    polygon = np.vstack([[[0, 0]], jagged, [[size, 0]]]).astype(np.int32)

    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    return np.rot90(mask, int(rng.integers(0, 4))).copy()


def ink_blot(rng: np.random.Generator, size: int) -> np.ndarray:
    blot = organic_hole(rng, size)
    scale = rng.uniform(0.3, 0.7)
    small = cv2.resize(blot, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((size, size), dtype=np.uint8)
    y, x = (int(rng.integers(0, max(1, size - s + 1))) for s in small.shape)
    h, w = min(small.shape[0], size - y), min(small.shape[1], size - x)
    mask[y : y + h, x : x + w] = small[:h, :w]
    return mask


def random_damage_mask(rng: np.random.Generator, size: int, min_ratio: float, max_ratio: float) -> np.ndarray:
    best = np.zeros((size, size), dtype=np.uint8)
    for _ in range(20):
        mask = np.zeros((size, size), dtype=np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            kind = rng.choice(["hole", "tear", "blot"], p=[0.5, 0.25, 0.25])
            maker = {"hole": organic_hole, "tear": torn_border, "blot": ink_blot}[str(kind)]
            mask |= maker(rng, size)
        ratio = mask.mean()
        if min_ratio <= ratio <= max_ratio:
            return mask
        if ratio <= max_ratio and ratio > best.mean():
            best = mask
    return best


def fill_damage(page: np.ndarray, mask: np.ndarray, ink_color: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fill damaged pixels with what shows through: dark table, opaque ink, or a white backing sheet."""
    size = page.shape[0]
    backing = rng.choice(["dark", "ink", "bright"], p=[0.45, 0.25, 0.30])
    if backing == "dark":
        backdrop = rng.uniform(10, 70) + rng.normal(0, 6, (size, size, 3))
    elif backing == "ink":
        backdrop = ink_color[None, None, :] + rng.normal(0, 4, (size, size, 3))
    else:
        backdrop = rng.uniform(238, 255) + rng.normal(0, 2, (size, size, 3))
    edge = cv2.GaussianBlur(mask.astype(np.float64), (0, 0), 0.8)[..., None]
    hard = mask[..., None].astype(np.float64)
    weight = np.maximum(hard, edge)
    filled = page * (1 - weight) + backdrop * weight
    if backing == "bright":
        rim = cv2.dilate(mask, np.ones((3, 3), np.uint8)) - mask
        filled[rim > 0] *= rng.uniform(0.75, 0.9)
    return filled


# ---------------------------------------------------------------------------
# Triplet assembly
# ---------------------------------------------------------------------------


def make_triplet(rng: np.random.Generator, config: SynthConfig) -> Triplet:
    size = config.tile_size
    if config.clean_paths and (not config.font_paths or rng.random() < 0.5):
        clean_gray = crop_clean_image(rng, config.clean_paths, size)
    else:
        clean_gray = render_text_tile(rng, config.font_paths, size, config.text_height_range)
    clean = binarize_ground_truth(clean_gray)

    ink_color = rng.choice(
        [
            np.array([45.0, 55.0, 75.0]),
            np.array([70.0, 40.0, 30.0]),
            np.array([30.0, 30.0, 35.0]),
        ]
    ) + rng.normal(0, 6, 3)

    page = aged_paper(rng, size, config.texture_paths)
    if rng.random() < 0.4:
        ghost = (
            np.fliplr(render_text_tile(rng, config.font_paths, size, config.text_height_range))
            if config.font_paths
            else np.fliplr(clean_gray)
        )
        ghost_alpha = cv2.GaussianBlur((255.0 - ghost) / 255.0, (0, 0), 1.5) * rng.uniform(0.08, 0.22)
        page = composite_ink(page, ghost_alpha, ink_color)

    page = composite_ink(page, ink_alpha(clean_gray, rng), ink_color)
    page = apply_stains(page, rng)

    mask = random_damage_mask(rng, size, config.min_mask_ratio, config.max_mask_ratio)
    page = fill_damage(page, mask, ink_color, rng)

    page += rng.normal(0, rng.uniform(1, 5), page.shape)
    degraded = np.clip(page, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        quality = int(rng.integers(45, 90))
        _, encoded = cv2.imencode(".jpg", degraded, [cv2.IMWRITE_JPEG_QUALITY, quality])
        degraded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return Triplet(degraded=degraded, mask=mask.astype(np.uint8), clean=clean)


def generate_and_save(index: int, config: SynthConfig) -> float:
    rng = np.random.default_rng([config.seed, index])
    triplet = make_triplet(rng, config)
    name = f"{index:06d}.png"
    cv2.imwrite(str(config.out_dir / "degraded" / name), triplet.degraded)
    cv2.imwrite(str(config.out_dir / "mask" / name), triplet.mask * 255)
    cv2.imwrite(str(config.out_dir / "clean" / name), triplet.clean)
    return float(triplet.mask.mean())


def list_images(directory: Path | None) -> tuple[str, ...]:
    if directory is None:
        return ()
    return tuple(sorted(str(p) for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic degraded Urdu ledger tiles.")
    parser.add_argument("--num-samples", type=int, default=15000)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--font", action="append", default=[], help="Urdu font file (repeatable)")
    parser.add_argument("--clean-dir", type=Path, default=None, help="Real clean Urdu line/page images")
    parser.add_argument("--texture-dir", type=Path, default=None, help="Aged paper texture photos")
    parser.add_argument("--min-mask-ratio", type=float, default=0.02)
    parser.add_argument("--max-mask-ratio", type=float, default=0.30)
    args = parser.parse_args()

    fonts = tuple(discover_urdu_fonts(args.font))
    clean_paths = list_images(args.clean_dir)
    if not fonts and not clean_paths:
        raise SystemExit(
            "No Urdu font found. Pass --font <Nastaliq.ttf>, set MIRAS_URDU_FONT, "
            "drop fonts in ml_pipeline/assets/fonts/, or use --clean-dir."
        )

    config = SynthConfig(
        out_dir=args.out_dir,
        seed=args.seed,
        min_mask_ratio=args.min_mask_ratio,
        max_mask_ratio=args.max_mask_ratio,
        font_paths=fonts,
        clean_paths=clean_paths,
        texture_paths=list_images(args.texture_dir),
    )
    for sub in ("degraded", "mask", "clean"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    worker = partial(generate_and_save, config=config)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            ratios = list(pool.map(worker, range(args.num_samples), chunksize=64))
    else:
        ratios = [worker(i) for i in range(args.num_samples)]

    manifest = {
        **{
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(config).items()
            if k not in {"clean_paths", "texture_paths"}
        },
        "num_samples": args.num_samples,
        "num_clean_images": len(clean_paths),
        "num_textures": len(config.texture_paths),
        "mean_mask_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.num_samples} triplets to {args.out_dir} (mean mask ratio {manifest['mean_mask_ratio']:.3f})")


if __name__ == "__main__":
    main()
