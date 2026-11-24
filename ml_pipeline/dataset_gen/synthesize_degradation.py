"""Synthetic degradation generator for PConv U-Net training data.

Produces paired ``(Degraded_Tile, Damage_Mask, Clean_Ground_Truth)`` triplets (256x256):

* ``clean``    - ``uint8`` HxW, ``0`` = ink, ``255`` = paper (binarized ground truth).
* ``mask``     - ``uint8`` HxW, ``1`` = damaged / hole, ``0`` = intact (project-wide polarity).
* ``degraded`` - ``uint8`` HxWx3 BGR photo-like tile.

Degradations split into two groups on purpose:

* **Non-destructive** (outside the mask): aged paper, faded iron-gall ink, localized blur,
  tea/water stains, sensor noise, JPEG artifacts. Ink stays visible, so the pixel lock keeps it.
* **Destructive** (inside the mask): Perlin-noise holes, jagged torn edges (``cv2.fillPoly``),
  opaque ink blots. Strokes there are gone and must be reconstructed.

Clean text comes from ``--clean-dir`` (e.g. CLE / Ali000007 / NUST-UHWR page images) when given,
otherwise from a procedural cursive-stroke renderer so the script runs with no datasets.
Paper comes from ``--paper-dir`` when given, otherwise from a procedural aged-paper texture.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.vision_cleanup.damage_mask import (  # noqa: E402
    MASK_MARGIN_PX,
    MAX_MASK_RATIO,
    largest_damage_ratio,
    mask_ratio,
)

TILE_SIZE = 256
MAX_DAMAGE_RATIO = 0.25
MIN_DAMAGE_RATIO = 0.02
MIN_INK_RATIO = 0.02
MIN_INK_ALPHA = 0.4
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Sample:
    degraded: np.ndarray
    mask: np.ndarray
    clean: np.ndarray


# --------------------------------------------------------------------------- noise


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin_noise(shape: tuple[int, int], scale: float, rng: np.random.Generator) -> np.ndarray:
    """Single-octave 2D Perlin gradient noise, roughly in ``[-1, 1]``."""
    h, w = shape
    grid_h, grid_w = int(np.ceil(h / scale)) + 2, int(np.ceil(w / scale)) + 2
    angles = rng.uniform(0.0, 2.0 * np.pi, (grid_h, grid_w))
    grad_y, grad_x = np.sin(angles), np.cos(angles)

    ys, xs = np.arange(h) / scale, np.arange(w) / scale
    y0, x0 = ys.astype(int)[:, None], xs.astype(int)[None, :]
    fy, fx = (ys - np.floor(ys))[:, None], (xs - np.floor(xs))[None, :]

    def corner(dy: int, dx: int) -> np.ndarray:
        return grad_y[y0 + dy, x0 + dx] * (fy - dy) + grad_x[y0 + dy, x0 + dx] * (fx - dx)

    u, v = _fade(fx), _fade(fy)
    top = corner(0, 0) + u * (corner(0, 1) - corner(0, 0))
    bottom = corner(1, 0) + u * (corner(1, 1) - corner(1, 0))
    return np.sqrt(2.0) * (top + v * (bottom - top))


def fractal_noise(
    shape: tuple[int, int], scale: float, rng: np.random.Generator, octaves: int = 4, persistence: float = 0.5
) -> np.ndarray:
    """Multi-octave Perlin noise normalized to ``[0, 1]``."""
    total = np.zeros(shape, dtype=np.float64)
    amplitude = 1.0
    for octave in range(octaves):
        total += amplitude * perlin_noise(shape, max(1.0, scale / 2**octave), rng)
        amplitude *= persistence
    low, high = total.min(), total.max()
    return (total - low) / (high - low) if high > low else np.zeros(shape)


# --------------------------------------------------------------------------- sources


def list_images(directory: Path | None) -> list[Path]:
    if directory is None:
        return []
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def binarize_clean(gray: np.ndarray) -> np.ndarray:
    """Otsu-binarize a clean text image to 0 ink / 255 paper."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def random_crop(image: np.ndarray, size: int, rng: np.random.Generator, pad_value: int = 255) -> np.ndarray:
    h, w = image.shape[:2]
    if h < size or w < size:
        pad = ((0, max(0, size - h)), (0, max(0, size - w))) + ((0, 0),) * (image.ndim - 2)
        image = np.pad(image, pad, mode="constant", constant_values=pad_value)
        h, w = image.shape[:2]
    y = int(rng.integers(0, h - size + 1))
    x = int(rng.integers(0, w - size + 1))
    return image[y : y + size, x : x + size].copy()


def clean_tile_from_page(
    page_gray: np.ndarray, size: int, rng: np.random.Generator, attempts: int = 10
) -> np.ndarray:
    """Random binarized crop of a clean page, preferring crops that actually contain text."""
    binary = binarize_clean(page_gray)
    best = random_crop(binary, size, rng)
    for _ in range(attempts):
        if (best == 0).mean() >= MIN_INK_RATIO:
            break
        best = random_crop(binary, size, rng)
    return best


def _bezier(points: np.ndarray, steps: int = 24) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps)[:, None]
    p0, p1, p2, p3 = points
    curve = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3
    return np.round(curve).astype(np.int32)


def procedural_text_tile(size: int, rng: np.random.Generator) -> np.ndarray:
    """Nastaʿlīq-like cursive strokes with nuqtas and optional table rules (0 ink / 255 paper)."""
    tile = np.full((size, size), 255, dtype=np.uint8)
    line_gap = int(rng.integers(30, 46))
    stroke = int(rng.integers(2, 5))
    baseline = int(rng.integers(18, 30))
    while baseline < size + line_gap:
        x = size - int(rng.integers(0, 12))  # right-to-left writing
        while x > 0:
            width = int(rng.integers(12, 40))
            dip = float(rng.uniform(-6, 10))  # Nastaʿlīq ligatures slope down-left
            pts = np.array(
                [
                    [x, baseline - rng.uniform(0, 14)],
                    [x - width * 0.33, baseline + rng.uniform(-12, 6)],
                    [x - width * 0.66, baseline + rng.uniform(-6, 10)],
                    [x - width, baseline + dip],
                ]
            )
            cv2.polylines(tile, [_bezier(pts)], False, 0, stroke, cv2.LINE_AA)
            for _ in range(int(rng.integers(0, 4))):  # nuqtas above / below the stroke
                dx = int(x - rng.uniform(0, width))
                dy = int(baseline + rng.choice([-1, 1]) * rng.uniform(8, 16))
                cv2.circle(tile, (dx, dy), int(rng.integers(1, 3)) + stroke // 2, 0, -1, cv2.LINE_AA)
            x -= width + int(rng.integers(4, 16))
        baseline += line_gap

    if rng.random() < 0.5:  # Jamabandi table rules
        for _ in range(int(rng.integers(1, 3))):
            pos = int(rng.integers(0, size))
            if rng.random() < 0.5:
                cv2.line(tile, (0, pos), (size - 1, pos), 0, max(1, stroke - 1))
            else:
                cv2.line(tile, (pos, 0), (pos, size - 1), 0, max(1, stroke - 1))
    return binarize_clean(tile)


def procedural_paper(size: int, rng: np.random.Generator) -> np.ndarray:
    """Yellowed, mottled paper texture as float32 BGR in ``[0, 255]``."""
    base = np.array([rng.uniform(140, 200), rng.uniform(185, 225), rng.uniform(205, 240)])
    mottle = fractal_noise((size, size), rng.uniform(40, 120), rng, octaves=5) - 0.5
    grain = rng.normal(0.0, 4.0, (size, size))
    shade = mottle * rng.uniform(20, 45) + grain
    paper = base[None, None, :] + shade[..., None] * np.array([1.0, 0.9, 0.8])
    return np.clip(paper, 0, 255).astype(np.float32)


def paper_from_texture(texture: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    bgr = texture if texture.ndim == 3 else cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    return random_crop(bgr[..., :3], size, rng).astype(np.float32)


# --------------------------------------------------------------------------- degradations


def render_faded_ink(clean: np.ndarray, paper: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Composite clean ink onto paper with iron-gall fading and localized Gaussian blur."""
    size = clean.shape[0]
    ink = (clean == 0).astype(np.float32)
    if rng.random() < 0.3:  # ink bleed into paper fibres
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))

    fade_map = fractal_noise(clean.shape, rng.uniform(40, 110), rng).astype(np.float32)
    strength = rng.uniform(0.0, 1.0 - MIN_INK_ALPHA)
    alpha_field = 1.0 - strength * fade_map

    sharp = cv2.GaussianBlur(ink, (0, 0), rng.uniform(0.4, 0.8))
    blurry = cv2.GaussianBlur(ink, (0, 0), rng.uniform(1.0, 1.8))
    ink_soft = sharp * (1 - fade_map) + blurry * fade_map  # faded regions are also blurrier
    alpha = np.clip(ink_soft * alpha_field, 0.0, 1.0)[..., None]

    ink_color = np.array([rng.uniform(15, 55), rng.uniform(20, 55), rng.uniform(25, 75)], dtype=np.float32)
    canvas = np.broadcast_to(ink_color, (size, size, 3))
    return paper * (1 - alpha) + canvas * alpha


def add_stains(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Translucent tea/water stains with darker tide-line rims (ink remains legible)."""
    out = image.astype(np.float32)
    for _ in range(int(rng.integers(0, 3))):
        field = fractal_noise(image.shape[:2], rng.uniform(50, 140), rng)
        blob = (field > rng.uniform(0.55, 0.75)).astype(np.float32)
        if not blob.any():
            continue
        edge = cv2.morphologyEx(blob, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        soft = cv2.GaussianBlur(blob * 0.6 + edge * 0.4, (0, 0), 3.0)[..., None]
        stain_color = np.array([rng.uniform(40, 90), rng.uniform(80, 130), rng.uniform(120, 170)], np.float32)
        tinted = cv2.addWeighted(out, 0.55, np.broadcast_to(stain_color, out.shape).astype(np.float32), 0.45, 0)
        opacity = rng.uniform(0.3, 0.8)
        out = out * (1 - soft * opacity) + tinted * soft * opacity
    return out


def _backing_color(rng: np.random.Generator) -> np.ndarray:
    """Colour seen through a hole: dark shadow, bright table / next page, or wood."""
    choice = rng.integers(0, 3)
    if choice == 0:
        return rng.uniform(5, 50, 3).astype(np.float32)
    if choice == 1:
        return rng.uniform(215, 255, 3).astype(np.float32)
    return np.array([rng.uniform(30, 70), rng.uniform(60, 100), rng.uniform(90, 140)], np.float32)


def noise_hole(size: int, area: float, rng: np.random.Generator) -> np.ndarray:
    """Organic insect/burn hole: one connected Perlin blob of roughly ``area`` fraction."""
    field = fractal_noise((size, size), rng.uniform(30, 80), rng)
    cy, cx = rng.uniform(0.15, 0.85, 2) * size
    yy, xx = np.mgrid[0:size, 0:size]
    radial = 1.0 - np.hypot(yy - cy, xx - cx) / size
    score = 0.6 * field + 0.4 * radial
    region = (score >= np.quantile(score, 1.0 - area)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    if count <= 1:
        return region
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def edge_tear(size: int, area: float, rng: np.random.Generator) -> np.ndarray:
    """Jagged tear carved in from one tile edge via ``cv2.fillPoly``."""
    region = np.zeros((size, size), dtype=np.uint8)
    mean_depth = area * size
    n = int(rng.integers(12, 30))
    along = np.linspace(0, size - 1, n)
    jitter = perlin_noise((1, n), max(2.0, n / 4), rng).ravel()
    depth = np.clip(mean_depth * (1.0 + 0.8 * jitter), 1, size * 0.6)

    edge = int(rng.integers(0, 4))
    if edge == 0:  # top
        pts = [(a, d) for a, d in zip(along, depth)] + [(size - 1, 0), (0, 0)]
    elif edge == 1:  # bottom
        pts = [(a, size - 1 - d) for a, d in zip(along, depth)] + [(size - 1, size - 1), (0, size - 1)]
    elif edge == 2:  # left
        pts = [(d, a) for a, d in zip(along, depth)] + [(0, size - 1), (0, 0)]
    else:  # right
        pts = [(size - 1 - d, a) for a, d in zip(along, depth)] + [(size - 1, size - 1), (size - 1, 0)]
    cv2.fillPoly(region, [np.round(pts).astype(np.int32)], 1)
    return region


def ink_blot(size: int, area: float, rng: np.random.Generator) -> np.ndarray:
    """Opaque ink blot: a lumpy ellipse."""
    region = np.zeros((size, size), dtype=np.uint8)
    radius = np.sqrt(area * size * size / np.pi)
    center = tuple(int(v) for v in rng.uniform(0.15, 0.85, 2) * size)
    axes = (max(2, int(radius * rng.uniform(0.7, 1.3))), max(2, int(radius * rng.uniform(0.7, 1.3))))
    cv2.ellipse(region, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    lumps = fractal_noise((size, size), rng.uniform(8, 20), rng) > 0.5
    grown = cv2.dilate(region, np.ones((7, 7), np.uint8)).astype(bool) & lumps
    return (region.astype(bool) | grown).astype(np.uint8)


def carve_damage(
    image: np.ndarray, rng: np.random.Generator, max_damage_ratio: float = MAX_DAMAGE_RATIO
) -> tuple[np.ndarray, np.ndarray]:
    """Destroy regions of ``image`` and return ``(damaged_image, mask)`` with mask ``1`` = destroyed."""
    size = image.shape[0]
    out = image.copy()
    mask = np.zeros((size, size), dtype=np.uint8)
    budget = rng.uniform(MIN_DAMAGE_RATIO, max_damage_ratio)
    events = int(rng.integers(1, 4))
    for _ in range(events):
        area = budget / events
        kind = rng.choice(["hole", "tear", "blot"], p=[0.5, 0.3, 0.2])
        if kind == "hole":
            region, color = noise_hole(size, area, rng), _backing_color(rng)
        elif kind == "tear":
            region, color = edge_tear(size, area, rng), _backing_color(rng)
        else:
            region = ink_blot(size, area, rng)
            color = np.array([rng.uniform(10, 40), rng.uniform(10, 40), rng.uniform(15, 50)], np.float32)
        if not region.any():
            continue
        # Darkened, frayed paper fibres just outside a hole/tear rim (intact but discoloured).
        rim = cv2.dilate(region, np.ones((5, 5), np.uint8)) & (1 - region)
        out[rim.astype(bool)] *= rng.uniform(0.75, 0.95)
        out[region.astype(bool)] = color
        mask |= region
    return out, mask


def finish_capture(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sensor noise + optional JPEG compression, returning ``uint8`` BGR."""
    noisy = image + rng.normal(0.0, rng.uniform(1.0, 5.0), image.shape)
    out = np.clip(noisy, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


# --------------------------------------------------------------------------- sample


def generate_sample(
    rng: np.random.Generator,
    clean_pages: list[Path] | None = None,
    paper_textures: list[Path] | None = None,
    tile_size: int = TILE_SIZE,
    max_damage_ratio: float = MAX_DAMAGE_RATIO,
    margin_px: int = MASK_MARGIN_PX,
    max_attempts: int = 8,
) -> Sample:
    """Build one triplet. Resamples damage until the largest region passes the lockout limit."""
    clean = None
    if clean_pages:
        page = cv2.imread(str(clean_pages[int(rng.integers(len(clean_pages)))]), cv2.IMREAD_GRAYSCALE)
        if page is not None:
            clean = clean_tile_from_page(page, tile_size, rng)
    if clean is None:
        clean = procedural_text_tile(tile_size, rng)

    paper = None
    if paper_textures:
        texture = cv2.imread(str(paper_textures[int(rng.integers(len(paper_textures)))]), cv2.IMREAD_COLOR)
        if texture is not None:
            paper = paper_from_texture(texture, tile_size, rng)
    if paper is None:
        paper = procedural_paper(tile_size, rng)

    aged = add_stains(render_faded_ink(clean, paper, rng), rng)
    for _ in range(max_attempts):
        damaged, mask = carve_damage(aged, rng, max_damage_ratio)
        if margin_px > 0:  # match the inference-time safety margin in damage_mask.py
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1,) * 2))
        if largest_damage_ratio(mask) <= MAX_MASK_RATIO:
            break
    return Sample(degraded=finish_capture(damaged, rng), mask=mask, clean=clean)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic degraded Urdu tile triplets.")
    parser.add_argument("--num-samples", type=int, default=15000)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--clean-dir", type=Path, default=None, help="Clean Urdu text page images")
    parser.add_argument("--paper-dir", type=Path, default=None, help="Aged paper texture images")
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--max-damage-ratio", type=float, default=MAX_DAMAGE_RATIO)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    clean_pages = list_images(args.clean_dir)
    papers = list_images(args.paper_dir)
    if args.clean_dir and not clean_pages:
        raise SystemExit(f"No images found in {args.clean_dir}")
    print(f"Clean source: {len(clean_pages)} pages" if clean_pages else "Clean source: procedural strokes")
    print(f"Paper source: {len(papers)} textures" if papers else "Paper source: procedural texture")

    dirs = {name: args.out_dir / name for name in ("degraded", "mask", "clean")}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    with open(args.out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "mask_ratio", "largest_region_ratio"])
        for index in range(args.num_samples):
            rng = np.random.default_rng([args.seed, index])
            sample = generate_sample(rng, clean_pages, papers, args.tile_size, args.max_damage_ratio)
            name = f"{index:06d}.png"
            cv2.imwrite(str(dirs["degraded"] / name), sample.degraded)
            cv2.imwrite(str(dirs["mask"] / name), sample.mask * 255)  # load back with `> 127`
            cv2.imwrite(str(dirs["clean"] / name), sample.clean)
            writer.writerow([name, f"{mask_ratio(sample.mask):.4f}", f"{largest_damage_ratio(sample.mask):.4f}"])
            if (index + 1) % 1000 == 0:
                print(f"{index + 1}/{args.num_samples}")
    print(f"Wrote {args.num_samples} triplets to {args.out_dir}")


if __name__ == "__main__":
    main()
