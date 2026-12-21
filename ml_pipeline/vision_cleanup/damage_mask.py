"""Morphological damage-mask extraction (tears, insect/burn holes, ink blots).

Mask polarity is fixed project-wide: ``1`` = damaged / hole, ``0`` = intact.

Strategy: threshold dark pixels against the global paper brightness (not Sauvola, whose
local window shatters large uniform holes into speckle), estimate a robust upper pen-stroke
width from the distance transform, then morphologically open the dark layer with an
elliptical element several strokes wide. Nastaʿlīq strokes, bold ligatures and nuqtas vanish;
only thick non-stroke blobs survive. Those blobs are filtered by area and eccentricity (to drop
long straight table rules) and by edge sharpness, then dilated by a safety margin so the inpainting
model sees the full damaged boundary. Tears, holes and blots have sharp edges; a book-fold shadow or
a tea stain that CLAHE did not fully flatten darkens gradually, so a dark blob whose boundary is soft
is lighting, not damage (holes found by colour on a white backing are exempt: their edge is chroma, not
brightness), and is left to the binarization (masking it made the model redraw good ink).

Holes that reveal a white backing sheet are found separately on colour input: aged paper is
tinted (non-zero LAB chroma) while the backing is neutral and lighter than the paper. On an
untinted page the two are indistinguishable, so bright-hole detection is skipped there; pass
such holes in via ``extra_mask``.

Defaults were tuned on synthetic triplets against ground-truth masks.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

DEFAULT_STROKE_WIDTH = 4.0
DARK_RATIO = 0.55
PAPER_PERCENTILE = 90
STROKE_PERCENTILE = 90
BLOT_WIDTH_FACTOR = 3.0
MIN_BLOB_AREA = 100
MAX_ECCENTRICITY = 0.995
RULE_THICKNESS_CV = 0.15
RULE_THICKNESS_ABS_PX = 1.0
MASK_MARGIN_PX = 3
MAX_MASK_RATIO = float(os.environ.get("MAX_MASK_RATIO", "0.35"))
MIN_PAPER_CHROMA = 6.0
BRIGHT_LIGHTNESS_MARGIN = 4.0
BRIGHT_CHROMA_RATIO = 0.7
BRIGHT_OPEN_PX = 7
MIN_EDGE_CONTRAST = 8.0  # grey levels per pixel at a blob's boundary; fold shadows measure ~4, holes ~20


def _ellipse(diameter: int) -> np.ndarray:
    diameter = max(3, diameter | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def dark_layer(page: np.ndarray, dark_ratio: float = DARK_RATIO, ignore: np.ndarray | None = None) -> np.ndarray:
    """Grayscale/BGR/binary page -> indicator of pixels much darker than the paper (1 dark / 0 paper).

    ``ignore`` marks pixels (e.g. bright backing) excluded when estimating the paper level.
    """
    gray = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    sample = gray if ignore is None or ignore.all() else gray[ignore == 0]
    paper_level = float(np.percentile(sample, PAPER_PERCENTILE))
    return (gray < paper_level * dark_ratio).astype(np.uint8)


def bright_hole_layer(
    page: np.ndarray,
    lightness_margin: float = BRIGHT_LIGHTNESS_MARGIN,
    chroma_ratio: float = BRIGHT_CHROMA_RATIO,
    open_px: int = BRIGHT_OPEN_PX,
) -> np.ndarray:
    """BGR page -> indicator of neutral white regions lighter than the tinted paper (holes on a white backing)."""
    if page.ndim != 3:
        return np.zeros(page.shape[:2], dtype=np.uint8)
    lab = cv2.cvtColor(page, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)

    light = lightness >= np.median(lightness)
    tinted = light & (chroma >= 0.5 * np.percentile(chroma[light], 75))
    if not tinted.any():
        return np.zeros(page.shape[:2], dtype=np.uint8)
    paper_chroma = float(np.median(chroma[tinted]))
    if paper_chroma < MIN_PAPER_CHROMA:
        return np.zeros(page.shape[:2], dtype=np.uint8)
    paper_lightness = float(np.median(lightness[tinted]))

    bright = (lightness >= paper_lightness + lightness_margin) & (chroma <= paper_chroma * chroma_ratio)
    return cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(open_px))


def estimate_stroke_width(
    page: np.ndarray, percentile: float = STROKE_PERCENTILE, default: float = DEFAULT_STROKE_WIDTH
) -> float:
    """Upper-percentile stroke width in pixels, measured along the medial ridges of dark pixels."""
    dark = dark_layer(page)
    if dark.sum() < 50:
        return default
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)))
    values = dist[ridge]
    if values.size == 0:
        return default
    # Distance to the nearest paper pixel counts the centre pixel once: width = 2d - 1.
    return float(max(1.0, 2.0 * np.percentile(values, percentile) - 1.0))


def _eccentricity(component: np.ndarray) -> float:
    moments = cv2.moments(component, binaryImage=True)
    if moments["m00"] == 0:
        return 0.0
    mu20 = moments["mu20"] / moments["m00"]
    mu02 = moments["mu02"] / moments["m00"]
    mu11 = moments["mu11"] / moments["m00"]
    common = np.sqrt(4 * mu11**2 + (mu20 - mu02) ** 2)
    major = (mu20 + mu02 + common) / 2
    minor = (mu20 + mu02 - common) / 2
    if major <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, 1.0 - minor / major)))


def edge_contrast_map(page: np.ndarray) -> np.ndarray:
    """Per-pixel local edge strength (grey levels / px), maxed over a 7 px window so a boundary traced a few
    pixels inside a ragged edge still sees the edge."""
    gray = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gy, gx = np.gradient(gray)
    return cv2.dilate(np.hypot(gx, gy), np.ones((7, 7), np.uint8))


def _has_soft_edge(component: np.ndarray, contrast: np.ndarray, min_contrast: float) -> bool:
    boundary = component - cv2.erode(component, np.ones((3, 3), np.uint8))
    values = contrast[boundary > 0]
    return bool(values.size) and float(np.median(values)) < min_contrast


def _is_ruled_line(component: np.ndarray, max_eccentricity: float) -> bool:
    """Straight table rule: elongated with near-constant thickness. Jagged torn edges vary a lot."""
    if _eccentricity(component) <= max_eccentricity:
        return False
    axis = 0 if component.shape[1] >= component.shape[0] else 1
    thickness = component.sum(axis=axis)
    thickness = thickness[thickness > 0]
    # A thin rule on an old scan wobbles by a pixel along its length: for a 3 px rule that is ~30 %, so the
    # relative test alone rejects real rules (seen on the 1905 Punjab report tables). Allow 1 px absolute.
    return bool(thickness.std() <= max(RULE_THICKNESS_CV * thickness.mean(), RULE_THICKNESS_ABS_PX))


def extract_damage_mask(
    page: np.ndarray,
    stroke_width: float | None = None,
    dark_ratio: float = DARK_RATIO,
    blot_width_factor: float = BLOT_WIDTH_FACTOR,
    min_blob_area: int = MIN_BLOB_AREA,
    max_eccentricity: float = MAX_ECCENTRICITY,
    margin_px: int = MASK_MARGIN_PX,
    extra_mask: np.ndarray | None = None,
    min_edge_contrast: float = MIN_EDGE_CONTRAST,
) -> np.ndarray:
    """Return a ``uint8`` mask with ``1`` on tears/holes/blots and ``0`` elsewhere.

    ``page`` should be the illumination-normalized image. BGR input additionally enables
    white-backing hole detection; a Sauvola binary works but misses large uniform holes.
    """
    bright = bright_hole_layer(page)
    width = stroke_width if stroke_width is not None else estimate_stroke_width(page)
    dark = dark_layer(page, dark_ratio, ignore=bright)

    blobs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ellipse(int(np.ceil(width * blot_width_factor))))
    blobs |= bright
    blobs = cv2.morphologyEx(blobs, cv2.MORPH_CLOSE, _ellipse(int(np.ceil(width))))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    contrast = edge_contrast_map(page) if count > 1 and min_edge_contrast > 0 else None
    mask = np.zeros_like(dark)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < min_blob_area:
            continue
        x, y, w, h = (stats[label, i] for i in range(4))
        component = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
        if _is_ruled_line(component, max_eccentricity):
            continue
        is_backing_hole = bright[y : y + h, x : x + w][component > 0].mean() > 0.5  # found by colour, not darkness
        if contrast is not None and not is_backing_hole:
            # 1 px border so the boundary of a blob touching the image edge is measured too
            window = contrast[max(0, y - 1) : y + h + 1, max(0, x - 1) : x + w + 1]
            padded = np.zeros(window.shape, np.uint8)
            padded[y - max(0, y - 1) : y - max(0, y - 1) + h, x - max(0, x - 1) : x - max(0, x - 1) + w] = component
            if _has_soft_edge(padded, window, min_edge_contrast):
                continue
        mask[y : y + h, x : x + w] |= component

    if extra_mask is not None:
        mask |= (extra_mask > 0).astype(np.uint8)
    if margin_px > 0 and mask.any():
        mask = cv2.dilate(mask, _ellipse(2 * margin_px + 1))
    return mask


def mask_ratio(mask: np.ndarray) -> float:
    return float((mask > 0).mean()) if mask.size else 0.0


def largest_damage_ratio(mask: np.ndarray) -> float:
    """Area of the largest contiguous damaged region as a fraction of the whole tile."""
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max() / mask.size)


def requires_manual_entry(mask: np.ndarray, max_ratio: float = MAX_MASK_RATIO) -> bool:
    """Large-tear lockout: too little surviving context to reconstruct safely."""
    return largest_damage_ratio(mask) > max_ratio


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a binary damage mask from a normalized page.")
    parser.add_argument("page", type=Path, help="Illumination-normalized page (e.g. *_normalized.png)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    page = cv2.imread(str(args.page), cv2.IMREAD_COLOR)
    if page is None:
        raise SystemExit(f"Could not read image: {args.page}")

    mask = extract_damage_mask(page)
    out = args.out or args.page.with_name(f"{args.page.stem}_mask.png")
    cv2.imwrite(str(out), mask * 255)
    print(f"Mask ratio: {mask_ratio(mask):.4f}  largest region: {largest_damage_ratio(mask):.4f}")


if __name__ == "__main__":
    main()
