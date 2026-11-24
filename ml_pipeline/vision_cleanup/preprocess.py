"""Stage 1 geometry & photometric cleanup for Patwari register photos.

Pipeline: 4-point perspective dewarp -> LAB-CLAHE illumination normalization
-> Sauvola local adaptive binarization.

All arrays are ``uint8``. Binarized output uses ``0`` for ink and ``255`` for paper.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

SAUVOLA_WINDOW = 25
SAUVOLA_K = 0.2
SAUVOLA_R = 128
MIN_PAGE_AREA_RATIO = 0.2


@dataclass(frozen=True)
class CleanupResult:
    dewarped: np.ndarray
    normalized: np.ndarray
    binary: np.ndarray
    corners: np.ndarray | None


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return corners ordered top-left, top-right, bottom-right, bottom-left."""
    pts = points.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(sums)], pts[np.argmin(diffs)], pts[np.argmax(sums)], pts[np.argmax(diffs)]],
        dtype=np.float32,
    )


def find_page_corners(image: np.ndarray, min_area_ratio: float = MIN_PAGE_AREA_RATIO) -> np.ndarray | None:
    """Detect the four outer corners of the register sheet, or ``None`` if not found."""
    gray = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * gray.shape[0] * gray.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(contour) < min_area:
            break
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx)
    return None


def warp_to_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def dewarp(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Flatten a tilted page capture. Returns the input unchanged when no page border is found."""
    corners = find_page_corners(image)
    if corners is None:
        return image.copy(), None
    return warp_to_corners(image, corners), corners


def normalize_illumination(
    image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply CLAHE on the LAB lightness channel only, neutralizing book-fold shadows."""
    lab = cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sauvola_binarize(
    image: np.ndarray, window_size: int = SAUVOLA_WINDOW, k: float = SAUVOLA_K, r: float = SAUVOLA_R
) -> np.ndarray:
    """Threshold with T(x,y) = m(x,y) * [1 + k * (s(x,y)/R - 1)]. Ink -> 0, paper -> 255."""
    gray = image if image.ndim == 2 else cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2GRAY)
    threshold = threshold_sauvola(gray, window_size=window_size, k=k, r=r)
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def preprocess_page(image: np.ndarray, apply_dewarp: bool = True) -> CleanupResult:
    bgr = to_bgr(image)
    dewarped, corners = dewarp(bgr) if apply_dewarp else (bgr.copy(), None)
    normalized = normalize_illumination(dewarped)
    binary = sauvola_binarize(normalized)
    return CleanupResult(dewarped=dewarped, normalized=normalized, binary=binary, corners=corners)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dewarp, normalize and binarize a register page photo.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/cleanup"))
    parser.add_argument("--no-dewarp", action="store_true")
    args = parser.parse_args()

    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.input}")

    result = preprocess_page(image, apply_dewarp=not args.no_dewarp)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    cv2.imwrite(str(args.out_dir / f"{stem}_dewarped.png"), result.dewarped)
    cv2.imwrite(str(args.out_dir / f"{stem}_normalized.png"), result.normalized)
    cv2.imwrite(str(args.out_dir / f"{stem}_binary.png"), result.binary)
    print(f"Page corners: {'not found' if result.corners is None else result.corners.tolist()}")


if __name__ == "__main__":
    main()
