"""Overlapping 256x256 tile slicer and stitcher (stride 192).

Pages smaller than one tile are padded with paper white. The last row/column of tiles is
snapped to the page edge so every pixel is covered without extra padding.

Damage masks must go through ``slice_mask_tiles`` / ``stitch_mask_tiles``: they pad with ``0``
(intact) instead of paper white, which would otherwise read as damage, and stitch by union.

After stitching inpainted tiles, always call ``apply_pixel_lock`` on the full page so every
``mask == 0`` pixel is the original cleaned pixel, regardless of how tiles were blended.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TILE_SIZE = 256
STRIDE = 192
PAPER_WHITE = 255


@dataclass(frozen=True)
class Tile:
    y: int
    x: int
    data: np.ndarray


def tile_starts(length: int, tile_size: int = TILE_SIZE, stride: int = STRIDE) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def pad_to_tile(image: np.ndarray, tile_size: int = TILE_SIZE, value: int = PAPER_WHITE) -> np.ndarray:
    pad_h = max(0, tile_size - image.shape[0])
    pad_w = max(0, tile_size - image.shape[1])
    if pad_h == 0 and pad_w == 0:
        return image
    pad = ((0, pad_h), (0, pad_w)) + ((0, 0),) * (image.ndim - 2)
    return np.pad(image, pad, mode="constant", constant_values=value)


def slice_tiles(
    image: np.ndarray, tile_size: int = TILE_SIZE, stride: int = STRIDE, pad_value: int = PAPER_WHITE
) -> list[Tile]:
    padded = pad_to_tile(image, tile_size, pad_value)
    return [
        Tile(y=y, x=x, data=padded[y : y + tile_size, x : x + tile_size].copy())
        for y in tile_starts(padded.shape[0], tile_size, stride)
        for x in tile_starts(padded.shape[1], tile_size, stride)
    ]


def stitch_tiles(tiles: list[Tile], output_shape: tuple[int, ...]) -> np.ndarray:
    """Average overlapping tiles back into a page cropped to ``output_shape``."""
    if not tiles:
        raise ValueError("No tiles to stitch")
    tile_h, tile_w = tiles[0].data.shape[:2]
    full_h = max(output_shape[0], max(t.y for t in tiles) + tile_h)
    full_w = max(output_shape[1], max(t.x for t in tiles) + tile_w)
    channels = tiles[0].data.shape[2:]

    total = np.zeros((full_h, full_w, *channels), dtype=np.float64)
    weight = np.zeros((full_h, full_w) + (1,) * len(channels), dtype=np.float64)
    for tile in tiles:
        total[tile.y : tile.y + tile_h, tile.x : tile.x + tile_w] += tile.data
        weight[tile.y : tile.y + tile_h, tile.x : tile.x + tile_w] += 1.0

    stitched = (total / np.maximum(weight, 1.0))[: output_shape[0], : output_shape[1]]
    if np.issubdtype(tiles[0].data.dtype, np.integer):
        return np.clip(np.rint(stitched), 0, np.iinfo(tiles[0].data.dtype).max).astype(tiles[0].data.dtype)
    return stitched.astype(tiles[0].data.dtype)


def slice_mask_tiles(mask: np.ndarray, tile_size: int = TILE_SIZE, stride: int = STRIDE) -> list[Tile]:
    """Slice a damage mask (1 = damaged). Padding is ``0`` so padded area never counts as damage."""
    return slice_tiles(mask, tile_size, stride, pad_value=0)


def stitch_mask_tiles(tiles: list[Tile], output_shape: tuple[int, ...]) -> np.ndarray:
    """Union overlapping mask tiles: a pixel is damaged if any tile marks it damaged."""
    if not tiles:
        raise ValueError("No tiles to stitch")
    tile_h, tile_w = tiles[0].data.shape[:2]
    full_h = max(output_shape[0], max(t.y for t in tiles) + tile_h)
    full_w = max(output_shape[1], max(t.x for t in tiles) + tile_w)
    out = np.zeros((full_h, full_w), dtype=np.uint8)
    for tile in tiles:
        region = out[tile.y : tile.y + tile_h, tile.x : tile.x + tile_w]
        np.maximum(region, (tile.data > 0).astype(np.uint8), out=region)
    return out[: output_shape[0], : output_shape[1]]


def apply_pixel_lock(restored: np.ndarray, original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-silent-hallucination guarantee: keep ``restored`` only where ``mask == 1``."""
    if restored.shape != original.shape:
        raise ValueError(f"Shape mismatch: restored {restored.shape} vs original {original.shape}")
    if mask.shape != original.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image {original.shape[:2]}")
    damaged = (mask == 1).reshape(mask.shape + (1,) * (original.ndim - 2))
    return np.where(damaged, restored, original).astype(original.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice a page image into overlapping tiles.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/tiles"))
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--stride", type=int, default=STRIDE)
    args = parser.parse_args()

    image = cv2.imread(str(args.input), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SystemExit(f"Could not read image: {args.input}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tiles = slice_tiles(image, args.tile_size, args.stride)
    for tile in tiles:
        cv2.imwrite(str(args.out_dir / f"{args.input.stem}_y{tile.y:05d}_x{tile.x:05d}.png"), tile.data)
    print(f"Wrote {len(tiles)} tiles to {args.out_dir}")


if __name__ == "__main__":
    main()
