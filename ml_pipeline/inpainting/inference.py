"""Page-level inference with the non-negotiable safety rules built in.

``restore_page`` runs: tile (256, stride 192) -> per-tile large-tear lockout -> PConv U-Net ->
stitch -> re-binarize -> **pixel lock on the whole page** (``mask == 0`` pixels are the original
cleaned binary, verbatim).

Locked-out tiles (largest contiguous damage > ``MAX_MASK_RATIO``) are **not** inpainted: their
damaged pixels keep the cleaned binary as-is and the tile is reported so the backend can emit
``[ILLEGIBLE — MANUAL ENTRY REQUIRED]`` for every field it touches.

The backend (``backend/app/services/inference.py``) is expected to wrap this module.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.dataset_gen.patch_slicer import (  # noqa: E402
    STRIDE,
    TILE_SIZE,
    Tile,
    apply_pixel_lock,
    slice_mask_tiles,
    slice_tiles,
    stitch_tiles,
)
from ml_pipeline.inpainting.dataset import build_model_input, to_input_tensor  # noqa: E402
from ml_pipeline.inpainting.pconv_unet import PConvConfig, PConvUNet  # noqa: E402
from ml_pipeline.vision_cleanup.damage_mask import MAX_MASK_RATIO, requires_manual_entry  # noqa: E402


@dataclass
class RestorationResult:
    restored: np.ndarray  # uint8 binary page, 0 ink / 255 paper
    mask: np.ndarray  # uint8, 1 = damaged
    reconstructed: np.ndarray  # uint8, 1 = pixel actually produced by the model (amber in the UI)
    locked_tiles: list[tuple[int, int]] = field(default_factory=list)  # (y, x) of manual-entry tiles


def load_model(path: Path | str, device: str | torch.device = "cpu") -> PConvUNet:
    state = torch.load(path, map_location=device, weights_only=True)
    model = PConvUNet(PConvConfig(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def _predict(model: PConvUNet, inputs: list[torch.Tensor], holes: list[np.ndarray], device, batch_size: int):
    outputs: list[np.ndarray] = []
    for start in range(0, len(inputs), batch_size):
        x = torch.stack(inputs[start : start + batch_size]).to(device)
        h = torch.from_numpy(np.stack(holes[start : start + batch_size]).astype(np.float32))[:, None].to(device)
        outputs.extend(model(x, h)[:, 0].float().cpu().numpy())
    return outputs


def restore_page(
    model: PConvUNet,
    degraded_bgr: np.ndarray,
    mask: np.ndarray,
    binary: np.ndarray | None = None,
    max_mask_ratio: float = MAX_MASK_RATIO,
    batch_size: int = 8,
) -> RestorationResult:
    """Restore an already dewarped page. ``mask`` is 1 = damaged, same H×W as the page."""
    page_binary, page_gray = build_model_input(degraded_bgr)
    binary = page_binary if binary is None else binary
    if mask.shape != binary.shape:
        raise ValueError(f"mask {mask.shape} does not match page {binary.shape}")
    mask = (mask > 0).astype(np.uint8)
    device = next(model.parameters()).device

    bin_tiles = slice_tiles(binary, TILE_SIZE, STRIDE)
    gray_tiles = slice_tiles(page_gray, TILE_SIZE, STRIDE)
    mask_tiles = slice_mask_tiles(mask, TILE_SIZE, STRIDE)

    locked, run_idx = [], []
    for i, m in enumerate(mask_tiles):
        if not m.data.any():
            continue
        if requires_manual_entry(m.data, max_mask_ratio):
            locked.append((m.y, m.x))
        else:
            run_idx.append(i)

    preds = _predict(
        model,
        [to_input_tensor(bin_tiles[i].data, gray_tiles[i].data) for i in run_idx],
        [mask_tiles[i].data for i in run_idx],
        device,
        batch_size,
    )
    out_tiles = [Tile(t.y, t.x, t.data.astype(np.float32) / 255.0) for t in bin_tiles]
    for i, pred in zip(run_idx, preds, strict=False):
        out_tiles[i] = Tile(out_tiles[i].y, out_tiles[i].x, pred.astype(np.float32))

    stitched = stitch_tiles(out_tiles, binary.shape)
    restored_binary = np.where(stitched >= 0.5, 255, 0).astype(np.uint8)

    # Pixels the model may change: damaged AND inside a tile that was not locked out.
    reconstructable = np.zeros_like(mask)
    for i in run_idx:
        t = mask_tiles[i]
        h, w = min(TILE_SIZE, mask.shape[0] - t.y), min(TILE_SIZE, mask.shape[1] - t.x)
        reconstructable[t.y : t.y + h, t.x : t.x + w] = 1
    for y, x in locked:
        reconstructable[y : y + TILE_SIZE, x : x + TILE_SIZE] = 0
    reconstructed = (mask & reconstructable).astype(np.uint8)

    final = apply_pixel_lock(restored_binary, binary, reconstructed)
    return RestorationResult(restored=final, mask=mask, reconstructed=reconstructed, locked_tiles=locked)


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore a dewarped page with a trained PConv U-Net.")
    parser.add_argument("page", type=Path, help="Dewarped page photo (BGR)")
    parser.add_argument("mask", type=Path, help="Damage mask PNG (non-zero = damaged)")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    page = cv2.imread(str(args.page), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    if page is None or mask is None:
        raise SystemExit("Could not read page or mask")
    result = restore_page(load_model(args.weights, args.device), page, (mask > 127).astype(np.uint8))
    out = args.out or args.page.with_name(f"{args.page.stem}_restored.png")
    cv2.imwrite(str(out), result.restored)
    print(f"Wrote {out}; reconstructed px={int(result.reconstructed.sum())}; locked tiles={result.locked_tiles}")


if __name__ == "__main__":
    main()
