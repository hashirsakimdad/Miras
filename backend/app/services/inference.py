"""Page pipeline: cleanup -> damage mask -> PConv U-Net inpainting -> stitch, wrapping ``ml_pipeline``.

Without trained weights (``MODEL_WEIGHTS_PATH`` unset or missing) nothing is reconstructed: the restored page is the
cleaned binary, and every damaged region counts as *unrestored*, so the OCR step marks the cells it touches
``[ILLEGIBLE — MANUAL ENTRY REQUIRED]``. The system never guesses.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.dataset_gen.patch_slicer import TILE_SIZE
from ml_pipeline.vision_cleanup.damage_mask import extract_damage_mask, mask_ratio
from ml_pipeline.vision_cleanup.preprocess import preprocess_page

log = logging.getLogger(__name__)

AMBER_BGR = (0, 191, 255)
RED_BGR = (40, 40, 220)
OVERLAY_ALPHA = 0.55


@dataclass
class PageArtifacts:
    dewarped: np.ndarray  # BGR
    binary: np.ndarray  # cleaned Sauvola binary, 0 ink / 255 paper
    mask: np.ndarray  # 1 = damaged
    restored: np.ndarray  # 0 ink / 255 paper, pixel-locked
    reconstructed: np.ndarray  # 1 = pixel produced by the model (amber)
    unrestored: np.ndarray  # 1 = damaged and NOT reconstructed (locked tile or no model) -> manual entry
    locked_tiles: list[tuple[int, int]] = field(default_factory=list)
    model_used: bool = False

    @property
    def mask_ratio(self) -> float:
        return mask_ratio(self.mask)


def render_overlay(art: PageArtifacts) -> np.ndarray:
    """Restored page with amber on model-reconstructed pixels and red on unrestored damage."""
    base = cv2.cvtColor(art.restored, cv2.COLOR_GRAY2BGR)
    out = base.copy()
    for layer, color in ((art.reconstructed, AMBER_BGR), (art.unrestored, RED_BGR)):
        sel = layer.astype(bool)
        if sel.any():
            tint = np.empty_like(base)
            tint[:] = color
            out[sel] = cv2.addWeighted(base, 1 - OVERLAY_ALPHA, tint, OVERLAY_ALPHA, 0)[sel]
    return out


class RestorationService:
    def __init__(self, weights_path: Path | None, device: str = "cpu", max_mask_ratio: float = 0.35) -> None:
        self.max_mask_ratio = max_mask_ratio
        self.device = device
        self.model = None
        if weights_path and Path(weights_path).exists():
            from ml_pipeline.inpainting.inference import load_model

            self.model = load_model(weights_path, device)
            log.info("Loaded PConv U-Net weights from %s", weights_path)
        elif weights_path:
            log.warning("MODEL_WEIGHTS_PATH=%s does not exist; running without inpainting", weights_path)

    @property
    def model_loaded(self) -> bool:
        return self.model is not None

    def process(self, raw_bgr: np.ndarray, apply_dewarp: bool = True) -> PageArtifacts:
        cleanup = preprocess_page(raw_bgr, apply_dewarp=apply_dewarp)
        mask = extract_damage_mask(cleanup.normalized)

        if self.model is not None and mask.any():
            from ml_pipeline.inpainting.inference import restore_page

            result = restore_page(
                self.model, cleanup.dewarped, mask, binary=cleanup.binary, max_mask_ratio=self.max_mask_ratio
            )
            restored, reconstructed, locked = result.restored, result.reconstructed, result.locked_tiles
        else:
            restored = cleanup.binary.copy()
            reconstructed = np.zeros_like(mask)
            locked = []

        unrestored = ((mask == 1) & (reconstructed == 0)).astype(np.uint8)
        return PageArtifacts(
            dewarped=cleanup.dewarped,
            binary=cleanup.binary,
            mask=mask,
            restored=restored,
            reconstructed=reconstructed,
            unrestored=unrestored,
            locked_tiles=locked,
            model_used=self.model is not None,
        )


__all__ = ["PageArtifacts", "RestorationService", "render_overlay", "TILE_SIZE"]
