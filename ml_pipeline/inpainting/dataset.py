"""PyTorch dataset over the frozen Data & Vision → Inpainting contract.

Layout: ``<root>/{degraded,mask,clean}/NNNNNN.png`` (256×256).
``degraded`` BGR uint8; ``clean`` gray uint8 (0 ink / 255 paper); ``mask`` 0/255 → ``mask > 127`` = damaged.

Model input is built exactly as at inference: Stage 1 cleanup (LAB-CLAHE + Sauvola) on the
degraded tile, so training and production see the same distribution.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ml_pipeline.vision_cleanup.preprocess import normalize_illumination, sauvola_binarize

SUBDIRS = ("degraded", "mask", "clean")


def build_model_input(degraded_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degraded BGR tile -> (Sauvola binary, CLAHE grayscale), both uint8."""
    normalized = normalize_illumination(degraded_bgr)
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    return sauvola_binarize(normalized), gray


def to_input_tensor(binary: np.ndarray, gray: np.ndarray) -> torch.Tensor:
    """Stack into ``[2, H, W]`` float32 in ``[0, 1]``."""
    return torch.from_numpy(np.stack([binary, gray]).astype(np.float32) / 255.0)


def is_validation(name: str, val_fraction: float) -> bool:
    """Deterministic split by file-name hash, stable across machines and dataset sizes."""
    return (zlib.crc32(name.encode()) % 10_000) < val_fraction * 10_000


def list_samples(root: Path) -> list[str]:
    for sub in SUBDIRS:
        if not (root / sub).is_dir():
            raise FileNotFoundError(f"Missing {root / sub}; expected {root}/{{degraded,mask,clean}}/")
    names = sorted(p.name for p in (root / "degraded").glob("*.png"))
    complete = [n for n in names if (root / "mask" / n).is_file() and (root / "clean" / n).is_file()]
    if not complete:
        raise FileNotFoundError(f"No complete triplets under {root}")
    return complete


class InpaintingDataset(Dataset):
    def __init__(
        self, root: Path | str, split: str = "train", val_fraction: float = 0.05, max_samples: int | None = None
    ) -> None:
        if split not in ("train", "val", "all"):
            raise ValueError(f"Unknown split {split!r}")
        self.root = Path(root)
        names = list_samples(self.root)
        if split != "all":
            names = [n for n in names if is_validation(n, val_fraction) == (split == "val")]
        self.names = names[:max_samples] if max_samples else names

    def __len__(self) -> int:
        return len(self.names)

    def _read(self, sub: str, name: str, flags: int) -> np.ndarray:
        image = cv2.imread(str(self.root / sub / name), flags)
        if image is None:
            raise OSError(f"Could not read {self.root / sub / name}")
        return image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        name = self.names[index]
        degraded = self._read("degraded", name, cv2.IMREAD_COLOR)
        hole = (self._read("mask", name, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        clean = self._read("clean", name, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        binary, gray = build_model_input(degraded)
        return {
            "input": to_input_tensor(binary, gray),
            "hole": torch.from_numpy(hole)[None],
            "target": torch.from_numpy(clean)[None],
            "name": name,
        }
