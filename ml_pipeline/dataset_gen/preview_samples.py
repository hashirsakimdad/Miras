"""Build a contact sheet of generated triplets plus Stage 1 cleanup output for visual QA.

Columns: degraded | ground-truth mask | detected mask | Sauvola binary | clean ground truth.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.vision_cleanup.damage_mask import extract_damage_mask
from ml_pipeline.vision_cleanup.preprocess import normalize_illumination, sauvola_binarize


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("data/preview.png"))
    args = parser.parse_args()

    names = sorted((args.data_dir / "degraded").glob("*.png"))[: args.rows]
    rows, scores = [], []
    for path in names:
        degraded = cv2.imread(str(path))
        truth = cv2.imread(str(args.data_dir / "mask" / path.name), cv2.IMREAD_GRAYSCALE) > 0
        clean = cv2.imread(str(args.data_dir / "clean" / path.name), cv2.IMREAD_GRAYSCALE)
        normalized = normalize_illumination(degraded)
        binary = sauvola_binarize(normalized)
        detected = extract_damage_mask(normalized).astype(bool)
        scores.append(iou(truth, detected))

        gray = [truth.astype(np.uint8) * 255, detected.astype(np.uint8) * 255, binary, clean]
        panels = [degraded] + [cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in gray]
        rows.append(np.hstack([cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 200))
                               for p in panels]))

    if not rows:
        raise SystemExit(f"No samples found in {args.data_dir / 'degraded'}")
    cv2.imwrite(str(args.out), np.vstack(rows))
    print(f"Wrote {args.out}; mask IoU per sample: {[round(s, 3) for s in scores]}, mean {np.mean(scores):.3f}")


if __name__ == "__main__":
    main()
