"""Run Stage 1 cleanup + damage masking on a real register photo for visual QA.

Writes ``{stem}_dewarped.png``, ``_normalized.png``, ``_binary.png``, ``_mask.png`` and a
side-by-side contact sheet. Reports mask ratio and large-tear lockout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.vision_cleanup.damage_mask import (
    extract_damage_mask,
    largest_damage_ratio,
    mask_ratio,
    requires_manual_entry,
)
from ml_pipeline.vision_cleanup.preprocess import preprocess_page


def _panel(image: np.ndarray, label: str) -> np.ndarray:
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    canvas = cv2.copyMakeBorder(bgr, 28, 4, 4, 4, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(canvas, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Raw register photo (JPG/PNG/TIFF)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/validation"))
    parser.add_argument("--no-dewarp", action="store_true")
    args = parser.parse_args()

    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.input}")

    result = preprocess_page(image, apply_dewarp=not args.no_dewarp)
    mask = extract_damage_mask(result.normalized)
    ratio = mask_ratio(mask)
    largest = largest_damage_ratio(mask)
    locked = requires_manual_entry(mask)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    cv2.imwrite(str(args.out_dir / f"{stem}_dewarped.png"), result.dewarped)
    cv2.imwrite(str(args.out_dir / f"{stem}_normalized.png"), result.normalized)
    cv2.imwrite(str(args.out_dir / f"{stem}_binary.png"), result.binary)
    cv2.imwrite(str(args.out_dir / f"{stem}_mask.png"), mask * 255)

    h = min(result.normalized.shape[0], 720)
    scale = h / result.normalized.shape[0]

    def resize(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (int(img.shape[1] * scale), h), interpolation=cv2.INTER_AREA)

    sheet = np.hstack(
        [
            _panel(resize(result.dewarped), "dewarped"),
            _panel(resize(result.normalized), "normalized"),
            _panel(resize(result.binary), "sauvola"),
            _panel(resize(mask * 255), "damage mask"),
        ]
    )
    cv2.imwrite(str(args.out_dir / f"{stem}_sheet.png"), sheet)
    print(
        f"Wrote {args.out_dir / stem}_*.png  mask_ratio={ratio:.4f}  "
        f"largest={largest:.4f}  manual_entry={'YES' if locked else 'no'}"
    )


if __name__ == "__main__":
    main()
