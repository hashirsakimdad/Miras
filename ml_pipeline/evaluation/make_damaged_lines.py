"""Damaged copies of held-out OCR test lines, for the raw / cleaned / restored benchmark (``benchmark_ocr.py``).

Takes the OCR test split (writers the OCR never saw), and for each line paints damage over part of the ink:
holes and tears (paper-coloured), ink blots (dark) and tea stains (tint only, no mask). The holes and blots go
into ``<name>.mask.png`` (255 = damaged), so the benchmark and the inpainting model see the true mask. Writes a
``manifest.jsonl`` that ``benchmark_ocr.py --manifest`` reads.

Usage::

    python -m ml_pipeline.evaluation.make_damaged_lines --data-roots /kaggle/input --out-dir /tmp/damaged --limit 400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.ocr.dataset import collect_samples, split_samples  # noqa: E402


def damage_mask(gray: np.ndarray, rng: np.random.Generator, coverage: tuple[float, float] = (0.03, 0.15)) -> np.ndarray:
    """Organic blobs over the ink, covering a target fraction of the line (uint8, 1 = damaged)."""
    h, w = gray.shape
    ink = gray < 128
    ys, xs = np.nonzero(ink) if ink.any() else (np.array([h // 2]), np.array([w // 2]))
    target = rng.uniform(*coverage) * h * w
    mask = np.zeros((h, w), np.uint8)
    for _ in range(40):
        if mask.sum() >= target:
            break
        i = int(rng.integers(len(xs)))
        cx, cy = int(xs[i]), int(ys[i])
        r = int(rng.uniform(0.15, 0.45) * h)
        angles = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(6, 12))))
        radii = r * rng.uniform(0.5, 1.2, len(angles))
        pts = np.stack([cx + radii * np.cos(angles), cy + 0.7 * radii * np.sin(angles)], 1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def damage(bgr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = damage_mask(gray, rng)
    out = bgr.astype(np.float64)
    h, w = gray.shape
    stain = cv2.GaussianBlur((rng.random((h, w)) < 0.002).astype(np.float64), (0, 0), h / 3)
    if stain.max() > 0:  # tea stain: tint, ink still readable, not in the mask
        stain = stain / stain.max() * rng.uniform(0.15, 0.4)
        out = out * (1 - stain[..., None]) + np.array([60.0, 110.0, 160.0]) * stain[..., None]
    paper = np.median(out[gray > 160], axis=0) if (gray > 160).any() else np.array([220.0, 220.0, 220.0])
    fill = paper * rng.uniform(0.85, 1.05) if rng.random() < 0.6 else np.array([25.0, 25.0, 30.0])  # hole or blot
    out[mask == 1] = fill
    return np.clip(out, 0, 255).astype(np.uint8), mask


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-roots", type=Path, nargs="+", required=True)
    p.add_argument("--sample-cache", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--sources", nargs="*", default=["unhd", "pucit"], help="Test-split sources to use")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    _, _, test = split_samples(collect_samples(args.data_roots, cache=args.sample_cache))
    test = [s for s in test if s.source in args.sources]
    rng = np.random.default_rng(args.seed)
    picked = [test[i] for i in rng.permutation(len(test))[: args.limit]]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out_dir / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for s in picked:
            bgr = cv2.imread(str(s.path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            damaged, mask = damage(bgr, rng)
            name = f"{s.source}_{n:05d}"
            cv2.imwrite(str(args.out_dir / f"{name}.png"), damaged)
            cv2.imwrite(str(args.out_dir / f"{name}.mask.png"), mask * 255)
            item = {"name": name, "image": f"{name}.png", "mask": f"{name}.mask.png", "text": s.text}
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} damaged test lines -> {args.out_dir / 'manifest.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
