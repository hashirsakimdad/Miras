"""Compare OCR checkpoints on the real test lines, per dataset (character error rate).

Uses the same deterministic split as training (``split_samples``), so the test lines were never trained on.

    python -m ml_pipeline.ocr.compare_models --data-roots data/real_ocr \
        --model new=checkpoints/ocr_crnn_real_v3_numbers.pth --model run2=checkpoints/ocr_crnn_real_v2.pth
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from ml_pipeline.ocr.charset import normalize_label
from ml_pipeline.ocr.dataset import collect_samples, load_line, split_samples
from ml_pipeline.ocr.recognizer import CRNNRecognizer
from ml_pipeline.ocr.train import cer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--sample-cache", type=Path, default=None)
    parser.add_argument("--model", action="append", required=True, help="name=path/to/weights.pth")
    parser.add_argument("--max-per-source", type=int, default=0, help="0 = every test line; else a fixed sample")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("data/validation/ocr_compare.json"))
    args = parser.parse_args()

    samples = collect_samples(args.data_roots, cache=args.sample_cache)
    _, _, test = split_samples(samples)
    by_source: dict[str, list] = {}
    for s in test:
        by_source.setdefault(s.source, []).append(s)
    if args.max_per_source:
        rng = random.Random(0)
        by_source = {k: rng.sample(v, min(len(v), args.max_per_source)) for k, v in by_source.items()}
    print({k: len(v) for k, v in by_source.items()}, flush=True)

    result: dict[str, dict[str, dict[str, float]]] = {}
    for spec in args.model:
        name, weights = spec.split("=", 1)
        rec = CRNNRecognizer(Path(weights), device=args.device)
        t0 = time.time()
        result[name] = {}
        for src, lines in sorted(by_source.items()):
            errs = [cer(rec.read(load_line(s.path))[0], normalize_label(s.text)) for s in lines]
            result[name][src] = {"lines": len(errs), "cer": sum(errs) / len(errs)}
        print(name, f"{time.time() - t0:.0f}s", json.dumps(result[name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
