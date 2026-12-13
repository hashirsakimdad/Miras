"""Pick the OCR confidence threshold the backend uses to flag cells for the clerk (``OCR_MIN_CONFIDENCE``).

Reads every held-out test line (writers the model never saw) with the trained recogniser, then for each
threshold reports how many lines would be flagged and how many misread lines the flag would catch. The
recommended threshold is the lowest one that still catches ``--target-recall`` of the misread lines, so the
amber flag stays meaningful without letting errors through unseen.

Writes ``ocr_calibration.json`` next to ``--out``. Runs on CPU in a few minutes; no GPU needed.

Example::

    python -m ml_pipeline.ocr.calibrate --weights /kaggle/input/.../ocr_crnn_best.pth --data-roots /kaggle/input
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.evaluation.benchmark_ocr import cer  # noqa: E402
from ml_pipeline.ocr.charset import normalize_label  # noqa: E402
from ml_pipeline.ocr.dataset import collect_samples, load_line, split_samples  # noqa: E402
from ml_pipeline.ocr.recognizer import CRNNRecognizer  # noqa: E402

THRESHOLDS = [round(t, 2) for t in np.arange(0.30, 1.00, 0.05)] + [0.97, 0.99]


def sweep(confidences: list[float], wrong: list[bool], target_recall: float) -> dict:
    """Flag rate, recall of misread lines and precision for each threshold, plus the recommended one."""
    conf = np.asarray(confidences, dtype=float)
    bad = np.asarray(wrong, dtype=bool)
    rows = []
    for t in sorted(set(THRESHOLDS)):
        flagged = conf < t
        caught = int((flagged & bad).sum())
        rows.append(
            {
                "threshold": t,
                "flagged_fraction": float(flagged.mean()) if conf.size else 0.0,
                "error_recall": caught / bad.sum() if bad.sum() else 1.0,
                "flag_precision": caught / flagged.sum() if flagged.sum() else 0.0,
                "missed_errors": int((~flagged & bad).sum()),
            }
        )
    ok = [r for r in rows if r["error_recall"] >= target_recall]
    recommended = ok[0]["threshold"] if ok else rows[-1]["threshold"]
    return {"rows": rows, "recommended_threshold": recommended, "target_recall": target_recall}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data-roots", type=Path, nargs="+", required=True)
    p.add_argument("--sample-cache", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("ocr_calibration.json"))
    p.add_argument("--target-recall", type=float, default=0.95, help="share of misread lines the flag must catch")
    p.add_argument("--max-lines", type=int, default=0, help="0 = every test line")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    rec = CRNNRecognizer(args.weights, device=args.device)
    _, _, test = split_samples(collect_samples(args.data_roots, cache=args.sample_cache))
    test = [s for s in test if rec.charset.encode(s.text)]
    if args.max_lines:
        test = test[: args.max_lines]
    print(f"{len(test)} held-out test lines on {args.device}", flush=True)

    start = time.time()
    confs, wrong, per_source = [], [], {}
    for n, s in enumerate(test, 1):
        text, conf = rec.read(load_line(s.path))
        err = cer(text, normalize_label(s.text))
        confs.append(conf)
        wrong.append(err > 0)
        per_source.setdefault(s.source, []).append((conf, err))
        if n % 500 == 0:
            print(f"  {n}/{len(test)} lines, {time.time() - start:.0f}s", flush=True)

    report = sweep(confs, wrong, args.target_recall)
    report["lines"] = len(test)
    report["misread_fraction"] = float(np.mean(wrong)) if wrong else 0.0
    report["per_source"] = {
        src: {
            "lines": len(v),
            "mean_confidence": float(np.mean([c for c, _ in v])),
            "misread_fraction": float(np.mean([e > 0 for _, e in v])),
        }
        for src, v in sorted(per_source.items())
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"misread lines: {report['misread_fraction']:.1%}")
    print("threshold  flagged  errors caught  flag precision  missed")
    for r in report["rows"]:
        print(
            f"   {r['threshold']:.2f}    {r['flagged_fraction']:6.1%}      {r['error_recall']:6.1%}"
            f"         {r['flag_precision']:6.1%}      {r['missed_errors']}"
        )
    print(f"recommended OCR_MIN_CONFIDENCE = {report['recommended_threshold']} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
