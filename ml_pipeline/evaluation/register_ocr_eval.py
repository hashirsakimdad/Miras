"""How well the OCR reads register cells: on synthetic register pages, against the text that was written.

Two readings per field, so a bad number says *where* it goes wrong:

* ``truth_box``: the CRNN reads the box where the text was written (padded a little): the OCR alone;
* ``chain``: the CRNN reads the cell ``TableExtractor`` found for that owner: cell finding plus OCR, as the app does.

Both read the binarised page, like the app. Reports exact-match rate and mean character error (CER) per field.

    python -m ml_pipeline.evaluation.register_ocr_eval --num-pages 10 --weights checkpoints/ocr_crnn_best.pth
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml_pipeline.dataset_gen.synthesize_register import Box, RegisterPage, make_register_page
from ml_pipeline.evaluation.benchmark_ocr import cer
from ml_pipeline.evaluation.register_reading_eval import _covers
from ml_pipeline.ocr.charset import normalize_label

FIELDS = {  # answer key field -> (truth box attribute, extractor cell name)
    "owner_details": ("owner_box", "owner_details"),
    "share_fraction": ("share_box", "share_fraction"),
    "khewat_no": ("khewat_box", "khewat_no"),
    "khatooni_no": ("khatooni_box", "khatooni_no"),
}


def _crop(binary: np.ndarray, box: Box, pad: int = 4) -> np.ndarray:
    x, y, w, h = box
    hh, ww = binary.shape
    return binary[max(0, y - pad) : min(hh, y + h + pad), max(0, x - pad) : min(ww, x + w + pad)]


def _same(a: str, b: str) -> str:
    return " ".join(normalize_label(a).split()), " ".join(normalize_label(b).split())


def score_page(page: RegisterPage, engine) -> dict[str, dict[str, list[float]]]:  # noqa: ANN001
    """``engine``: an OCR engine as the app uses it (``backend.app.services.ocr_service.CRNNEngine``)."""
    from backend.app.services.ocr_service import TableExtractor
    from ml_pipeline.vision_cleanup.preprocess import preprocess_page

    binary = preprocess_page(page.image, apply_dewarp=False).binary
    zero = np.zeros_like(binary)
    rows = TableExtractor(engine).extract(binary, zero, zero).rows  # no row parser: fields keep the OCR text
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for t in page.truth:
        row = None
        for r in rows:
            c = r.cells.get("owner_details")
            if c is not None and _covers((c.x, c.y, c.w, c.h), t.owner_box):
                row = r
                break
        for field, (box_attr, cell_name) in FIELDS.items():
            truth = getattr(t, field)
            crop = _crop(binary, getattr(t, box_attr))
            readings = {
                "truth_box": engine.read(crop)[0] if crop.size else "",
                "chain": "" if row is None else str(getattr(row, cell_name) or ""),
            }
            if field == "owner_details" and t.owner_lines > 1:
                del readings["truth_box"]  # the OCR reads one line; the app reads such a name a line at a time
            for mode, text in readings.items():
                got, want = _same(text, truth)
                out[f"{mode}/{field}"]["exact"].append(float(got == want))
                out[f"{mode}/{field}"]["cer"].append(min(1.0, cer(got, want)))
                if mode == "truth_box" and len(out[f"examples/{field}"]["x"]) < 3 and got != want:
                    out[f"examples/{field}"]["x"].append(f"{want} -> {got}")  # type: ignore[arg-type]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-pages", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/ocr_crnn_best.pth"))
    parser.add_argument("--out", type=Path, default=Path("data/validation/register_ocr_eval.json"))
    parser.add_argument("--scale", type=float, default=None, help="page size factor; 5 is a phone photo")
    args = parser.parse_args()
    from backend.app.services.ocr_service import CRNNEngine

    rec = CRNNEngine(args.weights)
    total: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for i in range(args.num_pages):
        seed = args.seed + i
        for key, stats in score_page(
            make_register_page(np.random.default_rng(seed), seed=seed, scale=args.scale), rec
        ).items():
            for k, v in stats.items():
                total[key][k].extend(v)
    summary = {
        key: {
            "n": len(s["exact"]),
            "exact": round(float(np.mean(s["exact"])), 3),
            "cer": round(float(np.mean(s["cer"])), 3),
        }
        for key, s in sorted(total.items())
        if not key.startswith("examples/")
    }
    examples = {key.split("/")[1]: s["x"] for key, s in total.items() if key.startswith("examples/")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "examples": examples}, ensure_ascii=False, indent=1), "utf-8")
    for key, s in summary.items():
        print(f"{key:28s} n={s['n']:4d} exact={s['exact']:.3f} cer={s['cer']:.3f}")
    for field, ex in examples.items():
        print(field, ex)


if __name__ == "__main__":
    main()
