"""Score how the register reader reads khasra lines (khasra number, area, written totals) on synthetic pages.

Each synthetic page (``ml_pipeline.dataset_gen.synthesize_register``) knows every khasra line it wrote: its holding
(khewat), khasra number, area in kanal and marla, and whether it is a holding's total under a ruled line. A line is
found when exactly one line the reader returns sits on it (the middle of the written line falls inside the reader's
area cell) and that read line sits on no other written line. For found lines it counts:

* ``placed``: the line went to the right holding (it carries the khewat cell written for that holding);
* ``total``: total lines marked as totals, other lines not;
* with ``--weights`` (the app's CRNN): ``khasra`` and ``area`` read exactly.

    python -m ml_pipeline.evaluation.khasra_reading_eval --num-pages 15 --weights checkpoints/ocr_crnn_best.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml_pipeline.dataset_gen.synthesize_register import RegisterPage, make_register_page
from ml_pipeline.evaluation.register_reading_eval import _covers

FIELDS = ("found", "placed", "total", "khasra", "area")


def score_page(page: RegisterPage, engine=None) -> dict:  # noqa: ANN001
    from backend.app.agents.revenue_math import normalize_digits
    from backend.app.services.ocr_service import NullOCREngine, TableExtractor
    from ml_pipeline.vision_cleanup.preprocess import preprocess_page

    binary = preprocess_page(page.image, apply_dewarp=False).binary
    zero = np.zeros_like(binary)
    lines = TableExtractor(engine or NullOCREngine()).extract(binary, zero, zero).khasra_lines

    def spans(t) -> list[int]:  # noqa: ANN001
        mid = t.box[1] + t.box[3] / 2
        return [
            i
            for i, ln in enumerate(lines)
            if "area" in ln.cells and ln.cells["area"].y <= mid <= ln.cells["area"].y + ln.cells["area"].h
        ]

    holding_box = {t.khewat_no: t.khewat_box for t in reversed(page.truth)}  # where each khewat is written
    hits = [spans(t) for t in page.khasra]
    claimed = [i for h in hits for i in h]
    ok = dict.fromkeys(FIELDS, 0)
    for t, h in zip(page.khasra, hits, strict=True):
        if len(h) != 1 or claimed.count(h[0]) != 1:
            continue
        ln = lines[h[0]]
        ok["found"] += 1
        kw = ln.cells.get("khewat_no")
        written = holding_box.get(t.khewat_no)
        ok["placed"] += int(kw is not None and written is not None and _covers((kw.x, kw.y, kw.w, kw.h), written))
        ok["total"] += int(ln.is_total == t.is_total)
        if engine:
            ok["khasra"] += int(t.is_total or normalize_digits(ln.khasra_no) == t.khasra_no)
            ok["area"] += int((ln.area.kanal, ln.area.marla) == (t.kanal, t.marla))
    n = len(page.khasra)
    return {"lines": n, "read": len(lines), "totals": sum(t.is_total for t in page.khasra), **ok}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-pages", type=int, default=15)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--scale", type=float, default=None, help="page size factor (4.5-5: a phone photo)")
    parser.add_argument("--weights", type=Path, default=None, help="CRNN checkpoint: read numbers too")
    parser.add_argument("--out", type=Path, default=Path("data/validation/khasra_reading_eval.json"))
    args = parser.parse_args()

    engine = None
    if args.weights is not None:
        from backend.app.services.ocr_service import CRNNEngine

        engine = CRNNEngine(str(args.weights))
    results = []
    for k in range(args.num_pages):
        seed = args.seed + k
        page = make_register_page(np.random.default_rng(seed), seed=seed, scale=args.scale)
        res = {"seed": seed, **score_page(page, engine)}
        results.append(res)
        print(json.dumps(res))
    n = sum(r["lines"] for r in results)
    total = {f: sum(r[f] for r in results) for f in FIELDS}
    summary = {
        "pages": len(results),
        "lines_read_vs_written": f"{sum(r['read'] for r in results)}/{n}",
        **{f"{f}_ok": round(total[f] / max(1, n), 3) for f in FIELDS if engine or f in ("found", "placed", "total")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "pages": results}, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
