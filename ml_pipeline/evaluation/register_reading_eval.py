"""Score table reading on synthetic register pages, without OCR.

Each page from ``synthesize_register`` comes with the boxes where every owner, share, khewat and khatooni number
was written. The reader's cell boxes are matched against them by position, so this measures the *structure* (did
every owner become exactly one row, did its share and carried numbers come from the right place), whatever the OCR
engine reads:

* ``owner``: the truth owner is covered (``OWNER_COVER`` of its height) by exactly one row's owner cell, and that
  cell covers no other owner;
* ``share``: that row's share cell overlaps where the owner's share was written;
* ``khewat`` / ``khatooni``: the carried number's cell is the one written for this owner's holding.

    python -m ml_pipeline.evaluation.register_reading_eval --num-pages 30 --out data/validation/register_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.dataset_gen.synthesize_register import Box, RegisterPage, make_register_page

OWNER_COVER = 0.75  # an owner's cell must hold most of the writing: half a two-line name is not the owner


def _v_overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _covers(cell: Box, written: Box, min_frac: float = 0.5) -> bool:
    """The cell holds at least ``min_frac`` of the written text's height, and overlaps it sideways."""
    cx, cy, cw, ch = cell
    wx, wy, ww, wh = written
    side = _v_overlap((cx, cx + cw), (wx, wx + ww)) > 0
    return side and _v_overlap((cy, cy + ch), (wy, wy + wh)) >= min_frac * max(1, wh)


def score_page(page: RegisterPage, engine=None) -> dict:  # noqa: ANN001
    """``engine``: OCR engine (default none). Without words, lines of a name written on two lines stay apart."""
    from backend.app.services.ocr_service import NullOCREngine, TableExtractor
    from ml_pipeline.vision_cleanup.preprocess import preprocess_page

    binary = preprocess_page(page.image, apply_dewarp=False).binary
    zero = np.zeros_like(binary)
    rows = TableExtractor(engine or NullOCREngine()).extract(binary, zero, zero).rows

    def box(row, field: str) -> Box | None:  # noqa: ANN001
        c = row.cells.get(field)
        return None if c is None else (c.x, c.y, c.w, c.h)

    owner_cells = [box(r, "owner_details") for r in rows]
    ok = {"owner": 0, "share": 0, "khewat": 0, "khatooni": 0}
    for t in page.truth:
        hits = [i for i, c in enumerate(owner_cells) if c is not None and _covers(c, t.owner_box, OWNER_COVER)]
        if len(hits) != 1:
            continue
        row = rows[hits[0]]
        others = [o for o in page.truth if o is not t and _covers(owner_cells[hits[0]], o.owner_box)]
        if others:
            continue
        ok["owner"] += 1
        share = box(row, "share_fraction")
        ok["share"] += int(share is not None and _covers(share, t.share_box, 0.3))
        for field, key, written in (("khewat_no", "khewat", t.khewat_box), ("khatooni_no", "khatooni", t.khatooni_box)):
            cell = box(row, field)
            ok[key] += int(cell is not None and _covers(cell, written, 0.3))
    n = len(page.truth)
    return {"owners": n, "rows": len(rows), **ok, "page_ok": len(rows) == n and all(v == n for v in ok.values())}


def overlay(page: RegisterPage, out: Path) -> None:
    """The page with truth owners (blue) and the reader's owner cells (green), for looking at a failure."""
    from backend.app.services.ocr_service import NullOCREngine, TableExtractor
    from ml_pipeline.vision_cleanup.preprocess import preprocess_page

    binary = preprocess_page(page.image, apply_dewarp=False).binary
    zero = np.zeros_like(binary)
    view = page.image.copy()
    for t in page.truth:
        x, y, w, h = t.owner_box
        cv2.rectangle(view, (x, y), (x + w, y + h), (200, 0, 0), 2)
    for r in TableExtractor(NullOCREngine()).extract(binary, zero, zero).rows:
        for field, colour in (
            ("owner_details", (0, 160, 0)),
            ("share_fraction", (0, 0, 220)),
            ("khewat_no", (160, 0, 160)),
        ):
            c = r.cells.get(field)
            if c is not None:
                cv2.rectangle(view, (c.x, c.y), (c.x + c.w, c.y + c.h), colour, 1)
    cv2.imwrite(str(out), view)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-pages", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("data/validation/register_eval"))
    parser.add_argument("--weights", type=Path, default=None, help="read with this CRNN (joins two-line names)")
    parser.add_argument("--two-line-rate", type=float, default=0.25)
    parser.add_argument("--scale", type=float, default=None, help="page size factor; 5 is a phone photo")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    engine = None
    if args.weights is not None:
        from backend.app.services.ocr_service import CRNNEngine

        engine = CRNNEngine(args.weights)
    results = []
    for i in range(args.num_pages):
        seed = args.seed + i
        page = make_register_page(
            np.random.default_rng(seed), seed=seed, scale=args.scale, two_line_rate=args.two_line_rate
        )
        res = {"seed": seed, **score_page(page, engine)}
        results.append(res)
        print(json.dumps(res))
        if not res["page_ok"]:
            overlay(page, args.out / f"fail_{seed}.png")
    total = {k: sum(r[k] for r in results) for k in ("owners", "rows", "owner", "share", "khewat", "khatooni")}
    n = max(1, total["owners"])
    summary = {
        "pages": len(results),
        "pages_ok": sum(r["page_ok"] for r in results),
        "rows_found_vs_owners": f"{total['rows']}/{total['owners']}",
        **{f"{k}_ok": round(total[k] / n, 3) for k in ("owner", "share", "khewat", "khatooni")},
    }
    (args.out / "results.json").write_text(
        json.dumps({"summary": summary, "pages": results}, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
