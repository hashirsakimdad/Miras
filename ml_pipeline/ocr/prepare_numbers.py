"""Real handwritten numbers for the OCR: turn two public sets into line images plus a ``numbers.ocr.csv`` manifest.

Register cells hold khewat/khatooni/khasra numbers and shares (``381``, ``3/8``, ``2-5-0``), which the Urdu line
sets barely contain. Both sources below are real people's handwriting; neither is computer-made:

* **CVL digit strings** (ICDAR 2013, CC BY-NC 4.0, Zenodo 10.5281/zenodo.1492173): scanned digit strings, the
  number in the file name ``<number>-<writer>-<n>.png``. ``cvl-strings-train.zip`` -> train,
  ``cvl-strings-eval.zip`` -> test.
* **MathWriting** (Google, CC BY-NC-SA 4.0): pen-written inks. Only ``inkCreationMethod == human`` samples from
  ``train/``, ``valid/`` and ``test/`` are used (``synthetic/`` is stitched together by a program and skipped;
  ``symbols/`` holds single symbols, not numbers, and ``join_digits`` uses its ``/`` and ``-``), and only those
  whose label is a plain number: digits joined by ``/ - . :`` (e.g. ``1/4``, ``25.3``).
  Stacked ``\\frac`` fractions are skipped: a left-to-right line reader cannot read one digit above another.
  Each ink is drawn into a grayscale image, as OUHD-L's pen traces are.

The manifest's ``split`` column keeps each set's published split. Both sets are non-commercial: academic use only.

    python -m ml_pipeline.ocr.prepare_numbers --cvl-dir data/real_ocr/cvl_strings \\
        --mathwriting data/real_ocr/mathwriting_dl/mathwriting-2024.tgz --out data/real_ocr/numbers
"""

from __future__ import annotations

import argparse
import csv
import re
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

NUMBER = re.compile(r"^[0-9]+(?:[/\-.:][0-9]+)*$")
_SPLITS = {"train": "train", "valid": "val", "test": "test", "eval": "test"}
_NS = "{http://www.w3.org/2003/InkML}"


def ink_label(label: str) -> str | None:
    """A MathWriting LaTeX label as plain text when it is just a number (``1 / 4`` -> ``1/4``), else None."""
    text = re.sub(r"\s+", "", label.replace("{", "").replace("}", "")) if "\\" not in label else ""
    return text if NUMBER.match(text) else None


def parse_inkml(data: bytes) -> tuple[dict[str, str], list[np.ndarray]]:
    root = ET.fromstring(data)
    notes = {a.get("type", ""): (a.text or "").strip() for a in root.iter(_NS + "annotation")}
    traces = []
    for tr in root.iter(_NS + "trace"):
        pts = [p.split() for p in (tr.text or "").strip().split(",") if p.strip()]
        xy = np.array([[float(p[0]), float(p[1])] for p in pts if len(p) >= 2], dtype=np.float64)
        if len(xy):
            traces.append(xy)
    return notes, traces


def render_ink(traces: list[np.ndarray], height: int = 64, margin: int = 6) -> np.ndarray:
    """Draw pen strokes as dark ink on white paper, the ink scaled to ``height - 2*margin`` pixels tall."""
    allp = np.concatenate(traces)
    lo, hi = allp.min(0), allp.max(0)
    span_h = max(hi[1] - lo[1], 1e-6)
    scale = (height - 2 * margin) / span_h
    width = int(np.ceil((hi[0] - lo[0]) * scale)) + 2 * margin
    width = max(width, height // 2)
    img = np.full((height, width), 255, np.uint8)
    thick = max(2, round(height / 22))
    for t in traces:
        p = np.round((t - lo) * scale + margin).astype(np.int32)
        if len(p) == 1:
            cv2.circle(img, tuple(p[0]), thick, 0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [p.reshape(-1, 1, 2)], False, 0, thick, cv2.LINE_AA)
    return img


def from_cvl(cvl_dir: Path, out: Path) -> list[dict[str, str]]:
    rows = []
    for name, split in (("cvl-strings-train.zip", "train"), ("cvl-strings-eval.zip", "test")):
        path = cvl_dir / name
        if not path.exists():
            print(f"skip {path} (missing)")
            continue
        dest = out / "cvl" / split
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                stem = Path(member).stem
                parts = stem.split("-")
                if not member.lower().endswith(".png") or len(parts) < 2 or not parts[0].isdigit():
                    continue
                target = dest / Path(member).name
                target.write_bytes(z.read(member))
                rows.append(
                    {
                        "image": target.relative_to(out).as_posix(),
                        "text": parts[0],
                        "source": "cvl_strings",
                        "group": parts[1],
                        "split": split,
                    }
                )
    return rows


def from_mathwriting(tgz: Path, out: Path) -> list[dict[str, str]]:
    rows, seen = [], 0
    with tarfile.open(tgz, "r:gz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if not member.isfile() or not member.name.endswith(".inkml") or len(parts) < 2:
                continue
            split = _SPLITS.get(parts[-2])
            if split is None:  # synthetic/ and symbols/
                continue
            seen += 1
            notes, traces = parse_inkml(tar.extractfile(member).read())
            if notes.get("inkCreationMethod", "human") != "human" or not traces:
                continue
            text = ink_label(notes.get("normalizedLabel") or notes.get("label", ""))
            if text is None:
                continue
            dest = out / "mathwriting" / split
            dest.mkdir(parents=True, exist_ok=True)
            target = dest / (Path(member.name).stem + ".png")
            cv2.imwrite(str(target), render_ink(traces))
            rows.append(
                {
                    "image": target.relative_to(out).as_posix(),
                    "text": text,
                    "source": "mathwriting",
                    "group": Path(member.name).stem,
                    "split": split,
                }
            )
    print(f"mathwriting: {len(rows)} plain-number inks out of {seen} human-split inks")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cvl-dir", type=Path)
    p.add_argument("--mathwriting", type=Path, help="mathwriting-2024.tgz")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.cvl_dir:
        rows += from_cvl(args.cvl_dir, args.out)
    if args.mathwriting:
        rows += from_mathwriting(args.mathwriting, args.out)
    with open(args.out / "numbers.ocr.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "text", "source", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault((r["source"], r["split"]), 0)
        by[(r["source"], r["split"])] += 1
    print(f"wrote {len(rows)} rows to {args.out / 'numbers.ocr.csv'}: {by}")


if __name__ == "__main__":
    main()
