"""Register numbers built from real handwritten single digits, for training only.

The real number sets (CVL strings, MathWriting) are written in Western digits; register cells are mostly written in
Urdu digits (``۳۸۱``, ``۳/۸``, ``۲-۵-۰``). No public set has whole handwritten Urdu numbers, so this joins real
ones side by side (owner decision, 2026-12-16):

* **Digits:** UHaT (Zenodo 3670611, CC BY 4.0) ``digits_train_set/<d>/*.jpg``: 28x28 white-on-black scans of
  people's single Urdu digits. Only the train set is used. Each digit keeps the size it was written at relative to
  its box, so ``۰`` stays a small dot and ``۱`` a short stroke, as on a page.
* **"/" and "-":** MathWriting (CC BY-NC-SA 4.0) ``symbols/*.inkml``. These are single symbols cut from people's
  pen inks (``inkCreationMethod == human``); only those labelled ``/`` and ``-`` are kept.

Nothing is drawn by a program except the layout: glyph order, spacing, a little baseline wobble and size jitter.
Rows have ``split == train``; numbers are tested only on whole real strings (CVL eval, MathWriting test).
The texts follow the register formats ``synthesize_rows`` uses (khewat/khatooni numbers, shares, areas).

    python -m ml_pipeline.ocr.join_digits --uhat data/real_ocr/uhat/data.zip \\
        --mathwriting data/real_ocr/mathwriting_dl/mathwriting-2024.tgz --out data/real_ocr/numbers --count 20000
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.llm_finetune import synthesize_rows as register
from ml_pipeline.ocr.charset import normalize_label
from ml_pipeline.ocr.prepare_numbers import NUMBER, parse_inkml

SOURCE = "uhat_joined"  # must not start with "synth": find_manifests drops those
HEIGHT = 64
SYMBOLS = ("/", "-")
_UHAT_DIGIT = re.compile(r"(?:^|/)digits_train_set/([0-9])/[^/]+\.(?:jpe?g|png|bmp)$", re.IGNORECASE)
_LABEL = re.compile(rb'type="(?:normalizedLabel|label)">([^<]*)<')


def ink_crop(img: np.ndarray, thresh: int = 128) -> np.ndarray | None:
    """Dark-ink-on-white crop to the ink's bounding box, or None when there is no ink."""
    ys, xs = np.nonzero(img < thresh)
    if not len(ys):
        return None
    return img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def load_uhat_digits(zip_path: Path) -> dict[str, list[tuple[np.ndarray, float]]]:
    """``digit -> [(ink crop, crop height / box height)]`` from UHaT's train set, dark ink on white."""
    digits: dict[str, list[tuple[np.ndarray, float]]] = {str(d): [] for d in range(10)}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = _UHAT_DIGIT.search(name)
            if not m:
                continue
            img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.mean() < 127:  # white ink on black
                img = 255 - img
            crop = ink_crop(img)
            if crop is not None and crop.size >= 4:
                digits[m.group(1)].append((crop, crop.shape[0] / img.shape[0]))
    return digits


def load_symbols(tgz: Path, labels: tuple[str, ...] = SYMBOLS) -> dict[str, list[list[np.ndarray]]]:
    """``label -> [pen traces]`` for MathWriting's human-written single symbols with the given labels."""
    found: dict[str, list[list[np.ndarray]]] = {lab: [] for lab in labels}
    in_symbols = False
    try:
        with tarfile.open(tgz, "r|gz") as tar:
            for member in tar:
                if Path(member.name).parent.name != "symbols":
                    if in_symbols:
                        break  # the symbols folder is stored in one run; no need to read the other 3 GB
                    continue
                if not (member.isfile() and member.name.endswith(".inkml")):
                    continue
                in_symbols = True
                data = tar.extractfile(member).read()
                m = _LABEL.search(data)
                if not m or m.group(1).decode().strip() not in labels:
                    continue
                notes, traces = parse_inkml(data)
                label = (notes.get("label") or notes.get("normalizedLabel") or "").strip()
                if label in found and traces and notes.get("inkCreationMethod", "human") == "human":
                    found[label].append(traces)
    except (tarfile.ReadError, EOFError) as exc:  # a partly downloaded archive still yields what it holds
        if not any(found.values()):
            raise
        print(f"note: {tgz} ended early ({exc}); using the symbols read so far")
    return found


def render_symbol(traces: list[np.ndarray], scale: float, thickness: int, margin: int = 2) -> np.ndarray:
    """Pen strokes at ``scale`` pixels per ink unit, dark ink on white, cropped to the ink."""
    allp = np.concatenate(traces)
    lo = allp.min(0)
    size = np.ceil((allp.max(0) - lo) * scale).astype(int) + 2 * margin + 1
    img = np.full((size[1], size[0]), 255, np.uint8)
    for t in traces:
        p = np.round((t - lo) * scale + margin).astype(np.int32)
        if len(p) == 1:
            cv2.circle(img, tuple(p[0]), max(1, thickness // 2), 0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [p.reshape(-1, 1, 2)], False, 0, thickness, cv2.LINE_AA)
    crop = ink_crop(img, 200)
    return crop if crop is not None else img


def number_text(rng: random.Random) -> str:
    """A register number in plain digits: khewat/khatooni (``381``, ``45/2``), share (``3/8``), area (``2-5-0``)."""
    while True:
        kind = rng.choices(("number", "share", "area"), weights=(45, 25, 30))[0]
        if kind == "number":
            text = register._number_no(rng)
        elif kind == "share":
            text = register._share(rng, "ascii")[0]
        else:
            text = register._area(rng, "ascii")[0]
        text = normalize_label(text)
        if NUMBER.match(text) and not re.search(r"[.:]", text):
            return text


def _resize(img: np.ndarray, h: float | None = None, w: float | None = None) -> np.ndarray:
    if h is not None:
        f = h / img.shape[0]
    else:
        f = w / img.shape[1]
    size = (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def compose(
    text: str,
    digits: dict[str, list[tuple[np.ndarray, float]]],
    symbols: dict[str, list[list[np.ndarray]]],
    rng: random.Random,
    height: int = HEIGHT,
) -> np.ndarray:
    """``text`` laid out left to right, as numbers run on the page, from one real glyph per character."""
    body = height * rng.uniform(0.5, 0.68)  # a full-height digit's ink height
    mid = height / 2 + rng.uniform(-3, 3)
    thickness = rng.randint(2, 4)
    glyphs: list[tuple[np.ndarray, float]] = []
    for ch in text:
        if ch.isdigit():
            crop, rel = rng.choice(digits[ch])
            # keep the size the writer gave it inside the box: ۰ and ۱ come out smaller than the others
            g = _resize(crop, h=max(4.0, body * min(1.0, rel / 0.85) * rng.uniform(0.9, 1.08)))
        else:
            traces = rng.choice(symbols[ch])
            span = np.ptp(np.concatenate(traces), axis=0) + 1e-6
            if ch == "-":
                g = render_symbol(traces, body * rng.uniform(0.35, 0.6) / span[0], thickness)
            else:
                g = render_symbol(traces, body * rng.uniform(0.85, 1.15) / span[1], thickness)
        glyphs.append((g, mid + rng.uniform(-2.5, 2.5)))
    gaps = [rng.randint(1, max(2, round(body * 0.25))) for _ in glyphs]
    margin = 8
    width = sum(g.shape[1] for g, _ in glyphs) + sum(gaps[:-1]) + 2 * margin
    canvas = np.full((height, width), 255, np.uint8)
    x = margin
    for (g, cy), gap in zip(glyphs, gaps, strict=True):
        g = g[: height - 2]
        y = int(np.clip(round(cy - g.shape[0] / 2), 1, height - 1 - g.shape[0]))
        region = canvas[y : y + g.shape[0], x : x + g.shape[1]]
        np.minimum(region, g, out=region)  # ink over paper, overlaps stay dark
        x += g.shape[1] + gap
    return canvas


def build(uhat_zip: Path, mathwriting_tgz: Path, out: Path, count: int, seed: int = 0) -> list[dict[str, str]]:
    digits = load_uhat_digits(uhat_zip)
    symbols = load_symbols(mathwriting_tgz)
    missing = [k for k, v in {**digits, **symbols}.items() if not v]
    if missing:
        raise ValueError(f"no real glyphs for {missing}")
    print("glyphs:", {k: len(v) for k, v in {**digits, **symbols}.items()})
    rng = random.Random(seed)
    dest = out / "uhat_joined" / "train"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        text = number_text(rng)
        target = dest / f"{i:06d}.png"
        cv2.imwrite(str(target), compose(text, digits, symbols, rng))
        rows.append(
            {
                "image": target.relative_to(out).as_posix(),
                "text": text,
                "source": SOURCE,
                "group": "train",
                "split": "train",
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uhat", type=Path, required=True, help="UHaT data.zip")
    p.add_argument("--mathwriting", type=Path, required=True, help="mathwriting-2024.tgz (for / and -)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rows = build(args.uhat, args.mathwriting, args.out, args.count, args.seed)
    manifest = args.out / "uhat_joined.ocr.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "text", "source", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {manifest}")


if __name__ == "__main__":
    main()
