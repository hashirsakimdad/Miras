"""Synthetic Jamabandi register cells for the OCR, written as a ``cells.ocr.csv`` manifest (see ``dataset.py``).

The public OCR data is long sentences; a register cell is short: an owner line, a khewat or khasra number like
``۴۵/۲``, a share like ``۳/۸`` or ``ربع``, an area like ``۲-۵-۰`` or ``۲ کنال ۵ مرلہ``. The cell texts come from
``llm_finetune.synthesize_rows`` (the row parser's generator), so both models see the same register formats.
Each cell is rendered right-to-left in a Nastaʿlīq font and aged: paper tint and grain, faded and blurred ink,
tea stains, stroke weight, slight rotation, cell borders, low resolution and JPEG loss. Labels are correct by
construction (``normalize_label`` of the rendered string).

Printed cells cannot teach Patwari handwriting; they teach the cell *formats* (digits, fractions, unit words)
that the handwriting sets barely contain. The real fix is clerk-typed cells from real registers, added as
another ``*.ocr.csv``.

Usage::

    python -m ml_pipeline.ocr.synth_cells --num-cells 30000 --out-dir data/ocr_cells
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.dataset_gen.synthesize_degradation import discover_urdu_fonts, fractal_noise  # noqa: E402
from ml_pipeline.llm_finetune import synthesize_rows as rows  # noqa: E402
from ml_pipeline.ocr.charset import normalize_label  # noqa: E402

REPO_FONT = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoNastaliqUrdu-Variable.ttf"
SOURCE = "synth_cells"
CELLS_PER_GROUP = 50  # one synthetic register page; split_samples keeps a group in one split
_FONTS: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def cell_text(rng: random.Random) -> str:
    """One register cell's text, in the formats ``synthesize_rows`` uses for the row parser."""
    style = rng.choices(("urdu", "ascii", "arabic"), weights=(6, 3, 1))[0]
    kind = rng.choices(("owner", "short_owner", "number", "share", "area"), weights=(20, 15, 20, 20, 25))[0]
    if kind == "owner":
        return rows._owner(rng)[0]
    if kind == "short_owner":
        _, owner = rows._owner(rng)
        return owner["name"] if rng.random() < 0.5 else f"{owner['name']} {owner['relation']} {owner['parent']}"
    if kind == "number":
        return rows._digits(rows._number_no(rng), style)
    if kind == "share":
        return rows._share(rng, style)[0]
    return rows._area(rng, style)[0]


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    return _FONTS[key]


def render_clean(text: str, font_path: str, rng: np.random.Generator) -> np.ndarray:
    """Black-on-white grayscale cell (0 ink, 255 paper), laid out right-to-left with the page's digit order."""
    font = _font(font_path, int(rng.integers(26, 50)))
    style = {"font": font, "direction": "rtl", "language": "ur"}
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, **style)
    pad_x, pad_y = int(rng.integers(6, 30)), int(rng.integers(4, 16))
    canvas = Image.new("L", (right - left + 2 * pad_x, bottom - top + 2 * pad_y), 255)
    ImageDraw.Draw(canvas).text((pad_x - left, pad_y - top), text, fill=int(rng.integers(0, 50)), **style)
    return np.asarray(canvas, dtype=np.uint8)


def _soft(rng: np.random.Generator, shape: tuple[int, int], coverage: float) -> np.ndarray:
    noise = fractal_noise(shape, int(rng.integers(1, 4)), 3, rng)
    return np.clip((noise - np.quantile(noise, 1 - coverage)) / 0.15, 0, 1)


def age(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Turn a clean cell into a photographed register cell (grayscale uint8)."""
    img = clean
    if rng.random() < 0.4:  # stroke weight: thinner or bolder pen
        kernel = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, kernel) if rng.random() < 0.5 else cv2.dilate(img, kernel)
    img = cv2.copyMakeBorder(img, 8, 8, 4, 4, cv2.BORDER_CONSTANT, value=255)  # room to rotate without clipping
    h, w = img.shape
    if rng.random() < 0.7:  # slight rotation and shear, as a hand-ruled row is never level
        angle, shear = rng.uniform(-2.5, 2.5), rng.uniform(-0.15, 0.15)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        m[0, 1] += shear
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)

    alpha = (255.0 - img.astype(np.float64)) / 255.0
    alpha *= 1.0 - rng.uniform(0.0, 0.7) * _soft(rng, (h, w), rng.uniform(0.1, 0.6))  # faded iron-gall ink
    alpha = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(0.3, 1.4))

    paper = rng.uniform(150, 235) * (1.0 + 0.12 * fractal_noise((h, w), int(rng.integers(1, 4)), 3, rng))
    for _ in range(int(rng.integers(0, 3))):  # tea and water stains
        paper *= 1.0 - rng.uniform(0.1, 0.35) * _soft(rng, (h, w), rng.uniform(0.05, 0.4))
    page = paper * (1 - alpha) + rng.uniform(10, 70) * alpha

    if rng.random() < 0.5:  # cell borders: ruled columns and the row line, partly cut by the crop
        rule = rng.uniform(30, 110)
        t = int(rng.integers(1, 3))
        if rng.random() < 0.6:
            for x in (int(rng.integers(0, 4)), w - 1 - int(rng.integers(0, 4))):
                cv2.line(page, (x, 0), (x, h), rule, t)
        if rng.random() < 0.6:
            y = h - 1 - int(rng.integers(0, 5))
            cv2.line(page, (0, y), (w, y), rule, t)

    page += rng.normal(0, rng.uniform(2, 9), page.shape)  # sensor grain
    page = np.clip(page, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:  # low-resolution phone photo
        f = rng.uniform(0.45, 0.85)
        small = cv2.resize(page, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        page = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.6:
        ok, buf = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])
        if ok:
            page = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return page


def generate(num_cells: int, out_dir: Path, fonts: Sequence[str], seed: int = 0) -> Path:
    """Write ``num_cells`` PNGs under ``out_dir/images`` and the manifest ``out_dir/cells.ocr.csv``."""
    text_rng, img_rng = random.Random(seed), np.random.default_rng(seed)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "cells.ocr.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "text", "source", "group"])
        for i in range(num_cells):
            text = cell_text(text_rng)
            img = age(render_clean(text, str(img_rng.choice(list(fonts))), img_rng), img_rng)
            name = f"images/cell_{i:06d}.png"
            cv2.imwrite(str(out_dir / name), img)
            writer.writerow([name, normalize_label(text), SOURCE, f"page_{i // CELLS_PER_GROUP:05d}"])
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{num_cells} cells", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--num-cells", type=int, default=30000)
    p.add_argument("--out-dir", type=Path, default=Path("data/ocr_cells"))
    p.add_argument("--font", nargs="*", default=[], help="Extra Urdu .ttf/.otf fonts")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    fonts = sorted({*discover_urdu_fonts(args.font), *([str(REPO_FONT)] if REPO_FONT.exists() else [])})
    if not fonts:
        raise SystemExit("No Urdu font found. Pass --font <Nastaliq.ttf>.")
    print("fonts:", ", ".join(Path(f).name for f in fonts), flush=True)
    manifest = generate(args.num_cells, args.out_dir, fonts, args.seed)
    print(f"wrote {args.num_cells} cells -> {manifest}", flush=True)


if __name__ == "__main__":
    main()
