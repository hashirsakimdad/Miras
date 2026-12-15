"""Synthetic *Register Haqdaran Zameen* pages in the real layout, with the answer for every page.

The Weeks 1-2 generator makes 256x256 tiles for the inpainting model. Table reading needs whole pages that look
like the register the patwari keeps, which the first real image (a 2011 Rawalpindi register) showed to be unlike a
ruled grid:

* right to left: khewat, khatooni, owner (3 الف), 2-4 narrow share columns, cultivator, khasra, area (two narrow
  columns), irrigation, rent, demand, remarks; widths scaled from the real page with random variation;
* a ruled header with column titles; below it the column rules are faint, broken and drift a little, and there
  are **no rules between entries**;
* holdings (khewats) of 1-5 owners, each owner on its own line and underlined; khewat and khatooni numbers written
  once, on the holding's first owner; khasra numbers and areas on lines of their own, not lined up with owners;
* aged paper, faded ink and a small tilt.

``RegisterPage.truth`` holds, per owner, the fields and the boxes where they were written, so a reader can be
scored without OCR (``ml_pipeline.evaluation.register_reading_eval``).

    python -m ml_pipeline.dataset_gen.synthesize_register --num-pages 20 --out-dir data/synthetic_register
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ml_pipeline.dataset_gen.synthesize_degradation import URDU_DIGITS, fractal_noise
from ml_pipeline.llm_finetune.synthesize_rows import _owner, _share

FONT = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoNastaliqUrdu-Variable.ttf"

# Right-to-left column widths on the 2011 register (785 px crop); the page is drawn at about 2.2x that.
REAL_WIDTHS = {
    "khewat": 36,
    "khatooni": 36,
    "owner": 107,
    "share": 38,  # each of 2-4 share columns
    "cultivator": 105,
    "khasra": 67,
    "area": 38,  # each of 2 area columns
    "irrigation": 71,
    "rent": 51,
    "demand": 53,
    "remarks": 57,
}
TITLES = {
    "khewat": "نمبر کھیوٹ",
    "khatooni": "نمبر کھتونی",
    "owner": "نام مالک معہ حصہ",
    "share": "حصہ",
    "cultivator": "نام کاشتکار",
    "khasra": "نمبر خسرہ",
    "area": "رقبہ",
    "irrigation": "وسائل آبپاشی",
    "rent": "لگان",
    "demand": "مطالبہ",
    "remarks": "کیفیت",
}
CULTIVATORS = ["مشترکہ مالکان", "خود کاشت", "مالکان"]


Box = tuple[int, int, int, int]  # x, y, w, h


@dataclass
class OwnerTruth:
    khewat_no: str
    khatooni_no: str
    owner_details: str
    share_fraction: str
    owner_box: Box
    share_box: Box
    khewat_box: Box  # where this holding's khewat number is written (on its first owner's line)
    khatooni_box: Box
    holding: int


@dataclass
class RegisterPage:
    image: np.ndarray
    columns: dict[str, list[tuple[int, int]]]  # role -> x ranges (left, right)
    header_bottom: int
    truth: list[OwnerTruth] = field(default_factory=list)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.RAQM)


def _fit(draw: ImageDraw.ImageDraw, text: str, size: int, max_w: int) -> ImageFont.FreeTypeFont:
    while size > 12:
        font = _font(size)
        left, _, right, _ = draw.textbbox((0, 0), text, font=font, direction="rtl", language="ur")
        if right - left <= max_w:
            return font
        size -= 2
    return _font(size)


def _write(draw: ImageDraw.ImageDraw, x_right: int, y_mid: int, text: str, font: ImageFont.FreeTypeFont) -> Box:
    """Right-aligned Urdu text; returns its ink box."""
    draw.text((x_right, y_mid), text, font=font, fill=0, anchor="rm", direction="rtl", language="ur")
    left, top, right, bottom = draw.textbbox(
        (x_right, y_mid), text, font=font, anchor="rm", direction="rtl", language="ur"
    )
    return (int(left), int(top), int(right - left), int(bottom - top))


def _layout(rng: np.random.Generator, scale: float, n_shares: int) -> list[tuple[str, int]]:
    roles = ["khewat", "khatooni", "owner"] + ["share"] * n_shares + ["cultivator", "khasra", "area", "area"]
    roles += ["irrigation", "rent", "demand", "remarks"]
    return [(r, int(REAL_WIDTHS[r] * scale * rng.uniform(0.9, 1.1))) for r in roles]  # right to left


def _broken_rule(ink: np.ndarray, x: int, y0: int, y1: int, rng: np.random.Generator, keep: float) -> None:
    """A hand-ruled column line: pieces with gaps, drifting a pixel or two."""
    y = y0
    drift = 0.0
    while y < y1:
        run = int(rng.integers(15, 70))
        drift = float(np.clip(drift + rng.normal(0, 0.6), -3, 3))
        if rng.random() < keep:
            cv2.line(ink, (x + int(drift), y), (x + int(drift), min(y1, y + run)), 0, int(rng.integers(1, 3)))
        y += run


def make_register_page(rng: np.random.Generator, seed: int = 0, tilt_deg: float | None = None) -> RegisterPage:
    py = random.Random(seed)
    scale = float(rng.uniform(2.0, 2.5))
    cols = _layout(rng, scale, n_shares=int(rng.integers(2, 5)))
    margin = int(rng.integers(30, 60))
    width = margin * 2 + sum(w for _, w in cols)
    height = int(width * rng.uniform(0.62, 0.75))

    xs_rtl = [width - margin]
    for _, w in cols:
        xs_rtl.append(xs_rtl[-1] - w)
    bands = {i: (xs_rtl[i + 1], xs_rtl[i]) for i in range(len(cols))}  # (left, right) per column, right to left
    columns: dict[str, list[tuple[int, int]]] = {}
    for i, (role, _) in enumerate(cols):
        columns.setdefault(role, []).append(bands[i])

    ink_img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(ink_img)
    top = int(rng.integers(40, 90))
    header_h = int(rng.integers(120, 170))
    header_bottom = top + header_h
    title_font = _font(int(rng.integers(14, 18)))
    for i, (role, _) in enumerate(cols):
        left, right = bands[i]
        if role in ("share", "area") and i > 0 and cols[i - 1][0] == role:
            continue  # one title over a group of sub-columns
        _write(
            draw,
            right - 4,
            top + header_h // 2,
            TITLES[role],
            _fit(draw, TITLES[role], title_font.size, right - left - 6),
        )

    # Body: holdings of owners, each owner on its own underlined line.
    owner_l, owner_r = columns["owner"][0]
    share_cols = columns["share"]
    line_h = int(rng.integers(44, 58))
    y = header_bottom + int(rng.integers(20, 35))
    bottom_limit = height - 50
    size = int(rng.integers(22, 28))
    truth: list[OwnerTruth] = []
    holding = 0
    khewat_no = int(rng.integers(1, 400))
    khatooni_no = khewat_no + int(rng.integers(0, 30))
    khasra_no = int(rng.integers(50, 2500))
    while y + line_h * 2 < bottom_limit:
        n_owners = int(rng.integers(1, 6))
        if y + line_h * n_owners > bottom_limit:
            n_owners = max(1, (bottom_limit - y) // line_h)
        kw, kt = str(khewat_no).translate(URDU_DIGITS), str(khatooni_no).translate(URDU_DIGITS)
        mid = y + line_h // 2
        kw_box = _write(
            draw,
            columns["khewat"][0][1] - 4,
            mid,
            kw,
            _fit(draw, kw, size - 2, columns["khewat"][0][1] - columns["khewat"][0][0] - 8),
        )
        kt_box = _write(
            draw,
            columns["khatooni"][0][1] - 4,
            mid,
            kt,
            _fit(draw, kt, size - 2, columns["khatooni"][0][1] - columns["khatooni"][0][0] - 8),
        )
        cult = str(rng.choice(CULTIVATORS))
        cl, cr = columns["cultivator"][0]
        _write(draw, cr - 6, mid, cult, _fit(draw, cult, size - 2, cr - cl - 12))
        # Khasra numbers with their areas, on lines of their own (not one per owner).
        ky = y
        for _ in range(int(rng.integers(1, n_owners + 2))):
            if ky + line_h > bottom_limit:
                break
            kmid = ky + int(line_h * 0.45)
            kl, kr = columns["khasra"][0]
            kn = str(khasra_no).translate(URDU_DIGITS)
            _write(draw, kr - 6, kmid, kn, _fit(draw, kn, size - 2, kr - kl - 12))
            for (al, ar), value in zip(columns["area"][::-1], (rng.integers(0, 40), rng.integers(0, 20)), strict=True):
                v = str(int(value)).translate(URDU_DIGITS)
                _write(draw, ar - 5, kmid, v, _fit(draw, v, size - 4, ar - al - 10))
            khasra_no += int(rng.integers(1, 9))
            ky += int(line_h * rng.uniform(0.7, 1.0))
        for _ in range(n_owners):
            mid = y + line_h // 2
            name, _ = _owner(py)
            owner_box = _write(draw, owner_r - 6, mid, name, _fit(draw, name, size, owner_r - owner_l - 14))
            share_text, _share_value = _share(py, "ascii" if py.random() < 0.5 else "urdu")
            sl, sr = share_cols[int(rng.integers(0, len(share_cols)))]
            share_box = _write(draw, sr - 4, mid, share_text, _fit(draw, share_text, size - 2, sr - sl - 8))
            uy = owner_box[1] + owner_box[3] + int(rng.integers(2, 5))  # the patwari's underline
            ux0 = owner_l + int(rng.integers(8, 40))
            draw.line(
                [(ux0, uy + int(rng.integers(-2, 3))), (owner_r - int(rng.integers(4, 12)), uy)],
                fill=0,
                width=int(rng.integers(1, 3)),
            )
            truth.append(
                OwnerTruth(
                    khewat_no=str(khewat_no),
                    khatooni_no=str(khatooni_no),
                    owner_details=name,
                    share_fraction=share_text,
                    owner_box=owner_box,
                    share_box=share_box,
                    khewat_box=kw_box,
                    khatooni_box=kt_box,
                    holding=holding,
                )
            )
            y += line_h
        y += int(rng.integers(10, 30))  # a little space before the next holding
        holding += 1
        khewat_no += int(rng.integers(1, 4))
        khatooni_no += int(rng.integers(1, 4))
        khasra_no += int(rng.integers(5, 40))

    ink = np.array(ink_img)
    for yy in (top, top + int(header_h * 0.3), header_bottom):  # header rules run across the whole table
        cv2.line(ink, (xs_rtl[-1], yy), (xs_rtl[0], yy), 0, int(rng.integers(1, 3)))
    keep = float(rng.uniform(0.55, 0.9))
    for x in xs_rtl:
        cv2.line(ink, (x, top), (x, header_bottom), 0, 2)
        _broken_rule(ink, x, header_bottom, height - 40, rng, keep)

    page = _age(ink, rng)
    if tilt_deg is None:
        tilt_deg = float(rng.uniform(-1.2, 1.2))
    page, truth = _tilt(page, truth, tilt_deg)
    return RegisterPage(image=page, columns=columns, header_bottom=header_bottom, truth=truth)


def _age(ink: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ink on aged paper: tinted, blotchy, grainy; ink faded in places."""
    h, w = ink.shape
    base = np.array([rng.uniform(150, 200), rng.uniform(185, 225), rng.uniform(205, 240)])
    blotch = fractal_noise((h, w), int(rng.integers(2, 5)), 4, rng)
    paper = base[None, None, :] * (1.0 + 0.10 * blotch[..., None]) + rng.normal(0, 3, (h, w, 1))
    alpha = (255.0 - ink.astype(np.float64)) / 255.0
    fade = fractal_noise((h, w), int(rng.integers(1, 4)), 3, rng)
    alpha *= 1.0 - rng.uniform(0.2, 0.5) * np.clip((fade - np.quantile(fade, 0.6)) / 0.2, 0, 1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), float(rng.uniform(0.5, 1.0)))
    ink_color = np.array([rng.uniform(20, 60), rng.uniform(20, 50), rng.uniform(20, 50)])
    out = paper * (1 - alpha[..., None]) + ink_color[None, None, :] * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _tilt(page: np.ndarray, truth: list[OwnerTruth], deg: float) -> tuple[np.ndarray, list[OwnerTruth]]:
    """A phone photo is rarely square to the page: rotate it, and the answer boxes with it."""
    h, w = page.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    border = tuple(int(v) for v in page[5, 5])
    rotated = cv2.warpAffine(page, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)

    def move(box: Box) -> Box:
        x, y, bw, bh = box
        pts = np.array([[x, y, 1], [x + bw, y, 1], [x, y + bh, 1], [x + bw, y + bh, 1]], np.float64) @ m.T
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

    moved = [
        OwnerTruth(
            **{
                **asdict(t),
                "owner_box": move(t.owner_box),
                "share_box": move(t.share_box),
                "khewat_box": move(t.khewat_box),
                "khatooni_box": move(t.khatooni_box),
            }
        )
        for t in truth
    ]
    return rotated, moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-pages", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic_register"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.num_pages):
        seed = args.seed + i
        page = make_register_page(np.random.default_rng(seed), seed=seed)
        cv2.imwrite(str(args.out_dir / f"register_{i:04d}.png"), page.image)
        answer = {
            "columns": page.columns,
            "header_bottom": page.header_bottom,
            "owners": [asdict(t) for t in page.truth],
        }
        (args.out_dir / f"register_{i:04d}.json").write_text(
            json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(f"wrote {args.num_pages} pages to {args.out_dir}")


if __name__ == "__main__":
    main()
