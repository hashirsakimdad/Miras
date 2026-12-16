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
import functools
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
LINE_BREAK_WORDS = frozenset({"ولد", "بنت", "زوجہ", "بیوہ", "قوم", "سکنہ"})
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
    owner_lines: int = 1  # a long name the patwari wrote on two lines is still one owner


@dataclass
class KhasraTruth:
    khewat_no: str  # the holding the line is written in
    khasra_no: str  # "" on a total line
    kanal: int
    marla: int
    is_total: bool
    box: Box  # the line across the khasra and area columns


@dataclass
class RegisterPage:
    image: np.ndarray
    columns: dict[str, list[tuple[int, int]]]  # role -> x ranges (left, right)
    header_bottom: int
    truth: list[OwnerTruth] = field(default_factory=list)
    khasra: list[KhasraTruth] = field(default_factory=list)


@functools.lru_cache(maxsize=256)
def _font(size: int) -> ImageFont.FreeTypeFont:
    # Cached: FreeType keeps its glyph cache per font object, and a new object for every measurement made a
    # phone-sized page take over a minute.
    return ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.RAQM)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font, direction="rtl", language="ur")
    return int(right - left)


def _fit(draw: ImageDraw.ImageDraw, text: str, size: int, max_w: int) -> ImageFont.FreeTypeFont:
    """The largest font up to ``size`` (not under 12) in which ``text`` fits ``max_w``. Width grows with the size,
    so one measurement gives the size to try; a few more steps down cover rounding."""
    width = _text_width(draw, text, _font(size))
    if width <= max_w:
        return _font(size)
    size = max(12, int(size * max_w / max(width, 1)))
    while size > 12 and _text_width(draw, text, _font(size)) > max_w:
        size -= 1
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


def _broken_rule(
    ink: np.ndarray, x: int, y0: int, y1: int, rng: np.random.Generator, keep: float, k: float = 1.0
) -> None:
    """A hand-ruled column line: pieces with gaps, drifting a pixel or two (``k``: page size factor)."""
    y = y0
    drift = 0.0
    while y < y1:
        run = int(rng.integers(15, 70) * k)
        drift = float(np.clip(drift + rng.normal(0, 0.6), -3, 3))
        if rng.random() < keep:
            x_at = x + int(drift * k)
            cv2.line(ink, (x_at, y), (x_at, min(y1, y + run)), 0, max(1, int(rng.integers(1, 3) * k)))
        y += run


def make_register_page(
    rng: np.random.Generator,
    seed: int = 0,
    tilt_deg: float | None = None,
    scale: float | None = None,
    two_line_rate: float = 0.25,
) -> RegisterPage:
    """``scale``: page size against the 2011 register image (785 px wide). Left out, 2.0-2.5 (about 1,900 px wide,
    a scan at low resolution); a phone photo of a register page is about 5 (about 4,000 px). Text, rules and
    spacing grow with it, so the same seed gives the same page at another resolution. ``two_line_rate``: share of
    long owner entries written on two lines."""
    py = random.Random(seed)
    drawn = float(rng.uniform(2.0, 2.5))
    k = 1.0 if scale is None else scale / 2.25

    def px(v: float) -> int:
        return int(round(v * k))

    scale = drawn if scale is None else scale
    cols = _layout(rng, scale, n_shares=int(rng.integers(2, 5)))
    margin = px(rng.integers(30, 60))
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
    top = px(rng.integers(40, 90))
    header_h = px(rng.integers(120, 170))
    header_bottom = top + header_h
    title_font = _font(px(rng.integers(14, 18)))
    for i, (role, _) in enumerate(cols):
        left, right = bands[i]
        if role in ("share", "area") and i > 0 and cols[i - 1][0] == role:
            continue  # one title over a group of sub-columns
        _write(
            draw,
            right - px(4),
            top + header_h // 2,
            TITLES[role],
            _fit(draw, TITLES[role], title_font.size, right - left - px(6)),
        )

    # Body: holdings of owners, each owner on its own underlined line.
    owner_l, owner_r = columns["owner"][0]
    share_cols = columns["share"]
    line_h = px(rng.integers(44, 58))
    y = header_bottom + px(rng.integers(20, 35))
    bottom_limit = height - px(50)
    size = px(rng.integers(22, 28))
    truth: list[OwnerTruth] = []
    khasra_truth: list[KhasraTruth] = []
    holding = 0
    khewat_no = int(rng.integers(1, 400))
    khatooni_no = khewat_no + int(rng.integers(0, 30))
    khasra_no = int(rng.integers(50, 2500))
    # Khasra numbers with their areas, on lines of their own (not one per owner). The area has two narrow parts,
    # kanal on the right (read first) and marla on the left. Under most holdings' khasra lines the patwari rules the
    # area column and writes the total below.
    kl, kr = columns["khasra"][0]
    (rl, rr), (ll, lr) = columns["area"]  # right part, then left part

    def area_line(kmid: int, khewat: int, kanal: int, marla: int, khasra: str, total: bool) -> None:
        boxes = []
        if khasra:
            kn = khasra.translate(URDU_DIGITS)
            boxes.append(_write(draw, kr - px(6), kmid, kn, _fit(draw, kn, size - px(2), kr - kl - px(12))))
        for (al, ar), value in (((rl, rr), kanal), ((ll, lr), marla)):
            v = str(value).translate(URDU_DIGITS)
            boxes.append(_write(draw, ar - px(5), kmid, v, _fit(draw, v, size - px(4), ar - al - px(10))))
        y0 = min(b[1] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        right = rr if total else kr
        khasra_truth.append(KhasraTruth(str(khewat), khasra, kanal, marla, total, (ll, y0, right - ll, y1 - y0)))

    while y + line_h * 2 < bottom_limit:
        n_owners = int(rng.integers(1, 6))
        if y + line_h * n_owners > bottom_limit:
            n_owners = max(1, (bottom_limit - y) // line_h)
        kw, kt = str(khewat_no).translate(URDU_DIGITS), str(khatooni_no).translate(URDU_DIGITS)
        mid = y + line_h // 2
        kw_box = _write(
            draw,
            columns["khewat"][0][1] - px(4),
            mid,
            kw,
            _fit(draw, kw, size - px(2), columns["khewat"][0][1] - columns["khewat"][0][0] - px(8)),
        )
        kt_box = _write(
            draw,
            columns["khatooni"][0][1] - px(4),
            mid,
            kt,
            _fit(draw, kt, size - px(2), columns["khatooni"][0][1] - columns["khatooni"][0][0] - px(8)),
        )
        cult = str(rng.choice(CULTIVATORS))
        cl, cr = columns["cultivator"][0]
        _write(draw, cr - px(6), mid, cult, _fit(draw, cult, size - px(2), cr - cl - px(12)))
        ky = y
        written: list[tuple[int, int]] = []
        for _ in range(int(rng.integers(1, n_owners + 2))):
            if ky + line_h * (2.2 if written else 1) > bottom_limit:
                break
            kanal, marla = int(rng.integers(0, 40)), int(rng.integers(0, 20))
            area_line(ky + int(line_h * 0.45), khewat_no, kanal, marla, str(khasra_no), False)
            written.append((kanal, marla))
            khasra_no += int(rng.integers(1, 9))
            ky += int(line_h * rng.uniform(0.7, 1.0))
        if written and rng.random() < 0.7 and ky + line_h < bottom_limit:
            rule_y = ky + int(line_h * 0.12)
            draw.line(
                [
                    (ll + px(rng.integers(3, 8)), rule_y + px(rng.integers(-1, 2))),
                    (rr - px(rng.integers(3, 8)), rule_y),
                ],
                fill=0,
                width=max(1, px(rng.integers(1, 3))),
            )
            marlas = sum(20 * a + b for a, b in written)
            ky += int(line_h * 0.3)
            area_line(ky + int(line_h * 0.45), khewat_no, marlas // 20, marlas % 20, "", True)
            ky += int(line_h * rng.uniform(0.8, 1.0))
        khasra_bottom = ky
        for _ in range(n_owners):
            mid = y + line_h // 2
            room = owner_r - owner_l - px(14)
            name, _ = _owner(py)
            lines, extra = 1, 0  # extra: height the second line adds to the entry
            wraps = py.random() < two_line_rate
            long_name = _text_width(draw, name, _font(size)) > room  # it would have to be written small
            if wraps and long_name and len(name.split()) >= 4 and y + int(line_h * 1.8) + line_h < bottom_limit:
                # A name too long for one line in the patwari's usual writing, written on two, the underline under
                # the second (the real register does this with names that carry qaum and sakin). A patwari breaks
                # the line before a part of the description (ولد, قوم, سکنہ ...), where the halves are most even;
                # else at the most even word gap.
                words = name.split()
                breaks = [i for i in range(1, len(words)) if words[i] in LINE_BREAK_WORDS] or list(range(1, len(words)))
                cut = min(
                    breaks,
                    key=lambda i: abs(
                        _text_width(draw, " ".join(words[:i]), _font(size))
                        - _text_width(draw, " ".join(words[i:]), _font(size))
                    ),
                )
                halves = [" ".join(words[:cut]), " ".join(words[cut:])]
                name_font = min((_fit(draw, half, size, room) for half in halves), key=lambda f: f.size)
                first = _write(draw, owner_r - px(6), mid, halves[0], name_font)
                mid2 = mid + int(first[3] * rng.uniform(0.85, 1.05))
                second = _write(draw, owner_r - px(6), mid2, halves[1], name_font)
                x0, y0 = min(first[0], second[0]), min(first[1], second[1])
                x1 = max(first[0] + first[2], second[0] + second[2])
                y1 = max(first[1] + first[3], second[1] + second[3])
                owner_box = (x0, y0, x1 - x0, y1 - y0)
                # The next entry starts as far below this one's second line as it would below a single line.
                extra = mid2 - mid + px(4)
                lines = 2  # the share is written beside the first line
            else:
                # A patwari does not write across a column rule: a name too long for the column even in small
                # writing is drawn again.
                for _try in range(20):
                    name_font = _fit(draw, name, size, room)
                    if _text_width(draw, name, name_font) <= room:
                        break
                    name, _ = _owner(py)
                owner_box = _write(draw, owner_r - px(6), mid, name, name_font)
            share_text, _share_value = _share(py, "ascii" if py.random() < 0.5 else "urdu")
            sl, sr = share_cols[int(rng.integers(0, len(share_cols)))]
            share_box = _write(draw, sr - px(4), mid, share_text, _fit(draw, share_text, size - px(2), sr - sl - px(8)))
            uy = owner_box[1] + owner_box[3] + px(rng.integers(2, 5))  # the patwari's underline
            ux0 = owner_l + px(rng.integers(8, 40))
            draw.line(
                [(ux0, uy + px(rng.integers(-2, 3))), (owner_r - px(rng.integers(4, 12)), uy)],
                fill=0,
                width=max(1, px(rng.integers(1, 3))),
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
                    owner_lines=lines,
                )
            )
            y += line_h + max(0, extra)
        y = max(y, khasra_bottom)  # a holding with more khasra lines than owners is as tall as its khasra lines
        y += px(rng.integers(10, 30))  # a little space before the next holding
        holding += 1
        khewat_no += int(rng.integers(1, 4))
        khatooni_no += int(rng.integers(1, 4))
        khasra_no += int(rng.integers(5, 40))

    ink = np.array(ink_img)
    for yy in (top, top + int(header_h * 0.3), header_bottom):  # header rules run across the whole table
        cv2.line(ink, (xs_rtl[-1], yy), (xs_rtl[0], yy), 0, max(1, px(rng.integers(1, 3))))
    keep = float(rng.uniform(0.55, 0.9))
    for x in xs_rtl:
        cv2.line(ink, (x, top), (x, header_bottom), 0, max(2, px(2)))
        _broken_rule(ink, x, header_bottom, height - px(40), rng, keep, k)

    page = _age(ink, rng, k)
    if tilt_deg is None:
        tilt_deg = float(rng.uniform(-1.2, 1.2))
    page, truth, khasra_truth = _tilt(page, truth, tilt_deg, khasra_truth)
    return RegisterPage(image=page, columns=columns, header_bottom=header_bottom, truth=truth, khasra=khasra_truth)


def _smooth_noise(shape: tuple[int, int], base_res: int, octaves: int, rng: np.random.Generator) -> np.ndarray:
    """``fractal_noise`` made at a quarter of the size and enlarged: it varies over hundreds of pixels, and at full
    size a phone-sized page took over a minute and most of a gigabyte."""
    h, w = shape
    small = fractal_noise((max(8, h // 4), max(8, w // 4)), base_res, octaves, rng).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _age(ink: np.ndarray, rng: np.random.Generator, k: float = 1.0) -> np.ndarray:
    """Ink on aged paper: tinted, blotchy, grainy; ink faded in places (``k``: page size factor, for the blur).

    float32 throughout: a phone-sized page is 4,000 x 2,800 px, and float64 copies of it ran short of memory."""
    h, w = ink.shape
    base = np.array([rng.uniform(150, 200), rng.uniform(185, 225), rng.uniform(205, 240)], np.float32)
    shade = 1.0 + 0.10 * _smooth_noise((h, w), int(rng.integers(2, 5)), 4, rng)  # blotches, shared by the channels
    grain = rng.standard_normal((h, w), dtype=np.float32) * 3.0
    alpha = (255.0 - ink.astype(np.float32)) / 255.0
    fade = _smooth_noise((h, w), int(rng.integers(1, 4)), 3, rng)
    alpha *= 1.0 - np.float32(rng.uniform(0.2, 0.5)) * np.clip((fade - np.quantile(fade, 0.6)) / 0.2, 0, 1)
    del fade
    alpha = cv2.GaussianBlur(alpha, (0, 0), float(rng.uniform(0.5, 1.0)) * k)
    ink_color = np.array([rng.uniform(20, 60), rng.uniform(20, 50), rng.uniform(20, 50)], np.float32)
    out = np.empty((h, w, 3), np.uint8)
    for c in range(3):  # one channel at a time keeps a phone-sized page under ~300 MB
        channel = base[c] * shade + grain
        channel += (ink_color[c] - channel) * alpha
        out[..., c] = np.clip(channel, 0, 255)
    return out


def _tilt(
    page: np.ndarray, truth: list[OwnerTruth], deg: float, khasra: list[KhasraTruth] | None = None
) -> tuple[np.ndarray, list[OwnerTruth], list[KhasraTruth]]:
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
    lines = [KhasraTruth(**{**asdict(t), "box": move(t.box)}) for t in khasra or []]
    return rotated, moved, lines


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
