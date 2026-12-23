"""Jamabandi table extraction: ruled-grid detection -> column slicing -> Urdu OCR -> per-cell damage flags.

Flags per field (Core Rules 2 & 3):
* overlaps ``mask == 1`` at all                      -> ``reconstructed_flags`` (amber, clerk must verify)
* overlaps damage that was NOT reconstructed          -> value ``[ILLEGIBLE — MANUAL ENTRY REQUIRED]``
  (locked-out large tear, or no model loaded)            + ``illegible_fields``
* OCR confidence below ``ocr_min_confidence``         -> ``low_confidence_fields``

Columns are read right-to-left (Urdu). ``DEFAULT_COLUMNS`` maps them to fields; extra columns are ignored.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from backend.app.agents.revenue_math import normalize_digits, parse_share
from backend.app.schemas.document import ILLEGIBLE, CellBox, JamabandiRecord, JamabandiRow, KhasraLine, LandArea

log = logging.getLogger(__name__)

DEFAULT_COLUMNS: tuple[str, ...] = ("khewat_no", "khatooni_no", "owner_details", "share_fraction", "land_area")
LINE_FRACTION = 0.5  # a ruled line must span at least half the page (after closing small gaps)
MIN_CELL_PX = 14
COLUMN_COVERAGE = 0.3  # a broken column rule must cover this much of the page height, gaps allowed
COLUMN_MAX_SKEW_DEG = 2.0  # slant of a phone photo that column detection straightens out
COLUMN_WOBBLE_PX = 2  # sideways drift of a hand-ruled line
STRAIGHTEN_MIN_SLANT = 0.003  # tilt (about 0.2 degrees) above which a register page is read straightened
CELL_INSET_PX = 3
MIN_INK_RATIO = 0.004  # below this a cell is treated as blank
MIN_DAMAGE_PX = 12  # ignore single-pixel slivers from the mask margin
# Damage at least this part of a written number's height, both ways, can hide a (one-digit) number.
LOST_NUMBER_MIN = 0.5
CRNN_MARGIN_PX = 8  # white paper put around a cell before the CRNN reads it
REGISTER_OWNER_PX = 240  # owner column width on the pages the register limits were tuned on
REGISTER_SHRINK_ABOVE = 1.4  # pages this much larger are laid out shrunk to that size
EDGE_RULE_PX = 8  # a drifting column rule reaches this far into a column band
MIN_GAP_PX = 3  # blank rows that set entries apart (fewer is a letter cut off its own line)
TWO_LINE_GAP = 0.6  # lines of one entry sit closer than this many line heights
TALL_LINE = 1.7  # a run this many single lines tall holds touching lines
MAX_UNDERLINE_PX = 5  # thicker horizontal ink is a blot, not the line a patwari draws under a name


# The shape of what is written in each field, for the OCR's decoder: a khewat number cannot read as letters, and
# a share's slash cannot read as a "1" (1/32 -> 1132). The grid layout's area cell holds the whole "2-5-0".
FIELD_KIND: dict[str, str] = {"khewat_no": "number", "khatooni_no": "number", "share_fraction": "share"}


class OCREngine(Protocol):
    name: str

    def read(self, cell_gray: np.ndarray, kind: str = "text") -> tuple[str, float]: ...


class NullOCREngine:
    """No OCR installed: every cell comes back empty with confidence 0, so the clerk types it."""

    name = "none"

    def read(self, cell_gray: np.ndarray, kind: str = "text") -> tuple[str, float]:
        return "", 0.0


class PaddleOCREngine:
    name = "paddleocr"

    def __init__(self, lang: str = "ur") -> None:
        from paddleocr import PaddleOCR

        self._ocr = PaddleOCR(lang=lang, use_angle_cls=False, show_log=False)

    def read(self, cell_gray: np.ndarray, kind: str = "text") -> tuple[str, float]:
        image = cv2.cvtColor(cell_gray, cv2.COLOR_GRAY2BGR)
        result = self._ocr.ocr(image, cls=False)
        lines = [line for page in (result or []) for line in (page or [])]
        if not lines:
            return "", 0.0
        # PaddleOCR returns [box, (text, score)]; order lines top-to-bottom, words right-to-left.
        lines.sort(key=lambda ln: (min(p[1] for p in ln[0]), -max(p[0] for p in ln[0])))
        text = " ".join(str(ln[1][0]) for ln in lines).strip()
        conf = float(min(ln[1][1] for ln in lines))
        return text, conf


class CRNNEngine:
    """Miras' own handwritten-Urdu line recogniser (``ml_pipeline/ocr``): UNHD, PUCIT-OHUL, Urdu OCR lines.

    Confidence is the weakest character's probability, so a single doubtful letter sends the cell to the clerk.
    """

    name = "crnn"

    def __init__(self, weights: Path, device: str = "cpu") -> None:
        from ml_pipeline.ocr.recognizer import CRNNRecognizer

        self._rec = CRNNRecognizer(weights, device=device)

    def read(self, cell_gray: np.ndarray, kind: str = "text") -> tuple[str, float]:
        """``kind``: the field's shape (see ``FIELD_KIND``); number fields decode only to numbers."""
        # Cells are cut tight to the ink; the recogniser was trained on lines with paper around the writing, and on
        # synthetic register pages a clean "356" cut tight read as "85". A white margin fixes that.
        pad = CRNN_MARGIN_PX
        padded = cv2.copyMakeBorder(cell_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        return self._rec.read(padded, kind)


def make_ocr_engine(kind: str = "auto", crnn_weights: Path | None = None, device: str = "cpu") -> OCREngine:
    """``auto``: our CRNN when its weights exist, else PaddleOCR if installed, else manual entry."""
    if kind in ("auto", "crnn"):
        if crnn_weights is not None and Path(crnn_weights).exists():
            try:
                return CRNNEngine(Path(crnn_weights), device=device)
            except Exception as exc:
                if kind == "crnn":
                    raise
                log.warning("CRNN OCR failed to load (%s); trying PaddleOCR", exc)
        elif kind == "crnn":
            raise FileNotFoundError(f"OCR_WEIGHTS_PATH not found: {crnn_weights}")
    if kind in ("auto", "paddleocr"):
        try:
            return PaddleOCREngine()
        except Exception as exc:  # not installed or failed to load models
            if kind == "paddleocr":
                raise
            log.warning("PaddleOCR unavailable (%s); cells will need manual entry", exc)
    return NullOCREngine()


def _line_positions(line_mask: np.ndarray, axis: int, min_fraction: float) -> list[int]:
    """Centers of ruled lines from a morphologically isolated line mask. ``axis=1`` -> horizontal lines (y)."""
    length = line_mask.shape[axis]
    profile = (line_mask > 0).sum(axis=axis)
    hits = np.flatnonzero(profile >= min_fraction * length)
    if hits.size == 0:
        return []
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > 2) + 1)
    return [int(g.mean()) for g in groups]


def detect_grid(binary: np.ndarray, min_fraction: float = LINE_FRACTION) -> tuple[list[int], list[int]]:
    """Return (row_lines_y, col_lines_x) of the ruled register table, top->bottom and left->right."""
    ink = (binary == 0).astype(np.uint8) * 255
    h, w = ink.shape
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 1)))
    horiz = cv2.morphologyEx(horiz, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 15), 1)))
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 20))))
    vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 15))))
    ys = _drop_close(_line_positions(horiz, axis=1, min_fraction=min_fraction))
    xs = _drop_close(_line_positions(vert, axis=0, min_fraction=min_fraction))
    return _table_lines(ys, xs, horiz, vert)


def _table_lines(
    ys: list[int], xs: list[int], horiz: np.ndarray, vert: np.ndarray, reach: int = 4
) -> tuple[list[int], list[int]]:
    """Keep the lines that form the table: rules cross each other, while the edges of a cropped photo (or a
    page border outside the table) only meet at corners. A stray edge line made an extra row or column and
    shifted every field by one. Verticals must cross >= 3 horizontals, then horizontals >= 2 kept verticals;
    if that leaves too little (a tiny table), the lines are returned unfiltered."""

    def crosses(y: int, x: int) -> bool:
        y0, y1, x0, x1 = max(0, y - reach), y + reach + 1, max(0, x - reach), x + reach + 1
        return bool(horiz[y0:y1, x0:x1].any() and vert[y0:y1, x0:x1].any())

    keep_x = [x for x in xs if sum(crosses(y, x) for y in ys) >= 3]
    keep_y = [y for y in ys if sum(crosses(y, x) for x in keep_x) >= 2]
    if len(keep_x) < 2 or len(keep_y) < 2:
        return ys, xs
    return keep_y, keep_x


def detect_columns(
    binary: np.ndarray,
    min_coverage: float = COLUMN_COVERAGE,
    max_skew_deg: float = COLUMN_MAX_SKEW_DEG,
) -> list[int]:
    """Column rule x-positions (see ``detect_columns_and_skew``)."""
    return detect_columns_and_skew(binary, min_coverage, max_skew_deg)[0]


def detect_columns_and_skew(
    binary: np.ndarray,
    min_coverage: float = COLUMN_COVERAGE,
    max_skew_deg: float = COLUMN_MAX_SKEW_DEG,
) -> tuple[list[int], float]:
    """Column rules of a register whose vertical lines are faint, photocopied or cut by handwriting.

    ``detect_grid`` wants each rule to run unbroken over half the page, which a real Jamabandi photo rarely gives:
    on the 2011 register crop it found only the frame. Here short vertical pieces are kept (anything at least
    ``max(12, h // 30)`` px tall, longer than most letter strokes) and a column is an x-position where such pieces
    cover at least ``min_coverage`` of the page height, gaps allowed. Single letters (alif, kaf) also leave short
    pieces, but they do not line up down the page, so their coverage stays low.

    Phone photos are rarely square to the page, so small slants up to ``max_skew_deg`` are tried and the one where
    the pieces line up best is used. Positions are x at the page's mid-height, left to right; the slant is returned
    as ``t``, the sideways shift of a column rule per pixel down (a page rotated by ``a`` degrees gives tan(a)).
    """
    ink = (binary == 0).astype(np.uint8) * 255
    h, w = ink.shape
    piece = max(12, h // 30)
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, piece)))
    if not vert.any():
        return [], 0.0
    widen = np.ones((1, 2 * COLUMN_WOBBLE_PX + 1), np.uint8)  # hand-ruled lines wander a pixel or two

    best_cov: np.ndarray | None = None
    best_raw: np.ndarray | None = None
    best_t = 0.0
    best_score = -1.0
    for deg in np.arange(-max_skew_deg, max_skew_deg + 1e-9, 0.25):
        t = float(np.tan(np.radians(deg)))
        shear = np.float32([[1, -t, t * h / 2], [0, 1, 0]])  # straightens a line of slope t, fixed at mid-height
        straight = cv2.warpAffine(vert, shear, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        cov = (cv2.dilate(straight, widen) > 0).sum(axis=0) / h
        score = float((cov**2).sum())  # aligned pieces pile into a few tall peaks
        if score > best_score:
            best_score, best_cov, best_t = score, cov, t
            best_raw = (straight > 0).sum(axis=0).astype(np.float64)
    assert best_cov is not None and best_raw is not None

    above = np.flatnonzero(best_cov >= min_coverage)
    if above.size == 0:
        return [], best_t
    peaks: list[tuple[int, float]] = []
    for group in np.split(above, np.flatnonzero(np.diff(above) > 1) + 1):
        # Found with the sideways allowance, placed by the line's own pixels: a letter beside the rule widens the
        # allowance plateau to one side and would pull its center off the line.
        if best_raw[group].max() > 0:
            core = group[best_raw[group] >= 0.5 * best_raw[group].max()]
            x = float((core * best_raw[core]).sum() / best_raw[core].sum())
        else:  # covered only through the sideways allowance (e.g. edges of a straightened photo): its middle
            x = float(group.mean())
        peaks.append((int(round(x)), float(best_cov[group].max())))
    out: list[tuple[int, float]] = []
    for x, cov in peaks:  # two peaks closer than a cell: keep the stronger line
        if out and x - out[-1][0] < MIN_CELL_PX:
            if cov > out[-1][1]:
                out[-1] = (x, cov)
            continue
        out.append((x, cov))
    return [x for x, _ in out], best_t


def _join_lines(cells: list[CellReading]) -> CellReading:
    """One cell read as several lines: text joined in reading order, the weakest line's confidence, any damage."""
    if len(cells) == 1:
        return cells[0]
    written = [c for c in cells if not c.blank]
    return CellReading(
        text=" ".join(c.text for c in written if c.text),
        confidence=min((c.confidence for c in written), default=1.0),
        blank=not written,
        touches_damage=any(c.touches_damage for c in cells),
        unrestored=any(c.unrestored for c in cells),
    )


def _move_box(box: CellBox, m: np.ndarray, shape: tuple[int, ...]) -> CellBox:
    """The axis-aligned box around ``box`` after the affine map ``m`` (2x3), kept on the page."""
    x0, y0, x1, y1 = box.x, box.y, box.x + box.w, box.y + box.h
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], np.float64) @ m.T
    h, w = shape[:2]
    lx, ly = np.clip(pts.min(axis=0), 0, [w - 1, h - 1])
    hx, hy = np.clip(pts.max(axis=0), 0, [w, h])
    return CellBox(x=int(lx), y=int(ly), w=max(1, int(round(hx - lx))), h=max(1, int(round(hy - ly))))


def find_header_bottom(binary: np.ndarray, xs: list[int], max_fraction: float = 0.6) -> int:
    """y of the rule closing the register's header block, or 0 when none is found.

    A Jamabandi rules its header (column titles and numbers) across the whole table, but not the entries below it.
    A header rule is a row where horizontal ink runs across most of at least 70 % of the column bands, narrow ones
    included; the lowest such rule in the top ``max_fraction`` of the page is the header's bottom (a total line near
    the foot is not). Box edges on a Shajra sheet stop at every gap between boxes, so they cross only about half.
    """
    if len(xs) < 2:
        return 0
    ink = (binary == 0).astype(np.uint8)
    h = ink.shape[0]
    bands = [(a + CELL_INSET_PX, c - CELL_INSET_PX) for a, c in zip(xs[:-1], xs[1:], strict=True)]
    bands = [(a, c) for a, c in bands if c > a]
    thick = cv2.dilate(ink, np.ones((3, 1), np.uint8))  # a hand-ruled line drifts a row up or down
    rules = [
        y
        for y in range(int(h * max_fraction))
        if sum(thick[y, a:c].mean() >= 0.6 for a, c in bands) >= 0.7 * len(bands)
    ]
    if not rules:
        return 0
    groups = np.split(np.array(rules), np.flatnonzero(np.diff(rules) > 1) + 1)
    return int(groups[-1].max())


def _erase_column_rules(binary: np.ndarray, xs: list[int], reach: int = EDGE_RULE_PX) -> np.ndarray:
    """A copy of the page with the column rules' strokes removed, for cutting and reading cells.

    Cells are cut a few pixels inside the rules, but a hand-ruled line drifts, and its pieces inside a cell were
    read as letters (a share cell read as "| | 3/4"). Only strokes near a rule and taller than a letter go (the same
    piece height as column detection: ``max(12, page height // 30)``). The page itself is not changed.
    """
    h, w = binary.shape
    ink = (binary == 0).astype(np.uint8)
    # odd height: OpenCV's opening with an even kernel leaves one row of the piece behind
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, h // 30) | 1)))
    near = np.zeros(w, bool)
    for x in xs:
        near[max(0, x - reach) : min(w, x + reach + 1)] = True
    tall[:, ~near] = 0
    out = binary.copy()
    out[tall > 0] = 255
    return out


def _without_edge_rules(band: np.ndarray, edge: int = EDGE_RULE_PX) -> np.ndarray:
    """The band with tall vertical strokes in its outer ``edge`` px removed.

    A hand-ruled column line drifts a few pixels, so pieces of it fall inside the column band; as ink in every row
    they joined entries together or became entries of their own. Writing does not sit against the rule, so only
    strokes taller than a letter (``max(12, page height // 30)``, as for column detection) near the edges go.
    """
    h, w = band.shape
    if w <= 2 * edge:
        return band
    ink = (band == 0).astype(np.uint8)
    piece = max(12, h // 30)
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, piece)))
    tall[:, edge:-edge] = 0
    out = band.copy()
    out[tall > 0] = 255
    return out


def _without_rule_pieces(ink: np.ndarray, rules: list[int], reach: int = 4, thin: int = 4) -> np.ndarray:
    """``ink`` (1 = ink) without thin vertical pieces on a column rule (x positions ``rules``, band coordinates).

    Pieces of a broken rule too short to be erased as a rule are left inside narrow number columns, where each one
    became a "line" of its own (read as 1 or 0). Writing stands off the rule; a piece is thin and on it.
    """
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out = ink.copy()
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        if w <= thin and h > w and any(abs(x + w / 2 - r) <= reach for r in rules):
            out[y : y + h, x : x + w][ink[y : y + h, x : x + w] > 0] = 0
    return out


def _find_underlines(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The underline strokes in a column band (``ink``: 1 = ink) and the rows they are on (see ``split_text_lines``)."""
    h, w = ink.shape
    under = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, int(w * 0.4)), 1)))
    underline_rows = under.any(axis=1)
    # An underline is a thin stroke. A solid blot or stain can be just as wide: it is ink to keep inside an entry
    # (where the damage mask flags it), not a separator.
    # Its widest rows can pass as thin, so the rows 3 px outside the stroke are checked too: a slanted real underline
    # can touch dense ink on one side (2011 register: at most 34 % ink 3 px out), a blot is solid on both (85 %+).
    flagged = np.flatnonzero(underline_rows)
    if flagged.size:
        for group in np.split(flagged, np.flatnonzero(np.diff(flagged) > 1) + 1):
            cols = np.flatnonzero(under[group].any(axis=0))
            edge = [y for y in (group[0] - 3, group[-1] + 3) if 0 <= y < h]
            solid = len(edge) == 2 and all(ink[y, cols].mean() > 0.5 for y in edge)
            if group.size > MAX_UNDERLINE_PX or solid:
                underline_rows[group] = False
                under[group] = 0
    return under, underline_rows


def split_text_lines(band: np.ndarray, min_ink_px: int = 2, min_height: int = 4) -> list[tuple[int, int]]:
    """(top, bottom) of each entry written in one column band of a register body, top to bottom.

    Real entries are not separated by ruled lines. Two things separate them: a blank gap, or the short underline a
    patwari draws under each owner's name (the lines of Nastaʿlīq handwriting themselves often touch, so on the 2011
    register the owner column had almost no blank rows). Underlines are found as horizontal runs over 40 % of the
    band's width, used as separators and left out of the entries. Pieces much shorter than a written line (a row of
    nuqtas, a loose stroke) are joined to the nearer neighbour instead of becoming entries of their own, and anything
    under ``min_height`` px left after that is dropped. Positions are relative to the band. For the owner column,
    ``owner_lines`` also says which neighbouring lines may be one entry written on two lines.
    """
    ink = (band == 0).astype(np.uint8)
    h, w = ink.shape
    if h == 0 or w == 0:
        return []
    under, underline_rows = _find_underlines(ink)
    return _split_runs(ink, under, underline_rows, min_ink_px, min_height)[0]


def _split_runs(
    ink: np.ndarray, under: np.ndarray, underline_rows: np.ndarray, min_ink_px: int, min_height: int
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """``split_text_lines`` after the underlines are found: the runs, and the rows that are underlines."""
    h, w = ink.shape
    profile = (ink & (1 - under)).sum(axis=1)
    sep = underline_rows | (profile < min_ink_px)

    runs: list[list[int]] = []
    y = 0
    while y < h:
        if sep[y]:
            y += 1
            continue
        start = y
        while y < h and not sep[y]:
            y += 1
        if profile[start:y].sum() >= max(min_ink_px * 3, 0.002 * w * (y - start)):
            runs.append([start, y])
    if not runs:
        return [], underline_rows

    while len(runs) > 1:
        heights = [b - a for a, b in runs]
        typical = float(np.median(heights))
        i = int(np.argmin(heights))
        if heights[i] >= 0.4 * typical:
            break
        gap_up = runs[i][0] - runs[i - 1][1] if i > 0 else None
        gap_down = runs[i + 1][0] - runs[i][1] if i + 1 < len(runs) else None
        if gap_down is None or (gap_up is not None and gap_up <= gap_down):
            if underline_rows[runs[i - 1][1] : runs[i][0]].any() and gap_down is not None:
                runs[i + 1][0] = runs[i][0]  # never join across an underline when the other side is free
            else:
                runs[i - 1][1] = runs[i][1]
        else:
            if underline_rows[runs[i][1] : runs[i + 1][0]].any() and gap_up is not None:
                runs[i - 1][1] = runs[i][1]
            else:
                runs[i + 1][0] = runs[i][0]
        del runs[i]
    # The tops of tall letters and the dots above a line, cut off their own line by a row or two of near-blank
    # paper, join the line just below. They are told from a real (short) entry by their ink, not their height:
    # on the 2011 register two owners 11 px tall sat 1 px apart, but each was a full line of writing.
    if len(runs) > 1:
        mass = [int(profile[a:b].sum()) for a, b in runs]
        typical_mass = float(np.median(mass))
        k = 0
        while k < len(runs) - 1:
            gap = runs[k + 1][0] - runs[k][1]
            if (
                mass[k] < 0.35 * typical_mass
                and gap < MIN_GAP_PX
                and not underline_rows[runs[k][1] : runs[k + 1][0]].any()
            ):
                runs[k + 1][0] = runs[k][0]
                mass[k + 1] += mass[k]
                del runs[k], mass[k]
                continue
            k += 1
    # A leftover sliver (the end of a rule, a speck of dirt) is not an entry, wherever it sits.
    return [(a, b) for a, b in runs if b - a >= min_height], underline_rows


def _cut_touching_lines(run: tuple[int, int], profile: np.ndarray, single: float) -> list[tuple[int, int]]:
    """``run`` cut into lines of about ``single`` height, each cut at the thinnest ink row near where the line
    should end, top to bottom. A run shorter than ``TALL_LINE`` single lines is one line."""
    top, bottom = run
    if bottom - top < TALL_LINE * single:
        return [run]
    n = max(2, round((bottom - top) / single))
    step = (bottom - top) / n
    lo, hi = top + int(0.6 * step), top + int(1.4 * step)
    cut = lo + int(np.argmin(profile[lo:hi])) if hi > lo else top + int(step)
    return [(top, cut), *_cut_touching_lines((cut, bottom), profile, single)]


def owner_lines(band: np.ndarray, min_ink_px: int = 2, min_height: int = 4) -> tuple[list[tuple[int, int]], list[str]]:
    """The lines in an owner column band, top to bottom, and how each pair of neighbours is linked:

    * ``"same"``: cut out of one run of touching ink, so one entry (read a line at a time, as the OCR reads lines);
    * ``"maybe"``: no underline between them and a gap under ``TWO_LINE_GAP`` line heights; the words decide
      (``continues_entry``): on the 2011 register an owner without an underline sat 2 px above the next owner;
    * ``""``: separate entries.

    A long entry (name, parentage, qaum, sakin) is often written on two lines.
    """
    ink = (band == 0).astype(np.uint8)
    if ink.size == 0:
        return [], []
    under, underline_rows = _find_underlines(ink)
    runs, underline_rows = _split_runs(ink, under, underline_rows, min_ink_px, min_height)
    if not runs:
        return [], []
    # The lines of a long entry often touch (a descender meets the line below), and one run then holds two lines,
    # which the OCR reads as a jumble of both. A run much taller than a single line is cut where its ink is thinnest
    # near the middle.
    single = float(np.median([b - a for a, b in runs]))
    profile = (ink & (1 - under)).sum(axis=1)
    lines: list[tuple[int, int]] = []
    touching: set[int] = set()  # k: lines k and k + 1 were cut out of one run
    for run in runs:
        pieces = _cut_touching_lines(run, profile, single)
        touching.update(range(len(lines), len(lines) + len(pieces) - 1))
        lines += pieces
    # A long horizontal stroke at a cut is an underline that was taken for writing where it touches the letters
    # (too thick there to pass as an underline, or slanted): the lines on either side are different owners.
    h, w = ink.shape
    # The ink is thickened by 2 rows up and down first: a hand-drawn underline slants, and no single row holds it.
    tall_ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    wide = cv2.morphologyEx(
        tall_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, int(w * 0.4)), 1))
    )
    for k in list(touching):
        cut, reach = lines[k][1], max(3, int(0.3 * single))  # it can sit on the tall letters of the line below
        if wide[max(0, cut - reach) : min(h, cut + reach + 1)].any():
            touching.discard(k)
            underline_rows[cut] = True
    links = [
        "same"
        if k in touching
        else "maybe"
        if not underline_rows[a[1] : b[0]].any() and b[0] - a[1] <= TWO_LINE_GAP * single
        else ""
        for k, (a, b) in enumerate(zip(lines[:-1], lines[1:], strict=True))
    ]
    return lines, links


# Words that carry an owner's description on from one line to the next: a new owner's entry starts with a name,
# never with these, and an entry does not end on a relation word.
CONTINUATION_WORDS = frozenset(
    {
        "ولد",
        "بنت",
        "زوجہ",
        "بیوہ",
        "پسر",
        "دختر",
        "پسران",
        "دختران",
        "قوم",
        "سکنہ",
        "ساکن",
        "موضع",
        "دیہہ",
        "ذات",
        "ہذا",
    }
)
RELATION_WORDS = frozenset(
    {"ولد", "بنت", "زوجہ", "بیوہ", "پسر", "دختر", "پسران", "دختران", "قوم", "سکنہ", "ساکن", "موضع"}
)


def continues_entry(upper: str, lower: str) -> bool:
    """Whether the ``lower`` line carries on the owner entry of the ``upper`` one, judged by its words."""
    up, low = upper.split(), lower.split()
    if not up or not low:
        return False
    return low[0] in CONTINUATION_WORDS or up[-1] in RELATION_WORDS


def _drop_close(positions: list[int], min_gap: int = MIN_CELL_PX) -> list[int]:
    out: list[int] = []
    for p in positions:
        if not out or p - out[-1] >= min_gap:
            out.append(p)
    return out


_AREA_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def parse_land_area(text: str) -> LandArea | None:
    """``"4-12-3"``, ``"۴ کنال ۱۲ مرلہ ۳ سرسائی"`` -> LandArea. Numbers are read as Kanal, Marla, Sarsahi in order."""
    nums = _AREA_NUM_RE.findall(normalize_digits(text))
    if not nums or len(nums) > 3:
        return None
    values = [float(n) for n in nums] + [0.0] * (3 - len(nums))
    if not values[0].is_integer() or not values[1].is_integer():
        return None
    return LandArea(kanal=int(values[0]), marla=int(values[1]), sarsahi=values[2])


Band = tuple[int, int]
_KHASRA_NO_RE = re.compile(r"\d+(\s*/\s*\d+)*")  # 245, 245/1, 245/1/2


def _area_from_parts(texts: list[str]) -> LandArea | None:
    """Area from its sub-columns, right to left: ``["4", "12"]`` -> 4 kanal 12 marla (a third part is sarsahi).

    One part holds the whole area (``"4-12"``). A blank part reads as 0; a part that is not one number fails.
    """
    if len(texts) == 1:
        return parse_land_area(texts[0])
    values: list[float] = []
    for text in texts:
        nums = _AREA_NUM_RE.findall(normalize_digits(text))
        if len(nums) > 1:
            return None
        values.append(float(nums[0]) if nums else 0.0)
    values += [0.0] * (3 - len(values))
    if not values[0].is_integer() or not values[1].is_integer():
        return None
    return LandArea(kanal=int(values[0]), marla=int(values[1]), sarsahi=values[2])


@dataclass(frozen=True)
class RegisterColumns:
    """Where the fields sit on a real Jamabandi page (x ranges, left to right). ``None``: not on this photo."""

    owner: Band
    share: Band
    khasra: Band
    khatooni: Band | None = None
    khewat: Band | None = None
    area: Band | None = None
    area_parts: tuple[Band, ...] = ()  # the area column's narrow parts, right to left (kanal, then marla)


def match_register_columns(xs: list[int]) -> RegisterColumns | None:
    """Name the columns of a *Register Haqdaran Zameen* from their widths, or ``None`` when the layout does not fit.

    Read right to left the form runs: 1 khewat, 2 khatooni, 3(الف) owner with description, 3(ب)… narrow share
    columns, 4 cultivator, 5 khasra, 6 area (one or two narrow columns), 7 irrigation, then rent, demand, remarks.
    The header words are often too faint to read, but the order of narrow and wide columns is reliable: at most
    two narrow columns (khewat, khatooni) at the right, then the owner column, the first wide one; then narrow share
    columns; then the wide cultivator column. (Owner and cultivator columns can be equally wide, so "widest" is not
    used.) A Shajra sheet of boxes also alternates wide and narrow; ``find_header_bottom`` is what rejects it.
    A photo may cut off the outer columns (khewat, khatooni), and those fields are then left for the clerk.
    Anything that does not follow this shape gets no columns at all: a wrong guess would put names in number fields.
    """
    if len(xs) < 7:
        return None
    bands: list[Band] = list(zip(xs[:-1], xs[1:], strict=True))[::-1]  # right to left
    widths = [c - a for a, c in bands]
    wide = 0.6 * max(widths)
    o = next((i for i, w in enumerate(widths) if w >= wide), None)
    if o is None or o > 2:
        return None  # at most khewat and khatooni (both narrow) stand right of the owner column
    owner_w = widths[o]
    right = bands[:o][::-1]  # outward from the owner column: khatooni, then khewat
    i = o + 1
    shares: list[Band] = []
    while i < len(bands) and widths[i] < 0.6 * owner_w:
        shares.append(bands[i])
        i += 1
    if not shares or i >= len(bands):
        return None  # no share columns, or no wide cultivator column after them
    i += 1  # the cultivator column (not read)
    # Proportions of the form (2011 register: owner 107 px, shares 36-43, khasra 67). Frames, border rules and
    # calligraphy panels on non-register pages fit the narrow/wide order by chance, but with hairline "columns"
    # (a double border line, 24 px) or one huge "share" span; those are not a register.
    if any(c - a < 0.2 * owner_w for a, c in shares) or shares[0][1] - shares[-1][0] > 2 * owner_w:
        return None
    if i >= len(bands) or widths[i] < 0.35 * owner_w:
        return None  # khasra numbers need a real column
    khasra = bands[i]
    area: Band | None = None
    i += 1
    parts: list[Band] = []
    while i < len(bands) and widths[i] <= khasra[1] - khasra[0] and len(parts) < 2:
        parts.append(bands[i])
        i += 1
    if parts:
        area = (parts[-1][0], parts[0][1])
    return RegisterColumns(
        owner=bands[o],
        share=(shares[-1][0], shares[0][1]),
        khatooni=right[0] if len(right) >= 1 else None,
        khewat=right[1] if len(right) >= 2 else None,
        khasra=khasra,
        area=area,
        area_parts=tuple(parts),
    )


def _lost_number_boxes(
    mask: np.ndarray, band: Band, body: int, scale: float, written: list[CellBox], line_h: float
) -> list[CellBox]:
    """Places in a number column (khewat, khatooni) where damage is large enough to have taken a whole number away.

    ``mask`` is the full page's; everything else is in layout pixels (full page / ``scale``). Damage on or right beside
    a number that is still written is that number's own (its cell is flagged as rebuilt), not a lost one.
    """
    x0, x1 = round((band[0] + CELL_INSET_PX) * scale), round((band[1] - CELL_INSET_PX) * scale)
    top = round(body * scale)
    if x1 <= x0 or top >= mask.shape[0]:
        return []
    num_h = float(np.median([b.h for b in written])) if written else line_h
    need = max(1.0, LOST_NUMBER_MIN * num_h * scale)
    damaged = (mask[top:, x0:x1] > 0).sum(axis=1) >= need
    for b in written:
        a, z = (b.y - body - num_h / 2) * scale, (b.y + b.h - body + num_h / 2) * scale
        damaged[max(0, round(a)) : max(0, round(z))] = False
    edges = np.flatnonzero(np.diff(np.concatenate(([0], damaged.astype(np.int8), [0]))))
    return [
        # One number tall, at the top of the damage: a long tear counts from where it starts, not from its middle.
        CellBox(
            x=band[0] + CELL_INSET_PX,
            y=body + round(a / scale),
            w=max(1, band[1] - band[0] - 2 * CELL_INSET_PX),
            h=max(1, round(min((z - a) / scale, num_h))),
        )
        for a, z in zip(edges[::2], edges[1::2], strict=True)
        if z - a >= need
    ]


@dataclass
class CellReading:
    text: str
    confidence: float
    blank: bool
    touches_damage: bool
    unrestored: bool


class RowParserHook(Protocol):
    """Fallback for cells plain code cannot parse (``backend.app.agents.row_parser.RowParser``)."""

    def apply(self, row: JamabandiRow, raw: dict[str, str]) -> list[str]: ...


class TableExtractor:
    def __init__(
        self,
        engine: OCREngine,
        columns: tuple[str, ...] = DEFAULT_COLUMNS,
        header_rows: int = 1,
        min_confidence: float = 0.80,
        row_parser: RowParserHook | None = None,
    ) -> None:
        self.engine = engine
        self.columns = columns
        self.header_rows = header_rows
        self.min_confidence = min_confidence
        self.row_parser = row_parser

    @staticmethod
    def _row_has_ink(
        restored: np.ndarray, mask: np.ndarray, top: int, bottom: int, col_bounds: list[tuple[int, int]]
    ) -> bool:
        y0, y1 = top + CELL_INSET_PX, bottom - CELL_INSET_PX
        for left, right in col_bounds:
            x0, x1 = left + CELL_INSET_PX, right - CELL_INSET_PX
            if y1 <= y0 or x1 <= x0:
                continue
            if float((restored[y0:y1, x0:x1] == 0).mean()) >= MIN_INK_RATIO or int(mask[y0:y1, x0:x1].sum()):
                return True
        return False

    def _read_cell(
        self, restored: np.ndarray, mask: np.ndarray, unrestored: np.ndarray, box: CellBox, kind: str = "text"
    ) -> CellReading:
        y0, y1, x0, x1 = box.y, box.y + box.h, box.x, box.x + box.w
        crop = restored[y0:y1, x0:x1]
        touches = int(mask[y0:y1, x0:x1].sum()) >= MIN_DAMAGE_PX
        lost = int(unrestored[y0:y1, x0:x1].sum()) >= MIN_DAMAGE_PX
        blank = float((crop == 0).mean()) < MIN_INK_RATIO and not touches
        if blank or lost:
            return CellReading("", 1.0 if blank else 0.0, blank, touches, lost)
        text, conf = self.engine.read(crop, kind)
        return CellReading(text.strip(), conf, False, touches, lost)

    def extract(self, restored: np.ndarray, mask: np.ndarray, unrestored: np.ndarray) -> JamabandiRecord:
        register = self._extract_register(restored, mask, unrestored)
        if register is not None:
            return register
        ys, xs = detect_grid(restored)
        if len(ys) < 2 or len(xs) < 2:
            log.info("No ruled table detected; clerk enters rows manually")
            return JamabandiRecord()

        col_bounds = list(zip(xs[:-1], xs[1:], strict=True))[::-1]  # right-to-left reading order
        rows: list[JamabandiRow] = []
        texts: list[dict[str, str]] = []  # what the OCR read in each kept row (damaged cells left out)
        headers_left = self.header_rows
        for r, (top, bottom) in enumerate(zip(ys[:-1], ys[1:], strict=True)):
            # Header rows are counted among rows with ink: a blank band between the photo's edge (or a margin rule)
            # and the table is not the header, and skipping it by position made the real header a data row.
            if headers_left and self._row_has_ink(restored, mask, top, bottom, col_bounds):
                headers_left -= 1
                continue
            if headers_left:
                continue
            row = JamabandiRow(row_id=f"r{r:03d}")
            raw_text: dict[str, str] = {}
            any_content = False
            for field, (left, right) in zip(self.columns, col_bounds, strict=False):
                box = CellBox(
                    x=left + CELL_INSET_PX,
                    y=top + CELL_INSET_PX,
                    w=max(1, right - left - 2 * CELL_INSET_PX),
                    h=max(1, bottom - top - 2 * CELL_INSET_PX),
                )
                cell = self._read_cell(restored, mask, unrestored, box, FIELD_KIND.get(field, "text"))
                any_content |= self._fill(row, field, box, cell, raw_text)
            if any_content:
                if self.row_parser is not None:
                    self.row_parser.apply(row, raw_text)
                rows.append(row)
                texts.append(raw_text)
        if rows and not self._looks_like_register(texts, len(col_bounds)):
            log.info(
                "Ruled lines found (%d columns, %d rows) but the cells do not read as a Jamabandi table; "
                "clerk enters rows manually",
                len(col_bounds),
                len(rows),
            )
            return JamabandiRecord()
        return JamabandiRecord(rows=rows)

    def _fill(self, row: JamabandiRow, field: str, box: CellBox, cell: CellReading, raw_text: dict[str, str]) -> bool:
        """Put one cell into the row with its flags (Core Rules 2 & 3). False when the cell is blank."""
        row.cells[field] = box
        if cell.blank:
            return False
        if cell.touches_damage:
            row.reconstructed_flags.append(field)
        if cell.unrestored:
            row.illegible_fields.append(field)
        elif cell.confidence < self.min_confidence:
            row.low_confidence_fields.append(field)
        self._assign(row, field, cell)
        if not cell.unrestored:
            raw_text[field] = cell.text
        return True

    def _extract_register(
        self, restored: np.ndarray, mask: np.ndarray, unrestored: np.ndarray
    ) -> JamabandiRecord | None:
        """Read a real register: ruled header, column rules often broken, no rules between entries.

        One row per entry in the owner column. Its share is what is written in the share columns beside it; the
        khewat and khatooni numbers are written once, on the first owner of the holding, and carried down to the
        owners below until the next number. Area is written per khasra, not per owner, so it is not put on owner
        rows here (the clerk enters the Khasra total at sign-off). Returns ``None`` when the page does not have this
        layout, so the ruled-grid reader can try.
        """
        xs, slant = detect_columns_and_skew(restored)
        to_page: np.ndarray | None = None
        if abs(slant) > STRAIGHTEN_MIN_SLANT:
            # A tilted photo: a 1-degree tilt moves a header rule 30 px across a page, so no pixel row follows it,
            # and column bands taken at mid-height cut into the rules at the top and bottom. Read the page
            # straightened, then put the cell boxes back where they are on the photo the clerk sees.
            h, w = restored.shape
            turn = cv2.getRotationMatrix2D((w / 2, h / 2), -float(np.degrees(np.arctan(slant))), 1.0)
            to_page = cv2.invertAffineTransform(turn)

            def straight(img: np.ndarray, fill: int) -> np.ndarray:
                return cv2.warpAffine(img, turn, (w, h), flags=cv2.INTER_NEAREST, borderValue=fill)

            restored, mask, unrestored = straight(restored, 255), straight(mask, 0), straight(unrestored, 0)
            xs = detect_columns(restored)
        layout = match_register_columns(xs)
        if layout is None:
            return None
        # The page's layout (header, entries, underlines) is found at the size the limits here were tuned at: a
        # register photographed whole by a phone is about twice that, and its underlines, rule drift and gaps were
        # taken for writing. The owner column's width is the ruler. Cells are still cut from the full page, so the
        # OCR reads every pixel the photo has.
        f = (layout.owner[1] - layout.owner[0]) / REGISTER_OWNER_PX
        if f > REGISTER_SHRINK_ABOVE:
            size = (max(1, round(restored.shape[1] / f)), max(1, round(restored.shape[0] / f)))
            work = np.where(cv2.resize(restored, size, interpolation=cv2.INTER_AREA) < 200, 0, 255).astype(np.uint8)
            work_xs = detect_columns(work)
            work_layout = match_register_columns(work_xs)
            if work_layout is None:  # the layout did not survive shrinking: read at full size
                f, work, work_xs, work_layout = 1.0, restored, xs, layout
        else:
            f, work, work_xs, work_layout = 1.0, restored, xs, layout
        top = find_header_bottom(work, work_xs)
        if top == 0:
            return None  # every register form rules its header; a page without one is not this layout
        body = top + CELL_INSET_PX
        # Cells are cut and read from copies without rule pieces (a cell holding only those is blank); damage flags
        # still come from the mask, and the restored page itself is not changed.
        work = _erase_column_rules(work, work_xs)
        page = _erase_column_rules(restored, [round(x * f) for x in work_xs], reach=round(EDGE_RULE_PX * f))

        def full(box: CellBox) -> CellBox:
            if f == 1.0:
                return box
            hh, ww = restored.shape
            x0, y0 = min(ww - 1, round(box.x * f)), min(hh - 1, round(box.y * f))
            return CellBox(
                x=x0, y=y0, w=max(1, min(ww - x0, round(box.w * f))), h=max(1, min(hh - y0, round(box.h * f)))
            )

        def read(box: CellBox, kind: str = "text") -> CellReading:
            return self._read_cell(page, mask, unrestored, full(box), kind)

        def entries(band: Band | None) -> list[CellBox]:
            if band is None:
                return []
            x0, x1 = band[0] + CELL_INSET_PX, band[1] - CELL_INSET_PX
            if x1 <= x0:
                return []
            return [
                CellBox(x=x0, y=body + a, w=x1 - x0, h=max(1, b - a))
                for a, b in split_text_lines(_without_edge_rules(work[body:, x0:x1]))
            ]

        # Owner entries: each line is read on its own (the OCR reads single lines); a line joins the entry above it
        # when the layout allows it and its words carry that entry on (a long name written on two lines).
        ox0, ox1 = work_layout.owner[0] + CELL_INSET_PX, work_layout.owner[1] - CELL_INSET_PX
        if ox1 <= ox0:
            return None
        spans, links = owner_lines(_without_edge_rules(work[body:, ox0:ox1]))
        if not spans:
            return None
        line_boxes = [CellBox(x=ox0, y=body + a, w=ox1 - ox0, h=max(1, b - a)) for a, b in spans]
        line_cells = [read(b) for b in line_boxes]
        groups: list[list[int]] = [[0]]
        for k in range(1, len(spans)):
            link = links[k - 1]
            if link == "same" or (link == "maybe" and continues_entry(line_cells[k - 1].text, line_cells[k].text)):
                groups[-1].append(k)
            else:
                groups.append([k])
        owners = []
        for g in groups:
            first, last = line_boxes[g[0]], line_boxes[g[-1]]
            owners.append(CellBox(x=ox0, y=first.y, w=ox1 - ox0, h=last.y + last.h - first.y))
        owner_cells = [_join_lines([line_cells[k] for k in g]) for g in groups]
        # A written number is not much shorter than a written line; the slanted end of an owner's underline running into
        # the khatooni column is a sliver, and taking it as a new number would end the carry-down early.
        min_h = 0.25 * float(np.median([b.h for b in line_boxes]))
        carried = {
            field: [(box, read(box, "number")) for box in entries(band) if box.h >= min_h]
            for field, band in (("khewat_no", work_layout.khewat), ("khatooni_no", work_layout.khatooni))
        }
        # A tear can take a holding's number away whole. The owners beside and below it must not silently get the
        # number of the holding above: the lost number is an illegible entry of its own (Core Rule 3).
        line_h = float(np.median([b.h for b in line_boxes]))
        for field, band in (("khewat_no", work_layout.khewat), ("khatooni_no", work_layout.khatooni)):
            if band is not None:
                found = carried[field]
                found += [
                    (box, CellReading("", 0.0, False, True, True))
                    for box in _lost_number_boxes(mask, band, body, f, [b for b, c in found if not c.blank], line_h)
                ]
                found.sort(key=lambda entry: entry[0].y + entry[0].h // 2)
        sx0, sx1 = work_layout.share[0] + CELL_INSET_PX, work_layout.share[1] - CELL_INSET_PX
        # The share is written in one of the narrow share columns; reading all of them as one cell read the rules
        # between them too. Each owner's share is read from the column with the most ink beside the owner.
        share_cols = [
            (a + CELL_INSET_PX, b - CELL_INSET_PX)
            for a, b in zip(work_xs[:-1], work_xs[1:], strict=True)
            if a >= work_layout.share[0] - 1 and b <= work_layout.share[1] + 1 and b - a > 2 * CELL_INSET_PX
        ]

        rows: list[JamabandiRow] = []
        for i, owner_box in enumerate(owners):
            row = JamabandiRow(row_id=f"r{i:03d}")
            raw_text: dict[str, str] = {}
            self._fill(row, "owner_details", full(owner_box), owner_cells[i], raw_text)
            if sx1 > sx0:
                share_box = CellBox(x=sx0, y=owner_box.y, w=sx1 - sx0, h=owner_box.h)
                y0, y1 = owner_box.y, owner_box.y + owner_box.h
                inked = [(int((work[y0:y1, a:b] == 0).sum()), a, b) for a, b in share_cols]
                if len(inked) > 1 and max(inked)[0] > 0:
                    _, a, b = max(inked)
                    share_box = CellBox(x=a, y=owner_box.y, w=b - a, h=owner_box.h)
                share_cell = read(share_box, "share")
                self._fill(row, "share_fraction", full(share_box), share_cell, raw_text)
                # Real share columns hold more than the fraction (sub-shares, marks). What does not read as a share
                # stays on the row for the clerk to check, instead of the whole page being thrown away.
                if (
                    row.share_fraction
                    and row.share_value is None
                    and not share_cell.unrestored
                    and "share_fraction" not in row.low_confidence_fields
                ):
                    row.low_confidence_fields.append("share_fraction")
            for field, found in carried.items():
                # The number written last at or within this owner's entry: a holding's number sits on its first
                # owner's line, and that owner's entry can start well above the writing (the space after the
                # previous underline), so "above the entry's middle" missed it.
                above = [
                    (box, cell)
                    for box, cell in found
                    if box.y + box.h // 2 <= owner_box.y + owner_box.h and not cell.blank
                ]
                if above:
                    box, cell = above[-1]
                    self._fill(row, field, full(box), cell, raw_text)
            if self.row_parser is not None:
                self.row_parser.apply(row, raw_text)
            rows.append(row)
        khasra_lines = self._read_khasra_lines(work, body, work_layout, read, full, carried.get("khewat_no", []))
        if to_page is not None:
            for row in rows:
                row.cells = {f_: _move_box(b, to_page, restored.shape) for f_, b in row.cells.items()}
            for ln in khasra_lines:
                ln.cells = {f_: _move_box(b, to_page, restored.shape) for f_, b in ln.cells.items()}
        log.info(
            "Read %d owner entries and %d khasra lines from a register page (%d columns)",
            len(rows),
            len(khasra_lines),
            len(xs) - 1,
        )
        return JamabandiRecord(rows=rows, khasra_lines=khasra_lines)

    def _read_khasra_lines(
        self,
        work: np.ndarray,
        body: int,
        layout: RegisterColumns,
        read: Callable[[CellBox, str], CellReading],
        full: Callable[[CellBox], CellBox],
        khewats: list[tuple[CellBox, CellReading]],
    ) -> list[KhasraLine]:
        """The khasra and area columns, one ``KhasraLine`` per written line, each in the holding beside it.

        Lines are found in the area column (an area is written on every line, the khasra cell of a total line is
        often blank). A short rule across the area column marks the line under it as the holding's total. With two
        area parts the right one is read as kanal and the left one as marla; with one, its text is parsed whole.
        """
        if layout.area is None:
            return []
        ax0, ax1 = layout.area[0] + CELL_INSET_PX, layout.area[1] - CELL_INSET_PX
        kx0, kx1 = layout.khasra[0] + CELL_INSET_PX, layout.khasra[1] - CELL_INSET_PX
        if ax1 <= ax0:
            return []
        # The khasra and area columns side by side (area on the left), without the pieces of their rules. Cells are
        # cut tight around the digits in it: a rule piece at a cell's edge was read as one more "1".
        nx0, nx1 = ax0, max(ax1, kx1)
        rules = [layout.area[0], *(b for a, b in layout.area_parts[1:]), layout.area[1], layout.khasra[1]]
        # Underlines first: a rule piece hanging from the total's rule is one blob with it, too wide to be a piece.
        nums = (_without_edge_rules(work[body:, nx0:nx1]) == 0).astype(np.uint8)
        under, underline_rows = _find_underlines(nums[:, : ax1 - nx0])
        nums[:, : ax1 - nx0][under > 0] = 0
        nums = _without_rule_pieces(nums, [x - nx0 for x in rules])
        ink = nums[:, : ax1 - nx0]

        def tight(x0: int, x1: int, a: int, b: int, pad: int = 2) -> CellBox:
            """The digits written in columns x0..x1 between body rows a..b, or the whole cell when it is blank."""
            region = nums[max(0, a) : b, x0 - nx0 : x1 - nx0]
            cols, rows = np.flatnonzero(region.any(axis=0)), np.flatnonzero(region.any(axis=1))
            if not cols.size:
                return CellBox(x=x0, y=body + a, w=max(1, x1 - x0), h=max(1, b - a))
            left, right = max(x0, x0 + int(cols[0]) - pad), min(x1, x0 + int(cols[-1]) + 1 + pad)
            top, bottom = max(0, a) + int(rows[0]), max(0, a) + int(rows[-1]) + 1
            return CellBox(x=left, y=body + max(0, top - pad), w=right - left, h=bottom - top + 2 * pad)

        writing = ink * (under == 0)
        runs = []
        for a, b in _split_runs(ink, under, underline_rows, 2, 4)[0]:
            rows = np.flatnonzero(writing[a:b].any(axis=1))  # the digits, without rule rows at the ends
            if rows.size:
                runs.append((a + int(rows[0]), a + int(rows[-1]) + 1))
        if not runs:
            return []
        # A number is about a written line tall; a sliver is a loose stroke, not a line.
        min_h = 0.25 * float(np.median([b - a for a, b in runs]))
        parts = [(a + CELL_INSET_PX, b - CELL_INSET_PX) for a, b in layout.area_parts if b - a > 2 * CELL_INSET_PX] or [
            (ax0, ax1)
        ]
        lines: list[KhasraLine] = []
        previous_bottom = 0
        for a, b in runs:
            if b - a < min_h:
                continue
            # The total's rule lies between this line and the one above it (or on this line's top rows).
            is_total = bool(underline_rows[previous_bottom : a + max(1, (b - a) // 3)].any())
            previous_bottom = b
            y, h = body + a, b - a
            line = KhasraLine(line_id=f"k{len(lines):03d}", is_total=is_total)
            if kx1 > kx0:
                box = tight(kx0, kx1, a - max(2, h // 8), b + max(2, h // 8))  # its digits can be a little taller
                self._fill_khasra(line, "khasra_no", full(box), [read(box, "number")])
            area_boxes = [tight(x0, x1, a, b) for x0, x1 in parts]
            area_cells = [read(bx, "area_part") for bx in area_boxes]
            union = CellBox(x=parts[-1][0], y=y, w=parts[0][1] - parts[-1][0], h=h)
            if not self._fill_khasra(line, "area", full(union), area_cells) and not line.khasra_no:
                continue  # nothing written on this line
            if is_total and _KHASRA_NO_RE.fullmatch(line.khasra_no):
                line.is_total = False  # a line with its own khasra number is a field, whatever is ruled above it
            # The holding: the khewat number written last at or above this line.
            above = [(box, cell) for box, cell in khewats if box.y + box.h // 2 <= y + h and not cell.blank]
            if above:
                box, cell = above[-1]
                line.khewat_no = ILLEGIBLE if cell.unrestored else cell.text
                line.cells["khewat_no"] = full(box)
            lines.append(line)
        # Some registers rule under every entry, across the area column too: there a rule marks no total.
        if sum(ln.is_total for ln in lines) * 2 > len(lines):
            for ln in lines:
                ln.is_total = False
        return lines

    def _fill_khasra(self, line: KhasraLine, field: str, box: CellBox, cells: list[CellReading]) -> bool:
        """Put a khasra or area reading on its line with flags, as ``_fill`` does for rows. False when blank."""
        line.cells[field] = box
        if all(c.blank for c in cells):
            return False
        if any(c.touches_damage for c in cells):
            line.reconstructed_flags.append(field)
        if any(c.unrestored for c in cells):
            line.illegible_fields.append(field)
            if field == "khasra_no":
                line.khasra_no = ILLEGIBLE
            return True
        confident = min(c.confidence for c in cells) >= self.min_confidence
        if field == "khasra_no":
            line.khasra_no = normalize_digits(cells[0].text).strip()
        else:
            area = _area_from_parts([c.text for c in cells])
            if area is None:
                confident = False
            else:
                line.area = area
        if not confident:
            line.low_confidence_fields.append(field)
        return True

    def _looks_like_register(self, texts: list[dict[str, str]], n_columns: int) -> bool:
        """A Jamabandi table has all the register columns, and its rows carry shares and areas that parse.

        On real photos of frames, borders and calligraphy panels, the ruled-line detector finds "tables" whose cells
        read as letters in the number columns. Those rows would only be noise for the clerk to delete, so they are
        dropped. Only text that was read and fails to parse counts against a table: when nothing could be read (no
        OCR engine, or every share/area cell damaged) the rows are kept, because the clerk types them.
        """
        if n_columns < len(self.columns):
            return False
        readable = parsed = 0
        for raw in texts:
            share_text, area_text = raw.get("share_fraction", ""), raw.get("land_area", "")
            if not (share_text or area_text):
                continue
            readable += 1
            share = parse_share(share_text) if share_text else None
            area = parse_land_area(area_text) if area_text else None
            if (share is not None and 0 < share <= 1) or (area is not None and area != LandArea()):
                parsed += 1
        return readable == 0 or parsed >= readable / 2

    @staticmethod
    def _assign(row: JamabandiRow, field: str, cell: CellReading) -> None:
        if field == "land_area":
            if cell.unrestored:
                return  # area stays 0-0-0 and is listed in illegible_fields
            area = parse_land_area(cell.text)
            if area is None:
                if "land_area" not in row.low_confidence_fields:
                    row.low_confidence_fields.append("land_area")
            else:
                row.land_area = area
            return
        value = ILLEGIBLE if cell.unrestored else cell.text
        setattr(row, field, value)
        if field == "share_fraction":
            share = parse_share(value)
            row.share_value = float(share) if share is not None else None
