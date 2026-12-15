"""Column rules of real registers: faint, broken by handwriting, and photographed at a slant."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.services.inference import RestorationService
from backend.app.services.ocr_service import detect_columns, detect_grid, find_header_bottom, split_text_lines
from backend.tests.conftest import make_page

COLUMNS = [40, 95, 180, 290, 360, 470, 555]
REAL_PAGE = Path("data/real/web_2026-12-15/jamabandi_2011_header_rows.png")


def _register(h: int = 420, w: int = 600, seed: int = 0) -> np.ndarray:
    """White page with column rules broken every few rows (as handwriting and fading leave them) and text strokes."""
    rng = np.random.default_rng(seed)
    page = np.full((h, w), 255, np.uint8)
    for x in COLUMNS:
        y = 0
        while y < h:
            run = int(rng.integers(15, 45))
            if rng.random() < 0.65:  # about a third of the line is missing
                page[y : y + run, x - 1 : x + 1] = 0
            y += run
    for _ in range(400):  # letter strokes: short, scattered, some as tall as an alif
        x, y = int(rng.integers(0, w - 10)), int(rng.integers(0, h - 30))
        if rng.random() < 0.3:
            page[y : y + int(rng.integers(10, 25)), x : x + 2] = 0
        else:
            page[y : y + 2, x : x + int(rng.integers(4, 12))] = 0
    return page


def _close(found: list[int], expected: list[int], tol: int) -> bool:
    return len(found) == len(expected) and all(abs(f - e) <= tol for f, e in zip(found, expected, strict=True))


def test_broken_column_rules_are_found() -> None:
    page = _register()
    assert len(detect_grid(page)[1]) < len(COLUMNS)  # the unbroken-rule detector misses them
    assert _close(detect_columns(page), COLUMNS, tol=2)


@pytest.mark.parametrize("deg", [-1.5, 1.0])
def test_slanted_photo_columns_are_found(deg: float) -> None:
    page = _register(seed=1)
    h, w = page.shape
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    tilted = cv2.warpAffine(page, rot, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
    assert _close(detect_columns(tilted), COLUMNS, tol=4)


def test_text_without_rules_has_no_columns() -> None:
    page = _register()
    for x in COLUMNS:
        page[:, x - 2 : x + 2] = 255
    assert detect_columns(page) == []


def test_fully_ruled_table_gives_the_same_columns_as_the_grid() -> None:
    art = RestorationService(None).process(make_page(None))
    assert _close(detect_columns(art.restored), detect_grid(art.restored)[1], tol=2)


@pytest.mark.skipif(not REAL_PAGE.exists(), reason="real register crop is local only (data/ is not in git)")
def test_real_2011_register_columns() -> None:
    from ml_pipeline.vision_cleanup.preprocess import sauvola_binarize

    gray = cv2.cvtColor(cv2.imread(str(REAL_PAGE)), cv2.COLOR_BGR2GRAY)
    xs = detect_columns(sauvola_binarize(gray))
    inner = [61, 114, 164, 236, 274, 311, 379, 485, 527, 565, 603, 640]  # rules checked by eye on the photo
    assert all(any(abs(x - e) <= 4 for x in xs) for e in inner)
    assert len(xs) <= len(inner) + 2  # plus at most the two photo edges


# --- Step 2: header and rows of a register body with no row rules -------------------------------------------


def _entry(band: np.ndarray, top: int, height: int, rng: np.random.Generator, nuqtas: bool = True) -> None:
    """A written entry: a busy band of strokes, dots just above it, like a line of Nastaʿlīq."""
    w = band.shape[1]
    for _ in range(25):
        x, y = int(rng.integers(2, w - 8)), int(rng.integers(top, top + height - 3))
        band[y : y + 3, x : x + int(rng.integers(3, 7))] = 0
    if nuqtas:
        for _ in range(4):
            x = int(rng.integers(2, w - 4))
            band[top - 4 : top - 2, x : x + 2] = 0


def test_entries_split_by_gaps_and_underlines() -> None:
    rng = np.random.default_rng(3)
    band = np.full((200, 120), 255, np.uint8)
    _entry(band, 10, 16, rng)  # blank gap below
    _entry(band, 44, 16, rng)
    band[61, 10:110] = 0  # underlined, and the next entry starts right under the underline
    _entry(band, 66, 16, rng)
    band[83, 5:115] = 0
    _entry(band, 88, 16, rng, nuqtas=False)
    band[150, 40:42] = 0  # a speck on its own
    lines = split_text_lines(band)
    assert len(lines) == 4
    for (top, bottom), start in zip(lines, [10, 44, 66, 88], strict=True):
        assert top <= start and bottom >= start + 14  # the dots above stay with their entry
    assert all(not (top <= 61 < bottom) and not (top <= 83 < bottom) for top, bottom in lines)


def test_empty_band_has_no_entries() -> None:
    band = np.full((120, 80), 255, np.uint8)
    band[50, 0:80] = 0  # only a rule
    assert split_text_lines(band) == []


def test_header_bottom_is_the_last_rule_across_the_columns() -> None:
    page = _register(seed=2)
    xs = detect_columns(page)
    page[60, xs[0] : xs[-1]] = 0
    page[95:97, xs[0] : xs[-1]] = 0
    page[400, xs[0] : xs[-1]] = 0  # a total line near the foot is not the header
    assert abs(find_header_bottom(page, xs) - 96) <= 2


@pytest.mark.skipif(not REAL_PAGE.exists(), reason="real register crop is local only (data/ is not in git)")
def test_real_2011_register_owner_entries() -> None:
    from ml_pipeline.vision_cleanup.preprocess import sauvola_binarize

    binary = sauvola_binarize(cv2.cvtColor(cv2.imread(str(REAL_PAGE)), cv2.COLOR_BGR2GRAY))
    xs = detect_columns(binary)
    top = find_header_bottom(binary, xs)
    assert 183 <= top <= 192  # rule under the column numbers, checked by eye
    owners = split_text_lines(binary[top + 2 :, xs[-2] + 3 : xs[-1] - 3])
    assert len(owners) == 8  # eight underlined names in the owner column of this crop
    khasra = split_text_lines(binary[top + 2 :, xs[6] + 3 : xs[7] - 3])
    assert khasra[0][0] < 15  # 381, written on the first line of the entry
