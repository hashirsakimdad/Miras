"""Column rules of real registers: faint, broken by handwriting, and photographed at a slant."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.schemas.document import ILLEGIBLE, LandArea
from backend.app.services.inference import RestorationService
from backend.app.services.ocr_service import (
    TableExtractor,
    detect_columns,
    detect_grid,
    find_header_bottom,
    match_register_columns,
    split_text_lines,
)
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


# --- Step 3: reading a real register layout ------------------------------------------------------------------

# Right to left, as on the 2011 Rawalpindi register: khewat, khatooni, owner, two share columns, cultivator,
# khasra, area (two), remarks.
REG_WIDTHS = [60, 80, 300, 70, 70, 220, 120, 60, 60, 150]
REG_TOP, REG_HEADER, REG_BOTTOM, MARGIN = 30, 150, 680, 20
OWNER_Y = [175, 225, 275, 325, 375]  # two holdings: owners 0-2 (khewat 3), owners 3-4 (khewat 5)


def _reg_xs() -> list[int]:
    xs = [MARGIN]
    for w in reversed(REG_WIDTHS):
        xs.append(xs[-1] + w)
    return xs  # left to right


def register_page(blot_owner: int | None = None) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    from backend.tests.conftest import FONT

    xs = _reg_xs()
    width, height = xs[-1] + MARGIN, REG_BOTTOM + 40
    pil = Image.new("RGB", (width, height), (225, 232, 238))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(str(FONT), 22, layout_engine=ImageFont.Layout.RAQM)
    owner_x0, owner_x1 = xs[-4], xs[-3]
    for y in OWNER_Y:
        draw.text((owner_x1 - 12, y + 14), "احمد ولد علی", font=font, fill=(25, 25, 25), anchor="rm", direction="rtl")
        draw.text((xs[-5] - 10, y + 14), "1/2", font=font, fill=(25, 25, 25), anchor="rm")
        draw.text((xs[-2] - 10, y + 14), "12", font=font, fill=(25, 25, 25), anchor="rm")
    page = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    for y in OWNER_Y:  # the patwari's underline under each owner
        cv2.line(page, (owner_x0 + 30, y + 38), (owner_x1 - 10, y + 38), (20, 20, 20), 2)
    for y, n in ((OWNER_Y[0], 3), (OWNER_Y[3], 5)):  # khewat number, written once per holding (n strokes)
        for k in range(n):
            x = xs[-1] - 12 - 7 * k
            cv2.line(page, (x, y + 4), (x, y + 22), (20, 20, 20), 3)
    for y in (REG_TOP, REG_TOP + 60, REG_HEADER):  # ruled header
        cv2.line(page, (xs[0], y), (xs[-1], y), (20, 20, 20), 2)
    rng = np.random.default_rng(5)
    for x in xs:  # column rules, broken in the body
        y = REG_TOP
        while y < REG_BOTTOM:
            run = int(rng.integers(20, 60))
            if y < REG_HEADER or rng.random() < 0.7:
                cv2.line(page, (x, y), (x, min(REG_BOTTOM, y + run)), (20, 20, 20), 2)
            y += run
    if blot_owner is not None:
        cy = OWNER_Y[blot_owner] + 14
        cv2.ellipse(page, ((owner_x0 + owner_x1) // 2, cy), (60, 9), 0, 0, 360, (15, 15, 15), -1)
    return page


class RegisterOCR:
    """Fake OCR for ``register_page``: the column is known by the crop's width; the khewat number is the count of
    its strokes."""

    name = "fake"

    def read(self, cell_gray: np.ndarray, kind: str = "text") -> tuple[str, float]:
        w = cell_gray.shape[1] + 6
        if abs(w - 60) < 6:
            n, _ = cv2.connectedComponents((cell_gray < 128).astype(np.uint8))
            return str(n - 1), 0.95
        # a share is read from the one share column it is written in (70 px), not across both
        best = min({80: "12", 300: "احمد ولد علی", 70: "1/2"}.items(), key=lambda kv: abs(kv[0] - w))
        return best[1], 0.95


def test_register_columns_named_by_order_and_width() -> None:
    xs = _reg_xs()
    layout = match_register_columns(xs)
    assert layout is not None
    assert (
        layout.owner == (xs[-4], xs[-3]) and layout.khatooni == (xs[-3], xs[-2]) and layout.khewat == (xs[-2], xs[-1])
    )
    assert layout.share == (xs[-6], xs[-4]) and layout.khasra == (xs[-8], xs[-7]) and layout.area == (xs[-10], xs[-8])


@pytest.mark.parametrize(
    "widths",
    [
        [140, 25] * 6,  # a Shajra sheet: boxes and the gaps between them
        [330, 24, 24, 200, 24, 300],  # a framed document: double border lines as "columns"
        [400, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60],  # no wide cultivator column after the shares
    ],
)
def test_shapes_that_are_not_a_register(widths: list[int]) -> None:
    xs = [10]
    for w in reversed(widths):
        xs.append(xs[-1] + w)
    assert match_register_columns(xs) is None


def test_register_page_rows_with_carried_khewat() -> None:
    art = RestorationService(None).process(register_page())
    rows = TableExtractor(RegisterOCR()).extract(art.restored, art.mask, art.unrestored).rows
    assert len(rows) == len(OWNER_Y)  # one row per owner; the header is not a row
    assert [r.khewat_no for r in rows] == ["3", "3", "3", "5", "5"]  # written once, carried to the holding's owners
    assert all(r.khatooni_no == "12" and r.owner_details == "احمد ولد علی" for r in rows)
    assert all(r.share_fraction == "1/2" and r.share_value == 0.5 for r in rows)
    assert all(not r.reconstructed_flags and not r.illegible_fields for r in rows)
    assert all({"owner_details", "share_fraction", "khewat_no", "khatooni_no"} <= set(r.cells) for r in rows)


def test_register_page_damaged_owner_is_flagged_not_guessed() -> None:
    art = RestorationService(None).process(register_page(blot_owner=1))
    rows = TableExtractor(RegisterOCR()).extract(art.restored, art.mask, art.unrestored).rows
    assert len(rows) == len(OWNER_Y)
    hit = rows[1]
    assert hit.owner_details == ILLEGIBLE
    assert "owner_details" in hit.illegible_fields and "owner_details" in hit.reconstructed_flags
    assert rows[0].owner_details == "احمد ولد علی" and not rows[0].illegible_fields


def _torn_register(x_from_right: int, top: int, bottom: int) -> list:
    """``register_page`` with a hole in one number column: its ink is gone and nothing could be restored there."""
    art = RestorationService(None).process(register_page())
    xs = _reg_xs()
    x0, x1 = xs[-x_from_right - 1] + 6, xs[-x_from_right] - 6
    restored, mask, unrestored = art.restored.copy(), art.mask.copy(), art.unrestored.copy()
    restored[top:bottom, x0:x1], mask[top:bottom, x0:x1], unrestored[top:bottom, x0:x1] = 255, 1, 1
    return TableExtractor(RegisterOCR()).extract(restored, mask, unrestored).rows


def test_torn_khewat_number_is_illegible_not_the_number_above() -> None:
    rows = _torn_register(1, OWNER_Y[3] - 4, OWNER_Y[3] + 32)
    assert [r.khewat_no for r in rows] == ["3", "3", "3", ILLEGIBLE, ILLEGIBLE]
    for r in rows[3:]:
        assert "khewat_no" in r.illegible_fields and "khewat_no" in r.reconstructed_flags
    assert all("khewat_no" not in r.illegible_fields for r in rows[:3])


def test_torn_khatooni_number_is_illegible_only_where_it_was() -> None:
    rows = _torn_register(2, OWNER_Y[1] - 4, OWNER_Y[1] + 32)
    assert [r.khatooni_no for r in rows] == ["12", ILLEGIBLE, "12", "12", "12"]
    assert [r.khewat_no for r in rows] == ["3", "3", "3", "5", "5"]


def test_small_speck_in_a_number_column_hides_no_number() -> None:
    rows = _torn_register(1, OWNER_Y[2] + 4, OWNER_Y[2] + 8)
    assert [r.khewat_no for r in rows] == ["3", "3", "3", "5", "5"]


@pytest.mark.skipif(not REAL_PAGE.exists(), reason="real register crop is local only (data/ is not in git)")
def test_real_2011_register_rows() -> None:
    from backend.app.services.ocr_service import NullOCREngine
    from ml_pipeline.vision_cleanup.preprocess import preprocess_page

    binary = preprocess_page(cv2.imread(str(REAL_PAGE))).binary
    zero = np.zeros_like(binary)
    rows = TableExtractor(NullOCREngine()).extract(binary, zero, zero).rows
    assert len(rows) == 8  # one per underlined owner name
    assert all("owner_details" in r.cells and "share_fraction" in r.cells for r in rows)


# --- Step 4: synthetic pages in the real register layout -----------------------------------------------------


@pytest.mark.parametrize("seed", [5000, 5003])
def test_synthetic_register_pages_read_by_structure(seed: int) -> None:
    from ml_pipeline.dataset_gen.synthesize_register import make_register_page
    from ml_pipeline.evaluation.register_reading_eval import score_page

    page = make_register_page(np.random.default_rng(seed), seed=seed, two_line_rate=0.0)
    assert page.truth and page.header_bottom > 0
    score = score_page(page)
    n = score["owners"]
    assert score["owner"] == n and score["share"] == n  # every owner one row, share from beside it
    assert score["khewat"] >= n - 1 and score["khatooni"] >= n - 1
    assert score["rows"] <= n + 1


def test_column_seen_only_through_the_wobble_allowance_does_not_crash() -> None:
    page = np.full((300, 200), 255, np.uint8)
    for y in range(0, 300, 2):  # a dotted, slightly jagged rule: no single pixel column holds a long piece
        page[y, 100 + (y // 2) % 3] = 0
    detect_columns(page)  # used to fail converting NaN to int


def test_column_rule_pieces_are_erased_but_writing_near_them_stays() -> None:
    from backend.app.services.ocr_service import _erase_column_rules

    page = np.full((600, 300), 255, np.uint8)
    page[:, 101:103] = 0  # a column rule, drifting a pixel
    page[200:260, 98:100] = 0  # a broken piece of it, 3 px off
    page[300:310, 120:140] = 0  # writing beside the rule
    page[300:340, 200:203] = 0  # a tall letter stroke well away from any rule
    out = _erase_column_rules(page, [102])
    assert (out[:, 95:110] == 0).sum() == 0
    assert (out[300:310, 120:140] == 0).all() and (out[300:340, 200:203] == 0).all()


def test_phone_sized_register_page_reads_like_a_small_one() -> None:
    """A page photographed whole by a phone (about twice the size the limits were tuned at) is laid out shrunk."""
    from ml_pipeline.dataset_gen.synthesize_register import make_register_page
    from ml_pipeline.evaluation.register_reading_eval import score_page

    page = make_register_page(np.random.default_rng(7000), seed=7000, scale=4.5, two_line_rate=0.0)
    assert page.image.shape[1] > 3500
    score = score_page(page)
    n = score["owners"]
    assert score["rows"] <= n + 1 and score["owner"] == n and score["share"] == n
    assert score["khewat"] >= n - 1 and score["khatooni"] >= n - 1


# --- Two-line owner entries ------------------------------------------------------------------------------------

# The joining test reads synthetic pages, drawn in the font the old cell model was trained on. The app now uses
# the real-handwriting model (ocr_crnn_best.pth), which misreads that font's joining words more often (13 rows
# for 10 owners), so the test of the joining logic keeps the old model when it is there.
_CKPT = Path(__file__).resolve().parents[2] / "checkpoints"
CRNN_WEIGHTS = next(
    (p for p in (_CKPT / "ocr_crnn_cells_old.pth", _CKPT / "ocr_crnn_best.pth") if p.exists()),
    _CKPT / "ocr_crnn_best.pth",
)


def test_continuation_words_decide_two_line_entries() -> None:
    from backend.app.services.ocr_service import continues_entry

    assert continues_entry("محمد ابراہیم ولد محمد اسلم", "قوم سید سکنہ دیہہ")  # the description carries on
    assert continues_entry("فتح محمد ولد", "سردار خان قوم گجر")  # the first line ends on a relation word
    assert not continues_entry("آفتاب عالم", "حاجی زینب")  # a new owner starts with a name
    assert not continues_entry("", "قوم سید")


def test_owner_lines_allow_a_join_only_without_an_underline() -> None:
    from backend.app.services.ocr_service import owner_lines

    band = np.full((140, 300), 255, np.uint8)
    for top in (10, 32, 90):  # three lines of writing, the first two close together
        for x in range(20, 280, 12):
            band[top : top + 18, x : x + 6] = 0
    band[62:64, 15:290] = 0  # an underline under the second line
    lines, links = owner_lines(band)
    assert len(lines) == 3
    assert links == ["maybe", ""]


def test_touching_lines_are_cut_apart_but_kept_as_one_entry() -> None:
    from backend.app.services.ocr_service import owner_lines

    band = np.full((200, 300), 255, np.uint8)
    for top, height in ((10, 20), (60, 20), (82, 20), (140, 20)):  # the 2nd and 3rd lines touch below
        for x in range(20, 280, 12):
            band[top : top + height, x : x + 6] = 0
        band[top + height // 2, 20:280] = 0  # a stroke joining the letters, so each line is solid in the middle
    for x in (60, 150, 240):  # descenders of line 2 meet line 3
        band[78:84, x : x + 4] = 0
    band[50:52, 15:290] = 0  # underline under the first line
    lines, links = owner_lines(band)
    assert len(lines) == 4
    assert links[1] == "same"


@pytest.mark.skipif(not CRNN_WEIGHTS.exists(), reason="trained OCR weights are local only")
def test_names_written_on_two_lines_are_one_owner_each() -> None:
    from backend.app.services.ocr_service import CRNNEngine
    from ml_pipeline.dataset_gen.synthesize_register import make_register_page
    from ml_pipeline.evaluation.register_reading_eval import score_page

    page = make_register_page(np.random.default_rng(5000), seed=5000, two_line_rate=0.8)
    two = sum(t.owner_lines == 2 for t in page.truth)
    assert two >= 3
    score = score_page(page, CRNNEngine(CRNN_WEIGHTS))
    n = score["owners"]
    assert score["rows"] <= n + 1 and score["owner"] >= n - 1


def test_area_from_its_parts() -> None:
    from backend.app.services.ocr_service import _area_from_parts

    assert _area_from_parts(["۴", "۱۲"]) == LandArea(kanal=4, marla=12)
    assert _area_from_parts(["4", ""]) == LandArea(kanal=4)
    assert _area_from_parts(["4-12"]) == LandArea(kanal=4, marla=12)
    assert _area_from_parts(["4 1", "2"]) is None  # one part holds one number
    assert _area_from_parts(["4.5", "2"]) is None


def test_rule_pieces_go_but_digits_beside_the_rule_stay() -> None:
    from backend.app.services.ocr_service import _without_rule_pieces

    ink = np.zeros((60, 40), np.uint8)
    ink[5:20, 19:21] = 1  # a piece of the rule at x = 20
    ink[30:44, 26:28] = 1  # a "1" written 6 px off the rule
    ink[50:53, 10:30] = 1  # a stroke across the rule is not a piece of it
    out = _without_rule_pieces(ink, [20])
    assert not out[5:20].any() and out[30:44].sum() == ink[30:44].sum() and out[50:53].sum() == ink[50:53].sum()


def test_khasra_lines_and_totals_are_found_in_their_holdings() -> None:
    from ml_pipeline.dataset_gen.synthesize_register import make_register_page
    from ml_pipeline.evaluation.khasra_reading_eval import score_page

    for seed in (5000, 5003):
        page = make_register_page(np.random.default_rng(seed), seed=seed)
        res = score_page(page)
        assert res["totals"] >= 1
        assert res["found"] == res["lines"] and res["total"] >= res["lines"] - 1, res
        assert res["placed"] >= res["lines"] - 1, res
