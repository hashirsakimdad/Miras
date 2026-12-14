from pathlib import Path

import numpy as np
import pytest
import torch

from backend.app.schemas.document import ILLEGIBLE, LandArea
from backend.app.services.inference import RestorationService, render_overlay
from backend.app.services.ocr_service import NullOCREngine, TableExtractor, detect_grid, parse_land_area
from backend.tests.conftest import WidthOCR, make_page
from ml_pipeline.inpainting.pconv_unet import PConvConfig, PConvUNet


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4-12-3", LandArea(kanal=4, marla=12, sarsahi=3)),
        ("۴ کنال ۱۲ مرلہ ۳ سرسائی", LandArea(kanal=4, marla=12, sarsahi=3)),
        ("2-5", LandArea(kanal=2, marla=5)),
        ("1-2-4.5", LandArea(kanal=1, marla=2, sarsahi=4.5)),
        ("", None),
        ("1-2-3-4", None),
        ("1.5-2", None),
    ],
)
def test_parse_land_area(text: str, expected: LandArea | None) -> None:
    assert parse_land_area(text) == expected


def test_detect_grid_finds_rows_and_columns() -> None:
    art = RestorationService(None).process(make_page(None))
    ys, xs = detect_grid(art.restored)
    assert len(ys) == 4 and len(xs) == 6


def test_no_model_marks_damaged_cell_illegible() -> None:
    art = RestorationService(None).process(make_page(blot_row=2))
    assert not art.model_used and art.reconstructed.sum() == 0
    assert np.array_equal(art.restored, art.binary)  # nothing invented
    rows = TableExtractor(WidthOCR()).extract(art.restored, art.mask, art.unrestored).rows
    assert [r.row_id for r in rows] == ["r001", "r002"]
    clean, damaged = rows
    assert clean.owner_details == "احمد ولد علی" and not clean.reconstructed_flags
    assert damaged.owner_details == ILLEGIBLE
    assert damaged.illegible_fields == ["owner_details"] and damaged.reconstructed_flags == ["owner_details"]
    assert damaged.khewat_no == "7" and damaged.share_value == 0.5  # undamaged cells still read
    assert set(damaged.cells) == {"khewat_no", "khatooni_no", "owner_details", "share_fraction", "land_area"}


def test_blank_band_above_the_table_is_not_taken_as_the_header() -> None:
    art = RestorationService(None).process(make_page(None))
    w = art.restored.shape[1]
    band = np.vstack([np.zeros((3, w), np.uint8), np.full((40, w), 255, np.uint8)])  # crop edge, then blank paper

    def pad(a: np.ndarray, top: np.ndarray) -> np.ndarray:
        return np.vstack([top.astype(a.dtype), a])

    empty = np.zeros_like(band)
    restored = pad(art.restored, band)
    rows = TableExtractor(WidthOCR()).extract(restored, pad(art.mask, empty), pad(art.unrestored, empty)).rows
    assert [r.khewat_no for r in rows] == ["7", "7"]  # header skipped, both data rows kept


def test_crop_edges_around_the_table_are_not_rows_or_columns() -> None:
    art = RestorationService(None).process(make_page(None))

    def frame(a: np.ndarray, fill: int, edge: int | None) -> np.ndarray:
        out = np.pad(a, 40, constant_values=fill)  # blank margin around the table
        if edge is not None:
            out[:3, :] = out[-3:, :] = out[:, :3] = out[:, -3:] = edge  # dark edges of the cropped photo
        return out

    restored = frame(art.restored, 255, 0)
    ys, xs = detect_grid(restored)
    assert len(ys) == 4 and len(xs) == 6  # the table's own rules only
    rows = TableExtractor(WidthOCR()).extract(restored, frame(art.mask, 0, None), frame(art.unrestored, 0, None)).rows
    assert [(r.khewat_no, r.owner_details) for r in rows] == [("7", "احمد ولد علی")] * 2


def test_null_ocr_flags_every_cell_low_confidence() -> None:
    art = RestorationService(None).process(make_page(None))
    rows = TableExtractor(NullOCREngine()).extract(art.restored, art.mask, art.unrestored).rows
    assert len(rows) == 2
    assert all(
        set(r.low_confidence_fields) == {"khewat_no", "khatooni_no", "owner_details", "share_fraction", "land_area"}
        for r in rows
    )


class LettersOCR:
    """Reads every cell as letters, as on a calligraphy panel whose frame looks like a ruled grid."""

    name = "letters"

    def read(self, cell_gray: np.ndarray) -> tuple[str, float]:
        return "ک سس گا", 0.9


def test_grid_whose_number_cells_read_as_letters_is_not_a_register() -> None:
    art = RestorationService(None).process(make_page(None))
    assert TableExtractor(LettersOCR()).extract(art.restored, art.mask, art.unrestored).rows == []
    # The same grid read properly is kept.
    assert len(TableExtractor(WidthOCR()).extract(art.restored, art.mask, art.unrestored).rows) == 2


def test_grid_with_fewer_columns_than_a_register_is_not_a_register() -> None:
    art = RestorationService(None).process(make_page(None))
    narrow = TableExtractor(WidthOCR(), columns=("khewat_no", "khatooni_no", "owner_details", "share_fraction",
                                                 "land_area", "remarks"))
    assert narrow.extract(art.restored, art.mask, art.unrestored).rows == []  # 5 columns < the 6 expected


def test_blank_page_without_grid_returns_no_rows() -> None:
    blank = np.full((300, 600), 255, np.uint8)
    zeros = np.zeros_like(blank)
    assert TableExtractor(WidthOCR()).extract(blank, zeros, zeros).rows == []


@pytest.fixture
def tiny_weights(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    config = PConvConfig(base_channels=8, levels=6, max_channels=32)
    path = tmp_path / "tiny.pth"
    torch.save({"config": vars(config), "model": PConvUNet(config).state_dict()}, path)
    return path


def test_model_reconstructs_amber_and_pixel_lock_holds(tiny_weights: Path) -> None:
    service = RestorationService(tiny_weights)
    art = service.process(make_page(blot_row=2))
    assert art.model_used and not art.locked_tiles
    assert art.reconstructed.sum() > 0 and art.unrestored.sum() == 0
    intact = art.mask == 0
    assert np.array_equal(art.restored[intact], art.binary[intact])  # Core Rule 1
    rows = TableExtractor(WidthOCR()).extract(art.restored, art.mask, art.unrestored).rows
    damaged = rows[1]
    assert damaged.reconstructed_flags == ["owner_details"] and not damaged.illegible_fields
    overlay = render_overlay(art)
    sel = art.reconstructed.astype(bool)
    assert (overlay[sel][:, 2] > overlay[sel][:, 0]).all()  # amber tint (R > B) on reconstructed pixels


def test_large_tear_is_locked_even_with_model(tiny_weights: Path) -> None:
    page = make_page(blot_row=None)
    page[20:300, 300:620] = 10  # huge blot covering most of a tile
    art = RestorationService(tiny_weights, max_mask_ratio=0.35).process(page)
    assert art.locked_tiles
    assert art.unrestored.sum() > 0


def test_make_ocr_engine_prefers_trained_crnn(tmp_path):
    import torch

    from backend.app.services.ocr_service import CRNNEngine, NullOCREngine, make_ocr_engine
    from ml_pipeline.ocr.charset import Charset
    from ml_pipeline.ocr.model import CRNN, CRNNConfig, config_dict

    cs = Charset.from_texts(["احمد ولد کریم"], min_count=1)
    model = CRNN(CRNNConfig(num_classes=len(cs)))
    weights = tmp_path / "ocr_crnn_best.pth"
    torch.save({"model": model.state_dict(), "config": config_dict(model.cfg), "charset": cs.chars[1:]}, weights)

    engine = make_ocr_engine("auto", weights)
    assert isinstance(engine, CRNNEngine)
    cell = np.full((50, 200), 255, np.uint8)
    cell[23:27, 20:180] = 0
    text, conf = engine.read(cell)
    assert isinstance(text, str) and 0.0 <= conf <= 1.0
    assert isinstance(make_ocr_engine("none", weights), NullOCREngine)
    with pytest.raises(FileNotFoundError):
        make_ocr_engine("crnn", tmp_path / "missing.pth")
