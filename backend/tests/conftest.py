"""Shared fixtures: a synthetic ruled Jamabandi page and a FastAPI client with injected local state."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from backend.app.services.inference import RestorationService
from backend.app.services.ocr_service import TableExtractor
from backend.app.services.storage_service import LocalStorage

FONT = Path(__file__).resolve().parents[2] / "ml_pipeline" / "assets" / "fonts" / "NotoNastaliqUrdu-Variable.ttf"

# Image columns left -> right. Reading right-to-left gives khewat, khatooni, owner, share, land_area.
COLUMN_WIDTHS = [210, 130, 390, 150, 170]  # land_area, share, owner, khatooni, khewat
COLUMN_TEXT = {210: "4-10-0", 130: "1/2", 390: "احمد ولد علی", 150: "12", 170: "7"}
LEFT, TOP, ROW_H, ROWS = 20, 20, 90, 3  # header + 2 data rows


def column_edges() -> list[int]:
    xs = [LEFT]
    for w in COLUMN_WIDTHS:
        xs.append(xs[-1] + w)
    return xs


def make_page(blot_row: int | None = 2) -> np.ndarray:
    """A clean ruled register page with Urdu text in every cell; optional ink blot over the owner cell of a row."""
    xs = column_edges()
    width, height = xs[-1] + LEFT, TOP + ROW_H * ROWS + TOP
    pil = Image.new("RGB", (width, height), (225, 232, 238))  # slightly tinted paper (BGR later)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(str(FONT), 26, layout_engine=ImageFont.Layout.RAQM)
    for r in range(ROWS):
        for c in range(len(COLUMN_WIDTHS)):
            _x0, x1 = xs[c], xs[c + 1]
            text = "عنوان" if r == 0 else COLUMN_TEXT[COLUMN_WIDTHS[c]]
            draw.text(
                (x1 - 12, TOP + r * ROW_H + ROW_H // 2),
                text,
                font=font,
                fill=(25, 25, 25),
                anchor="rm",
                direction="rtl",
                language="ur",
            )
    page = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    for y in [TOP + r * ROW_H for r in range(ROWS + 1)]:
        cv2.line(page, (xs[0], y), (xs[-1], y), (20, 20, 20), 3)
    for x in xs:
        cv2.line(page, (x, TOP), (x, TOP + ROWS * ROW_H), (20, 20, 20), 3)
    if blot_row is not None:
        cx = (xs[2] + xs[3]) // 2
        cy = TOP + blot_row * ROW_H + ROW_H // 2
        cv2.ellipse(page, (cx, cy), (70, 26), 0, 0, 360, (15, 15, 15), -1)
    return page


class WidthOCR:
    """Fake OCR: returns the known text of a column, identified by its crop width."""

    name = "fake"

    def read(self, cell_gray: np.ndarray, kind: str = "text") -> tuple[str, float]:
        width = cell_gray.shape[1] + 6  # TableExtractor insets cells by 3 px per side
        best = min(COLUMN_TEXT, key=lambda w: abs(w - width))
        return COLUMN_TEXT[best], 0.97


@pytest.fixture(autouse=True)
def _fresh_llm_reply_cache() -> None:
    """The audit's LLM reply cache lives for the process; a reply cached by one test must not answer another."""
    from backend.app.agents import legal_auditor

    legal_auditor._REPLY_CACHE.clear()


@pytest.fixture
def page() -> np.ndarray:
    return make_page()


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    from backend.app.main import create_app

    app = create_app()
    app.state.storage = LocalStorage(tmp_path / "store")
    app.state.restoration = RestorationService(None)
    app.state.extractor = TableExtractor(WidthOCR())
    app.state.llm = None
    with TestClient(app) as c:
        yield c


def png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()
