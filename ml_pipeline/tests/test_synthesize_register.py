"""The synthetic register page maker: sizes, answer boxes and fonts."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ml_pipeline.dataset_gen.synthesize_register import _fit, _text_width, make_register_page


def test_text_is_fitted_to_its_column() -> None:
    draw = ImageDraw.Draw(Image.new("L", (10, 10), 255))
    text = "محمد ابراہیم ولد محمد اسلم قوم سید سکنہ دیہہ ہذا"
    font = _fit(draw, text, 60, 300)
    assert _text_width(draw, text, font) <= 300 and font.size < 60
    assert _fit(draw, "۱۲", 30, 300).size == 30  # short text keeps its size


def test_scale_makes_a_larger_page_with_larger_writing() -> None:
    small = make_register_page(np.random.default_rng(3), seed=3, tilt_deg=0.0)
    large = make_register_page(np.random.default_rng(3), seed=3, tilt_deg=0.0, scale=4.5)
    assert large.image.shape[1] > 1.7 * small.image.shape[1]
    assert np.median([t.owner_box[3] for t in large.truth]) > 1.5 * np.median([t.owner_box[3] for t in small.truth])


def test_answer_boxes_hold_ink_and_lie_in_their_columns() -> None:
    page = make_register_page(np.random.default_rng(11), seed=11, tilt_deg=0.0)
    gray = page.image.mean(axis=2)
    ((owner_l, owner_r),) = page.columns["owner"]
    assert page.truth
    for t in page.truth:
        x, y, w, h = t.owner_box
        assert owner_l <= x and x + w <= owner_r
        assert y > page.header_bottom
        assert (gray[y : y + h, x : x + w] < 120).any()  # something is written there
