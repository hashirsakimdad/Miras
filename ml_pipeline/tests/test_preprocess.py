import cv2
import numpy as np

from ml_pipeline.vision_cleanup.preprocess import (
    dewarp,
    find_page_corners,
    normalize_illumination,
    order_corners,
    preprocess_page,
    sauvola_binarize,
)


def _tilted_page() -> tuple[np.ndarray, np.ndarray]:
    canvas = np.full((600, 500, 3), 40, dtype=np.uint8)
    corners = np.array([[80, 60], [430, 90], [410, 540], [60, 510]], dtype=np.int32)
    cv2.fillPoly(canvas, [corners], (215, 225, 235))
    return canvas, corners


def test_order_corners_returns_tl_tr_br_bl() -> None:
    shuffled = np.array([[410, 540], [80, 60], [60, 510], [430, 90]], dtype=np.float32)
    ordered = order_corners(shuffled)
    np.testing.assert_array_equal(ordered, [[80, 60], [430, 90], [410, 540], [60, 510]])


def test_find_page_corners_on_tilted_page() -> None:
    page, expected = _tilted_page()
    corners = find_page_corners(page)
    assert corners is not None
    assert np.abs(corners - expected).max() < 8


def test_dewarp_produces_mostly_paper() -> None:
    page, _ = _tilted_page()
    flat, corners = dewarp(page)
    assert corners is not None
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    assert (gray > 150).mean() > 0.95


def test_dewarp_without_border_returns_input() -> None:
    page = np.full((200, 200, 3), 220, dtype=np.uint8)
    flat, corners = dewarp(page)
    assert corners is None
    np.testing.assert_array_equal(flat, page)


def test_normalize_illumination_boosts_ink_contrast_in_shadow() -> None:
    gray = np.full((256, 256), 220, dtype=np.uint8)
    gray[:, 128:] = 110
    for y in range(20, 240, 24):
        cv2.line(gray, (140, y), (240, y), 80, 2)
    normalized = cv2.cvtColor(normalize_illumination(cv2.merge([gray, gray, gray])), cv2.COLOR_BGR2GRAY)
    assert normalized.shape == gray.shape
    assert normalized.dtype == np.uint8

    ink = gray == 80
    shadow_paper = (gray == 110) & (np.arange(256)[None, :] > 128)
    before = gray[shadow_paper].mean() - gray[ink].mean()
    after = normalized[shadow_paper].mean() - normalized[ink].mean()
    assert after > before


def test_sauvola_keeps_faint_ink_on_dark_stain() -> None:
    image = np.full((200, 200), 220, dtype=np.uint8)
    image[:, 100:] = 140
    image[95:105, 20:80] = 150
    image[95:105, 120:180] = 80
    binary = sauvola_binarize(image)
    assert set(np.unique(binary)) <= {0, 255}
    assert (binary[97:103, 30:70] == 0).mean() > 0.9
    assert (binary[97:103, 130:170] == 0).mean() > 0.9
    assert (binary[20:60, 130:170] == 255).mean() > 0.9


def test_preprocess_page_outputs_shapes() -> None:
    page, _ = _tilted_page()
    result = preprocess_page(page)
    assert result.binary.shape == result.dewarped.shape[:2]
    assert result.normalized.shape == result.dewarped.shape
