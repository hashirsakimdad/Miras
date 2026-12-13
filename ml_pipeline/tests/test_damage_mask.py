import cv2
import numpy as np

from ml_pipeline.vision_cleanup.damage_mask import (
    estimate_stroke_width,
    extract_damage_mask,
    largest_damage_ratio,
    mask_ratio,
    requires_manual_entry,
)


def _page_with_strokes() -> np.ndarray:
    page = np.full((256, 256), 255, dtype=np.uint8)
    for y in range(30, 230, 40):
        cv2.line(page, (20, y), (236, y + 10), 0, 3)
    for x in range(30, 230, 25):
        cv2.circle(page, (x, 50), 2, 0, -1)
    return page


def test_stroke_width_estimate_is_close_to_pen_width() -> None:
    assert 2.0 <= estimate_stroke_width(_page_with_strokes()) <= 5.0


def test_thin_strokes_and_nuqtas_are_not_masked() -> None:
    mask = extract_damage_mask(_page_with_strokes())
    assert mask.dtype == np.uint8
    assert mask.sum() == 0


def test_blot_is_masked_with_correct_polarity() -> None:
    page = _page_with_strokes()
    cv2.circle(page, (128, 128), 30, 0, -1)
    mask = extract_damage_mask(page, stroke_width=3.0)
    assert set(np.unique(mask)) == {0, 1}
    assert mask[128, 128] == 1
    assert mask[5, 5] == 0
    blot_area = np.pi * 30**2
    assert blot_area * 0.9 < mask.sum() < blot_area * 2.0


def test_long_straight_rule_is_ignored() -> None:
    page = np.full((256, 256), 255, dtype=np.uint8)
    cv2.rectangle(page, (0, 120), (255, 132), 0, -1)
    mask = extract_damage_mask(page, stroke_width=3.0)
    assert mask.sum() == 0


def test_jagged_torn_edge_is_kept_unlike_a_rule() -> None:
    page = np.full((256, 256), 255, dtype=np.uint8)
    depth = 14 + np.cumsum(np.random.default_rng(0).normal(0, 4, 257)).clip(-10, 40)
    polygon = np.vstack([[[0, 0]], np.stack([np.arange(257), depth], axis=1), [[256, 0]]]).astype(np.int32)
    cv2.fillPoly(page, [polygon], 0)
    mask = extract_damage_mask(page, stroke_width=3.0, margin_px=0)
    torn = page == 0
    assert (mask[torn] == 1).mean() > 0.9


def _tinted_page() -> np.ndarray:
    page = np.empty((256, 256, 3), dtype=np.uint8)
    page[:] = (150, 200, 225)
    for y in range(30, 230, 40):
        cv2.line(page, (20, y), (236, y + 10), (40, 50, 70), 3)
    return page


def test_white_backed_hole_on_tinted_paper_is_masked() -> None:
    page = _tinted_page()
    cv2.circle(page, (128, 140), 25, (250, 250, 250), -1)
    mask = extract_damage_mask(page)
    assert mask[140, 128] == 1
    assert mask[10, 240] == 0
    assert extract_damage_mask(_tinted_page()).sum() == 0


def test_extra_mask_is_merged() -> None:
    extra = np.zeros((256, 256), dtype=np.uint8)
    extra[10:20, 10:20] = 255
    mask = extract_damage_mask(_page_with_strokes(), extra_mask=extra, margin_px=0)
    assert mask[15, 15] == 1


def test_large_tear_lockout() -> None:
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[:160, :160] = 1
    assert largest_damage_ratio(mask) > 0.35
    assert requires_manual_entry(mask)

    small = np.zeros((256, 256), dtype=np.uint8)
    small[:40, :40] = 1
    small[200:240, 200:240] = 1
    assert not requires_manual_entry(small)
    assert abs(mask_ratio(small) - 2 * 1600 / 256**2) < 1e-9


def _page_with_fold_shadow() -> np.ndarray:
    """Strokes on paper whose right edge darkens gradually into a book-fold shadow."""
    page = _page_with_strokes().astype(np.float32)
    x = np.arange(256, dtype=np.float32)
    shade = 1.0 - 0.85 * np.clip((x - 150) / 106, 0, 1) ** 1.5  # paper falls from 255 to ~40 over 106 px
    return (page * shade[None, :]).astype(np.uint8)


def test_soft_fold_shadow_is_not_damage() -> None:
    page = _page_with_fold_shadow()
    assert extract_damage_mask(page, stroke_width=3.0).sum() == 0
    assert extract_damage_mask(page, stroke_width=3.0, min_edge_contrast=0).sum() > 1000  # caught before the fix


def test_sharp_blot_on_a_shadowed_page_is_still_masked() -> None:
    page = _page_with_fold_shadow()
    cv2.circle(page, (90, 128), 25, 0, -1)
    mask = extract_damage_mask(page, stroke_width=3.0)
    assert mask[128, 90] == 1
    assert mask[:, 200:].sum() == 0
