import importlib

import numpy as np
import pytest

from ml_pipeline.dataset_gen.patch_slicer import (
    apply_pixel_lock,
    slice_mask_tiles,
    slice_tiles,
    stitch_mask_tiles,
    stitch_tiles,
)


def test_small_mask_padding_is_intact_not_damaged() -> None:
    mask = np.zeros((100, 140), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    tiles = slice_mask_tiles(mask)
    assert len(tiles) == 1
    assert tiles[0].data.shape == (256, 256)
    assert tiles[0].data.sum() == 100  # only the real damage, padding stays 0


def test_mask_stitch_is_union_and_round_trips() -> None:
    rng = np.random.default_rng(0)
    mask = (rng.random((700, 530)) > 0.97).astype(np.uint8)
    stitched = stitch_mask_tiles(slice_mask_tiles(mask), mask.shape)
    np.testing.assert_array_equal(stitched, mask)

    tiles = slice_mask_tiles(np.zeros_like(mask))
    tiles[0].data[200:256, 200:256] = 1  # damage flagged in one tile's overlap zone only
    assert stitch_mask_tiles(tiles, mask.shape)[200:256, 200:256].all()


def test_pixel_lock_restores_every_intact_pixel_after_blending() -> None:
    rng = np.random.default_rng(1)
    original = rng.integers(0, 256, (600, 450), dtype=np.uint8)
    mask = np.zeros(original.shape, dtype=np.uint8)
    mask[100:180, 50:300] = 1

    tiles = slice_tiles(original)
    for tile in tiles:  # simulate a model that alters everything, including intact ink
        tile.data[:] = rng.integers(0, 256, tile.data.shape, dtype=np.uint8)
    blended = stitch_tiles(tiles, original.shape)

    locked = apply_pixel_lock(blended, original, mask)
    np.testing.assert_array_equal(locked[mask == 0], original[mask == 0])
    np.testing.assert_array_equal(locked[mask == 1], blended[mask == 1])


def test_pixel_lock_supports_colour_and_rejects_bad_shapes() -> None:
    original = np.full((32, 32, 3), 200, dtype=np.uint8)
    restored = np.zeros_like(original)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:4] = 1
    locked = apply_pixel_lock(restored, original, mask)
    assert (locked[:4] == 0).all() and (locked[4:] == 200).all()

    with pytest.raises(ValueError):
        apply_pixel_lock(restored[:16], original, mask)
    with pytest.raises(ValueError):
        apply_pixel_lock(restored, original, mask[:16])


def test_max_mask_ratio_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import ml_pipeline.vision_cleanup.damage_mask as damage_mask

    monkeypatch.setenv("MAX_MASK_RATIO", "0.2")
    assert importlib.reload(damage_mask).MAX_MASK_RATIO == pytest.approx(0.2)
    monkeypatch.delenv("MAX_MASK_RATIO")
    assert importlib.reload(damage_mask).MAX_MASK_RATIO == pytest.approx(0.35)
