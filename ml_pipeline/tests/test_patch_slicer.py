import numpy as np
import pytest

from ml_pipeline.dataset_gen.patch_slicer import slice_tiles, stitch_tiles, tile_starts


def test_tile_starts_cover_edges() -> None:
    assert tile_starts(256) == [0]
    assert tile_starts(100) == [0]
    assert tile_starts(640) == [0, 192, 384]
    assert tile_starts(700) == [0, 192, 384, 444]


@pytest.mark.parametrize("shape", [(700, 500), (256, 256), (120, 300), (513, 777, 3)])
def test_slice_and_stitch_roundtrip(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    tiles = slice_tiles(image)
    assert all(t.data.shape[:2] == (256, 256) for t in tiles)
    np.testing.assert_array_equal(stitch_tiles(tiles, image.shape), image)


def test_small_image_is_padded_with_paper_white() -> None:
    image = np.zeros((100, 100), dtype=np.uint8)
    (tile,) = slice_tiles(image)
    assert tile.data[:100, :100].max() == 0
    assert tile.data[150, 150] == 255


def test_stitch_requires_tiles() -> None:
    with pytest.raises(ValueError):
        stitch_tiles([], (10, 10))
