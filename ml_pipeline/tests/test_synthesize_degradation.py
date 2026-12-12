from pathlib import Path

import cv2
import numpy as np
import pytest

from ml_pipeline.dataset_gen.synthesize_degradation import (
    SynthConfig,
    discover_urdu_fonts,
    fractal_noise,
    generate_and_save,
    make_triplet,
    perlin_noise,
    random_damage_mask,
)
from ml_pipeline.vision_cleanup.damage_mask import extract_damage_mask
from ml_pipeline.vision_cleanup.preprocess import normalize_illumination

FONTS = tuple(discover_urdu_fonts())
needs_font = pytest.mark.skipif(not FONTS, reason="No Urdu font installed")


def test_perlin_noise_is_bounded_and_smooth() -> None:
    noise = perlin_noise((256, 256), (4, 4), np.random.default_rng(0))
    assert noise.shape == (256, 256)
    assert np.abs(noise).max() <= 1.0
    assert np.abs(np.diff(noise, axis=1)).max() < 0.1
    assert fractal_noise((64, 64), 2, 3, np.random.default_rng(1)).shape == (64, 64)


def test_damage_mask_ratio_within_bounds() -> None:
    rng = np.random.default_rng(42)
    for _ in range(20):
        mask = random_damage_mask(rng, 256, 0.02, 0.30)
        assert set(np.unique(mask)) <= {0, 1}
        assert mask.mean() <= 0.30


@needs_font
def test_triplet_shapes_and_polarity(tmp_path: Path) -> None:
    config = SynthConfig(out_dir=tmp_path, font_paths=FONTS)
    triplet = make_triplet(np.random.default_rng([1234, 0]), config)
    assert triplet.degraded.shape == (256, 256, 3)
    assert triplet.clean.shape == triplet.mask.shape == (256, 256)
    assert set(np.unique(triplet.clean)) <= {0, 255}
    assert (triplet.clean == 0).mean() > 0.01
    assert set(np.unique(triplet.mask)) <= {0, 1}

    intact = triplet.mask == 0
    degraded_gray = cv2.cvtColor(triplet.degraded, cv2.COLOR_BGR2GRAY)
    paper = intact & (triplet.clean == 255)
    assert degraded_gray[paper].mean() > degraded_gray[triplet.mask == 1].mean()


@needs_font
def test_detected_mask_matches_synthetic_damage(tmp_path: Path) -> None:
    config = SynthConfig(out_dir=tmp_path, font_paths=FONTS)
    scores = []
    for index in range(20):
        triplet = make_triplet(np.random.default_rng([99, index]), config)
        detected = extract_damage_mask(normalize_illumination(triplet.degraded)).astype(bool)
        truth = triplet.mask.astype(bool)
        union = (detected | truth).sum()
        scores.append((detected & truth).sum() / union if union else 1.0)
    assert np.mean(scores) > 0.7


@needs_font
def test_generation_is_deterministic_and_saves_files(tmp_path: Path) -> None:
    for sub in ("degraded", "mask", "clean"):
        (tmp_path / sub).mkdir()
    config = SynthConfig(out_dir=tmp_path, font_paths=FONTS)
    generate_and_save(3, config)
    first = cv2.imread(str(tmp_path / "degraded" / "000003.png"))
    generate_and_save(3, config)
    second = cv2.imread(str(tmp_path / "degraded" / "000003.png"))
    np.testing.assert_array_equal(first, second)
    mask = cv2.imread(str(tmp_path / "mask" / "000003.png"), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) <= {0, 255}


def test_real_line_images_are_stacked_into_a_full_tile(tmp_path: Path) -> None:
    from ml_pipeline.dataset_gen.synthesize_degradation import crop_clean_image

    # Fake handwritten line scans: grey paper (200), dark strokes (40), short and wide like UNHD / PUCIT lines.
    paths = []
    for i in range(3):
        line = np.full((70, 900), 200, dtype=np.uint8)
        cv2.putText(line, "line text " * 6, (5, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 40, 3)
        path = tmp_path / f"line_{i}.png"
        cv2.imwrite(str(path), line)
        paths.append(str(path))
    tile = crop_clean_image(np.random.default_rng(0), paths)
    assert tile.shape == (256, 256) and tile.dtype == np.uint8
    assert set(np.unique(tile)) <= {0, 255}  # grey scanner paper became pure white, strokes pure black
    ink_rows = np.where((tile == 0).any(axis=1))[0]
    assert ink_rows.max() - ink_rows.min() > 128  # several lines stacked, not one strip in the middle
    assert 0.02 < float(np.mean(tile == 0)) < 0.5
