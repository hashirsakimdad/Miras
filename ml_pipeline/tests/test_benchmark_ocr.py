import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml_pipeline.evaluation.benchmark_ocr import (
    cer,
    format_table,
    levenshtein,
    load_directory,
    load_manifest,
    normalize_text,
    run_benchmark,
    wer,
)


def test_levenshtein_and_rates() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert cer("بشیر", "بشیر") == 0.0
    assert cer("پشیر", "بشیر") == pytest.approx(0.25)  # one lost nuqta pattern = one substitution
    assert cer("", "") == 0.0 and cer("x", "") == 1.0
    assert wer("احمد ولد علی", "احمد ولد ولی") == pytest.approx(1 / 3)


def test_normalize_text_folds_urdu_variants() -> None:
    assert normalize_text("علي  ۱۲‌") == "علی 12"
    assert normalize_text("كهيوٹ") == "کہیوٹ"
    assert normalize_text("بِشیر", strip_diacritics=True) == "بشیر"


def _write_sample(directory: Path, name: str, damaged: bool) -> None:
    img = np.full((64, 256, 3), 230, np.uint8)
    cv2.putText(img, "ab", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    if damaged:
        cv2.circle(img, (180, 32), 22, (10, 10, 10), -1)
    cv2.imwrite(str(directory / f"{name}.png"), img)
    (directory / f"{name}.gt.txt").write_text("ab", encoding="utf-8")


def test_run_benchmark_with_fake_engine(tmp_path: Path) -> None:
    _write_sample(tmp_path, "000", damaged=False)
    _write_sample(tmp_path, "001", damaged=True)
    samples = load_directory(tmp_path)
    assert [s.name for s in samples] == ["000", "001"]

    def fake_ocr(img: np.ndarray) -> str:  # perfect on binarized input, garbage on the colour photo
        return "ab" if img.ndim == 2 else "xx"

    rows: list[dict] = []
    summary = run_benchmark(samples, fake_ocr, per_sample=rows)
    assert set(summary) == {"raw", "cleaned"}  # no weights -> no restored variant
    assert summary["raw"]["cer_mean"] == 1.0 and summary["cleaned"]["cer_mean"] == 0.0
    assert summary["cleaned"]["n_damaged"] == 1
    assert rows[1]["damaged"] and rows[1]["cleaned"]["prediction"] == "ab"
    assert "cleaned" in format_table(summary)


def test_load_manifest(tmp_path: Path) -> None:
    _write_sample(tmp_path, "000", damaged=False)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps({"image": "000.png", "text": "احمد"}, ensure_ascii=False) + "\n\n", encoding="utf-8")
    [sample] = load_manifest(manifest)
    assert sample.image == tmp_path / "000.png" and sample.text == "احمد" and sample.mask is None
