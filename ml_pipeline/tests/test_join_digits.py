import csv
import io
import random
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.ocr.dataset import collect_samples, split_samples
from ml_pipeline.ocr.join_digits import (
    SOURCE,
    build,
    compose,
    load_symbols,
    load_uhat_digits,
    number_text,
)
from ml_pipeline.ocr.prepare_numbers import NUMBER


def _digit_jpg(d: int, small: bool = False) -> bytes:
    img = np.zeros((28, 28), np.uint8)  # UHaT: white ink on black
    if small:
        cv2.circle(img, (14, 14), 3, 255, -1)
    else:
        cv2.putText(img, str(d), (5, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _uhat(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for d in range(10):
            z.writestr(f"data/digits_train_set/{d}/{d} (1).jpg", _digit_jpg(d, small=d == 0))
            z.writestr(f"data/digits_test_set/{d}/{d} (1).jpg", _digit_jpg(d))
        z.writestr("data/characters_train_set/alif/alif (1).jpg", _digit_jpg(1))


def _sym(label: str, trace: str, method: str = "human") -> bytes:
    return f"""<ink xmlns="http://www.w3.org/2003/InkML">
<annotation type="label">{label}</annotation>
<annotation type="inkCreationMethod">{method}</annotation>
<trace>{trace}</trace>
</ink>""".encode()


def _mathwriting(path: Path) -> None:
    members = {
        "mathwriting-2024/symbols/a.inkml": _sym("/", "0 20 0, 10 0 1"),
        "mathwriting-2024/symbols/b.inkml": _sym("-", "0 0 0, 12 1 1"),
        "mathwriting-2024/symbols/c.inkml": _sym("x", "0 0 0, 5 5 1"),
        "mathwriting-2024/train/d.inkml": _sym("-", "0 0 0, 9 9 1"),  # a whole expression, not a symbol
    }
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_uhat_uses_train_digits_only_and_keeps_relative_size(tmp_path: Path) -> None:
    _uhat(tmp_path / "data.zip")
    digits = load_uhat_digits(tmp_path / "data.zip")
    assert {k: len(v) for k, v in digits.items()} == {str(d): 1 for d in range(10)}
    crop, rel = digits["0"][0]
    assert crop.mean() > 100 and crop.min() < 80  # inverted to dark ink on white
    assert rel < 0.4 < digits["5"][0][1]  # the dot-like ۰ stays small


def test_symbols_are_human_single_symbols(tmp_path: Path) -> None:
    _mathwriting(tmp_path / "mw.tgz")
    symbols = load_symbols(tmp_path / "mw.tgz")
    assert {k: len(v) for k, v in symbols.items()} == {"/": 1, "-": 1}


def test_number_text_is_a_plain_register_number() -> None:
    rng = random.Random(0)
    texts = [number_text(rng) for _ in range(300)]
    assert all(NUMBER.match(t) and "." not in t and ":" not in t for t in texts)
    assert any("/" in t for t in texts) and any("-" in t for t in texts) and any(t.isdigit() for t in texts)


def test_compose_lays_glyphs_left_to_right(tmp_path: Path) -> None:
    _uhat(tmp_path / "data.zip")
    _mathwriting(tmp_path / "mw.tgz")
    digits, symbols = load_uhat_digits(tmp_path / "data.zip"), load_symbols(tmp_path / "mw.tgz")
    rng = random.Random(1)
    short = compose("7", digits, symbols, rng)
    long = compose("2-5-0", digits, symbols, rng)
    assert short.shape[0] == long.shape[0] == 64 and short.dtype == np.uint8
    assert long.shape[1] > short.shape[1]
    assert long.max() == 255 and long.min() < 80 and long.mean() > 180
    ink_cols = np.flatnonzero((long < 128).any(0))
    assert ink_cols[0] >= 4 and ink_cols[-1] <= long.shape[1] - 4  # paper margin both sides


def test_build_manifest_is_train_only_and_reaches_training(tmp_path: Path) -> None:
    _uhat(tmp_path / "data.zip")
    _mathwriting(tmp_path / "mw.tgz")
    out = tmp_path / "numbers"
    rows = build(tmp_path / "data.zip", tmp_path / "mw.tgz", out, count=12, seed=3)
    assert len(rows) == 12 and {r["split"] for r in rows} == {"train"} and {r["source"] for r in rows} == {SOURCE}
    assert all("\\" not in r["image"] and r["image"].startswith("uhat_joined/train/") for r in rows)
    with open(out / "uhat_joined.ocr.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "text", "source", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    train, val, test = split_samples(collect_samples([out]))
    assert len(train) == 12 and not val and not test
