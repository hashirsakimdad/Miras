import csv
import io
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.ocr.dataset import collect_samples, split_samples
from ml_pipeline.ocr.prepare_numbers import from_cvl, from_mathwriting, ink_label, parse_inkml, render_ink


def _inkml(label: str, method: str = "human") -> bytes:
    return f"""<ink xmlns="http://www.w3.org/2003/InkML">
<annotation type="normalizedLabel">{label}</annotation>
<annotation type="inkCreationMethod">{method}</annotation>
<trace>0 0 0, 10 20 1, 20 0 2</trace>
<trace>30 0 3, 30 20 4</trace>
</ink>""".encode()


def test_ink_label_keeps_plain_numbers_only() -> None:
    assert ink_label("1 / 4") == "1/4"
    assert ink_label("{25}.3") == "25.3"
    assert ink_label("2-5-0") == "2-5-0"
    assert ink_label("\\frac{1}{4}") is None  # stacked: a line reader cannot read it
    assert ink_label("x+1") is None
    assert ink_label("") is None


def test_render_ink_is_dark_ink_on_white() -> None:
    notes, traces = parse_inkml(_inkml("12"))
    assert notes["normalizedLabel"] == "12" and len(traces) == 2
    img = render_ink(traces)
    assert img.shape[0] == 64 and img.dtype == np.uint8
    assert img.max() == 255 and img.min() < 50 and img.mean() > 180


def _tgz(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_mathwriting_keeps_human_numbers_and_published_split(tmp_path: Path) -> None:
    tgz = tmp_path / "mw.tgz"
    _tgz(
        tgz,
        {
            "mathwriting-2024/train/aaaaaaaaaaaaaaaa.inkml": _inkml("3/8"),
            "mathwriting-2024/valid/bbbbbbbbbbbbbbbb.inkml": _inkml("381"),
            "mathwriting-2024/test/cccccccccccccccc.inkml": _inkml("x^2"),
            "mathwriting-2024/synthetic/dddddddddddddddd.inkml": _inkml("12", "boundingBoxes"),
            "mathwriting-2024/symbols/eeeeeeeeeeeeeeee.inkml": _inkml("7"),
        },
    )
    rows = from_mathwriting(tgz, tmp_path / "out")
    assert sorted((r["text"], r["split"]) for r in rows) == [("3/8", "train"), ("381", "val")]


def test_cvl_and_manifest_split_reach_training(tmp_path: Path) -> None:
    cvl = tmp_path / "cvl"
    cvl.mkdir()
    ok, png = cv2.imencode(".png", np.full((40, 120), 255, np.uint8))
    for name, split in (("cvl-strings-train.zip", "train"), ("cvl-strings-eval.zip", "eval")):
        with zipfile.ZipFile(cvl / name, "w") as z:
            z.writestr(f"{split}/", "")
            z.writestr(f"{split}/135579-0001-10.png", png.tobytes())
            z.writestr(f"{split}/readme", "x")
    out = tmp_path / "numbers"
    rows = from_cvl(cvl, out)
    assert [(r["text"], r["split"], r["group"]) for r in rows] == [
        ("135579", "train", "0001"),
        ("135579", "test", "0001"),
    ]
    with open(out / "numbers.ocr.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "text", "source", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    train, val, test = split_samples(collect_samples([out]))
    assert len(train) == 1 and len(test) == 1 and not val
    assert {s.source for s in train + test} == {"cvl_strings"}


def test_manifest_paths_work_across_windows_and_linux(tmp_path: Path) -> None:
    from ml_pipeline.ocr.dataset import find_manifests

    (tmp_path / "cvl" / "train").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "cvl" / "train" / "a.png"), np.full((40, 120), 255, np.uint8))
    cv2.imwrite(str(tmp_path / "cvl" / "train" / "b.png"), np.full((40, 120), 255, np.uint8))
    with open(tmp_path / "numbers.ocr.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "text", "source", "group", "split"])
        w.writeheader()
        w.writerow(
            {"image": "cvl\\train\\a.png", "text": "12", "source": "cvl_strings", "group": "1", "split": "train"}
        )
        w.writerow({"image": "cvl/train/b.png", "text": "34", "source": "cvl_strings", "group": "1", "split": "train"})
    assert sorted(s.text for s in find_manifests(tmp_path)) == ["12", "34"]
