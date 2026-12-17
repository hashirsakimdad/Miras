import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from ml_pipeline.ocr.charset import Charset, normalize_label
from ml_pipeline.ocr.dataset import (
    HEIGHT,
    LineDataset,
    collate,
    collect_samples,
    prepare,
    split_samples,
)
from ml_pipeline.ocr.model import CRNN, CRNNConfig

TEXTS = ["کون سوچ سکتا تھا", "زمین کا رقبہ ۲ کنال", "احمد ولد کریم", "بیع ۳ مرلہ"]


def _line_image(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = np.full((90, 600), 235, np.uint8)
    for _ in range(12):  # pen strokes
        x, y = int(rng.integers(20, 560)), int(rng.integers(25, 65))
        cv2.ellipse(img, (x, y), (int(rng.integers(8, 25)), int(rng.integers(3, 10))), 0, 0, 300, 20, 3)
    cv2.imwrite(str(path), img)


def _fake_corpus(root: Path) -> None:
    unhd = root / "unhd" / "UNHD-Complete-Data"
    unhd.mkdir(parents=True)
    for w in range(1, 7):
        for line in range(1, 3):
            stem = f"{w:03d}_001_{line}"
            _line_image(unhd / f"{stem}.png", w * 10 + line)
            (unhd / f"{stem}.gt.txt").write_text("﻿" + TEXTS[(w + line) % 4] + "\n", encoding="utf-8")
    ocr = root / "urdoocr"
    (ocr / "urdu_ocr_data" / "line_undegraded").mkdir(parents=True)
    (ocr / "urdu_ocr_data" / "line_degraded").mkdir(parents=True)
    with open(ocr / "main.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["", "file_name", "text"])
        for i in range(4):
            _line_image(ocr / "urdu_ocr_data" / "line_undegraded" / f"{i}.png", 100 + i)
            _line_image(ocr / "urdu_ocr_data" / "line_degraded" / f"{i}.png", 200 + i)
            wr.writerow([i, f"/{i}.png", TEXTS[i] + " \n"])
    cells = root / "cells"
    cells.mkdir()
    _line_image(cells / "c1.png", 7)
    (cells / "register.ocr.csv").write_text("image,text\nc1.png,۱۲/۳\n", encoding="utf-8")
    nust = root / "nust" / "UHWR"
    (nust / "Dataset" / "images").mkdir(parents=True)
    for split, nums in (("train", range(0, 6)), ("val", range(6, 8)), ("test", range(8, 10))):
        lines = []
        for i in nums:
            _line_image(nust / "Dataset" / "images" / f"{i:05d}.jpg", 300 + i)
            lines.append(f"Dataset/images/{i:05d}.jpg\t{TEXTS[i % 4]}")
        (nust / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ouhd = root / "ouhdl"
    (ouhd / "Dataset" / "Data_1000" / "img").mkdir(parents=True)
    for split, nums in (("train", range(0, 3)), ("val", range(3, 4)), ("test", range(4, 5))):
        with open(ouhd / f"{split}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["id", "csv", "img", "line", "writer_id"])
            for i in nums:
                rel = f"Dataset/Data_1000/img/img_{i:04d}_0.png"
                _line_image(ouhd / rel, 500 + i)
                wr.writerow([i, "x.csv", rel, TEXTS[i % 4], i])
    forms = root / "forms" / "Line_data_newforms"
    (forms / "Images").mkdir(parents=True)
    with open(forms / "New_data_labels.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["", "Labels", "path"])
        for i, (box, line) in enumerate(((1, 1), (1, 2), (2, 1), (3, 1))):
            name = f"textbox_{box}_line_{line}_.png"
            _line_image(forms / "Images" / name, 400 + i)
            wr.writerow([i, TEXTS[i], name])
    synth = root / "synth"
    synth.mkdir()
    _line_image(synth / "s1.png", 9)
    (synth / "cells.ocr.csv").write_text("image,text,source\ns1.png,۴۵,synth_cells\n", encoding="utf-8")


def test_normalize_and_charset_roundtrip():
    assert normalize_label("﻿ کریم  ۱۲‌/۳ ") == "کریم 12/3"
    cs = Charset.from_texts(TEXTS * 2)
    assert cs.chars[0] == "<blank>"
    enc = cs.encode("احمد ولد کریم")
    # CTC best path: repeats collapse unless separated by a blank.
    path = [0, enc[0], enc[0]] + [x for c in enc[1:] for x in (c, 0)]
    assert cs.decode_greedy(path) == "احمد ولد کریم"
    assert Charset(cs.chars[1:]).chars == cs.chars


def test_collect_and_split_keep_writers_apart(tmp_path):
    _fake_corpus(tmp_path)
    samples = collect_samples([tmp_path])
    sources = {s.source for s in samples}
    # Real handwriting only: the computer-rendered urdoocr lines and synthetic cells are not collected.
    assert sources == {"unhd", "manifest", "nust_uhwr", "ouhdl", "form_lines"}
    assert next(s.text for s in samples if s.source == "manifest") == "12/3"
    assert len([s for s in samples if s.source == "nust_uhwr"]) == 10
    train, val, test = split_samples(samples, val_fraction=0.3, test_fraction=0.3)
    # NUST-UHWR keeps its published split.
    assert [len([s for s in part if s.source == "nust_uhwr"]) for part in (train, val, test)] == [6, 2, 2]
    assert [len([s for s in part if s.source == "ouhdl"]) for part in (train, val, test)] == [3, 1, 1]
    # Lines of one form (one writer) stay in one split.
    forms = [{s.group for s in part if s.source == "form_lines"} for part in (train, val, test)]
    assert not (forms[0] & forms[1]) and not (forms[0] & forms[2]) and not (forms[1] & forms[2])
    groups = [{s.group for s in part} for part in (train, val, test)]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    assert sorted(map(str, (s.path for s in train + val + test))) == sorted(str(s.path) for s in samples)


def test_prepare_flips_and_leaves_room_for_ctc():
    img = np.full((40, 100), 255, np.uint8)
    img[10:30, 5:15] = 0  # ink at the left edge
    x = prepare(img, text_len=30)
    assert x.shape[0] == HEIGHT and x.dtype == np.float32
    assert x.shape[1] // 4 >= 2 * 30  # enough CTC frames for 30 characters
    assert x[:, -x.shape[1] // 4 :].min() < 0.5  # left-edge ink ends up on the right after the flip


def test_dataset_batches_and_model_shapes(tmp_path):
    _fake_corpus(tmp_path)
    samples = collect_samples([tmp_path])
    cs = Charset.from_texts([s.text for s in samples], min_count=1)
    ds = LineDataset(samples, cs, train=True)
    batch = collate([ds[i] for i in range(4)])
    assert batch["images"].shape[:3] == (4, 1, HEIGHT)
    assert batch["targets"].numel() == int(batch["target_lengths"].sum())
    model = CRNN(CRNNConfig(num_classes=len(cs))).eval()
    with torch.no_grad():
        out = model(batch["images"])
    assert out.shape == (4, batch["images"].shape[-1] // 4, len(cs))
    assert torch.allclose(out.exp().sum(-1), torch.ones(out.shape[:2]), atol=1e-4)
    assert (CRNN.output_lengths(batch["widths"]) >= batch["target_lengths"]).all()


def test_training_smoke_run_writes_checkpoint_and_report(tmp_path):
    pytest.importorskip("torch")
    from ml_pipeline.ocr.recognizer import CRNNRecognizer
    from ml_pipeline.ocr.train import BEST_NAME, main

    _fake_corpus(tmp_path / "data")
    out = tmp_path / "out"
    main(
        [
            "--data-roots",
            str(tmp_path / "data"),
            "--out-dir",
            str(out),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--lr",
            "3e-3",
        ]
    )
    assert (out / BEST_NAME).exists() and (out / "ocr_last.pth").exists()
    rows = list(csv.DictReader(open(out / "ocr_history.csv")))
    assert len(rows) == 2 and all(float(r["val_cer"]) >= 0 for r in rows)
    report = json.loads((out / "ocr_eval.json").read_text(encoding="utf-8"))
    assert "per_source" in report
    text, conf = CRNNRecognizer(out / BEST_NAME).read(cv2.imread(str(next((tmp_path / "data").rglob("*.png"))), 0))
    assert isinstance(text, str) and 0.0 <= conf <= 1.0
    # --resume auto continues instead of starting over.
    main(
        [
            "--data-roots",
            str(tmp_path / "data"),
            "--out-dir",
            str(out),
            "--epochs",
            "3",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--resume",
            "auto",
        ]
    )
    assert len(list(csv.DictReader(open(out / "ocr_history.csv")))) == 3


def test_pucit_excel_labels_prefer_revised_text(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from ml_pipeline.ocr.dataset import find_pucit

    root = tmp_path / "Pucit"
    for split in ("train", "test"):
        (root / f"{split}_lines").mkdir(parents=True)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Num", "Caption", "Revised", None, "Explanation"])
        ws.append(["59-1", "بناء پر", "بنا پر"])
        ws.append(["59-2", "صرف کیپشن", None])
        ws.append(["99-9", "تصویر نہیں", "تصویر نہیں"])  # no image: skipped
        wb.save(root / f"{split}_labels_v2.xlsx")
        _line_image(root / f"{split}_lines" / "59-1.png", 1)
        _line_image(root / f"{split}_lines" / "59-2.jpg", 2)
    samples = sorted(find_pucit(tmp_path), key=lambda s: (s.group, s.path.name))
    assert [s.text for s in samples] == ["بنا پر", "صرف کیپشن", "بنا پر", "صرف کیپشن"]
    assert {s.group for s in samples} == {"pucit:59", "test"}


def test_sample_cache_round_trip(tmp_path):
    _fake_corpus(tmp_path / "data")
    cache = tmp_path / "samples.json"
    first = collect_samples([tmp_path / "data"], cache=cache)
    assert cache.exists()
    (tmp_path / "data" / "cells" / "register.ocr.csv").unlink()  # a rescan would now differ
    assert collect_samples([tmp_path / "data"], cache=cache) == first


def test_letter_confidence_scores_each_letter_by_its_peak_frame():
    from ml_pipeline.ocr.recognizer import letter_confidence

    # frames: blank, a(0.6), a(0.95), blank, b(0.9), b(0.4), b(0.85), blank
    idx = [0, 1, 1, 0, 2, 2, 2, 0]
    best = [0.99, 0.6, 0.95, 0.99, 0.9, 0.4, 0.85, 0.99]
    assert letter_confidence(best, idx) == pytest.approx(0.9)  # min(a=0.95, b=0.9), edge frames ignored
    assert letter_confidence([0.99, 0.99], [0, 0]) == 0.0
    # the same letter twice needs a blank between: two separate letters, each with its own peak
    assert letter_confidence([0.7, 0.99, 0.8], [1, 0, 1]) == pytest.approx(0.7)


def test_calibration_sweep_picks_lowest_threshold_meeting_recall():
    from ml_pipeline.ocr.calibrate import sweep

    conf = [0.99, 0.98, 0.95, 0.62, 0.55, 0.41, 0.97, 0.88]
    wrong = [False, False, False, True, True, True, False, True]
    out = sweep(conf, wrong, target_recall=0.95)
    by_t = {r["threshold"]: r for r in out["rows"]}
    assert out["recommended_threshold"] == 0.9  # 0.88 is the most confident misread line
    assert by_t[0.9]["error_recall"] == 1.0 and by_t[0.9]["missed_errors"] == 0
    assert by_t[0.65]["missed_errors"] == 1
    assert by_t[0.9]["flagged_fraction"] == pytest.approx(4 / 8)


def test_number_runs_are_targeted_in_reading_order_and_decoded_back():
    from ml_pipeline.ocr.charset import to_reading_order

    assert to_reading_order("کھیوٹ 45/2 رقبہ 2-5-0") == "کھیوٹ 2/54 رقبہ 0-5-2"
    assert to_reading_order(to_reading_order("حصہ 3/8")) == "حصہ 3/8"
    cs = Charset.from_texts(["حصہ 3/8 12"] * 2)
    enc = cs.encode("حصہ 3/8")
    assert [cs.chars[i] for i in enc][-3:] == ["8", "/", "3"]  # a right-to-left reading meets 8 first
    assert cs.decode_greedy([x for i in enc for x in (i, 0)]) == "حصہ 3/8"
    old = Charset(cs.chars[1:], number_order="logical")  # checkpoints from before keep their decoding
    assert [old.chars[i] for i in old.encode("حصہ 3/8")][-3:] == ["3", "/", "8"]


def test_synthetic_cells_are_never_collected_for_training(tmp_path):
    from ml_pipeline.ocr.synth_cells import REPO_FONT, SOURCE, generate

    if not REPO_FONT.exists():
        pytest.skip("repo Nastaliq font missing")
    manifest = generate(6, tmp_path / "cells", [str(REPO_FONT)], seed=3)
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    assert len(rows) == 6 and all(r["text"] == normalize_label(r["text"]) for r in rows)
    assert {r.get("source") for r in rows} == {SOURCE}
    assert collect_samples([tmp_path / "cells"]) == []  # the owner ruled out synthetic training data


def test_init_weights_copies_rows_by_character():
    from ml_pipeline.ocr.train import load_matching

    old_cs = Charset(["ا", "ب", "1"])
    old = CRNN(CRNNConfig(num_classes=len(old_cs)))
    ckpt = {"model": old.state_dict(), "charset": old_cs.chars[1:]}
    new_cs = Charset(["ا", "ب", "1", "/", "-"])
    new = CRNN(CRNNConfig(num_classes=len(new_cs)))
    load_matching(new, new_cs, ckpt)
    for ch in ("<blank>", "ا", "ب", "1"):
        assert torch.equal(new.head.weight[new_cs.index[ch]], old.head.weight[old_cs.index[ch]])
    assert torch.equal(new.cnn[0].weight, old.cnn[0].weight)


def test_damaged_lines_mask_only_painted_damage(tmp_path):
    from ml_pipeline.evaluation.make_damaged_lines import damage

    img = np.full((80, 400, 3), 225, np.uint8)
    cv2.putText(img, "khasra 123", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)
    out, mask = damage(img, np.random.default_rng(0))
    assert out.shape == img.shape and mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 1}
    assert 0.0 < mask.mean() < 0.5  # some damage, never the whole line
    assert (mask[cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128] == 1).any()  # it lands on ink


def test_benchmark_runs_with_the_crnn_engine(tmp_path):
    from ml_pipeline.evaluation.benchmark_ocr import Sample, crnn_engine, run_benchmark
    from ml_pipeline.ocr.train import save

    cs = Charset.from_texts(TEXTS * 2)
    save(tmp_path / "ocr.pth", CRNN(CRNNConfig(num_classes=len(cs))), cs)
    _line_image(tmp_path / "a.png", 0)
    summary = run_benchmark([Sample("a", tmp_path / "a.png", TEXTS[0])], crnn_engine(tmp_path / "ocr.pth"))
    assert set(summary) == {"raw", "cleaned"} and summary["raw"]["n"] == 1
