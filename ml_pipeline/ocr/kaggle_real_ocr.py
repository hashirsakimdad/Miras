"""Miras-AI: train the Urdu OCR on REAL handwriting only, then compare it with the old model on held-out writers.

The owner ruled out synthetic training data (2026-12-16): the old model was fine-tuned on 30,000 synthetic register
cells and looked good on synthetic pages but not on real ones. This run uses only real labelled lines:
UNHD, PUCIT-OHUL, NUST-UHWR (official split kept), the 80 clean form lines and OUHD-L
(2,403 pen-written lines from 311 writers, CC BY 4.0, fetched from Hugging Face at run time).
Computer-rendered font lines (urdoocr) and synthetic cells are left out by the dataset code itself.

Against overfitting: trained from scratch (the old weights already fit the synthetic cells), strong register-style
augmentation, dropout 0.3, AdamW weight decay 0.01, one-cycle LR, early stopping on validation writers, and the
training-vs-validation CER gap is logged every epoch.

Kaggle: GPU T4, Internet on. Inputs: the four datasets below + this notebook's previous output
(hashirsakimdad/miras-ocr-cells, the old model) for the comparison.
Outputs in /kaggle/working/ocr_real: ocr_crnn_best.pth, ocr_history.csv, ocr_eval.json, calib_old.json,
calib_new.json, compare.json.
"""

import glob
import json
import os
import subprocess
import sys

REPO, BRANCH = "https://github.com/hashirsakimdad/Miras.git", "ml/real-data-ocr"
OUT, CACHE = "/kaggle/working/ocr_real", "/tmp/samples.json"
OUHDL = "https://huggingface.co/datasets/saad2002/ouhd-l-online-urdu-nastaliq-handwriting/resolve/main/ouhdl_v1.0_core.tar.gz"
ROOTS = ["/kaggle/input", "/tmp/ouhdl"]


def run(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


run(sys.executable, "-m", "pip", "install", "-q", "openpyxl")
run("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, "/tmp/Miras")
os.chdir("/tmp/Miras")
sys.path.insert(0, "/tmp/Miras")
os.makedirs(OUT, exist_ok=True)
# OUHD-L: only the line images and the split files (the 23 kinematic plots per line are not needed).
os.makedirs("/tmp/ouhdl", exist_ok=True)
subprocess.run(
    f"curl -sL {OUHDL} | tar -xzf - -C /tmp/ouhdl --wildcards '*/img/*' '*train.csv' '*val.csv' '*test.csv'",
    shell=True,
    check=True,
)

from collections import Counter  # noqa: E402

from ml_pipeline.ocr.dataset import collect_samples, split_samples  # noqa: E402

samples = collect_samples(ROOTS, cache=CACHE)
train_s, val_s, test_s = split_samples(samples)
print("lines per dataset:", Counter(s.source for s in samples), flush=True)
print("test lines per dataset:", Counter(s.source for s in test_s), flush=True)
assert not any(s.source.startswith("synth") or s.source == "urdoocr" for s in samples), "synthetic data found"

run(
    sys.executable,
    "-m",
    "ml_pipeline.ocr.train",
    "--data-roots",
    *ROOTS,
    "--sample-cache",
    CACHE,
    "--out-dir",
    OUT,
    "--epochs",
    "60",
    "--patience",
    "8",
    "--dropout",
    "0.3",
    "--weight-decay",
    "0.01",
    "--lr",
    "1e-3",
    "--batch-size",
    "32",
    "--max-val",
    "3000",
    "--workers",
    "4",
    "--time-limit-hours",
    "10.5",
)

# The old (synthetic-tuned) model and the new one, read on the same real held-out writers.
old = [p for p in glob.glob("/kaggle/input/**/ocr_crnn_best.pth", recursive=True) if "ocr_real" not in p]
models = {"new": f"{OUT}/ocr_crnn_best.pth"} | ({"old": old[0]} if old else {})
for name, weights in models.items():
    run(
        sys.executable,
        "-m",
        "ml_pipeline.ocr.calibrate",
        "--weights",
        weights,
        "--data-roots",
        *ROOTS,
        "--sample-cache",
        CACHE,
        "--out",
        f"{OUT}/calib_{name}.json",
        "--device",
        "cuda",
    )

import torch  # noqa: E402

from ml_pipeline.ocr.charset import normalize_label  # noqa: E402
from ml_pipeline.ocr.dataset import load_line  # noqa: E402
from ml_pipeline.ocr.recognizer import CRNNRecognizer  # noqa: E402
from ml_pipeline.ocr.train import cer  # noqa: E402

compare: dict[str, dict[str, dict[str, float]]] = {}
for name, weights in models.items():
    rec = CRNNRecognizer(weights, device="cuda")
    per: dict[str, list[float]] = {}
    for s in test_s:
        text, _ = rec.read(load_line(s.path))
        per.setdefault(s.source, []).append(cer(text, normalize_label(s.text)))
    compare[name] = {src: {"lines": len(errs), "cer": sum(errs) / len(errs)} for src, errs in per.items()}
    del rec
    torch.cuda.empty_cache()
with open(f"{OUT}/compare.json", "w", encoding="utf-8") as fh:
    json.dump(compare, fh, indent=2)
print(json.dumps(compare, indent=2), flush=True)
if os.path.exists(f"{OUT}/ocr_last.pth"):
    os.remove(f"{OUT}/ocr_last.pth")
print("done:", os.listdir(OUT), flush=True)
