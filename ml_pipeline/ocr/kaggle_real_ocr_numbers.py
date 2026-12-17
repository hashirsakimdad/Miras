"""Miras-AI: fine-tune the real-handwriting OCR (run 2) so it also reads register numbers, then compare.

Run 2 (``hashirsakimdad/miras-real-ocr-v2``) reads real Urdu lines well but misreads khewat/khatooni numbers
(96-99 % CER on register cells): the real line sets hold almost no numbers. This run starts from run 2's weights
and trains on the same real lines plus ``hashirsakimdad/miras-real-numbers``, all real handwriting:

* CVL digit strings (train / test as published) and MathWriting human number inks (train / valid / test),
  from ``prepare_numbers``;
* Urdu numbers joined from real UHaT single digits and MathWriting's human ``/`` and ``-`` (``join_digits``),
  training only. Numbers are tested only on whole real strings.

Same anti-overfitting settings as run 2 (dropout 0.3, weight decay 0.01, early stopping on validation), with a
lower learning rate and fewer epochs because it starts from trained weights.

Kaggle: GPU T4, Internet on. Inputs: the four line datasets, ``miras-real-numbers``, and the outputs of
``miras-real-ocr-v2`` (run 2, the starting point) and ``miras-ocr-cells`` (the old model), for the comparison.
Outputs in /kaggle/working/ocr_real: ocr_crnn_best.pth, ocr_history.csv, ocr_eval.json, calib_*.json, compare.json.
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


def find_weights(include: str, exclude: str | None = None) -> str | None:
    found = sorted(glob.glob("/kaggle/input/**/ocr_crnn_best.pth", recursive=True))
    found = [p for p in found if include in p and (exclude is None or exclude not in p)]
    print(f"weights matching {include!r}: {found}", flush=True)
    return found[0] if found else None


run(sys.executable, "-m", "pip", "install", "-q", "openpyxl")
run("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, "/tmp/Miras")
os.chdir("/tmp/Miras")
sys.path.insert(0, "/tmp/Miras")
os.makedirs(OUT, exist_ok=True)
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
print("train per dataset:", Counter(s.source for s in train_s), flush=True)
print("test per dataset:", Counter(s.source for s in test_s), flush=True)
assert not any(s.source.startswith("synth") or s.source == "urdoocr" for s in samples), "synthetic data found"
assert not any(s.source == "uhat_joined" for s in val_s + test_s), "joined numbers must be training only"
assert any(s.source == "cvl_strings" for s in test_s), "miras-real-numbers is not attached"

run2 = find_weights("ocr_real")  # run 2's output folder; this run writes to /kaggle/working, not /kaggle/input
old = find_weights("", exclude="ocr_real")
assert run2, "attach the output of hashirsakimdad/miras-real-ocr-v2"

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
    "--init-weights",
    run2,
    "--epochs",
    "25",
    "--patience",
    "6",
    "--dropout",
    "0.3",
    "--weight-decay",
    "0.01",
    "--lr",
    "3e-4",
    "--batch-size",
    "32",
    "--max-val",
    "4000",
    "--workers",
    "4",
    "--time-limit-hours",
    "10.5",
)

models = {"new": f"{OUT}/ocr_crnn_best.pth", "run2": run2} | ({"old": old} if old else {})
run(
    sys.executable,
    "-m",
    "ml_pipeline.ocr.calibrate",
    "--weights",
    models["new"],
    "--data-roots",
    *ROOTS,
    "--sample-cache",
    CACHE,
    "--out",
    f"{OUT}/calib_new.json",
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
