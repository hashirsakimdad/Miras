"""Miras-AI: build the inpainting training set once (CPU only) and save it as /kaggle/working/processed.tar.

Attach this notebook's output to kaggle_train and it unpacks the tar instead of spending ~2.5 h generating.
Same recipe as kaggle_train cell 5: 15,000 triplets, half Noto Nastaliq text, half real UNHD / PUCIT / UrduOCR
handwriting, with synthetic stains, fading, holes and tears.
"""

import glob
import os
import subprocess
import sys
import tarfile
import urllib.request

REPO, BRANCH = "https://github.com/hashirsakimdad/Miras.git", "ml/train-run"
NUM_SAMPLES, DATA_DIR, REAL_DIR = 15000, "/tmp/miras/processed", "/tmp/miras/real_lines"


def run(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


run(f"git clone -q --depth 1 -b {BRANCH} {REPO} /tmp/Miras")
os.chdir("/tmp/Miras")
run(f"{sys.executable} -m pip install -q -r ml_pipeline/requirements.txt")
os.makedirs("ml_pipeline/assets/fonts", exist_ok=True)
font = "ml_pipeline/assets/fonts/NotoNastaliqUrdu-Regular.ttf"
if not os.path.exists(font):
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/"
        "fonts/NotoNastaliqUrdu/hinted/ttf/NotoNastaliqUrdu-Regular.ttf",
        font,
    )

os.makedirs(REAL_DIR, exist_ok=True)
real = [
    p
    for p in glob.glob("/kaggle/input/**/*.*", recursive=True)
    if p.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".bmp"))
    and any(k in p.lower() for k in ("unhd", "pucit", "uhwr", "urdoocr", "urdu_ocr_data"))
    and "/checkpoints/" not in p
    and "character" not in p.lower()
    and not ("urdu_ocr_data" in p.lower() and "undegraded" not in p.lower())
]
for i, src in enumerate(real):
    os.symlink(src, f"{REAL_DIR}/{i:06d}{os.path.splitext(src)[1].lower()}")
print(len(real), "real handwritten line images", flush=True)

run(
    f"{sys.executable} -m ml_pipeline.dataset_gen.synthesize_degradation --num-samples {NUM_SAMPLES} "
    f"--out-dir {DATA_DIR} --workers {os.cpu_count() or 4}" + (f" --clean-dir {REAL_DIR}" if real else "")
)
counts = {d: len(os.listdir(f"{DATA_DIR}/{d}")) for d in os.listdir(DATA_DIR) if os.path.isdir(f"{DATA_DIR}/{d}")}
print("triplet folders:", counts, flush=True)
with tarfile.open("/kaggle/working/processed.tar", "w") as tar:
    tar.add(DATA_DIR, arcname="processed")
size_mb = os.path.getsize("/kaggle/working/processed.tar") // 2**20
print("wrote /kaggle/working/processed.tar", size_mb, "MB", flush=True)
