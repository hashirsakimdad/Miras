"""Find labelled handwritten Urdu line images and turn them into CRNN batches.

Supported layouts (as published on Kaggle; found anywhere under the given roots):

* **UNHD** - ``<name>.png`` next to ``<name>.gt.txt``. Names are ``<writer>_<page>_<line>``.
* **PUCIT-OHUL** - ``train_labels*.xlsx`` / ``test_labels*.xlsx`` (``Num``, ``Caption``, ``Revised``) beside
  ``train_lines/`` / ``test_lines/`` holding ``<Num>.<ext>``.
* **Urdu OCR data** - ``main.csv`` (``file_name``, ``text``) with images under ``urdu_ocr_data/**``.
* **Manifest** - any ``*.ocr.csv`` with ``image,text`` columns (paths relative to the CSV). Use this for real
  register cells once clerks have typed them.

Splits keep writers apart: a UNHD writer or a PUCIT test line never appears in training, so the
validation CER measures reading *new* handwriting, not memorised lines.
"""

from __future__ import annotations

import csv
import random
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ml_pipeline.ocr.charset import Charset, normalize_label

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
HEIGHT = 64
MAX_WIDTH = 1600


@dataclass(frozen=True)
class Sample:
    path: Path
    text: str
    source: str
    group: str  # writer / page id used for leakage-free splits; "test" pins a sample to the test split


def _images_by_stem(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS}


def find_unhd(root: Path) -> list[Sample]:
    out = []
    for gt in root.rglob("*.gt.txt"):
        stem = gt.name[: -len(".gt.txt")]
        img = next((gt.with_name(stem + e) for e in IMAGE_EXTS if gt.with_name(stem + e).exists()), None)
        text = normalize_label(gt.read_text(encoding="utf-8-sig", errors="ignore"))
        if img and text:
            out.append(Sample(img, text, "unhd", "unhd:" + stem.split("_")[0]))
    return out


def find_pucit(root: Path) -> list[Sample]:
    out = []
    for xlsx in root.rglob("*labels*.xlsx"):
        split = "test" if "test" in xlsx.name.lower() else "train"
        folder = xlsx.parent / f"{split}_lines"
        if not folder.is_dir():
            continue
        images = _images_by_stem(folder)
        from openpyxl import load_workbook  # only needed for PUCIT

        rows = load_workbook(xlsx, read_only=True).active.iter_rows(values_only=True)
        header = [str(h).strip().lower() if h else "" for h in next(rows)]
        num_i = header.index("num")
        text_cols = [header.index(c) for c in ("revised", "caption") if c in header]
        for row in rows:
            if not row or row[num_i] is None:
                continue
            num = str(row[num_i]).strip()
            text = next((normalize_label(str(row[i])) for i in text_cols if row[i] and str(row[i]).strip()), "")
            if num in images and text:
                group = "test" if split == "test" else "pucit:" + num.split("-")[0]
                out.append(Sample(images[num], text, "pucit", group))
    return out


def find_urdoocr(root: Path) -> list[Sample]:
    out = []
    for csv_path in root.rglob("main.csv"):
        images = {}
        for p in csv_path.parent.rglob("*"):
            if p.suffix.lower() in IMAGE_EXTS and "degraded" not in p.parent.name.replace("undegraded", ""):
                images.setdefault(p.name, p)
        with open(csv_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = Path(str(row.get("file_name", "")).lstrip("/")).name
                text = normalize_label(row.get("text", ""))
                if name in images and text:
                    out.append(Sample(images[name], text, "urdoocr", "urdoocr:" + name))
    return out


def find_manifests(root: Path) -> list[Sample]:
    out = []
    for csv_path in root.rglob("*.ocr.csv"):
        with open(csv_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                img = (csv_path.parent / row["image"]).resolve()
                text = normalize_label(row.get("text", ""))
                if img.exists() and text:
                    out.append(Sample(img, text, "manifest", "manifest:" + img.stem))
    return out


def collect_samples(roots: Iterable[Path]) -> list[Sample]:
    samples: list[Sample] = []
    seen: set[Path] = set()
    for root in roots:
        for finder in (find_unhd, find_pucit, find_urdoocr, find_manifests):
            for s in finder(Path(root)):
                if s.path not in seen:
                    seen.add(s.path)
                    samples.append(s)
    return samples


def _bucket(group: str) -> float:
    return zlib.crc32(group.encode("utf-8")) / 2**32


def split_samples(
    samples: list[Sample], val_fraction: float = 0.05, test_fraction: float = 0.05
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Deterministic split by group (writer/page), so the same split comes out on every machine."""
    train, val, test = [], [], []
    for s in samples:
        if s.group == "test":
            test.append(s)
            continue
        b = _bucket(s.group)
        (test if b < test_fraction else val if b < test_fraction + val_fraction else train).append(s)
    return train, val, test


def load_line(path: Path) -> np.ndarray:
    """Grayscale uint8, dark ink on light paper."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"unreadable image: {path}")
    if img.mean() < 127:  # white-on-black scans
        img = 255 - img
    return img


def crop_to_ink(img: np.ndarray, pad: int = 4) -> np.ndarray:
    _, ink = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(ink)
    if ys.size == 0:
        return img
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, img.shape[1])
    return img[y0:y1, x0:x1]


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Register-style noise: slant, stroke thickness, blur, fading, stains and small holes."""
    h, w = img.shape
    if rng.random() < 0.5:  # slant / slight rotation
        shear = rng.uniform(-0.25, 0.25)
        m = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)
    if rng.random() < 0.4:  # thicker or thinner pen
        k = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, k) if rng.random() < 0.5 else cv2.dilate(img, k)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
    if rng.random() < 0.4:  # faded ink / grey paper
        lo, hi = rng.uniform(0, 90), rng.uniform(200, 255)
        img = (lo + img.astype(np.float32) / 255 * (hi - lo)).astype(np.uint8)
    if rng.random() < 0.3:  # tea stain
        stain = np.full_like(img, 255)
        cv2.circle(stain, (rng.randrange(w), rng.randrange(h)), rng.randint(h // 3, h * 2), rng.randint(150, 220), -1)
        img = np.minimum(img, cv2.GaussianBlur(stain, (0, 0), 9))
    if rng.random() < 0.2:  # small hole: white blob over a few strokes
        cv2.ellipse(
            img, (rng.randrange(w), rng.randrange(h)), (rng.randint(2, 8), rng.randint(2, 6)), 0, 0, 360, 255, -1
        )
    if rng.random() < 0.3:
        img = np.clip(
            img.astype(np.int16) + np.random.default_rng(rng.randrange(2**32)).integers(-25, 26, img.shape), 0, 255
        )
        img = img.astype(np.uint8)
    return img


def prepare(img: np.ndarray, text_len: int) -> np.ndarray:
    """Crop, resize to HEIGHT, flip so right-to-left Urdu reads left-to-right for CTC, float32 in [0, 1]."""
    img = crop_to_ink(img)
    h, w = img.shape
    new_w = max(int(round(w * HEIGHT / max(h, 1))), 8 * text_len + 8, 32)  # CTC needs >= 2 frames per char
    img = cv2.resize(img, (min(new_w, MAX_WIDTH), HEIGHT), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img[:, ::-1]).astype(np.float32) / 255.0


class LineDataset(Dataset):
    def __init__(self, samples: list[Sample], charset: Charset, train: bool = False, seed: int = 0) -> None:
        self.samples = [s for s in samples if charset.encode(s.text)]
        self.charset = charset
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, list[int], str]:
        s = self.samples[i]
        img = load_line(s.path)
        if self.train:
            img = augment(img, random.Random(hash((self.seed, i, random.random()))))
        target = self.charset.encode(s.text)
        x = prepare(img, len(target))
        return torch.from_numpy(x)[None], target, s.text


def collate(batch: list[tuple[torch.Tensor, list[int], str]]) -> dict:
    """Pad to the widest line with paper (1.0). Returns CTC-ready targets and lengths."""
    width = max(x.shape[-1] for x, _, _ in batch)
    images = torch.ones(len(batch), 1, HEIGHT, width)
    for k, (x, _, _) in enumerate(batch):
        images[k, :, :, : x.shape[-1]] = x
    return {
        "images": images,
        "widths": torch.tensor([x.shape[-1] for x, _, _ in batch]),
        "targets": torch.tensor([t for _, tgt, _ in batch for t in tgt], dtype=torch.long),
        "target_lengths": torch.tensor([len(tgt) for _, tgt, _ in batch]),
        "texts": [txt for _, _, txt in batch],
    }
