"""Find labelled handwritten Urdu line images and turn them into CRNN batches.

Supported layouts (as published on Kaggle; found anywhere under the given roots):

* **UNHD** - ``<name>.png`` next to ``<name>.gt.txt``. Names are ``<writer>_<page>_<line>``.
* **PUCIT-OHUL** - ``train_labels*.xlsx`` / ``test_labels*.xlsx`` (``Num``, ``Caption``, ``Revised``) beside
  ``train_lines/`` / ``test_lines/`` holding ``<Num>.<ext>``.
* **NUST-UHWR** - ``train.txt`` / ``val.txt`` / ``test.txt`` (``<image path>\t<text>``, paths relative to the
  file); its official split is kept.
* **Form lines** (Kaggle ``80cleanocrlines``) - a CSV with ``Labels`` and ``path`` columns beside ``Images/``.
* **Manifest** - any ``*.ocr.csv`` with ``image,text`` columns (paths relative to the CSV). Use this for real
  register cells once clerks have typed them. Optional ``source`` and ``group`` (rows sharing a group stay in one
  split, e.g. a register page) columns, and ``split`` (train/val/test) to keep a dataset's published split.
  ``prepare_numbers.py`` writes one for real handwritten numbers (CVL digit strings, MathWriting).

Only real handwriting is trained on: the owner ruled out synthetic data (2026-12-16). "Urdu OCR data" (``main.csv``)
is computer-rendered font text and manifests whose source names synthetic data (``synth...``) are skipped;
``find_urdoocr`` is kept only to read that set on purpose.

Splits keep writers apart: a UNHD writer or a PUCIT test line never appears in training, so the
validation CER measures reading *new* handwriting, not memorised lines.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
import zlib
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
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


class FileIndex:
    """One ``os.walk`` over a root, so each dataset reader looks files up instead of walking the tree again
    (Kaggle's ``/kaggle/input`` is a slow network mount with tens of thousands of line images)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.dirs: dict[Path, list[str]] = {}
        self._name_sets: dict[Path, set[str]] = {}
        for dirpath, _, files in os.walk(self.root):
            self.dirs[Path(dirpath)] = files

    def names(self, folder: Path) -> set[str]:
        if folder not in self._name_sets:
            self._name_sets[folder] = set(self.dirs.get(folder, ()))
        return self._name_sets[folder]

    def files(self, predicate: Callable[[str], bool]) -> Iterator[Path]:
        for folder, names in self.dirs.items():
            for name in names:
                if predicate(name):
                    yield folder / name

    def images_under(self, folder: Path) -> Iterator[Path]:
        for d, names in self.dirs.items():
            if d == folder or folder in d.parents:
                yield from (d / n for n in names if n.lower().endswith(IMAGE_EXTS))


def _index(root: Path | FileIndex) -> FileIndex:
    return root if isinstance(root, FileIndex) else FileIndex(root)


def _read_texts(paths: list[Path], workers: int = 32) -> list[str]:
    """Read many small label files in parallel: each first read on a network mount costs a round trip."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda q: q.read_text(encoding="utf-8-sig", errors="ignore"), paths))


def find_unhd(root: Path | FileIndex) -> list[Sample]:
    idx, out = _index(root), []
    pairs = []
    for gt in idx.files(lambda n: n.endswith(".gt.txt")):
        stem = gt.name[: -len(".gt.txt")]
        img = next((gt.with_name(stem + e) for e in IMAGE_EXTS if stem + e in idx.names(gt.parent)), None)
        if img:
            pairs.append((gt, img, stem))
    for (_, img, stem), raw in zip(pairs, _read_texts([g for g, _, _ in pairs]), strict=True):
        text = normalize_label(raw)
        if text:
            out.append(Sample(img, text, "unhd", "unhd:" + stem.split("_")[0]))
    return out


def find_pucit(root: Path | FileIndex) -> list[Sample]:
    idx, out = _index(root), []
    for xlsx in idx.files(lambda n: "labels" in n.lower() and n.lower().endswith(".xlsx")):
        split = "test" if "test" in xlsx.name.lower() else "train"
        folder = xlsx.parent / f"{split}_lines"
        if folder not in idx.dirs:
            continue
        images = {p.stem: p for p in idx.images_under(folder)}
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


def find_urdoocr(root: Path | FileIndex) -> list[Sample]:
    idx, out = _index(root), []
    for csv_path in idx.files(lambda n: n == "main.csv"):
        images: dict[str, Path] = {}
        for p in idx.images_under(csv_path.parent):
            if "degraded" not in p.parent.name.replace("undegraded", ""):  # clean lines only
                images.setdefault(p.name, p)
        with open(csv_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = Path(str(row.get("file_name", "")).lstrip("/")).name
                text = normalize_label(row.get("text", ""))
                if name in images and text:
                    out.append(Sample(images[name], text, "urdoocr", "urdoocr:" + name))
    return out


def find_nust_uhwr(root: Path | FileIndex) -> list[Sample]:
    idx, out = _index(root), []
    for split_file in idx.files(lambda n: n in ("train.txt", "val.txt", "test.txt")):
        split = split_file.stem
        for line in split_file.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            if "\t" not in line:
                continue
            rel, raw = line.split("\t", 1)
            img = split_file.parent / rel.strip()
            text = normalize_label(raw)
            if text and img.name in idx.names(img.parent):
                out.append(Sample(img, text, "nust_uhwr", split))  # the official split, kept as published
    return out


def find_ouhdl(root: Path | FileIndex) -> list[Sample]:
    """OUHD-L (CC BY 4.0): real pen-written lines, 311 writers; the line image the pen trace was drawn into."""
    idx, out = _index(root), []
    for split_file in idx.files(lambda n: n in ("train.csv", "val.csv", "test.csv")):
        with open(split_file, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if not {"img", "line"} <= set(reader.fieldnames or []):
                continue
            for row in reader:
                img = split_file.parent / row["img"].strip()
                text = normalize_label(row.get("line", ""))
                if text and img.name in idx.names(img.parent):
                    out.append(Sample(img, text, "ouhdl", split_file.stem))  # published writer-separated split
    return out


def find_form_lines(root: Path | FileIndex) -> list[Sample]:
    idx, out = _index(root), []
    for csv_path in idx.files(lambda n: n.lower().endswith("labels.csv")):
        folder = csv_path.parent / "Images"
        if folder not in idx.dirs:
            continue
        names = idx.names(folder)
        with open(csv_path, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                name, text = str(row.get("path", "")).strip(), normalize_label(row.get("Labels", ""))
                if name in names and text:
                    form = "_".join(name.split("_")[:2])  # textbox_<n>: one form, one writer
                    out.append(Sample(folder / name, text, "form_lines", "forms:" + form))
    return out


def find_manifests(root: Path | FileIndex) -> list[Sample]:
    idx, out = _index(root), []
    for csv_path in idx.files(lambda n: n.endswith(".ocr.csv")):
        with open(csv_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                img = (csv_path.parent / row["image"].replace("\\", "/")).resolve()  # manifests made on Windows
                text = normalize_label(row.get("text", ""))
                source = (row.get("source") or "manifest").strip()
                if source.lower().startswith("synth"):
                    continue  # synthetic cells are not trained on
                if img.exists() and text:
                    split = (row.get("split") or "").strip().lower()
                    group = (
                        split if split in ("train", "val", "test") else f"{source}:" + (row.get("group") or img.stem)
                    )
                    out.append(Sample(img, text, source, group))  # a published split column is kept as it is
    return out


def collect_samples(roots: Iterable[Path], cache: Path | None = None) -> list[Sample]:
    """Every labelled line under ``roots``. With ``cache``, reuse a previous scan saved there (or save this one)."""
    if cache is not None and Path(cache).exists():
        rows = json.loads(Path(cache).read_text(encoding="utf-8"))
        return [Sample(Path(r["path"]), r["text"], r["source"], r["group"]) for r in rows]
    samples: list[Sample] = []
    seen: set[Path] = set()
    for root in roots:
        t0 = time.time()
        idx = FileIndex(Path(root))
        print(f"indexed {sum(map(len, idx.dirs.values()))} files under {root} in {time.time() - t0:.0f}s", flush=True)
        for finder in (find_unhd, find_pucit, find_nust_uhwr, find_ouhdl, find_form_lines, find_manifests):
            t0 = time.time()
            found = finder(idx)
            print(f"  {finder.__name__}: {len(found)} lines in {time.time() - t0:.0f}s", flush=True)
            for s in found:
                if s.path not in seen:
                    seen.add(s.path)
                    samples.append(s)
    if cache is not None:
        rows = [{"path": str(x.path), "text": x.text, "source": x.source, "group": x.group} for x in samples]
        Path(cache).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return samples


def _bucket(group: str) -> float:
    return zlib.crc32(group.encode("utf-8")) / 2**32


def split_samples(
    samples: list[Sample], val_fraction: float = 0.05, test_fraction: float = 0.05
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Deterministic split by group (writer/page), so the same split comes out on every machine."""
    train, val, test = [], [], []
    for s in samples:
        if s.group in ("train", "val", "test"):  # a published split, kept as it is
            {"train": train, "val": val, "test": test}[s.group].append(s)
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
    if rng.random() < 0.4:  # wider or narrower handwriting
        img = cv2.resize(img, (max(8, int(w * rng.uniform(0.75, 1.25))), h), interpolation=cv2.INTER_AREA)
        h, w = img.shape
    if rng.random() < 0.3:  # the line not quite level
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2.0, 2.0), 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)
    if rng.random() < 0.3:  # a few narrow strips lost (cut-out): the model must read from context too
        for _ in range(rng.randint(1, 3)):
            sw = max(2, int(w * rng.uniform(0.02, 0.06)))
            x = rng.randrange(max(1, w - sw))
            img[:, x : x + sw] = 255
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
