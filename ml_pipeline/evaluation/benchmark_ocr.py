"""Raw vs. Cleaned vs. Restored OCR benchmark (character / word error rate).

Input is either a JSONL manifest (one ``{"image": ..., "text": ..., "mask": optional}`` per line, paths relative to
the manifest) or a directory of ``<name>.png|jpg`` images with ``<name>.gt.txt`` / ``<name>.txt`` ground truth
(the CLE / NUST-UHWR line layout). For every image the same OCR engine reads three variants:

* ``raw``      the photo as given
* ``cleaned``  Stage 1: LAB-CLAHE + Sauvola binary
* ``restored`` Stage 2: PConv U-Net inpainting with the pixel lock (only with ``--weights``)

Usage::

    python -m ml_pipeline.evaluation.benchmark_ocr --data-dir data/eval --engine tesseract \
        --weights checkpoints/pconv_unet_best.pth --out data/eval/cer_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.vision_cleanup.damage_mask import extract_damage_mask  # noqa: E402
from ml_pipeline.vision_cleanup.preprocess import normalize_illumination, sauvola_binarize  # noqa: E402

OCRFn = Callable[[np.ndarray], str]
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
# Arabic Yeh/Kaf/Heh variants that OCR engines mix up with the Urdu code points.
_URDU_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ۃ"})
_DIACRITICS = re.compile("[ً-ٰٟ]")


def normalize_text(text: str, strip_diacritics: bool = False) -> str:
    text = unicodedata.normalize("NFC", text).translate(_DIGITS).translate(_URDU_FOLD)
    text = text.replace("‌", "").replace("‍", "").replace("ـ", "")  # ZWNJ, ZWJ, tatweel
    if strip_diacritics:
        text = _DIACRITICS.sub("", text)
    return " ".join(text.split())


def levenshtein(a: Iterable, b: Iterable) -> int:
    a, b = list(a), list(b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(prediction: str, truth: str) -> float:
    if not truth:
        return 0.0 if not prediction else 1.0
    return levenshtein(prediction, truth) / len(truth)


def wer(prediction: str, truth: str) -> float:
    t = truth.split()
    if not t:
        return 0.0 if not prediction.split() else 1.0
    return levenshtein(prediction.split(), t) / len(t)


@dataclass
class Sample:
    name: str
    image: Path
    text: str
    mask: Path | None = None


@dataclass
class VariantScores:
    cer: list[float] = field(default_factory=list)
    wer: list[float] = field(default_factory=list)
    cer_damaged: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, float | int | None]:
        def mean(xs: list[float]) -> float | None:
            return round(statistics.fmean(xs), 4) if xs else None

        return {
            "n": len(self.cer),
            "cer_mean": mean(self.cer),
            "cer_median": round(statistics.median(self.cer), 4) if self.cer else None,
            "wer_mean": mean(self.wer),
            "n_damaged": len(self.cer_damaged),
            "cer_damaged_mean": mean(self.cer_damaged),
        }


def load_manifest(path: Path) -> list[Sample]:
    samples = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        image = path.parent / item["image"]
        mask = path.parent / item["mask"] if item.get("mask") else None
        samples.append(Sample(item.get("name", f"{i:06d}"), image, item["text"], mask))
    return samples


def load_directory(directory: Path) -> list[Sample]:
    samples = []
    for image in sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        for gt in (image.with_suffix(".gt.txt"), image.with_suffix(".txt")):
            if gt.exists():
                mask = image.with_name(f"{image.stem}.mask.png")
                samples.append(
                    Sample(image.stem, image, gt.read_text(encoding="utf-8").strip(), mask if mask.exists() else None)
                )
                break
    return samples


def make_variants(bgr: np.ndarray, mask: np.ndarray, model=None) -> dict[str, np.ndarray]:
    normalized = normalize_illumination(bgr)
    binary = sauvola_binarize(normalized)
    variants = {"raw": bgr, "cleaned": binary}
    if model is not None:
        from ml_pipeline.inpainting.inference import restore_page

        variants["restored"] = restore_page(model, bgr, mask, binary=binary).restored
    return variants


def tesseract_engine(lang: str = "urd") -> OCRFn:
    import pytesseract

    if lang not in pytesseract.get_languages():
        raise SystemExit(f"Tesseract language '{lang}' not installed (install urd.traineddata into tessdata)")
    return lambda img: pytesseract.image_to_string(img, lang=lang, config="--psm 7")


def paddle_engine(lang: str = "ur") -> OCRFn:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(lang=lang, use_angle_cls=False, show_log=False)

    def run(img: np.ndarray) -> str:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        lines = [ln for page in (ocr.ocr(img, cls=False) or []) for ln in (page or [])]
        lines.sort(key=lambda ln: -max(p[0] for p in ln[0]))  # right-to-left
        return " ".join(str(ln[1][0]) for ln in lines)

    return run


def crnn_engine(weights: Path | None = None, device: str = "cpu") -> OCRFn:
    """Our handwritten-Urdu CRNN (the backend's default OCR). Weights from ``--ocr-weights``."""
    from ml_pipeline.ocr.recognizer import CRNNRecognizer

    if weights is None:
        raise SystemExit("--engine crnn needs --ocr-weights checkpoints/ocr_crnn_best.pth")
    rec = CRNNRecognizer(weights, device=device)

    def run(img: np.ndarray) -> str:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return rec.read(gray)[0]

    return run


ENGINES: dict[str, Callable[..., OCRFn]] = {
    "tesseract": tesseract_engine,
    "paddleocr": paddle_engine,
    "crnn": crnn_engine,
}


def run_benchmark(
    samples: list[Sample], ocr: OCRFn, model=None, strip_diacritics: bool = False, per_sample: list[dict] | None = None
) -> dict[str, dict]:
    scores: dict[str, VariantScores] = {}
    for s in samples:
        bgr = cv2.imread(str(s.image), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"skip unreadable {s.image}", file=sys.stderr)
            continue
        if s.mask is not None:
            m = cv2.imread(str(s.mask), cv2.IMREAD_GRAYSCALE)
            mask = (m > 127).astype(np.uint8) if m is not None else extract_damage_mask(normalize_illumination(bgr))
        else:
            mask = extract_damage_mask(normalize_illumination(bgr))
        truth = normalize_text(s.text, strip_diacritics)
        row = {"name": s.name, "damaged": bool(mask.any())}
        for variant, image in make_variants(bgr, mask, model).items():
            pred = normalize_text(ocr(image), strip_diacritics)
            c, w = cer(pred, truth), wer(pred, truth)
            sc = scores.setdefault(variant, VariantScores())
            sc.cer.append(c)
            sc.wer.append(w)
            if mask.any():
                sc.cer_damaged.append(c)
            row[variant] = {"cer": round(c, 4), "prediction": pred}
        if per_sample is not None:
            per_sample.append(row)
    return {variant: sc.summary() for variant, sc in scores.items()}


def format_table(summary: dict[str, dict]) -> str:
    lines = [f"{'variant':<10} {'n':>5} {'CER':>8} {'median':>8} {'WER':>8} {'CER(damaged)':>13}"]
    for variant, s in summary.items():

        def f(v: float | None) -> str:
            return "-" if v is None else f"{v:.4f}"

        lines.append(
            f"{variant:<10} {s['n']:>5} {f(s['cer_mean']):>8} {f(s['cer_median']):>8} {f(s['wer_mean']):>8} "
            f"{f(s['cer_damaged_mean']):>13}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path)
    src.add_argument("--data-dir", type=Path)
    parser.add_argument("--engine", choices=sorted(ENGINES), default="paddleocr")
    parser.add_argument("--weights", type=Path, default=None, help="pconv_unet_best.pth; enables the restored variant")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ocr-weights", type=Path, default=None, help="ocr_crnn_best.pth for --engine crnn")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strip-diacritics", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Write a JSON report here")
    args = parser.parse_args()

    samples = load_manifest(args.manifest) if args.manifest else load_directory(args.data_dir)
    samples = samples[: args.limit] if args.limit else samples
    if not samples:
        raise SystemExit("No samples found")
    model = None
    if args.weights:
        from ml_pipeline.inpainting.inference import load_model

        model = load_model(args.weights, args.device)
    rows: list[dict] = []
    ocr = crnn_engine(args.ocr_weights, args.device) if args.engine == "crnn" else ENGINES[args.engine]()
    summary = run_benchmark(samples, ocr, model, args.strip_diacritics, rows)
    print(format_table(summary))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "engine": args.engine,
            "weights": str(args.weights) if args.weights else None,
            "summary": summary,
            "samples": rows,
        }
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
