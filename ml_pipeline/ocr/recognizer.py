"""Load a trained CRNN checkpoint and read one Urdu line or table cell."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ml_pipeline.ocr.charset import Charset
from ml_pipeline.ocr.constrained import AREA_PART, DIGITS, NUMBER, Pattern, constrained_decode, share_pattern
from ml_pipeline.ocr.dataset import prepare
from ml_pipeline.ocr.model import CRNN, CRNNConfig


class CRNNRecognizer:
    def __init__(self, weights: Path, device: str = "cpu") -> None:
        ckpt = torch.load(weights, map_location=device, weights_only=False)
        self.charset = Charset(ckpt["charset"], ckpt.get("number_order", "logical"))
        self.model = CRNN(CRNNConfig(**ckpt["config"])).to(device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.device = device
        other = frozenset(self.charset.chars[1:]) - DIGITS - {"/"}
        self.patterns: dict[str, Pattern] = {"number": NUMBER, "area_part": AREA_PART, "share": share_pattern(other)}

    @torch.no_grad()
    def read(self, gray: np.ndarray, kind: str = "text") -> tuple[str, float]:
        """``gray``: uint8 line or cell image, dark ink on light paper. Returns ``(text, confidence)``.

        ``kind`` is the field's shape: ``"text"`` (anything), ``"number"`` (khewat, khatooni, khasra: ``245/1``),
        ``"area_part"`` (one part of an area: ``12``) or ``"share"`` (``1/32``, words around it allowed). A shaped
        field is decoded to the most likely text of that shape (``ml_pipeline.ocr.constrained``), but only when
        the plain reading has a digit in it: a cell with no number (a ditto mark, a word share such as ``ثلث``)
        keeps its plain reading, so a number is never made up for it.

        Confidence is the weakest decoded letter's probability, so one doubtful letter is enough to send the
        cell to the clerk. A letter spans a run of frames; it scores its most certain frame, because the frames
        at its edges blur into the neighbouring blank and say nothing about which letter it is.
        """
        if gray.ndim == 3:
            gray = gray.mean(axis=2).astype(np.uint8)
        x = torch.from_numpy(prepare(gray, 0))[None, None].to(self.device)
        probs = self.model(x)[0].exp()  # [T, C]
        best, idx = probs.max(-1)
        text = self.charset.decode_greedy(idx.tolist())
        if not text:
            return "", 0.0
        labels = idx.tolist()
        pattern = self.patterns.get(kind)
        if pattern is not None and any(c in DIGITS for c in text):
            fit = constrained_decode(probs.log().cpu().numpy(), self.charset.chars, pattern)
            if fit is not None:
                labels = fit
                text = self.charset.decode_greedy(labels)
                best = probs[torch.arange(len(labels)), torch.tensor(labels)]
        if not text:
            return "", 0.0
        return text, letter_confidence(best.tolist(), labels)


def letter_confidence(best: list[float], idx: list[int]) -> float:
    """Min over decoded letters of each letter's peak frame probability (CTC runs of one non-blank class)."""
    peaks: list[float] = []
    prev = 0
    for p, i in zip(best, idx, strict=True):
        if i == 0:
            prev = 0
            continue
        if i != prev:
            peaks.append(p)
        else:
            peaks[-1] = max(peaks[-1], p)
        prev = i
    return min(peaks) if peaks else 0.0
