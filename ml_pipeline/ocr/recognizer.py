"""Load a trained CRNN checkpoint and read one Urdu line or table cell."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ml_pipeline.ocr.charset import Charset
from ml_pipeline.ocr.dataset import prepare
from ml_pipeline.ocr.model import CRNN, CRNNConfig


class CRNNRecognizer:
    def __init__(self, weights: Path, device: str = "cpu") -> None:
        ckpt = torch.load(weights, map_location=device, weights_only=False)
        self.charset = Charset(ckpt["charset"])
        self.model = CRNN(CRNNConfig(**ckpt["config"])).to(device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.device = device

    @torch.no_grad()
    def read(self, gray: np.ndarray) -> tuple[str, float]:
        """``gray``: uint8 line or cell image, dark ink on light paper. Returns ``(text, confidence)``.

        Confidence is the lowest per-character probability on the best path, so one doubtful letter is
        enough to send the cell to the clerk.
        """
        if gray.ndim == 3:
            gray = gray.mean(axis=2).astype(np.uint8)
        x = torch.from_numpy(prepare(gray, 0))[None, None].to(self.device)
        probs = self.model(x)[0].exp()  # [T, C]
        best, idx = probs.max(-1)
        text = self.charset.decode_greedy(idx.tolist())
        if not text:
            return "", 0.0
        chars = best[idx != 0]
        return text, float(chars.min()) if chars.numel() else 0.0
