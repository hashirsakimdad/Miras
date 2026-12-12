"""CRNN line recogniser: a VGG-style CNN squeezes the 64-px line height to 1, a BiLSTM reads the columns,
and a linear layer scores every character class (plus the CTC blank) for each column.

Input ``[B, 1, 64, W]`` (paper = 1.0, already flipped so the line reads left-to-right).
Output ``[B, T, C]`` log-probabilities with ``T = W // 4`` (batch-first so ``DataParallel`` gathers on the
batch axis; transpose to ``[T, B, C]`` for ``nn.CTCLoss``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class CRNNConfig:
    num_classes: int
    hidden: int = 256
    lstm_layers: int = 2
    dropout: float = 0.2


def _block(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    def __init__(self, cfg: CRNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.cnn = nn.Sequential(
            *_block(1, 64),
            nn.MaxPool2d(2, 2),  # 32 x W/2
            *_block(64, 128),
            nn.MaxPool2d(2, 2),  # 16 x W/4
            *_block(128, 256),
            *_block(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # 8 x W/4
            *_block(256, 384),
            *_block(384, 384),
            nn.MaxPool2d((2, 1), (2, 1)),  # 4 x W/4
            *_block(384, 384),
            nn.MaxPool2d((4, 1), (4, 1)),  # 1 x W/4
            nn.Dropout2d(cfg.dropout),
        )
        self.rnn = nn.LSTM(
            384, cfg.hidden, num_layers=cfg.lstm_layers, bidirectional=True, dropout=cfg.dropout, batch_first=False
        )
        self.head = nn.Linear(2 * cfg.hidden, cfg.num_classes)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths, 4, rounding_mode="floor").clamp(min=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(1.0 - x)  # ink = 1 so padding (paper) is zero
        f = f.squeeze(2).permute(2, 0, 1)  # [T, B, C]
        f, _ = self.rnn(f)
        return self.head(f).log_softmax(-1).transpose(0, 1)


def config_dict(cfg: CRNNConfig) -> dict:
    return asdict(cfg)
