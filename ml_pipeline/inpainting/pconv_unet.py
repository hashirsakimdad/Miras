"""Partial Convolution U-Net (Liu et al., 2018) for Nastaʿlīq stroke inpainting.

Mask conventions — read carefully, the two are opposite:

* Project-wide **damage mask** ``hole``: ``1`` = damaged, ``0`` = intact (``dataset_gen``, ``inference``).
* Inside this module, PConv works on the **valid mask** ``M = 1 - hole``: ``1`` = usable pixel.

Every layer computes::

    x' = W^T (X ⊙ M) · sum(1) / sum(M) + b    if sum(M) > 0
    x' = 0                                    otherwise
    M' = 1 if sum(M) > 0 else 0

so the output never depends on pixel values inside the hole, and the hole shrinks layer by layer.

Tensors are ``[B, C, H, W]`` ``float32`` in ``[0, 1]``. Default input is 2 channels
(Sauvola binary + CLAHE grayscale of the degraded tile); output is 1 channel (clean binary,
``0`` = ink, ``1`` = paper).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


class PartialConv2d(nn.Module):
    """Mask-aware convolution. ``mask`` may have 1 channel (shared) or ``in_channels`` channels."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, bias: bool = True
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, self.padding, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_normal_(self.conv.weight, a=0.2, nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mask.shape[1] not in (1, x.shape[1]):
            raise ValueError(f"mask has {mask.shape[1]} channels, expected 1 or {x.shape[1]}")
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            m = mask.float()
            ones = torch.ones(1, m.shape[1], self.kernel_size, self.kernel_size, device=x.device)
            # Number of valid input elements under each window, in units of full input channels.
            valid = F.conv2d(m, ones, stride=self.stride, padding=self.padding) * (x.shape[1] / m.shape[1])
            window = float(self.in_channels * self.kernel_size * self.kernel_size)
            new_mask = (valid > 0).float()
            ratio = window / valid.clamp(min=1.0) * new_mask

        out = self.conv(x * mask.to(x.dtype))
        out = out * ratio.to(out.dtype)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1).to(out.dtype)
        return out * new_mask.to(out.dtype), new_mask


class PConvBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, kernel: int, stride: int, batch_norm: bool, activation: str | None
    ) -> None:
        super().__init__()
        self.pconv = PartialConv2d(in_ch, out_ch, kernel, stride, bias=not batch_norm)
        self.bn = nn.BatchNorm2d(out_ch) if batch_norm else None
        if activation == "relu":
            self.act: nn.Module | None = nn.ReLU(inplace=True)
        elif activation == "leaky":
            self.act = nn.LeakyReLU(0.2, inplace=True)
        else:
            self.act = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.pconv(x, mask)
        if self.bn is not None:
            x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x, mask


@dataclass(frozen=True)
class PConvConfig:
    in_channels: int = 2
    out_channels: int = 1
    base_channels: int = 64
    levels: int = 6
    max_channels: int = 512


class PConvUNet(nn.Module):
    """``levels``-deep PConv U-Net. Input side must be divisible by ``2 ** levels`` (256 / 64 = 4)."""

    def __init__(self, config: PConvConfig | None = None) -> None:
        super().__init__()
        self.config = config or PConvConfig()
        cfg = self.config
        kernels = [7, 5, 5] + [3] * max(0, cfg.levels - 3)
        channels = [min(cfg.base_channels * 2**i, cfg.max_channels) for i in range(cfg.levels)]

        self.encoders = nn.ModuleList()
        prev = cfg.in_channels
        for i, ch in enumerate(channels):
            self.encoders.append(PConvBlock(prev, ch, kernels[i], 2, batch_norm=i > 0, activation="relu"))
            prev = ch

        # Decoder level i fuses upsampled features with encoder skip i-1 (or the raw input for i == 0).
        self.decoders = nn.ModuleList()
        for i in reversed(range(cfg.levels)):
            skip = channels[i - 1] if i > 0 else cfg.in_channels
            out = channels[i - 1] if i > 0 else cfg.out_channels
            last = i == 0
            self.decoders.append(
                PConvBlock(prev + skip, out, 3, 1, batch_norm=not last, activation=None if last else "leaky")
            )
            prev = out
        self._freeze_encoder_bn = False

    def freeze_encoder_bn(self, frozen: bool = True) -> None:
        """Fine-tuning stage from the paper: keep encoder BatchNorm statistics fixed."""
        self._freeze_encoder_bn = frozen
        self.train(self.training)

    def train(self, mode: bool = True) -> PConvUNet:
        super().train(mode)
        if mode and self._freeze_encoder_bn:
            for block in self.encoders:
                if block.bn is not None:
                    block.bn.eval()
        return self

    def forward(self, x: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
        """``x``: ``[B, C, H, W]``; ``hole``: ``[B, 1, H, W]`` with ``1`` = damaged. Returns ``[B, 1, H, W]``."""
        factor = 2**self.config.levels
        if x.shape[-1] % factor or x.shape[-2] % factor:
            raise ValueError(f"Input {tuple(x.shape[-2:])} must be divisible by {factor}")
        valid = 1.0 - hole.to(x.dtype)

        features, masks = [x], [valid]
        h, m = x, valid
        for block in self.encoders:
            h, m = block(h, m)
            features.append(h)
            masks.append(m)

        for depth, block in enumerate(self.decoders):
            skip_x, skip_m = features[-2 - depth], masks[-2 - depth]
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            m = F.interpolate(m, scale_factor=2, mode="nearest")
            h = torch.cat([h, skip_x], dim=1)
            m = torch.cat([m.expand(-1, h.shape[1] - skip_x.shape[1], -1, -1), skip_m.expand_as(skip_x)], dim=1)
            h, m = block(h, m)
        return torch.sigmoid(h)


def build_model(config: dict | PConvConfig | None = None) -> PConvUNet:
    if isinstance(config, dict):
        config = PConvConfig(**config)
    return PConvUNet(config)


def config_dict(model: PConvUNet) -> dict:
    return asdict(model.config)
