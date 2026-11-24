"""Restoration metrics on ``[B, 1, H, W]`` tensors in ``[0, 1]``.

PSNR / SSIM are computed on the *composite* (prediction inside the hole, original outside),
which is what the pixel lock ships. ``hole_ink_f1`` scores stroke recovery inside the hole only,
the number that matters for nuqtas and ligatures (ink = pixel < 0.5).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    mse = F.mse_loss(pred.float(), target.float(), reduction="none").flatten(1).mean(1)
    return (10 * torch.log10(1.0 / (mse + eps))).mean()


def _gaussian_window(size: int = 11, sigma: float = 1.5, device: torch.device | None = None) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred, target = pred.float(), target.float()
    window = _gaussian_window(device=pred.device)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(pred, window, padding=pad)
    mu_y = F.conv2d(target, window, padding=pad)
    sigma_x = F.conv2d(pred * pred, window, padding=pad) - mu_x**2
    sigma_y = F.conv2d(target * target, window, padding=pad) - mu_y**2
    sigma_xy = F.conv2d(pred * target, window, padding=pad) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
    return value.mean()


def hole_ink_f1(pred: torch.Tensor, target: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """F1 of ink pixels inside the damaged region (1.0 when the hole has no ink and none is predicted)."""
    region = hole > 0.5
    pred_ink = (pred < 0.5) & region
    true_ink = (target < 0.5) & region
    tp = (pred_ink & true_ink).sum().float()
    denom = pred_ink.sum().float() + true_ink.sum().float()
    return torch.where(denom > 0, 2 * tp / denom.clamp(min=1.0), torch.ones((), device=pred.device))


def composite(output: torch.Tensor, original: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    return hole * output + (1.0 - hole) * original
