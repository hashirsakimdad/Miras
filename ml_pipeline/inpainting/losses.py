"""Composite PConv inpainting loss (Liu et al., 2018), weights from CLAUDE.md::

    L_total = L_valid + 6 L_hole + 0.05 L_perceptual + 120 (L_style_out + L_style_comp) + 0.1 L_tv

``hole`` follows the project polarity (``1`` = damaged). ``comp`` is the training-time composite:
model output inside the hole, ground truth outside — the same thing the inference pixel lock
produces, so the loss scores what clerks will actually see.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class LossWeights:
    valid: float = 1.0
    hole: float = 6.0
    perceptual: float = 0.05
    style: float = 120.0
    tv: float = 0.1


class VGG16Features(nn.Module):
    """Frozen VGG-16 ``pool1``/``pool2``/``pool3`` activations for perceptual & style losses."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.slices = nn.ModuleList([features[:5], features[5:10], features[10:17]])
        for param in self.parameters():
            param.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode: bool = True) -> VGG16Features:
        return super().train(False)  # always frozen

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        x = image.expand(-1, 3, -1, -1) if image.shape[1] == 1 else image
        x = (x - self.mean) / self.std
        outputs = []
        for layer in self.slices:
            x = layer(x)
            outputs.append(x)
        return outputs


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    """Feature correlations, always in float32. Under mixed precision autocast would run the ``bmm`` in fp16, whose
    sum over ``h*w`` (16k terms at 128x128) overflows fp16's 65504 to inf, the style loss to nan, and the grad scaler
    then skips every step, so the model never trains. Autocast is switched off here for that reason."""
    b, c, h, w = features.shape
    with torch.autocast(device_type=features.device.type, enabled=False):
        flat = features.reshape(b, c, h * w).float()
        return torch.bmm(flat, flat.transpose(1, 2)) / (c * h * w)


def total_variation(image: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """TV of ``image`` restricted to ``region`` (1-pixel dilated hole), mean over that region."""
    dx = (image[..., :, 1:] - image[..., :, :-1]).abs() * region[..., :, 1:] * region[..., :, :-1]
    dy = (image[..., 1:, :] - image[..., :-1, :]).abs() * region[..., 1:, :] * region[..., :-1, :]
    return (dx.sum() + dy.sum()) / region.sum().clamp(min=1.0)


class InpaintingLoss(nn.Module):
    def __init__(self, weights: LossWeights | None = None, use_vgg: bool = True, pretrained_vgg: bool = True) -> None:
        super().__init__()
        self.weights = weights or LossWeights()
        self.vgg = VGG16Features(pretrained_vgg) if use_vgg else None

    def forward(self, output: torch.Tensor, target: torch.Tensor, hole: torch.Tensor) -> dict[str, torch.Tensor]:
        output, target, hole = output.float(), target.float(), hole.float()
        valid = 1.0 - hole
        comp = hole * output + valid * target

        terms = {
            "valid": F.l1_loss(valid * output, valid * target),
            "hole": F.l1_loss(hole * output, hole * target),
            "tv": total_variation(comp, F.max_pool2d(hole, 3, stride=1, padding=1)),
        }
        if self.vgg is not None:
            feat_out, feat_comp, feat_gt = self.vgg(output), self.vgg(comp), self.vgg(target.detach())
            terms["perceptual"] = sum(
                F.l1_loss(o, g) + F.l1_loss(c, g) for o, c, g in zip(feat_out, feat_comp, feat_gt, strict=False)
            )
            terms["style"] = sum(
                F.l1_loss(gram_matrix(o), gram_matrix(g)) + F.l1_loss(gram_matrix(c), gram_matrix(g))
                for o, c, g in zip(feat_out, feat_comp, feat_gt, strict=False)
            )
        w = self.weights
        terms["total"] = (
            w.valid * terms["valid"]
            + w.hole * terms["hole"]
            + w.tv * terms["tv"]
            + w.perceptual * terms.get("perceptual", torch.zeros((), device=output.device))
            + w.style * terms.get("style", torch.zeros((), device=output.device))
        )
        return terms
