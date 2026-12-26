"""Training objectives: supervised fidelity, physics self-consistency, and task-feature matching."""
from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .physics import box_blur_x, linear_to_srgb, srgb_to_linear

__all__ = [
    "charbonnier",
    "fft_l1",
    "occupancy_loss",
    "reblur_consistency",
    "temporal_consistency",
    "TaskFeatureLoss",
    "supervised_loss",
]


def charbonnier(pred: Tensor, target: Tensor, eps: float = 1e-3, weight: Tensor | None = None) -> Tensor:
    """Smooth L1 used by LaKDNet and most restoration networks; `weight` [B, 1, H, W] (or broadcastable), if
    given, is a per-pixel weight and the result is the weighted mean."""
    d = torch.sqrt((pred - target) ** 2 + eps * eps)
    if weight is None:
        return d.mean()
    w = weight.to(d.dtype).expand_as(d)
    return (d * w).sum() / w.sum().clamp_min(1e-6)


def fft_l1(pred: Tensor, target: Tensor) -> Tensor:
    """L1 distance between 2-D spectra (the frequency reconstruction loss of MIMO-UNet).

    A box blur removes whole frequency bands along x, so penalising the spectrum directly gives the
    network an explicit gradient for exactly the components that pixel losses under-weight.
    """
    fp = torch.fft.rfft2(pred, norm="ortho")
    ft = torch.fft.rfft2(target, norm="ortho")
    return (torch.view_as_real(fp) - torch.view_as_real(ft)).abs().mean()


def supervised_loss(pred: Tensor, target: Tensor, w_fft: float = 0.1, weight: Tensor | None = None) -> Tensor:
    """Charbonnier (per-pixel weighted by `weight` if given, see `charbonnier`) plus the spectral L1."""
    return charbonnier(pred, target, weight=weight) + w_fft * fft_l1(pred, target)


def reblur_consistency(pred: Tensor, observed: Tensor, ell: Tensor | float, gamma: float = 2.2) -> Tensor:
    """Self-supervised range-space constraint: re-blurring the restored frame must reproduce the input.

    The blur is applied in linear light with the per-pixel length map `ell` ([B, 1, H, W] canonical px,
    for example the network's own `ell` output, or a constant). No sharp ground truth is needed. This
    loss says nothing about the null space of the blur (zero-mean patterns with the blur period), which
    must come from supervised pre-training or from a second exposure / belt speed.
    """
    reblurred = linear_to_srgb(box_blur_x(srgb_to_linear(pred, gamma), ell, precise=False), gamma)
    return charbonnier(reblurred, observed)


def occupancy_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Binary cross-entropy plus soft Dice between silhouette logits [B, 1, H, W] and a target map in [0, 1].

    The Dice term keeps the (small) objects from being outvoted by the background, the cross-entropy
    term keeps the probabilities calibrated near the contour, where the ramp of a blurred edge lives."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0)
    return bce + dice.mean()


def temporal_consistency(pred_t: Tensor, pred_prev_shifted: Tensor, valid: Tensor | None = None) -> Tensor:
    """Belt-frame consistency: the restored frame equals the previous restored frame carried by the belt.

    `pred_prev_shifted` is the previous output translated by the measured displacement. `valid`
    ([B, 1, H, W] in {0, 1}) masks pixels that left the frame or that sit on tall objects, whose
    parallax makes a single belt shift inexact.
    """
    diff = torch.sqrt((pred_t - pred_prev_shifted) ** 2 + 1e-6)
    if valid is None:
        return diff.mean()
    return (diff * valid).sum() / (valid.sum() * diff.shape[1]).clamp(min=1.0)


class TaskFeatureLoss(nn.Module):
    """Task-driven perceptual loss (after SR4IR): match the downstream network's own features.

    `extractor` maps an image batch [B, 3, H, W] to a sequence of feature maps, for example the
    backbone / neck outputs of the frozen instance-segmentation model that will consume the deblurred
    frames. The loss is the mean L1 distance between features of the restored and the sharp image.
    """

    def __init__(self, extractor: Callable[[Tensor], Sequence[Tensor]], weights: Sequence[float] | None = None) -> None:
        super().__init__()
        self.extractor = extractor
        self.weights = weights

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        with torch.no_grad():
            ft = self.extractor(target)
        fp = self.extractor(pred)
        w = self.weights or [1.0] * len(fp)
        return sum(wi * (a - b.detach()).abs().mean() for wi, a, b in zip(w, fp, ft)) / sum(w)
