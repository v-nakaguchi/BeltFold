"""Conveyor blur physics: box kernels, exact spatially varying 1-D box blur, analytic inverse filters.

Conventions
-----------
* Images are float tensors [B, C, H, W] in [0, 1]; the belt moves along +x (the last axis) after
  rectification, so every kernel in this file is one-dimensional along x.
* A blur "length" is the distance the scene travels during the exposure, in pixels. It is a real
  number: kernels are area-sampled, so a length of 12.4 px is represented exactly.
* Blur is physical integration of radiance, so it is applied in linear light. `srgb_to_linear` /
  `linear_to_srgb` use a plain gamma curve, which is a good approximation of a camera response for
  this purpose and is trivially invertible.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .boxmath import box_kernel_1d, box_mtf, wiener_bank_1d

__all__ = [
    "srgb_to_linear",
    "linear_to_srgb",
    "box_kernel_1d",
    "box_blur_x",
    "wiener_bank_1d",
    "box_mtf",
]


def srgb_to_linear(x: Tensor, gamma: float = 2.2) -> Tensor:
    """Gamma-decode a display-referred image to linear light."""
    return x.clamp(min=0.0) ** gamma


def linear_to_srgb(x: Tensor, gamma: float = 2.2) -> Tensor:
    """Gamma-encode linear light. A small floor keeps the gradient finite at zero."""
    return x.clamp(min=1e-8) ** (1.0 / gamma)


def box_blur_x(img: Tensor, ell: Tensor | float, precise: bool = True) -> Tensor:
    """Spatially varying box blur along x using a summed-area table. Differentiable in `img` and `ell`.

    out(x) = (1 / ell) * integral of img over [x + 0.5 - ell/2, x + 0.5 + ell/2], img piecewise constant.

    Args:
        img: [B, C, H, W].
        ell: blur length in pixels, a float or a tensor broadcastable to [B, 1, H, W]. Pixels with
            ell < 0.01 are returned unchanged (static, sharp regions).
        precise: accumulate in float64 to avoid cancellation in long prefix sums.
    Returns:
        [B, C, H, W] blurred image. Rows are edge-replicated beyond the image border.
    """
    B, C, H, W = img.shape
    if not torch.is_tensor(ell):
        ell = torch.full((1, 1, 1, 1), float(ell), dtype=img.dtype, device=img.device)
    ell = ell.to(img.dtype).expand(B, 1, H, W)
    pad = int(math.ceil(float(ell.detach().max()) / 2.0)) + 2
    work = img.double() if precise else img
    x = F.pad(work, (pad, pad, 0, 0), mode="replicate")                  # [B, C, H, W + 2 pad]
    mean = x.mean(dim=-1, keepdim=True)                                   # keeps prefix sums small
    prefix = torch.cumsum(x - mean, dim=-1)
    prefix = F.pad(prefix, (1, 0))                                        # [B, C, H, W + 2 pad + 1], prefix[0] = 0

    centre = torch.arange(W, device=img.device, dtype=work.dtype).view(1, 1, 1, W) + pad + 0.5
    half = (ell.to(work.dtype) / 2.0).clamp(min=5e-3)
    lo = centre - half                                                    # [B, 1, H, W]
    hi = centre + half

    def sample(u: Tensor) -> Tensor:
        i0 = u.floor().clamp(0, prefix.shape[-1] - 2)
        frac = u - i0
        i0 = i0.long().expand(B, C, H, W)
        p0 = torch.gather(prefix, -1, i0)
        p1 = torch.gather(prefix, -1, i0 + 1)
        return p0 + frac * (p1 - p0)

    out = (sample(hi) - sample(lo)) / (2.0 * half) + mean
    out = out.to(img.dtype)
    return torch.where(ell < 1e-2, img, out)
