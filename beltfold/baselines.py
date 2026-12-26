"""Reference models for fair comparison: a compact NAFNet and a classical Wiener deconvolution."""
from __future__ import annotations

from typing import Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .boxmath import box_mtf
from .physics import wiener_bank_1d

__all__ = ["NAFNetTiny", "wiener_deblur", "wiener_fft", "wiener_candidates", "WIENER_EPS", "WIENER_DOMAINS", "WIENER_PRIORS"]

# regularisation strengths worth trying: from near-exact inversion (a clean blur at 8 bits) to heavy smoothing
WIENER_EPS = (1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.3, 1.0)
WIENER_DOMAINS = ("gamma", "linear")                                              # filter the encoded values, or linear light
WIENER_PRIORS = (0.0, 1.0, 2.0, 3.0)                                              # exponent p of the regulariser eps * (|f| / F0) ** p
WIENER_F0 = 0.1                                                                   # cycles / px at which every prior has strength eps


class LayerNorm2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, c, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class NAFBlock(nn.Module):
    """NAFNet block (Chen et al., ECCV 2022): LayerNorm, depth-wise 3x3, SimpleGate, simplified channel attention."""

    def __init__(self, c: int) -> None:
        super().__init__()
        dw = 2 * c
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(self.conv1(self.norm1(x)))
        a, b = h.chunk(2, dim=1)
        h = a * b
        h = self.conv3(h * self.sca(h))
        y = x + h * self.beta
        h = self.conv4(self.norm2(y))
        a, b = h.chunk(2, dim=1)
        return y + self.conv5(a * b) * self.gamma


class NAFNetTiny(nn.Module):
    """A small NAFNet U-Net. Blind and isotropic: the generic strong baseline for this compute class.

    `in_ch` > 3 adds input planes beside the RGB frame (tools/train_blind.py feeds the told blur length as a
    constant fourth plane: the measured-motion idea of GyroDeblurNet without the canonicalisation); the
    global residual always adds the RGB frame."""

    def __init__(self, width: int = 16, enc: Sequence[int] = (1, 1, 2), middle: int = 4, dec: Sequence[int] = (1, 1, 1), in_ch: int = 3) -> None:
        super().__init__()
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.encoders, self.downs, self.decoders, self.ups = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, stride=2))
            c *= 2
        self.middle = nn.Sequential(*[NAFBlock(c) for _ in range(middle)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        self.pad = 2 ** len(enc)

    def forward(self, b: Tensor, state: Tensor | None = None) -> dict[str, Tensor]:
        H, W = b.shape[-2:]
        ph, pw = (-H) % self.pad, (-W) % self.pad
        x = F.pad(b, (0, pw, 0, ph), mode="replicate") if (ph or pw) else b
        h = self.intro(x)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            h = enc(h)
            skips.append(h)
            h = down(h)
        h = self.middle(h)
        for dec, up, s in zip(self.decoders, self.ups, reversed(skips)):
            h = dec(up(h) + s)
        out = self.ending(h) + x[:, :3]
        return {"out": out[..., :H, :W]}


def wiener_deblur(b: Tensor, length: float, eps: float = 2e-2, taps: int | None = None) -> Tensor:
    """Classical non-blind baseline: one truncated 1-D Wiener inverse for a known blur length. b [B, C, H, W].

    A cheap filter with a flat regulariser, as a streaming pipeline would run it. As a reference for a
    comparison it is not the strongest classical filter: use `wiener_candidates` for that.
    """
    taps = taps or (int(8 * length) | 1)
    w = torch.from_numpy(wiener_bank_1d([length], [eps], taps)).to(b)            # [1, T]
    B, C, H, W = b.shape
    x = F.pad(b, (taps // 2, taps // 2, 0, 0), mode="replicate").reshape(B * C, 1, H, W + taps - 1)
    return F.conv2d(x, w.view(1, 1, 1, -1)).reshape(B, C, H, W)


def _mirrored_spectrum(b: Tensor, pad_y: int = 32) -> tuple[Tensor, int]:
    """rfft2 of `b` [B, C, H, W] extended evenly along x and mirror-padded along y; returns (spectrum, pad_y used).

    The even extension makes the frame periodic along x without a jump at the ends, so that a long
    inverse filter does not ring from the frame border.
    """
    py = int(min(pad_y, b.shape[-2] - 1))
    x = F.pad(b, (0, 0, py, py), mode="reflect") if py > 0 else b
    return torch.fft.rfft2(torch.cat([x, x.flip(-1)], dim=-1)), py


def _wiener_gain(length: float, eps: float, power: float, hp: int, wp: int, like: Tensor) -> Tensor:
    """[hp, wp // 2 + 1] real gain K / (K^2 + eps * (|f| / F0)^power) for a box of `length` px along x."""
    fx = torch.fft.rfftfreq(wp, dtype=torch.float64)                             # [wp // 2 + 1] cycles / px along the belt
    fy = torch.fft.fftfreq(hp, dtype=torch.float64)                              # [hp]
    K = torch.from_numpy(box_mtf(float(length), fx.numpy()))[None, :]            # [1, F] real and signed
    if power == 0:
        reg = torch.full((hp, fx.numel()), float(eps), dtype=torch.float64)
    else:
        reg = float(eps) * (torch.hypot(fx[None, :], fy[:, None]) / WIENER_F0) ** float(power)
    g = K / (K * K + reg).clamp(min=1e-12)
    g[0, 0] = 1.0                                                                # mean brightness is passed unchanged
    return g.to(device=like.device, dtype=like.real.dtype)


def wiener_fft(b: Tensor, length: float, eps: float, power: float = 0.0) -> Tensor:
    """Wiener deconvolution of a box blur of `length` px along x, in the Fourier domain. [B, C, H, W] -> same.

        W(fx, fy) = K(fx) / (K(fx)^2 + eps * (|f| / F0)^power),   |f| = hypot(fx, fy),   F0 = 0.1 cycles / px

    K is the response of the area-sampled box. power = 0 is the flat regulariser of the textbook filter
    (noise against a scene with a flat spectrum). power = 2 is the Wiener filter for white noise against
    a scene whose power falls as 1 / |f|^2, as that of natural images does: it trusts coarse detail
    more and fine detail less, and that makes it a two-dimensional filter although the blur is not.
    """
    spec, py = _mirrored_spectrum(b)
    hp, wp = spec.shape[-2], 2 * b.shape[-1]
    out = torch.fft.irfft2(spec * _wiener_gain(length, eps, power, hp, wp, spec), s=(hp, wp))
    return out[..., py : py + b.shape[-2], : b.shape[-1]]


def wiener_candidates(
    b: Tensor, length: float, eps_list: Sequence[float] = WIENER_EPS, domains: Sequence[str] = WIENER_DOMAINS,
    priors: Sequence[float] = WIENER_PRIORS, gamma: float = 2.2,
) -> Iterator[tuple[tuple[str, float, float], Tensor]]:
    """Every Wiener restoration worth trying for a box blur of known length; yields ((domain, eps, prior), image).

    A reference is only fair if it is the best the classical filter can do, and that depends on the
    camera and on the scene. Three choices are swept:

    * domain: the exposure adds up light, so the box acts on linear values ("linear"); noise, sharpening
      and compression act on the encoded values ("gamma").
    * eps: weak regularisation comes close to exact inversion and suits a clean blur whose length is
      known exactly; noise, compression and an error in the length call for strong regularisation.
    * prior: the exponent of the regulariser, see `wiener_fft`. 0 is flat; 2 matches the spectrum of
      natural images. On real frames with a camera model the exponents 2 to 3 were 0.2 to 0.8 dB better
      than flat, and within 0.05 dB of each other.

    The caller scores all candidates against the truth and keeps the best. That choice is made with the
    truth in hand, so it flatters the filter slightly: the reference is, if anything, too strong.

    b: [B, C, H, W] gamma-encoded values in [0, 1], belt along x.
    """
    b = b.clamp(0.0, 1.0)
    hp_wp = None
    for dom in domains:
        if dom not in ("linear", "gamma"):
            raise ValueError(f"unknown domain {dom!r}")
        spec, py = _mirrored_spectrum(b ** gamma if dom == "linear" else b)
        hp_wp = (spec.shape[-2], 2 * b.shape[-1])
        for eps in eps_list:
            for p in priors:
                y = torch.fft.irfft2(spec * _wiener_gain(length, eps, p, hp_wp[0], hp_wp[1], spec), s=hp_wp)
                y = y[..., py : py + b.shape[-2], : b.shape[-1]].clamp(0.0, 1.0)
                yield (dom, float(eps), float(p)), (y ** (1.0 / gamma) if dom == "linear" else y)
