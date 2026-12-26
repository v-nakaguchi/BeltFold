"""Box-blur algebra in NumPy only (no PyTorch import), shared by the estimators and the network."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = ["box_kernel_1d", "box_mtf", "wiener_bank_1d"]


def box_kernel_1d(length: float) -> np.ndarray:
    """Centred, area-sampled box kernel of real-valued `length` pixels. Sums to one.

    The continuous box of width `length` is integrated over unit pixel cells, so the kernel is exact
    for a piecewise-constant image and has no rounding of the blur length.
    """
    length = max(float(length), 1e-6)
    half = length / 2.0
    r = int(math.ceil(half + 0.5))
    idx = np.arange(-r, r + 1, dtype=np.float64)
    lo = np.maximum(idx - 0.5, -half)
    hi = np.minimum(idx + 0.5, half)
    w = np.clip(hi - lo, 0.0, None)
    return w / w.sum()


def box_mtf(length: float, freqs: np.ndarray) -> np.ndarray:
    """Frequency response (real, signed) of `box_kernel_1d(length)` at `freqs` in cycles/pixel."""
    k = box_kernel_1d(length)
    r = (len(k) - 1) // 2
    n = np.arange(-r, r + 1, dtype=np.float64)
    return (k[None, :] * np.cos(2.0 * np.pi * freqs[:, None] * n[None, :])).sum(axis=1)


def wiener_bank_1d(
    lengths: Sequence[float],
    eps_list: Sequence[float],
    taps: int,
    n_fft: int = 4096,
    edge_taper: float = 0.25,
) -> np.ndarray:
    """Bank of truncated 1-D Wiener inverses of box blurs, one per (length, eps) pair.

    W(f) = K(f) / (K(f)^2 + eps), with K the response of the area-sampled box. Each impulse response
    is truncated to `taps` samples, tapered at its ends and renormalised to unit DC gain, so every
    filter preserves local mean brightness exactly.

    Returns:
        float32 array [len(lengths) * len(eps_list), taps], ordered length-major.
    """
    if taps % 2 != 1:
        raise ValueError("taps must be odd")
    freqs = np.fft.rfftfreq(n_fft)
    half = taps // 2
    n_edge = max(int(round(edge_taper * half)), 1)
    ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(n_edge) + 0.5) / n_edge))
    window = np.ones(taps)
    window[:n_edge] = ramp
    window[-n_edge:] = ramp[::-1]

    bank = []
    for length in lengths:
        K = box_mtf(length, freqs)
        for eps in eps_list:
            Wf = K / (K * K + eps)
            w = np.fft.irfft(Wf, n=n_fft)
            w = np.concatenate([w[-half:], w[: half + 1]])               # centre the impulse response
            w = w * window
            bank.append(w / w.sum())
    return np.stack(bank).astype(np.float32)
