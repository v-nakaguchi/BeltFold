"""Belt shift between consecutive frames by phase correlation in PyTorch, for a GPU.

`GpuShift` computes what `phase_correlation` (beltfold/estimators.py) computes: the dominant translation
between the previous frame and this one, with static content suppressed by `min_shift`. On a CPU that
takes 15 to 30 ms per frame of 640 px (two Fourier transforms and an inverse one); on a GPU well under a
millisecond. The spectrum of each frame is kept for the next call, so every frame is transformed once.

    gs = GpuShift(torch.device("cuda"))
    for view in frames:
        small, s = reduced_linear(view)          # tools/infer_video.py: 640 px, approximately linear light
        r = gs(small, min_shift=1.0)             # None for the first frame, else (dx, dy, quality) in px of `small`

Same window, gradients, crop to FFT-friendly sizes, peak search and sub-pixel refinement as the NumPy
version; the results agree up to the rounding of single-precision transforms (tests/test_beltfold.py
checks it on the CPU, tools/time_pipeline.py on the GPU against the NumPy result of the same frames).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .estimators import _fft_crop

__all__ = ["GpuShift"]


def _parabola(m1: float, c: float, p1: float) -> float:
    """Sub-pixel offset of a peak from three samples (as `estimators._refine_peak`)."""
    den = m1 - 2.0 * c + p1
    return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))


class GpuShift:
    """Phase correlation of each frame against the one before, on a PyTorch device (any device works)."""

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.dev = torch.device(device)
        self._prev: torch.Tensor | None = None                   # spectrum of the previous frame [h, w] complex64
        self._shape: tuple[int, int] | None = None
        self._win: torch.Tensor | None = None
        self._dist: torch.Tensor | None = None
        self._host: torch.Tensor | None = None                   # page-locked staging buffer (CUDA)

    def reset(self) -> None:
        """Forget the previous frame (the next call returns None)."""
        self._prev = None

    def _setup(self, h: int, w: int) -> None:
        if self._shape == (h, w):
            return
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)        # the window of the NumPy version
        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(yy - h // 2, xx - w // 2).astype(np.float32)           # distance from zero shift
        self._win = torch.from_numpy(win).to(self.dev)
        self._dist = torch.from_numpy(dist).to(self.dev)
        self._shape, self._prev, self._host = (h, w), None, None

    def _spectrum(self, a: torch.Tensor) -> torch.Tensor:
        """a [h, w] float32 -> FFT of (d/dx + i d/dy) x window [h, w] complex64, with np.gradient's differences."""
        gx, gy = torch.empty_like(a), torch.empty_like(a)
        gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2
        gx[:, 0], gx[:, -1] = a[:, 1] - a[:, 0], a[:, -1] - a[:, -2]
        gy[1:-1] = (a[2:] - a[:-2]) / 2
        gy[0], gy[-1] = a[1] - a[0], a[-1] - a[-2]
        return torch.fft.fft2(torch.complex(gx * self._win, gy * self._win))

    @torch.inference_mode()
    def __call__(self, small: np.ndarray, min_shift: float = 1.5,
                 max_shift: float | None = None) -> tuple[float, float, float] | None:
        """small [H, W] grey frame -> (dx, dy, quality) of the previous frame's content in this one, or None if there is
        no previous frame. Quality as in `phase_correlation`: peak over the surface's standard deviation."""
        a = np.ascontiguousarray(_fft_crop(np.asarray(small, dtype=np.float32)))
        h, w = a.shape
        self._setup(h, w)
        if self.dev.type == "cuda":
            if self._host is None:
                self._host = torch.empty((h, w), dtype=torch.float32).pin_memory()
            self._host.numpy()[...] = a                           # the last call ended in a synchronisation
            t = self._host.to(self.dev, non_blocking=True)
        else:
            t = torch.from_numpy(a)
        spec = self._spectrum(t)
        prev, self._prev = self._prev, spec
        if prev is None:
            return None
        R = torch.conj(prev) * spec
        R = R / (R.abs() + 1e-9)
        r = torch.fft.fftshift(torch.fft.ifft2(R).abs())                        # [h, w], zero shift at (h // 2, w // 2)
        neighbours = F.max_pool2d(F.pad(r[None, None], (1, 1, 1, 1), mode="circular"), 3, stride=1)[0, 0]
        valid = (self._dist >= min_shift) & (r >= neighbours)                  # local maxima of the wrapped surface only
        if max_shift is not None:
            valid &= self._dist <= max_shift
        rm = torch.where(valid, r, torch.zeros_like(r))
        k = torch.argmax(rm)
        py, px = k // w, k % w
        five = torch.stack([rm.reshape(-1)[k], r[py, (px - 1) % w], r[py, px], r[py, (px + 1) % w],
                            r[(py - 1) % h, px], r[(py + 1) % h, px]]).double()
        out = torch.cat([five, r.double().std(correction=0)[None], k.double()[None]]).cpu().numpy()   # one synchronisation
        peak, xm, c, xp, ym, yp, sd, kk = (float(v) for v in out)
        if peak <= 0.0:
            return 0.0, 0.0, 0.0
        iy, ix = divmod(int(kk), w)
        return ix + _parabola(xm, c, xp) - w // 2, iy + _parabola(ym, c, yp) - h // 2, peak / (sd + 1e-12)
