"""Canonicalisation: rotate the frame so the belt moves along +x and resample x so that the blur
length becomes the fixed value `L_star` the network was trained for.

The measurements that drive it (`phase_correlation`, `estimate_blur_length`, `KinematicsTracker`) live in
`beltfold.estimators`, which has no PyTorch dependency, and are re-exported here for convenience.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .estimators import KinematicsTracker, estimate_blur_length, phase_correlation

__all__ = [
    "phase_correlation",
    "estimate_blur_length",
    "KinematicsTracker",
    "Canonicalizer",
    "FastCanonicalizer",
    "CanonicalMeta",
]


@dataclass
class CanonicalMeta:
    height: int
    width: int
    canon_h: int
    canon_w: int
    rot_k: int
    scale_x: float            # canonical px per native px along the belt


class Canonicalizer:
    """Rectify a frame so the belt moves along +x and its blur length equals `L_star`.

    Args:
        L_star, fold_x, fold_y: must match the network configuration.
        belt_axis: "x" if the belt moves horizontally in the native frame, "y" if vertically. (For a
            camera that is not square to the belt, rotate / rectify the frame with a homography first;
            only the 90-degree cases are handled here because they are exact.)
        max_upscale: guard against absurd resampling when the blur estimate is tiny.
    """

    def __init__(self, L_star: int = 12, fold_x: int = 12, fold_y: int = 2, belt_axis: str = "x", max_upscale: float = 3.0) -> None:
        if belt_axis not in ("x", "y"):
            raise ValueError("belt_axis must be 'x' or 'y'")
        self.L_star, self.fold_x, self.fold_y = L_star, fold_x, fold_y
        self.rot_k = 0 if belt_axis == "x" else 1
        self.max_upscale = max_upscale

    def to_canonical(self, img: Tensor, ell: float, clamp: bool = True) -> tuple[Tensor, CanonicalMeta]:
        """img [B, C, H, W] native, ell = native blur length (px). Returns canonical image and metadata.

        `clamp=False` for maps that are not images in [0, 1] (blur-length maps, features)."""
        H0, W0 = img.shape[-2:]
        x = torch.rot90(img, self.rot_k, dims=(-2, -1)) if self.rot_k else img
        H, W = x.shape[-2:]
        scale = float(np.clip(self.L_star / max(ell, 1e-3), 1.0 / self.max_upscale, self.max_upscale))
        cw = max(int(round(W * scale / self.fold_x)), 1) * self.fold_x
        ch = int(math.ceil(H / self.fold_y)) * self.fold_y
        if cw != W:
            x = F.interpolate(x, size=(H, cw), mode="bicubic", align_corners=False, antialias=True)
            x = x.clamp(0.0, 1.0) if clamp else x
        if ch != H:
            x = F.pad(x, (0, 0, 0, ch - H), mode="replicate")
        return x, CanonicalMeta(H0, W0, ch, cw, self.rot_k, cw / W)

    def from_canonical(self, img: Tensor, meta: CanonicalMeta, clamp: bool = True) -> Tensor:
        """Inverse of `to_canonical` for a tensor [B, C, canon_h, canon_w]. `clamp=False` for non-image maps.

        Values are not rescaled: a blur-length map stays in canonical pixels (divide by `meta.scale_x`
        to get native pixels)."""
        H, W = (meta.height, meta.width) if meta.rot_k == 0 else (meta.width, meta.height)
        x = img[..., :H, :]
        if x.shape[-1] != W:
            x = F.interpolate(x, size=(H, W), mode="bicubic", align_corners=False, antialias=True)
            x = x.clamp(0.0, 1.0) if clamp else x
        return torch.rot90(x, -meta.rot_k, dims=(-2, -1)) if meta.rot_k else x


class FastCanonicalizer(Canonicalizer):
    """`Canonicalizer` for streaming on a GPU: the same frames, computed faster and in fewer shapes.

    * On a GPU the resampling along the belt is the same antialiased bicubic interpolation, applied as a
      product with a matrix that is built once per pair of lengths (by interpolating an identity matrix)
      and kept on the device: a matrix product runs on the tensor cores, in FP16 as well, and exports to
      ONNX / TensorRT as a plain MatMul. On a CPU the interpolation itself is faster and is used.
    * The canonical width is padded (edge pixels repeated) up to a multiple of `bucket` px. The blur in
      the canonical frame stays exactly `L_star`; only the padded columns are extra. The belt speed, and
      with it the canonical width, changes a little from frame to frame, and every new width is a new
      shape: cuDNN picks its algorithms per shape (slowly, the first time) and a TensorRT engine is built
      for a range of shapes. With `bucket` = 32 a steady belt gives two or three shapes. `bucket` = 0
      leaves the width as `Canonicalizer` makes it.

    `from_canonical` drops the padding and resamples back.
    """

    def __init__(self, L_star: int = 12, fold_x: int = 12, fold_y: int = 2, belt_axis: str = "x", max_upscale: float = 3.0,
                 bucket: int = 32, max_cached: int = 48) -> None:
        super().__init__(L_star, fold_x, fold_y, belt_axis, max_upscale)
        self.bucket = math.lcm(int(bucket), fold_x) if bucket and bucket > 0 else fold_x
        self.max_cached = max_cached
        self._mats: dict[tuple, Tensor] = {}

    def resample_matrix(self, n_in: int, n_out: int, like: Tensor) -> Tensor:
        """[n_in, n_out] with x @ M == F.interpolate(x, size=(H, n_out), mode="bicubic", antialias=True) along the last axis."""
        key = (n_in, n_out, like.device, like.dtype)
        m = self._mats.pop(key, None)
        if m is None:
            eye = torch.eye(n_in, device=like.device, dtype=torch.float32)[None, None]         # row i: an impulse at i
            m = F.interpolate(eye, size=(n_in, n_out), mode="bicubic", align_corners=False, antialias=True)[0, 0].to(like.dtype)
            if len(self._mats) >= self.max_cached:                                           # forget the least recently used
                self._mats.pop(next(iter(self._mats)))
        self._mats[key] = m
        return m

    def _resample(self, x: Tensor, n_out: int) -> Tensor:
        """Resample the last axis of x [B, C, H, n_in] to n_out samples."""
        if x.is_cuda:
            return torch.matmul(x, self.resample_matrix(x.shape[-1], n_out, x))                # [B, C, H, n_in] @ [n_in, n_out]
        return F.interpolate(x, size=(x.shape[-2], n_out), mode="bicubic", align_corners=False, antialias=True)

    def to_canonical(self, img: Tensor, ell: float, clamp: bool = True) -> tuple[Tensor, CanonicalMeta]:
        """img [B, C, H, W] native -> canonical [B, C, canon_h, padded width] and metadata (canon_w is the unpadded width)."""
        H0, W0 = img.shape[-2:]
        x = torch.rot90(img, self.rot_k, dims=(-2, -1)) if self.rot_k else img
        H, W = x.shape[-2:]
        scale = float(np.clip(self.L_star / max(ell, 1e-3), 1.0 / self.max_upscale, self.max_upscale))
        cw = max(int(round(W * scale / self.fold_x)), 1) * self.fold_x
        ch = int(math.ceil(H / self.fold_y)) * self.fold_y
        if cw != W:
            x = self._resample(x, cw)
            x = x.clamp(0.0, 1.0) if clamp else x
        padded = int(math.ceil(cw / self.bucket)) * self.bucket
        if padded != cw or ch != H:
            x = F.pad(x, (0, padded - cw, 0, ch - H), mode="replicate")
        return x, CanonicalMeta(H0, W0, ch, cw, self.rot_k, cw / W)

    def from_canonical(self, img: Tensor, meta: CanonicalMeta, clamp: bool = True) -> Tensor:
        H, W = (meta.height, meta.width) if meta.rot_k == 0 else (meta.width, meta.height)
        x = img[..., :H, : meta.canon_w]
        if x.shape[-1] != W:
            x = self._resample(x, W)
            x = x.clamp(0.0, 1.0) if clamp else x
        return torch.rot90(x, -meta.rot_k, dims=(-2, -1)) if meta.rot_k else x

