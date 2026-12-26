"""BeltFold: a real-time deblurring network for scenes translating along one known axis.

Input contract (produced by `beltfold.kinematics.Canonicalizer`)
----------------------------------------------------------------
* The belt moves along +x (last tensor axis).
* The frame has been resampled along x so that the blur of the dominant content equals `L_star`
  pixels. Because every belt speed and exposure is mapped onto this one blur length, the network only
  ever has to invert (a narrow family around) a single known kernel.

Default network (the variant the ablation supports)
---------------------------------------------------
    fold      lossless pixel-unshuffle (fold_y, fold_x) = (4, 4): [B, 3, H, W] -> [B, 48, H/4, W/4]
    stem      1x1 convolution, ReLU, 3x3 convolution
    trunk     n_blocks residual blocks of two plain 3x3 convolutions, long skip
    head      3x3 convolution, pixel-shuffle, added to the input (global residual)
Only Conv, ReLU, Add, Reshape and Transpose are used: no normalisation, attention or global pooling, so
full-frame inference behaves like patch training and the graph exports cleanly to TensorRT.

Optional, experimental modules (each was tested on procedural conveyor data; see README, "Results")
---------------------------------------------------------------------------------------------------
* `use_bank`: analytic inverse sweep. A fixed bank of 1-D Wiener inverses of box blurs, one per
  blur-length multiplier and regularisation level, mixed per pixel by a softmax head, plus a residual.
  Interpretable, but at equal compute it scored 0.3 dB below the plain network.
* `strip_k`, `strip_dilation`: depth-wise 1xK strips along the belt; with fold_x * strip_dilation =
  L_star their taps are one blur length apart (the comb structure of the exact box-blur inverse).
* `fold_x = L_star`: the polyphase fold, in which a box blur is a two-tap block operator. Elegant, but
  it creates a channel bottleneck and was 0.1 dB behind a 4x6 fold at equal compute.
* `recurrent`: the trunk state of the previous frame, shifted by the belt displacement, is fused with
  the current stem features. With one fixed exposure this added only 0.07 dB, as the physics predicts.
* `ell_head`: regresses a per-pixel blur-length map from detached trunk features, so it cannot
  affect restoration. Needs supervision from synthetic data.
* `sr`: the head unfolds by (sr fold_y, sr fold_x) instead of (fold_y, fold_x), so the restored frame has
  sr times the resolution of the input (deblurring and super-resolution in one network, for a
  low-resolution camera); the global residual then rides on a bicubic upsampling of the input.
* `phase`: with `recurrent`, the state is carried by a whole number of cells (an exact index shift, no
  interpolation, which would smear the sub-pixel detail that super-resolution lives on) and the
  remaining fraction of a cell is given to the network as a constant channel.
* `occ_head`: a second head on the same trunk predicts the silhouette map of the conveyed objects (the
  sharp silhouette, from the blurred frame), so that one network restores the frame and segments the
  objects; train.py --occ-dir trains it from silhouettes of the sharp frames. With `occ_detach` the head
  reads the trunk features through a stop-gradient, so its loss cannot change the restoration: the head
  then only reports what the restoration features already contain.

Shapes use [B, C, H, W]; h = H / fold_y, w = W / fold_x.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .physics import wiener_bank_1d

__all__ = ["BeltFoldConfig", "BeltFoldNet", "fold", "unfold", "shift_x", "count_macs", "load_checkpoint"]


@dataclass
class BeltFoldConfig:
    L_star: int = 12                                   # canonical blur length of the dominant content (px)
    fold_x: int = 4                                    # pixel-unshuffle factor along the belt
    fold_y: int = 4                                    # pixel-unshuffle factor across the belt
    width: int = 64                                    # trunk channels
    n_blocks: int = 8
    strip_k: int = 0                                   # experimental: depth-wise strip length in taps (0 disables)
    strip_dilation: int = 1                            # tap spacing in cells; L_star / fold_x puts taps one blur length apart
    lambdas: Sequence[float] = (0.89, 0.96, 1.04, 1.11)  # experimental sweep: blur-length multipliers (belt .. tallest object)
    eps: Sequence[float] = (0.05, 0.3)                 # Wiener regularisation: one assertive, one conservative
    bank_taps: int = 73                                # FIR length of each inverse filter (about 6 L_star + 1)
    use_bank: bool = False                             # experimental: analytic inverse sweep + per-pixel mixture
    recurrent: bool = False
    phase: bool = False                                # recurrent: the state is carried by whole cells and the sub-cell remainder
    #                                                    of the belt shift is given to the network as a constant channel
    sr: int = 1                                        # output scale: the restored frame has sr times the input's height and width
    ell_head: bool = False                             # per-pixel blur-length map from detached features (needs supervision)
    occ_head: bool = False                             # per-pixel object occupancy (a silhouette map) from the trunk features
    occ_detach: bool = False                           # the occupancy head trains on detached features (no gradient into the trunk)
    act: str = "relu"

    @property
    def n_hyp(self) -> int:
        """Number of mixture hypotheses, including the identity."""
        return 1 + len(self.lambdas) * len(self.eps) if self.use_bank else 0


def fold(x: Tensor, fy: int, fx: int) -> Tensor:
    """Anisotropic pixel-unshuffle. [B, C, H, W] -> [B, C*fy*fx, H/fy, W/fx]. Lossless."""
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // fy, fy, W // fx, fx)
    return x.permute(0, 1, 3, 5, 2, 4).reshape(B, C * fy * fx, H // fy, W // fx)


def unfold(x: Tensor, fy: int, fx: int) -> Tensor:
    """Inverse of `fold`. [B, C*fy*fx, h, w] -> [B, C, h*fy, w*fx]."""
    B, Cf, h, w = x.shape
    C = Cf // (fy * fx)
    x = x.reshape(B, C, fy, fx, h, w)
    return x.permute(0, 1, 4, 2, 5, 3).reshape(B, C, h * fy, w * fx)


def shift_x(feat: Tensor, shift: float) -> Tensor:
    """Translate a feature map by `shift` cells along +x with linear interpolation and edge replication.

    Used to carry the recurrent state with the belt: content at column x moves to column x + shift.
    """
    if abs(shift) < 1e-6:
        return feat
    W = feat.shape[-1]
    base = torch.arange(W, device=feat.device, dtype=torch.float32) - shift       # source coordinate; float32 even for a
    i0 = base.floor()                                                             # half-precision map, which cannot count columns
    frac = (base - i0).view(1, 1, 1, W).to(feat.dtype)
    i0 = i0.long()
    a = feat.index_select(-1, i0.clamp(0, W - 1))
    b = feat.index_select(-1, (i0 + 1).clamp(0, W - 1))
    return a + frac * (b - a)


class AnalyticInverseSweep(nn.Module):
    """Fixed bank of 1-D regularised inverse filters along x. No learned parameters."""

    def __init__(self, cfg: BeltFoldConfig) -> None:
        super().__init__()
        lengths = [lam * cfg.L_star for lam in cfg.lambdas]
        bank = torch.from_numpy(wiener_bank_1d(lengths, cfg.eps, cfg.bank_taps))     # [K, T]
        self.K = bank.shape[0]
        self.T = cfg.bank_taps
        # groups=3 convolution: the same K filters for R, G and B.  weight [3K, 1, 1, T]
        self.register_buffer("weight", bank[:, None, None, :].repeat(3, 1, 1, 1), persistent=False)
        hyp_len = [0.0] + [l for l in lengths for _ in cfg.eps]
        self.register_buffer("hyp_lengths", torch.tensor(hyp_len), persistent=False)  # [K + 1]

    def forward(self, b: Tensor) -> Tensor:
        """b [B, 3, H, W] -> q [B, K + 1, 3, H, W]; q[:, 0] is the input itself."""
        B, _, H, W = b.shape
        x = F.pad(b, (self.T // 2, self.T // 2, 0, 0), mode="replicate")
        q = F.conv2d(x, self.weight, groups=3)                                        # [B, 3K, H, W], channel-major
        q = q.reshape(B, 3, self.K, H, W).transpose(1, 2)                             # [B, K, 3, H, W]
        return torch.cat([b[:, None], q], dim=1)


class StripCombBlock(nn.Module):
    """x -> x + conv3x3(act(conv3x3(x + strip(x)))).

    `strip` is a depth-wise 1 x K convolution along folded x. Because one folded cell spans one blur
    length, its taps are exactly a comb at multiples of the blur length: the structure of the inverse
    of a box blur. It is zero-initialised, so each block starts as a plain residual block.
    """

    def __init__(self, c: int, strip_k: int, act: nn.Module, dilation: int = 1) -> None:
        super().__init__()
        self.strip = (
            nn.Conv2d(c, c, (1, strip_k), padding=(0, dilation * (strip_k // 2)), dilation=(1, dilation), groups=c, bias=False)
            if strip_k > 1
            else None
        )
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.act = act
        if self.strip is not None:
            nn.init.zeros_(self.strip.weight)
        with torch.no_grad():
            self.conv2.weight.mul_(0.1)                # gentle residual branch at initialisation (no norm layers)
            self.conv2.bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        h = x if self.strip is None else x + self.strip(x)
        return x + self.conv2(self.act(self.conv1(h)))


class BeltFoldNet(nn.Module):
    def __init__(self, cfg: BeltFoldConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or BeltFoldConfig()
        fy, fx, c = cfg.fold_y, cfg.fold_x, cfg.width
        act: nn.Module = nn.ReLU(inplace=True) if cfg.act == "relu" else nn.GELU()

        self.sweep = AnalyticInverseSweep(cfg) if cfg.use_bank else None
        n_hyp = cfg.n_hyp
        in_full = 3 + (n_hyp - 1 if cfg.use_bank else 0)        # RGB + luminance of each bank output
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]), persistent=False)    # 1-D: keeps .to(channels_last) valid

        self.stem = nn.Sequential(
            nn.Conv2d(in_full * fy * fx, c, 1),                 # mixes all phases of one blur period
            act,
            nn.Conv2d(c, c, 3, padding=1),
        )
        self.fuse = nn.Conv2d(2 * c + (1 if cfg.phase else 0), c, 1) if cfg.recurrent else None
        self.blocks = nn.ModuleList([StripCombBlock(c, cfg.strip_k, act, cfg.strip_dilation) for _ in range(cfg.n_blocks)])
        self.trunk_out = nn.Conv2d(c, c, 3, padding=1)
        self.head_res = nn.Conv2d(c, 3 * fy * fx * cfg.sr * cfg.sr, 3, padding=1)
        self.head_alpha = nn.Conv2d(c, n_hyp * fy * fx, 3, padding=1) if cfg.use_bank else None
        self.head_ell = (
            nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, fy * fx, 3, padding=1))
            if cfg.ell_head
            else None
        )
        self.head_occ = nn.Conv2d(c, fy * fx, 3, padding=1) if cfg.occ_head else None
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)
        if self.head_occ is not None:
            nn.init.zeros_(self.head_occ.weight)
            nn.init.constant_(self.head_occ.bias, -2.0)                 # starts at 12 % occupancy everywhere
        if self.head_alpha is not None:
            nn.init.zeros_(self.head_alpha.weight)
            nn.init.zeros_(self.head_alpha.bias)

    def forward(self, b: Tensor, state: Tensor | None = None, phase: Tensor | float = 0.0) -> dict[str, Tensor]:
        """
        Args:
            b: canonical blurred frame [B, 3, H, W], H % fold_y == 0 and W % fold_x == 0.
            state: previous trunk state already shifted with the belt, [B, width, h, w], or None.
            phase: with `cfg.phase`, the part of the belt shift (in cells) that the state was not shifted by,
                in [-0.5, 0.5]: a float or a tensor [B].
        Returns dict:
            out   [B, 3, sr H, sr W]  restored frame (sr = 1 unless the network super-resolves)
            occ_logits [B, 1, H, W] logits of the object silhouette map (only with `occ_head`)
            alpha [B, K+1, H, W]    hypothesis weights (only with the bank)
            ell   [B, 1, H, W]      expected blur length in canonical px (only with the bank)
            state [B, width, h, w]  trunk state for the next frame
        """
        cfg = self.cfg
        fy, fx = cfg.fold_y, cfg.fold_x
        if self.sweep is not None:
            q = self.sweep(b)                                               # [B, K+1, 3, H, W]
            q_luma = (q[:, 1:] * self.luma.view(1, 1, 3, 1, 1)).sum(dim=2)  # [B, K, H, W]
            x = torch.cat([b, q_luma], dim=1)                               # [B, 3+K, H, W]
        else:
            q = None
            x = b
        f = self.stem(fold(x, fy, fx))                                      # [B, c, h, w]
        if self.fuse is not None:
            if state is None:
                state = torch.zeros_like(f)
            parts = [f, state]
            if cfg.phase:
                ph = torch.as_tensor(phase, dtype=f.dtype, device=f.device).reshape(-1, 1, 1, 1)
                parts.append(ph.expand(f.shape[0], 1, f.shape[2], f.shape[3]))
            f = self.fuse(torch.cat(parts, dim=1))
        h = f
        for blk in self.blocks:
            h = blk(h)
        h = f + self.trunk_out(h)                                           # long skip
        res = unfold(self.head_res(h), fy * cfg.sr, fx * cfg.sr)            # [B, 3, sr H, sr W]
        if cfg.sr > 1:                                                      # the global residual rides on an upsampled input
            b = F.interpolate(b, scale_factor=cfg.sr, mode="bicubic", align_corners=False)

        out: dict[str, Tensor] = {"state": h}
        if q is not None:
            logits = unfold(self.head_alpha(h), fy, fx)                     # [B, K+1, H, W]
            alpha = torch.softmax(logits, dim=1)
            mix = (alpha[:, :, None] * q).sum(dim=1)                        # [B, 3, H, W]
            out["alpha"] = alpha
            out["ell"] = (alpha * self.sweep.hyp_lengths.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
            out["out"] = mix + res
        else:
            out["out"] = b + res
        if self.head_ell is not None:                                       # [B, 1, H, W], canonical px in (0, 1.6 L_star)
            # Reads detached trunk features: supervising the length map can never disturb the restorer.
            out["ell"] = 1.6 * cfg.L_star * torch.sigmoid(unfold(self.head_ell(h.detach()), fy, fx))
        if self.head_occ is not None:                                       # [B, 1, H, W] logits of the silhouette map
            out["occ_logits"] = unfold(self.head_occ(h.detach() if cfg.occ_detach else h), fy, fx)
        return out


def count_macs(model: nn.Module, example: Tensor) -> float:
    """Multiply-accumulates of all convolutions for one forward pass on `example` (bias and activations ignored)."""
    total = 0.0
    hooks = []

    def hook(m: nn.Conv2d, _inp, out: Tensor) -> None:
        nonlocal total
        kh, kw = m.kernel_size
        total += out.shape[0] * out.shape[2] * out.shape[3] * m.out_channels * (m.in_channels // m.groups) * kh * kw

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(example)
    model.train(was_training)
    for h in hooks:
        h.remove()
    sweep = getattr(model, "sweep", None)
    if sweep is not None:                                                    # functional conv of the fixed bank
        B, _, H, W = example.shape
        total += B * H * W * 3 * sweep.K * sweep.T
    return total


def load_checkpoint(path: str | Path) -> tuple["BeltFoldConfig", "BeltFoldNet"]:
    """Configuration and network (weights loaded, on the CPU) from a checkpoint written by train.py.

    Exits with a plain message if the file is missing or is not such a checkpoint.
    """
    if not Path(path).is_file():
        raise SystemExit(f"checkpoint {path} not found")
    ck = torch.load(path, map_location="cpu")
    if not isinstance(ck, dict) or "cfg" not in ck or "state" not in ck:
        raise SystemExit(f"{path} is not a checkpoint written by train.py (it holds no network configuration)")
    cfg = BeltFoldConfig(**ck["cfg"])
    net = BeltFoldNet(cfg)
    net.load_state_dict(ck["state"])
    return cfg, net
