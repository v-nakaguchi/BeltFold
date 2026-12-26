"""The network of BeltFold without the canonical resampling, as a --restorer of tools/evaluate.py, tools/shape_eval.py
and tools/track_eval.py: the matched comparison that isolates what the resampling contributes.

    FOLD_NATIVE_WEIGHTS=runs/cv2_native_4/ckpt.pt python tools/shape_eval.py --restorer tools/restorers/fold_native.py --sharp-dir tools/data/cv_v2/fold4/test --belt-axis y --blur 4.4 9.5 --object-size 150 --segmenter tools/my_segmenter.py
    (on Windows: set FOLD_NATIVE_WEIGHTS=runs\\cv2_native_4\\ckpt.pt, or pass --restorer-set WEIGHTS=...)

`FoldNative` is beltfold.model.BeltFoldNet layer for layer (the 4 x 4 pixel fold, the stem, the eight residual blocks of
two plain 3 x 3 convolutions, the long skip, the head and the global residual; 64 channels) applied to the frame as the
camera delivers it. Because the frame is not resampled to one blur length, the network is told the length instead: it
enters as one more constant plane beside the 48 folded planes (blur_px / 16), which adds 64 weights to the first 1 x 1
convolution and is how a plain network is given a known degradation level (the noise level map of FFDNet). Everything
else, the training included (tools/train_fold_native.py: the same frames, blur model, camera model, loss, schedule and
number of iterations as train.py), is held as in BeltFold, so that a difference between the two is a difference the
canonical resampling makes. The told length is the one the scorer passes: the known length in the synthetic tests, the
production estimate in tools/track_eval.py.

Settings: WEIGHTS (or the FOLD_NATIVE_WEIGHTS variable); HALF (FP16 on a GPU, the precision the scorers run BeltFold in).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PROJECT, device, to_image, to_tensor  # noqa: E402 - also puts the beltfold folder on the path
from beltfold.model import BeltFoldConfig, BeltFoldNet, fold, unfold  # noqa: E402

WEIGHTS = Path(os.environ.get("FOLD_NATIVE_WEIGHTS", PROJECT / "runs" / "cv2_native_1" / "ckpt.pt"))
HALF = os.environ.get("FOLD_NATIVE_HALF", "1") == "1"
BLUR_SCALE = 16.0                                              # the told length enters as blur_px / 16, as in tools/train_blind.py


class FoldNative(nn.Module):
    """BeltFoldNet on a native frame, told the blur length as a constant plane beside the folded frame."""

    def __init__(self, cfg: BeltFoldConfig) -> None:
        super().__init__()
        if cfg.use_bank or cfg.recurrent or cfg.sr != 1 or cfg.strip_k:
            raise ValueError("FoldNative covers the plain network only (no bank, recurrence, strips or super-resolution)")
        self.cfg = cfg
        self.core = BeltFoldNet(cfg)
        first = self.core.stem[0]
        self.core.stem[0] = nn.Conv2d(first.in_channels + 1, first.out_channels, 1)      # 48 folded planes + the blur plane

    def forward(self, b: Tensor, told: Tensor) -> dict[str, Tensor]:
        """b [B, 3, H, W] with H % fold_y == 0 and W % fold_x == 0; told [B] blur lengths in px. Returns {"out": [B, 3, H, W]}."""
        core, cfg = self.core, self.cfg
        x = fold(b, cfg.fold_y, cfg.fold_x)                                            # [B, 48, h, w]
        plane = (told.to(x.dtype) / BLUR_SCALE).view(-1, 1, 1, 1).expand(-1, 1, x.shape[-2], x.shape[-1])
        f = core.stem(torch.cat([x, plane], dim=1))                                    # [B, c, h, w]
        h = f
        for blk in core.blocks:
            h = blk(h)
        h = f + core.trunk_out(h)                                                      # long skip
        return {"out": b + unfold(core.head_res(h), cfg.fold_y, cfg.fold_x)}           # global residual


_net: FoldNative | None = None


def _load() -> FoldNative:
    global _net
    if _net is None:
        if not Path(WEIGHTS).is_file():
            raise FileNotFoundError(f"checkpoint not found: {WEIGHTS} (train one with tools/train_fold_native.py or set FOLD_NATIVE_WEIGHTS)")
        ck = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or ck.get("kind") != "fold_native" or "cfg" not in ck or "state" not in ck:
            raise ValueError(f"{WEIGHTS} is not a checkpoint written by tools/train_fold_native.py")
        net = FoldNative(BeltFoldConfig(**ck["cfg"]))
        net.load_state_dict(ck["state"], strict=True)
        net = net.eval().to(device())
        if HALF and device().type == "cuda":
            net = net.half()
        _net = net
    return _net


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    """[H, W, 3] float32 RGB in [0, 1], belt along x -> the restored frame; the network is told blur_px."""
    net = _load()
    x = to_tensor(img, device())                                                   # [1, 3, H, W]
    H, W = x.shape[-2:]
    fy, fx = net.cfg.fold_y, net.cfg.fold_x
    ph, pw = (-H) % fy, (-W) % fx
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")                             # to a multiple of the fold, as the canonical frame is
    if HALF and x.device.type == "cuda":
        x = x.half()
    with torch.inference_mode():
        y = net(x, torch.tensor([float(blur_px)], device=x.device))["out"][..., :H, :W]
    return to_image(y)
