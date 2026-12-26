"""DeblurGAN-v2 with the MobileNet backbone (Kupyn et al., ICCV 2019), GoPro weights, as a --restorer of
tools/evaluate.py and tools/shape_eval.py. Blind: the blur length is ignored. This is the network the conveyor
deblurring papers use (README, Research programme).

    python tools/evaluate.py --restorer tools/restorers/deblurganv2.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150

Needs the cloned repository (github.com/VITA-Group/DeblurGANv2) and fpn_mobilenet.h5 (a PyTorch state dict
despite the name): by default ..\\baselines\\DeblurGANv2\\fpn_mobilenet.h5 next to this project (DEBLURGANV2_REPO
and DEBLURGANV2_WEIGHTS override). Only the repository's model files are imported; its predict.py needs
albumentations and fire, which are not required here. As in the authors' predict.py the generator runs in
train mode (instance norms use the statistics of the frame), the input is scaled to [-1, 1] and padded with
zeros to a multiple of 32.

Settings: WEIGHTS; HALF (FP16 on the GPU); TILE for the tiled fallback when the frame does not fit.
"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BASELINES, crop_to, device, forward_whole_or_tiled, load_state, to_image, to_tensor  # noqa: E402

REPO = Path(os.environ.get("DEBLURGANV2_REPO", BASELINES / "DeblurGANv2"))
WEIGHTS = Path(os.environ.get("DEBLURGANV2_WEIGHTS", REPO / "fpn_mobilenet.h5"))
HALF = os.environ.get("RESTORER_HALF", "0") == "1"
TILE = 1024

_net = None


def _load():
    global _net
    if _net is None:
        if not (REPO / "models" / "fpn_mobilenet.py").is_file():
            raise FileNotFoundError(f"DeblurGANv2 repository not found at {REPO} (clone github.com/VITA-Group/DeblurGANv2 there or set DEBLURGANV2_REPO)")
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))                                          # the repo's own `models` package
        import warnings
        warnings.filterwarnings("ignore", message=".*upsample.*")                   # the repo uses the old name of interpolate
        from models.fpn_mobilenet import FPNMobileNet                              # noqa: E402
        norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=True)   # 'instance' in the repo's config
        net = FPNMobileNet(norm_layer=norm, pretrained=False)
        net.load_state_dict(load_state(WEIGHTS), strict=True)
        net = net.to(device())
        net.train(True)                                                            # as the authors' predict.py: frame statistics in the norms
        for p in net.parameters():
            p.requires_grad_(False)
        if HALF and device().type == "cuda":
            net = net.half()
        _net = net
    return _net


def _forward(net, x: torch.Tensor) -> torch.Tensor:
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    xp = F.pad(x, (0, pw, 0, ph)) if (ph or pw) else x                             # zeros, as in predict.py
    y = net(xp * 2.0 - 1.0)                                                        # [-1, 1] in and out
    return crop_to((y + 1.0) * 0.5, (H, W))


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    net = _load()
    x = to_tensor(img, device())
    if HALF and x.device.type == "cuda":
        x = x.half()
    with torch.no_grad():                                                          # not inference_mode: the norms update their buffers in train mode
        y = forward_whole_or_tiled(lambda t: _forward(net, t), x, TILE)
    return to_image(y)
