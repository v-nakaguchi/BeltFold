"""BeltFold told a blur length that is wrong by a known factor, as a --restorer of tools/evaluate.py and
tools/shape_eval.py: what an error of the blur-length estimate costs downstream.

    python tools/shape_eval.py --restorer tools/restorers/beltfold_told.py --restorer-set CKPT=runs/cv2_beltfold_4/ckpt.pt --restorer-set FACTOR=0.9 --sharp-dir tools/data/cv_v2/fold4/test --belt-axis y --blur 4.4 9.5 --object-size 150 --segmenter tools/my_segmenter.py

(One line.) The scorer blurs the frame with a box of blur_px and passes that length on; this file canonicalises the
frame by FACTOR x blur_px instead, runs the network of CKPT and resamples back, with the very operations
tools/shape_eval.py applies to --ckpt (beltfold.kinematics.Canonicalizer, the network in FP16 on a GPU). With
FACTOR = 1 the result is therefore the one --ckpt gives, which checks the file; FACTOR = 0.8 or 1.2 is a blur length
(a duty cycle, or a belt shift) taken 20 % too short or too long.

On real blur tools/track_eval.py has the same switch for the production path: --lam-dom FACTOR.

Settings: CKPT (or the BELTFOLD_CKPT variable); FACTOR; HALF (FP16 on a GPU, as the scorers run the network).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import device, to_image, to_tensor  # noqa: E402 - also puts the beltfold folder on the path
from beltfold.kinematics import Canonicalizer  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402

CKPT = os.environ.get("BELTFOLD_CKPT", "")
FACTOR = float(os.environ.get("BELTFOLD_TOLD_FACTOR", "1.0"))
HALF = True

_state: dict = {}


def _load() -> dict:
    if not _state:
        if not CKPT:
            raise FileNotFoundError("no checkpoint: pass --restorer-set CKPT=runs/.../ckpt.pt or set BELTFOLD_CKPT")
        cfg, net = load_checkpoint(str(CKPT))
        half = bool(HALF) and device().type == "cuda"
        net = net.eval().to(device())
        _state.update({"cfg": cfg, "net": net.half() if half else net, "half": half,
                       "can": Canonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y)})        # the scorers hold the belt along x
    return _state


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    """[H, W, 3] float32 RGB in [0, 1], belt along x -> the frame restored as if its blur were FACTOR x blur_px long."""
    st = _load()
    x = to_tensor(img, device())                                                   # [1, 3, H, W]
    with torch.inference_mode():
        c, meta = st["can"].to_canonical(x.float(), float(blur_px) * float(FACTOR))  # [1, 3, H, canonical width]
        o = st["net"](c.half() if st["half"] else c)
        y = st["can"].from_canonical(o["out"].float().clamp(0, 1), meta)           # [1, 3, H, W]
    return to_image(y)
