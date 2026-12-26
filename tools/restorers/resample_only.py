"""The canonical resampling of BeltFold without its network, as a --restorer of tools/evaluate.py, tools/shape_eval.py
and tools/track_eval.py: a control that shows what the resampling does to a frame by itself.

    python tools/shape_eval.py --restorer tools/restorers/resample_only.py --sharp-dir tools/data/cv_v2/fold4/test --belt-axis y --blur 4.4 9.5 --object-size 150 --segmenter tools/my_segmenter.py

The frame is resampled along the belt by L_STAR / blur_px, exactly as the production path does before the network
(beltfold.kinematics.FastCanonicalizer: antialiased bicubic interpolation, canonical width rounded to a multiple of
FOLD px and padded to a multiple of BUCKET px), and resampled straight back by blur_px / L_STAR. Nothing else touches
it. If the outlines of the eggs change, the resampling changed them; if they do not, a change seen after BeltFold
comes from its network.

Settings: L_STAR, FOLD and BUCKET as in the checkpoints of this study (6 px, 4, 32); HALF runs the resampling in FP16
on the GPU, as the production path does (RESAMPLE_HALF=0 switches it off; on a CPU it is FP32).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import device, to_image, to_tensor  # noqa: E402 - also puts the beltfold folder on the path
from beltfold.kinematics import FastCanonicalizer  # noqa: E402

L_STAR = 6
FOLD = 4
BUCKET = 32
HALF = os.environ.get("RESAMPLE_HALF", "1") == "1"

_can: FastCanonicalizer | None = None


def _canonicalizer() -> FastCanonicalizer:
    global _can
    if _can is None:
        _can = FastCanonicalizer(int(L_STAR), int(FOLD), int(FOLD), belt_axis="x", bucket=int(BUCKET))   # the scorers hold the belt along x
    return _can


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    """[H, W, 3] float32 RGB in [0, 1], belt along x -> the frame resampled to the canonical blur length and back."""
    can = _canonicalizer()
    x = to_tensor(img, device())                                                   # [1, 3, H, W]
    if HALF and x.device.type == "cuda":
        x = x.half()
    with torch.inference_mode():
        c, meta = can.to_canonical(x, float(blur_px))                              # [1, 3, H, canonical width padded]
        y = can.from_canonical(c.clamp(0.0, 1.0), meta)                            # [1, 3, H, W]
    return to_image(y)
