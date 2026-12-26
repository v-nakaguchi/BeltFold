"""A network trained by tools/train_blind.py (a small NAFNet, blind or told the blur length as an input plane), as a
--restorer of tools/evaluate.py, tools/shape_eval.py and tools/track_eval.py.

    BLIND_WEIGHTS=runs/told_small/ckpt.pt python tools/evaluate.py --restorer tools/restorers/blind_net.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150
    (on Windows: set BLIND_WEIGHTS=runs\\told_small\\ckpt.pt, or edit WEIGHTS below)

The checkpoint says whether the network takes the blur plane; the told length is the one the scorer passes
(the known length in the synthetic tests, the production estimate in track_eval.py), scaled as in training.

Settings: WEIGHTS; HALF (FP16 on the GPU).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PROJECT, device, to_image, to_tensor  # noqa: E402
from beltfold.baselines import NAFNetTiny  # noqa: E402

WEIGHTS = Path(os.environ.get("BLIND_WEIGHTS", PROJECT / "runs" / "blind_small" / "ckpt.pt"))
HALF = os.environ.get("RESTORER_HALF", "0") == "1"

_net = None
_ck: dict = {}


def _load():
    global _net
    if _net is None:
        if not Path(WEIGHTS).is_file():
            raise FileNotFoundError(f"checkpoint not found: {WEIGHTS} (train one with tools/train_blind.py or set BLIND_WEIGHTS)")
        ck = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "layout" not in ck or "state" not in ck:
            raise ValueError(f"{WEIGHTS} is not a checkpoint written by tools/train_blind.py")
        _ck.update({"blur_channel": bool(ck.get("blur_channel", False)), "blur_scale": float(ck.get("blur_scale", 16.0)), "arch": ck.get("arch", "?")})
        net = NAFNetTiny(in_ch=4 if _ck["blur_channel"] else 3, **ck["layout"])
        net.load_state_dict(ck["state"], strict=True)
        net = net.eval().to(device())
        if HALF and device().type == "cuda":
            net = net.half()
        _net = net
    return _net


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    net = _load()
    x = to_tensor(img, device())
    if _ck["blur_channel"]:
        plane = torch.full_like(x[:, :1], float(blur_px) / _ck["blur_scale"])
        x = torch.cat([x, plane], dim=1)
    if HALF and x.device.type == "cuda":
        x = x.half()
    with torch.inference_mode():
        y = net(x)["out"]
    return to_image(y)
