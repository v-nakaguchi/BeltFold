"""ESTRNN (Zhong et al., ECCV 2020 / IJCV 2022), the efficient video deblurring network, as a --restorer of
tools/evaluate.py and tools/shape_eval.py. Blind, and a sequence method: it restores the middle frame of five
consecutive frames (two past, two future). The scorers give it a synthetic sequence of the sharp frame moving
along the belt (beltfold.restorers.translated_sequence; --restorer-shift sets the shift per frame, default
twice the blur length, a duty cycle of one half).

    python tools/evaluate.py --restorer tools/restorers/estrnn.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150

Needs the cloned repository (github.com/zzh-tech/ESTRNN) and one of its checkpoints: by default
..\\baselines\\ESTRNN\\checkpoints\\ESTRNN_C80B15_BSD_3ms24ms.tar next to this project (ESTRNN_REPO and
ESTRNN_WEIGHTS override). The three BSD checkpoints were trained on real beam-splitter blur of 8, 16 and 24
ms exposures; 3ms24ms is the longest blur. The repository's model package is imported (its thop import is
stubbed if thop is not installed). As in the authors' inference.py the frames are given in BGR order and
scaled to [-0.5, 0.5]; here they are also reflect-padded to a multiple of 8 (the cell downsamples by 4).

Settings: WEIGHTS; FEATURES / BLOCKS describe the checkpoint (C80B15: n_features 16, 15 blocks; 2.47 M
parameters); HALF (FP16 on the GPU).
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BASELINES, crop_to, device, load_state, pad_to_multiple, to_image, to_tensor  # noqa: E402

REPO = Path(os.environ.get("ESTRNN_REPO", BASELINES / "ESTRNN"))
WEIGHTS = Path(os.environ.get("ESTRNN_WEIGHTS", REPO / "checkpoints" / "ESTRNN_C80B15_BSD_3ms24ms.tar"))
FEATURES = 16                                                                     # the repo's n_features; "C80" is 5 x 16 channels in the middle
BLOCKS = 15
PAST, FUTURE = 2, 2
FRAMES = PAST + 1 + FUTURE                                                         # what the scorers pass
HALF = os.environ.get("RESTORER_HALF", "0") == "1"

_net = None


def _load():
    global _net
    if _net is None:
        if not (REPO / "model" / "ESTRNN.py").is_file():
            raise FileNotFoundError(f"ESTRNN repository not found at {REPO} (clone github.com/zzh-tech/ESTRNN there or set ESTRNN_REPO)")
        try:
            import thop  # noqa: F401
        except ImportError:                                                        # only used by the repo's profiler
            sys.modules["thop"] = types.SimpleNamespace(profile=None)
        for k in [k for k in sys.modules if k == "model" or k.startswith("model.")]:
            del sys.modules[k]                                                     # a top-level package called `model` could be anything
        sys.path.insert(0, str(REPO))
        import importlib
        arch = importlib.import_module("model.ESTRNN")
        para = types.SimpleNamespace(n_features=FEATURES, n_blocks=BLOCKS, future_frames=FUTURE, past_frames=PAST, activation="gelu")
        net = arch.Model(para)
        net.load_state_dict(load_state(WEIGHTS, keys=("state_dict",)), strict=True)
        net.device = device()                                                      # the repo hard-codes cuda for its state tensor
        net = net.eval().to(device())
        if HALF and device().type == "cuda":
            net = net.half()
        _net = net
    return _net


def restore_sequence(frames: list[np.ndarray], blur_px: float) -> np.ndarray:
    net = _load()
    if len(frames) != FRAMES:
        raise ValueError(f"ESTRNN wants {FRAMES} frames, got {len(frames)}")
    dev = device()
    seq = torch.stack([to_tensor(f[..., ::-1], dev)[0] for f in frames])          # [F, 3, H, W] BGR, as the repo reads frames
    seq, hw = pad_to_multiple(seq, 8, "reflect")
    x = (seq - 0.5)[None]                                                          # [1, F, 3, H, W] in [-0.5, 0.5]
    if HALF and dev.type == "cuda":
        x = x.half()
    with torch.inference_mode():
        y = net(x)                                                                 # [1, F - past - future, 3, H, W]
    out = crop_to(y[:, 0].float() + 0.5, hw)
    return to_image(out)[..., ::-1].copy()                                         # back to RGB
