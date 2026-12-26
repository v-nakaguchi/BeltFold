"""FFTformer (Kong et al., CVPR 2023), GoPro weights, as a --restorer of tools/evaluate.py and tools/shape_eval.py.
Blind; the 34-dB class on GoPro at a cost of seconds per frame: the quality ceiling of blind restoration.

    python tools/evaluate.py --restorer tools/restorers/fftformer.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150

Needs the cloned repository (github.com/kkkls/FFTformer), the einops package (pip install einops) and the
weights: by default ..\\baselines\\FFTformer\\pretrain_model\\fftformer_GoPro.pth next to this project
(FFTFORMER_REPO and FFTFORMER_WEIGHTS override). Only the architecture file is imported. As in the authors'
test.py the frame is reflect-padded to a multiple of 32. A 1640 x 1080 frame does not fit a 12 GB card in
one piece (a single activation of 4.6 GB is requested): frames above WHOLE_MAX_PIXELS are processed in
overlapping tiles of TILE px with 64 px of context and blended, and the report says so; a frame below it
that still runs out of memory falls back to tiles as well.

Settings: WEIGHTS; TILE; WHOLE_MAX_PIXELS; HALF is not offered (the FFT layers are run in FP32).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BASELINES, crop_to, device, forward_whole_or_tiled, load_state, pad_to_multiple, to_image, to_tensor  # noqa: E402

REPO = Path(os.environ.get("FFTFORMER_REPO", BASELINES / "FFTformer"))
WEIGHTS = Path(os.environ.get("FFTFORMER_WEIGHTS", REPO / "pretrain_model" / "fftformer_GoPro.pth"))
TILE = 512
WHOLE_MAX_PIXELS = 1_000_000                                                       # 650 x 720 whole; 1640 x 1080 in tiles

_net = None


def _load():
    global _net
    if _net is None:
        arch = REPO / "basicsr" / "models" / "archs" / "fftformer_arch.py"
        if not arch.is_file():
            raise FileNotFoundError(f"FFTformer repository not found at {REPO} (clone github.com/kkkls/FFTformer there or set FFTFORMER_REPO)")
        try:
            import einops  # noqa: F401
        except ImportError as e:
            raise ImportError("FFTformer needs einops: pip install einops") from e
        spec = importlib.util.spec_from_file_location("fftformer_arch", arch)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                                               # imports torch and einops only
        net = mod.fftformer()                                                      # the GoPro layout: dim 48, blocks [6, 6, 12], 4 refinement blocks
        net.load_state_dict(load_state(WEIGHTS), strict=True)
        _net = net.eval().to(device())
    return _net


def _forward(net, x: torch.Tensor) -> torch.Tensor:
    xp, hw = pad_to_multiple(x, 32, "reflect")
    return crop_to(net(xp), hw)


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    net = _load()
    x = to_tensor(img, device())
    with torch.inference_mode():
        y = forward_whole_or_tiled(lambda t: _forward(net, t), x, TILE, overlap=64, whole_max_pixels=WHOLE_MAX_PIXELS)
    return to_image(y)
