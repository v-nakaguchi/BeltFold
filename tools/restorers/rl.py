"""Richardson-Lucy deconvolution with total-variation regularisation (Dey et al. 2006), told the blur length,
as a --restorer of tools/evaluate.py and tools/shape_eval.py: the second classical reference beside the
Wiener filter that the scorers always run. Non-blind, iterative, no training.

    python tools/evaluate.py --restorer tools/restorers/rl.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150

The blur is the area-sampled box of the told length along x (beltfold.boxmath.box_kernel_1d), applied in
linear light (DOMAIN = "linear": exposure adds light; "gamma" deconvolves the encoded values instead). Each
iteration multiplies the estimate by the back-projected ratio of the observation to the re-blurred
estimate, divided by the total-variation term 1 - TV * div(grad x / |grad x|), which holds the noise
amplification of plain Richardson-Lucy in check. ITERS iterations from the blurred frame itself.

Settings: ITERS, TV (0 = plain Richardson-Lucy), DOMAIN; TABLE, a JSON file written by tools/fit_classical.py on the
training stops of a fold ({"rl": {"<blur px>": {"ITERS": n, "TV": t}}}): ITERS and TV then come from the entry
of the blur length nearest to the told one (--restorer-set TABLE=... on the scorers).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import device, to_image, to_tensor  # noqa: E402 - also puts the beltfold folder on the path
from beltfold.boxmath import box_kernel_1d  # noqa: E402

ITERS = 30
TV = 0.002
DOMAIN = "linear"
GAMMA = 2.2
EPS = 1e-4
TABLE = ""

_tables: dict[str, dict] = {}


def settings_for(blur_px: float) -> tuple[int, float]:
    """(ITERS, TV) for a told blur length: the module settings, or the TABLE entry of the nearest blur length."""
    if not TABLE:
        return int(ITERS), float(TV)
    if TABLE not in _tables:
        import json
        _tables[TABLE] = json.loads(Path(TABLE).read_text())["rl"]
    t = _tables[TABLE]
    key = min(t, key=lambda b: abs(float(b) - float(blur_px)))
    return int(t[key]["ITERS"]), float(t[key]["TV"])


def _blur(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Box blur along x of [1, 3, H, W] with the [T] kernel k, edges replicated (the kernel is symmetric, so this is its own adjoint)."""
    B, C, H, W = x.shape
    r = (k.numel() - 1) // 2
    xp = F.pad(x.reshape(B * C, 1, H, W), (r, r, 0, 0), mode="replicate")
    return F.conv2d(xp, k.view(1, 1, 1, -1)).reshape(B, C, H, W)


def _tv_divergence(x: torch.Tensor) -> torch.Tensor:
    """div(grad x / |grad x|) of [1, 3, H, W], forward differences, replicated borders."""
    gx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    n = torch.sqrt(gx * gx + gy * gy + 1e-8)
    ux, uy = gx / n, gy / n
    dx = ux - F.pad(ux[..., :, :-1], (1, 0, 0, 0))
    dy = uy - F.pad(uy[..., :-1, :], (0, 0, 1, 0))
    return dx + dy


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    dev = device()
    y = to_tensor(img, dev).clamp(0.0, 1.0)
    if DOMAIN == "linear":
        y = y ** GAMMA
    k = torch.from_numpy(box_kernel_1d(float(blur_px)).astype(np.float32)).to(dev)
    iters, tv = settings_for(blur_px)
    x = y.clone()
    with torch.inference_mode():
        for _ in range(iters):
            ratio = y / (_blur(x, k) + EPS)
            x = x * _blur(ratio, k)
            if tv > 0:
                x = x / (1.0 - tv * _tv_divergence(x)).clamp_min(0.1)
            x = x.clamp(0.0, 1.5)
    if DOMAIN == "linear":
        x = x.clamp(0.0, 1.0) ** (1.0 / GAMMA)
    return to_image(x)
