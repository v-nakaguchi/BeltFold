"""The Wiener filter told the blur length (beltfold.baselines.wiener_fft), as a --restorer of tools/evaluate.py,
tools/shape_eval.py and tools/track_eval.py, so that it is scored like every other method: on the same frames, through
the same segmenter, and on real blur too.

    python tools/evaluate.py --restorer tools/restorers/wiener.py --restorer-set TABLE=tools/data/cv_v3/fold1/classical.json --sharp-dir ... --belt-axis y --blur 2.5 4.4 6 --object-size 51

The scorers' own Wiener rows pick the best filter of the bank on the test frames themselves (evaluate.py, an upper
bound) or use one fixed filter (shape_eval.py). Here the filter is the one chosen on the training stops of a fold
(tools/fit_classical.py), so that its settings, like the networks' weights, never see the test stops.

Settings: KEY = "domain:eps:prior" (default linear:0.002:3, shape_eval.py's default); TABLE, a JSON file written by
tools/fit_classical.py ({"wiener": {"<blur px>": [domain, eps, prior]}}): the entry of the blur length nearest to the
told one is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import device, to_image, to_tensor  # noqa: E402 - also puts the beltfold folder on the path
from beltfold.baselines import wiener_fft  # noqa: E402

KEY = "linear:0.002:3"
TABLE = ""
GAMMA = 2.2

_tables: dict[str, dict] = {}


def key_for(blur_px: float) -> tuple[str, float, float]:
    """(domain, eps, prior) for a told blur length: KEY, or the TABLE entry of the nearest blur length."""
    if TABLE:
        if TABLE not in _tables:
            _tables[TABLE] = json.loads(Path(TABLE).read_text())["wiener"]
        t = _tables[TABLE]
        dom, eps, prior = t[min(t, key=lambda b: abs(float(b) - float(blur_px)))]
        return str(dom), float(eps), float(prior)
    dom, eps, prior = str(KEY).split(":")
    return dom, float(eps), float(prior)


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    dom, eps, prior = key_for(blur_px)
    x = to_tensor(img, device()).float().clamp(0.0, 1.0)                          # [1, 3, H, W], belt along x
    with torch.inference_mode():
        if dom == "linear":
            y = wiener_fft(x ** GAMMA, float(blur_px), eps, prior).clamp(0.0, 1.0) ** (1.0 / GAMMA)
        else:
            y = wiener_fft(x, float(blur_px), eps, prior).clamp(0.0, 1.0)
    return to_image(y)
