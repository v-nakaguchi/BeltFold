"""Shared helpers of the restorer wrappers in this folder (not a restorer itself).

Every wrapper turns a [H, W, 3] float32 RGB frame in [0, 1] into the tensor its network wants, pads to the
multiple the network needs, runs it, and turns the result back. A frame of 1640 x 1080 px does not always
fit a 12 GB card in one piece for the heavy networks: `forward_whole_or_tiled` tries the whole frame and,
on a CUDA out-of-memory error, falls back to overlapping tiles blended with a linear ramp (the report of
tools/evaluate.py says when that happened, since tiles change the result a little).
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]                                      # the beltfold folder
BASELINES = Path(os.environ.get("BELTFOLD_BASELINES", PROJECT.parent / "baselines"))  # ..\baselines next to it
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

tiled_last_call = {"tiled": False}                                                 # set by forward_whole_or_tiled


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(img: np.ndarray, dev: torch.device) -> torch.Tensor:
    """[H, W, 3] float32 RGB in [0, 1] -> [1, 3, H, W] float32 on `dev`."""
    return torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).permute(2, 0, 1)[None].to(dev)


def to_image(t: torch.Tensor) -> np.ndarray:
    """[1, 3, H, W] -> [H, W, 3] float32 in [0, 1]."""
    return t[0].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()


def pad_to_multiple(x: torch.Tensor, m: int, mode: str = "reflect") -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad [B, C, H, W] at the bottom and right so that H and W are multiples of `m`; returns (padded, (H, W))."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    if ph == 0 and pw == 0:
        return x, (H, W)
    return F.pad(x, (0, pw, 0, ph), mode=mode), (H, W)


def crop_to(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return x[..., : hw[0], : hw[1]]


def strip_prefix(sd: dict, prefixes: tuple[str, ...] = ("module.model.", "module.", "model.")) -> dict:
    """A state dict without the DataParallel / wrapper prefixes that some checkpoints carry."""
    for p in prefixes:
        if all(k.startswith(p) for k in sd):
            return {k[len(p):]: v for k, v in sd.items()}
    return dict(sd)


def load_state(path: str | Path, keys: tuple[str, ...] = ("params", "model", "state_dict")) -> dict:
    """The state dict inside a checkpoint file, whichever of the usual keys holds it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"weights not found: {p}")
    d = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(d, dict):
        for k in keys:
            if k in d and isinstance(d[k], dict):
                return strip_prefix(d[k])
    return strip_prefix(d)


def shim_package(name: str, path: Path | None = None, **attrs: object) -> types.ModuleType:
    """Register a stand-in package `name` whose submodules are looked up in `path` (a folder of the cloned repo),
    without running the repo's own __init__ files and their imports. Attributes are set on the stand-in."""
    if name in sys.modules:
        mod = sys.modules[name]
    else:
        mod = types.ModuleType(name)
        if path is not None:
            mod.__path__ = [str(path)]                                             # a package: submodules come from here
        sys.modules[name] = mod
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or ("out of memory" in str(e).lower() and isinstance(e, RuntimeError))


def forward_whole_or_tiled(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, tile: int = 768, overlap: int = 64,
                           whole_max_pixels: int | None = None) -> torch.Tensor:
    """fn(x) for x [1, C, H, W]; on a CUDA out-of-memory error the frame is processed in overlapping tiles instead.
    Frames with more than `whole_max_pixels` pixels go straight to tiles (a failed whole-frame attempt costs time
    and leaves the card fragmented)."""
    tiled_last_call["tiled"] = False
    if whole_max_pixels is None or x.shape[-2] * x.shape[-1] <= whole_max_pixels:
        oom = False
        try:
            return fn(x)
        except Exception as e:                                                     # noqa: BLE001 - only an out-of-memory error is handled
            if not _is_oom(e):
                raise
            oom = True
        if oom:                                                                    # outside the except block: its traceback would keep the activations alive
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    tiled_last_call["tiled"] = True
    return forward_tiled(fn, x, tile, overlap)


def forward_tiled(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, tile: int = 768, overlap: int = 64, context: int | None = None) -> torch.Tensor:
    """fn on overlapping square tiles of x [1, C, H, W], blended with linear ramps across the overlaps.

    Each tile is run with `context` extra pixels around it (default `overlap`, where the frame has them) and
    cropped back, so that the network's own border handling lands outside the pixels that are kept."""
    _, _, H, W = x.shape
    tile = int(tile)
    overlap = int(min(overlap, tile // 4))
    ctx = overlap if context is None else int(context)
    step = tile - overlap
    ys = list(range(0, max(H - tile, 0) + 1, step)) if H > tile else [0]
    xs = list(range(0, max(W - tile, 0) + 1, step)) if W > tile else [0]
    if H > tile and ys[-1] + tile < H:
        ys.append(H - tile)
    if W > tile and xs[-1] + tile < W:
        xs.append(W - tile)
    out = torch.zeros_like(x)
    weight = torch.zeros((1, 1, H, W), dtype=x.dtype, device=x.device)
    ramp = torch.ones(tile, dtype=x.dtype, device=x.device)
    if overlap > 0:
        r = torch.linspace(0.0, 1.0, overlap + 2, dtype=x.dtype, device=x.device)[1:-1]
        ramp[:overlap] = r
        ramp[-overlap:] = r.flip(0)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            cy0, cx0, cy1, cx1 = max(y0 - ctx, 0), max(x0 - ctx, 0), min(y1 + ctx, H), min(x1 + ctx, W)
            res = fn(x[..., cy0:cy1, cx0:cx1])[..., y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0]
            wy = ramp[: y1 - y0].clone()
            wx = ramp[: x1 - x0].clone()
            if y0 == 0:
                wy[:overlap] = 1.0                                                 # frame borders carry full weight
            if y1 == H:
                wy[-overlap:] = 1.0
            if x0 == 0:
                wx[:overlap] = 1.0
            if x1 == W:
                wx[-overlap:] = 1.0
            w = (wy[:, None] * wx[None, :])[None, None]
            out[..., y0:y1, x0:x1] += res * w
            weight[..., y0:y1, x0:x1] += w
    return out / weight.clamp_min(1e-6)
