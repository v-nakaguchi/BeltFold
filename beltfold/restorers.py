"""Any other restoration method through the same scorers: the --restorer hook of tools/evaluate.py and tools/shape_eval.py.

A restorer is a Python file (a filled-in copy of tools/restorers/template.py, or one of the wrappers next to
it) that defines

    restore(img, blur_px) -> img            one frame in, one frame out, or
    restore_sequence(frames, blur_px) -> img   several consecutive frames in, the middle one restored
    FRAMES = 5                              (sequence restorers only) how many frames to pass, an odd number

`img` and every frame are [H, W, 3] float32 RGB in [0, 1] with the belt along x, which is how the scorers
hold a frame; `blur_px` is the blur length the method is told (a blind method ignores it). The scorers
degrade a sharp frame with a known box blur and the camera model, hand it to the restorer, and judge the
result as they judge the BeltFold network: PSNR and SSIM on the frame and on the eggs (evaluate.py), and the
silhouette errors through the line's segmenter (shape_eval.py). A video method gets a synthetic sequence:
the sharp frame translated along the belt by a fixed shift per frame, each copy blurred and degraded on its
own (translated_sequence), the frame under test in the middle.

The file is executed once per run, so a model loaded at the top level or lazily on the first call is
loaded once. Upper-case module constants (WEIGHTS, HALF, ...) are its settings; `settings` of
load_restorer overrides them before the first call (on the command line of the scorers: --restorer-set KEY=VALUE,
read by parse_settings).
"""
from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable

import numpy as np

__all__ = ["RestorerHook", "load_restorer", "parse_settings", "translated_sequence", "translate_x", "run_restorer"]


@dataclass
class RestorerHook:
    name: str                                                   # the file's stem, for tables
    frames: int                                                 # frames wanted: 1, or an odd number for a sequence method
    restore: Callable[[np.ndarray, float], np.ndarray] | None
    restore_sequence: Callable[[list[np.ndarray], float], np.ndarray] | None
    module: ModuleType

    def __call__(self, frames: list[np.ndarray], blur_px: float) -> np.ndarray:
        """The restored middle frame of `frames` (a list of length self.frames), [H, W, 3] float32 in [0, 1]."""
        if len(frames) != self.frames:
            raise ValueError(f"restorer {self.name} wants {self.frames} frame(s), got {len(frames)}")
        if self.frames == 1:
            out = self.restore(frames[0], float(blur_px))                       # type: ignore[misc]
        else:
            out = self.restore_sequence(list(frames), float(blur_px))           # type: ignore[misc]
        out = np.asarray(out)
        if out.shape != frames[0].shape:
            raise ValueError(f"restorer {self.name} returned shape {out.shape} for an input of shape {frames[0].shape}")
        return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def parse_settings(items: list[str] | None) -> dict[str, object]:
    """["ITERS=30", "TV=0.002", "TABLE=path/x.json"] -> {"ITERS": 30, "TV": 0.002, "TABLE": "path/x.json"}: integers and
    floats where the value reads as one, otherwise the text."""
    out: dict[str, object] = {}
    for item in items or []:
        key, sep, val = str(item).partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"restorer setting {item!r}: expected KEY=VALUE")
        val = val.strip()
        for cast in (int, float):
            try:
                out[key] = cast(val)
                break
            except ValueError:
                continue
        else:
            out[key] = val
    return out


def load_restorer(path: str | Path, settings: dict[str, object] | None = None) -> RestorerHook:
    """Import a restorer file (see the module docstring); `settings` overrides its upper-case constants."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"restorer file not found: {p}")
    spec = importlib.util.spec_from_file_location(f"beltfold_restorer_{p.stem}", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    single = getattr(mod, "restore", None)
    seq = getattr(mod, "restore_sequence", None)
    if not callable(single) and not callable(seq):
        raise AttributeError(f"{p} defines neither restore(img, blur_px) nor restore_sequence(frames, blur_px)")
    frames = int(getattr(mod, "FRAMES", 1 if callable(single) else 5))
    if callable(seq) and not callable(single):
        if frames < 3 or frames % 2 == 0:
            raise ValueError(f"{p}: FRAMES must be an odd number of at least 3 for a sequence restorer, got {frames}")
    else:
        frames = 1                                                               # a single-frame method, even if it also has a sequence form
    for k, v in (settings or {}).items():
        if not hasattr(mod, k):
            raise AttributeError(f"{p} has no setting {k}")
        setattr(mod, k, v)
    return RestorerHook(p.stem, frames, single if callable(single) else None, seq if callable(seq) else None, mod)


def translate_x(img: np.ndarray, dx: int) -> np.ndarray:
    """`img` [H, W, ...] moved by `dx` whole pixels along x (content moves towards +x for dx > 0), edges replicated."""
    dx = int(dx)
    if dx == 0:
        return img.copy()
    out = np.empty_like(img)
    if dx > 0:
        out[:, dx:] = img[:, :-dx]
        out[:, :dx] = img[:, :1]
    else:
        out[:, :dx] = img[:, -dx:]
        out[:, dx:] = img[:, -1:]
    return out


def translated_sequence(sharp: np.ndarray, n: int, shift_px: float) -> list[np.ndarray]:
    """`n` (odd) sharp frames of a belt moving `shift_px` per frame along x: the middle one is `sharp` itself, its
    neighbours are `sharp` moved by whole pixels (the shift rounded), edges replicated. A conveyor moves the belt and
    everything on it as one, so the translation is the whole motion; the ends of the frame are the only fiction."""
    if n < 1 or n % 2 == 0:
        raise ValueError(f"n must be odd, got {n}")
    s = int(round(float(shift_px)))
    h = n // 2
    return [translate_x(sharp, k * s) if k else sharp.copy() for k in range(-h, h + 1)]


def run_restorer(hook: RestorerHook, frames: list[np.ndarray], blur_px: float, sync: Callable[[], None] | None = None) -> tuple[np.ndarray, float]:
    """(restored middle frame, seconds taken). `sync` (torch.cuda.synchronize) makes the time honest on a GPU."""
    if sync is not None:
        sync()
    t0 = time.perf_counter()
    out = hook(frames, blur_px)
    if sync is not None:
        sync()
    return out, time.perf_counter() - t0
