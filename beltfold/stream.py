"""Per-frame restoration on a GPU, with the time of every stage measured.

`Restorer` takes one camera frame (BGR uint8, as OpenCV reads it) and the blur length of that frame,
and returns the restored frame. It is what tools/infer_video.py runs per frame and what
tools/time_pipeline.py times. On a CUDA device it

    uploads the frame (uint8, from page-locked memory) and converts it on the GPU,
    canonicalises it (FastCanonicalizer: resampling as a cached matrix product, width padded to a
        multiple of `bucket` px so that few shapes occur),
    runs the network in FP16 with channels-last tensors and cuDNN's algorithm search switched on,
    resamples back and converts to uint8 on the GPU before the download.

`legacy=True` runs the path tools/infer_video.py used before (conversion on the CPU, the antialiased
interpolation, NCHW tensors, no algorithm search, every canonical width as it comes), so that the two
can be timed against each other.

Stage times come from CUDA events recorded on the stream, so measuring them adds no synchronisation
inside a frame; the download at the end waits for the frame anyway. On a CPU wall-clock times are used.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .kinematics import Canonicalizer, FastCanonicalizer
from .model import BeltFoldConfig, BeltFoldNet, shift_x

STAGES = ("upload", "to canonical", "network", "back", "download")


class Restorer:
    def __init__(self, net: BeltFoldNet, cfg: BeltFoldConfig, belt_axis: str, device: torch.device, half: bool | None = None,
                 bucket: int = 32, legacy: bool = False) -> None:
        self.cfg, self.dev, self.legacy = cfg, device, legacy
        self.cuda = device.type == "cuda"
        self.half = self.cuda if half is None else (half and self.cuda)
        if legacy:
            self.can: Canonicalizer = Canonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y, belt_axis=belt_axis)
        else:
            self.can = FastCanonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y, belt_axis=belt_axis, bucket=bucket)
        if self.cuda:
            torch.backends.cudnn.benchmark = not legacy                     # one search per new shape, then the fastest algorithm
        net = net.eval().to(device)
        if self.half:
            net = net.half()
        if self.cuda and not legacy:
            net = net.to(memory_format=torch.channels_last)
        self.net = net
        self.state: torch.Tensor | None = None
        self.shapes_seen: set[tuple[int, ...]] = set()
        self._host: torch.Tensor | None = None                             # page-locked upload buffer

    def reset(self) -> None:
        """Forget the recurrent state (call when the belt stops)."""
        self.state = None

    @torch.inference_mode()
    def warmup(self, height: int, width: int, blur_lo: float, blur_hi: float, step: float = 0.05) -> int:
        """Run the network once on every canonical shape that blur lengths from blur_lo to blur_hi px give for frames of
        height x width px, before the first real frame. cuDNN's algorithm search (current path) then happens here
        instead of on a live frame, where it costs tens of milliseconds per new shape. Returns the number of new shapes."""
        x = torch.zeros(1, 3, height, width, device=self.dev, dtype=torch.float16 if self.half and not self.legacy else torch.float32)
        n = 0
        for ell in np.arange(blur_lo, blur_hi + 1e-9, step):
            c, meta = self.can.to_canonical(x, float(ell))
            if self.legacy:
                c = c.half() if self.half else c
            elif self.cuda:
                c = c.contiguous(memory_format=torch.channels_last)
            if tuple(c.shape) in self.shapes_seen:
                continue
            self.shapes_seen.add(tuple(c.shape))
            n += 1
            y = self.net(c)["out"]
            self.can.from_canonical((y.float() if self.legacy else y).clamp(0, 1), meta)
        if self.cuda:
            torch.cuda.synchronize(self.dev)
        return n

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray, ell: float, shift: float = 0.0) -> tuple[np.ndarray, dict[str, float], bool]:
        """bgr [H, W, 3] uint8 -> (restored [H, W, 3] uint8, stage times in ms, whether the canonical shape was new).

        `shift` (px per frame along the belt) is only used by a recurrent network, to carry its state."""
        if self.cuda:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES) + 1)]
            mark = lambda i: ev[i].record()                                 # noqa: E731
        else:
            wall = [0.0] * (len(STAGES) + 1)

            def mark(i: int) -> None:
                wall[i] = time.perf_counter()
        mark(0)
        if self.legacy:                                                     # the former path of tools/infer_video.py
            x = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1)[None].to(self.dev)
            x = (x.half() if self.half else x.float()) / 255.0
        else:
            if self.cuda:
                if self._host is None or tuple(self._host.shape) != bgr.shape:
                    self._host = torch.empty(bgr.shape, dtype=torch.uint8).pin_memory()
                self._host.numpy()[...] = bgr
                g = self._host.to(self.dev, non_blocking=True)
            else:
                g = torch.from_numpy(np.ascontiguousarray(bgr))
            x = g.permute(2, 0, 1).flip(0)[None]                           # [1, 3, H, W] RGB
            x = x.to(torch.float16 if self.half else torch.float32) / 255.0
        mark(1)
        c, meta = self.can.to_canonical(x.float() if self.legacy else x, ell)
        if self.legacy:
            c = c.half() if self.half else c
        elif self.cuda:
            c = c.contiguous(memory_format=torch.channels_last)
        new_shape = tuple(c.shape) not in self.shapes_seen
        self.shapes_seen.add(tuple(c.shape))
        mark(2)
        cfg = self.cfg
        if cfg.recurrent and self.state is not None and self.state.shape[-1] == c.shape[-1] // cfg.fold_x:
            o = self.net(c, shift_x(self.state, shift * meta.scale_x / cfg.fold_x))   # the state travels with the belt
        else:
            o = self.net(c)
        self.state = o["state"] if cfg.recurrent else None
        mark(3)
        y = o["out"].float().clamp(0, 1) if self.legacy else o["out"].clamp(0, 1)
        y = self.can.from_canonical(y, meta)
        mark(4)
        if self.legacy:
            out = (y[0].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8)
        else:
            out = (y[0].flip(0).permute(1, 2, 0).float() * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
        mark(5)
        if self.cuda:
            ev[-1].synchronize()
            times = {s: float(ev[i].elapsed_time(ev[i + 1])) for i, s in enumerate(STAGES)}
        else:
            times = {s: 1000.0 * (wall[i + 1] - wall[i]) for i, s in enumerate(STAGES)}
        return np.ascontiguousarray(out), times, new_shape


def summarise(records: list[dict[str, float]]) -> dict[str, float]:
    """Median of every stage, and of their sum, over the frames given."""
    if not records:
        return {}
    out = {s: float(np.median([r[s] for r in records])) for s in STAGES}
    out["total"] = float(np.median([sum(r[s] for s in STAGES) for r in records]))
    return out
