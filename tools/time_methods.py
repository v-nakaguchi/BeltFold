"""Time per frame of every restoration method under one protocol, in FP32 and in FP16, on a frame of your line.

    python tools/time_methods.py --sharp-dir tools/data/cv_v2/fold4/test --belt-axis y --blur 9.5 4.4 6 --ckpt runs/cv2_beltfold_4/ckpt.pt --restorer tools/restorers/wiener.py tools/restorers/rl.py tools/restorers/nafnet.py tools/restorers/deblurganv2.py tools/restorers/estrnn.py tools/restorers/fftformer.py --segmenter tools/my_segmenter.py --out experiments/results/rev1/time_v2_main.json

(One line.) The first image of --sharp-dir is blurred along the belt by the first --blur length and passed through
the camera model (tools/evaluate.py: degrade). Every method then restores that one frame, and two times are measured
for it, each in FP32 and, where the method offers it, in FP16:

    gpu    the restoration alone: the frame is already on the device and the result stays there. The wall clock
           runs from the call to the end of torch.cuda.synchronize(), so the whole computation is inside it and
           nothing else is: no copy from or to the host memory. This is the number that compares methods.
    call   the method as the scorers call it: a frame in host memory in, the restored frame in host memory out
           (upload, restoration, download), synchronised likewise. The wrappers of the other methods move
           float32 frames from pageable memory; the BeltFold production path (beltfold.stream.Restorer) moves 8-bit
           frames from page-locked memory. This is what one process pays per frame as the code stands.

Each time is the median of --repeats calls made back to back after --warmup calls that are not counted (cuDNN picks
its algorithms on the first calls of a shape; a method loads its model on a call before those). A method whose call
takes longer than 2 s is timed with one warm-up call and three repeats. Minimum, maximum and the repeats are written
too.

--restorer-set KEY=VALUE passes a setting to the --restorer files that have it, as on the scorers (the classical
methods take their fitted settings from TABLE=<fold>/classical.json, which fixes the number of iterations).

BeltFold is timed at every --blur length, because its canonical frame, and with it its cost, depends on the blur:
at the canonical length (--L-star of the checkpoint, 6 px here) the frame is not resampled at all, so that row is
the time of the same network without the resampling. The other methods are timed at the first length only (their
cost does not depend on it, or only through the length of a filter).

For the methods that run in both precisions the two outputs are compared (PSNR of the FP16 result against the FP32
result on the whole frame, and whether every value is finite): a time in FP16 means something only if the output is
the same picture. With --segmenter the line's segmenter is timed as the scorers call it (FP32, and FP16 if the file
offers HALF), and the belt shift measurement (reduction to 640 px on the CPU, phase correlation on the device) on
the same frame against a shifted copy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.gpu_shift import GpuShift  # noqa: E402
from beltfold.imfile import check_roi, imread  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.restorers import load_restorer, parse_settings  # noqa: E402
from beltfold.shape import load_segmenter  # noqa: E402
from beltfold.stream import Restorer  # noqa: E402
from evaluate import IMG_EXT, degrade  # noqa: E402
from infer_video import reduced_linear  # noqa: E402

SLOW_S = 2.0                                               # a first call longer than this: one warm-up call, three repeats


def stats(t: list[float]) -> dict:
    a = np.asarray(t, np.float64)
    return {"median_ms": float(np.median(a)), "min_ms": float(a.min()), "max_ms": float(a.max()), "mean_ms": float(a.mean()),
            "repeats": int(len(a))}


def timed(fn, warmup: int, repeats: int, sync) -> dict:
    """Median wall-clock time of fn() in ms, synchronised after every call; a slow method gets fewer calls."""
    if sync:
        sync()
    t0 = time.perf_counter()
    fn()
    if sync:
        sync()
    first = time.perf_counter() - t0
    if first > SLOW_S:
        warmup, repeats = 0, 3                                                    # the call just made was the warm-up
    else:
        warmup = max(warmup - 1, 0)
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        t.append((time.perf_counter() - t0) * 1000.0)
    out = stats(t)
    out["first_call_ms"] = 1000.0 * first
    return out


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


class OnDevice:
    """Runs a wrapper's own restore function with the frame already on the device and the result left there.

    The wrappers of tools/restorers upload with `to_tensor` and download with `to_image` (tools/restorers/_common.py).
    Here the module's `to_tensor` hands back a tensor uploaded once before the timing, and its `to_image` returns a
    placeholder without touching the result, so that the timed call holds the method's computation on the device and
    nothing else. The caller synchronises after the call, which waits for that computation to finish."""

    def __init__(self, hook) -> None:
        self.hook, self.mod = hook, hook.module
        if not hasattr(self.mod, "to_tensor") or not hasattr(self.mod, "to_image"):
            raise AttributeError(f"{hook.name}: the wrapper does not use to_tensor and to_image")
        self._real_in, self._real_out = self.mod.to_tensor, self.mod.to_image
        self._cache: dict[tuple, torch.Tensor] = {}
        self._dummy = np.zeros((1, 1, 3), np.float32)

    def _key(self, img: np.ndarray) -> tuple:
        return (img.__array_interface__["data"][0], img.shape, img.strides)

    def _to_tensor(self, img: np.ndarray, dev: torch.device) -> torch.Tensor:
        k = self._key(img)
        if k not in self._cache:
            self._cache[k] = self._real_in(img, dev)
        return self._cache[k]

    def __enter__(self) -> "OnDevice":
        self.mod.to_tensor = self._to_tensor
        self.mod.to_image = lambda t: self._dummy
        return self

    def __exit__(self, *exc) -> None:
        self.mod.to_tensor, self.mod.to_image = self._real_in, self._real_out
        self._cache.clear()

    def __call__(self, frames: list[np.ndarray], blur: float) -> None:
        if self.hook.frames == 1:
            self.mod.restore(frames[0], float(blur))
        else:
            self.mod.restore_sequence(list(frames), float(blur))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sharp-dir", required=True, help="the frame timed is the first image of this folder")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--blur", type=float, nargs="+", default=[9.5],
                    help="blur lengths (px): the frame is degraded with the first, which the other methods are told; BeltFold is timed at each")
    ap.add_argument("--ckpt", default=None, help="BeltFold checkpoint (timed through the production path)")
    ap.add_argument("--restorer", nargs="*", default=[], metavar="FILE")
    ap.add_argument("--restorer-set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting for the --restorer files that have it (as on the scorers), e.g. TABLE=tools/data/cv_v2/fold4/classical.json; may be repeated")
    ap.add_argument("--segmenter", default=None, help="time the line's segmenter too (tools/my_segmenter.py)")
    ap.add_argument("--tag", default="", help="a word added to the names of the --restorer rows (told, blind, ...)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    files = sorted(p for p in Path(args.sharp_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {args.sharp_dir}")
    bgr = imread(files[0], cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"cannot read {files[0]}")
    roi = check_roi(args.roi, bgr.shape[1], bgr.shape[0])
    if roi is not None:
        bgr = np.ascontiguousarray(bgr[roi[1] : roi[3], roi[0] : roi[2]])
    H, W = bgr.shape[:2]
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else None
    blur0 = float(args.blur[0])
    sharp_x = bgr[..., ::-1].astype(np.float32) / 255.0
    if args.belt_axis == "y":
        sharp_x = np.ascontiguousarray(np.rot90(sharp_x, 1))
    blur_x = np.ascontiguousarray(degrade(sharp_x, blur0, np.random.default_rng(0), False), dtype=np.float32)   # belt along x, as the wrappers want it
    blur_native = np.rot90(blur_x, -1) if args.belt_axis == "y" else blur_x
    blur_bgr = np.ascontiguousarray((np.clip(blur_native, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
    where = torch.cuda.get_device_name(0) if cuda else "CPU"
    print(f"frame {files[0].name}: {W}x{H} px, degraded with a blur of {blur0:g} px, {where}; torch {torch.__version__}"
          + (f", cuDNN {torch.backends.cudnn.version()}" if cuda else "") + f"; median of {args.repeats} back-to-back calls after {args.warmup} warm-up calls")
    if not cuda:
        print("WARNING: no CUDA device; these CPU times say nothing about the GPU pipeline (FP16 is not used on a CPU).")
    rows: dict[str, dict] = {}
    extra = parse_settings(args.restorer_set)

    def show(name: str, prec: str, r: dict) -> None:
        g, c = r.get("gpu"), r.get("call")
        cell = lambda d: "-" if not d else f"{d['median_ms']:9.2f} ms ({d['min_ms']:.2f} to {d['max_ms']:.2f}, n {d['repeats']})"   # noqa: E731
        extra = f"   {r['note']}" if r.get("note") else ""
        print(f"  {name:34s} {prec:5s} gpu {cell(g):>38s} | call {cell(c):>38s}{extra}", flush=True)

    # ---- BeltFold through the production path, at every blur length
    if args.ckpt:
        outs: dict[tuple[str, float], np.ndarray] = {}
        for half in ((False, True) if cuda else (False,)):
            prec = "FP16" if half else "FP32"
            cfg, net = load_checkpoint(args.ckpt)
            restorer = Restorer(net, cfg, args.belt_axis, dev, half=half)
            dtype = torch.float16 if restorer.half else torch.float32
            x8 = torch.from_numpy(blur_bgr).to(dev)                                # [H, W, 3] uint8 on the device, uploaded once
            for ell in args.blur:
                ell = float(ell)

                @torch.inference_mode()
                def on_device(ell=ell):
                    x = x8.permute(2, 0, 1).flip(0)[None].to(dtype) / 255.0        # [1, 3, H, W] RGB, converted on the device as in production
                    c, meta = restorer.can.to_canonical(x, ell)
                    if cuda:
                        c = c.contiguous(memory_format=torch.channels_last)
                    y = restorer.can.from_canonical(restorer.net(c)["out"].clamp(0, 1), meta)
                    return (y[0].flip(0).permute(1, 2, 0).float() * 255.0 + 0.5).clamp(0, 255).to(torch.uint8), tuple(c.shape)

                _, shape = on_device()
                r = {"gpu": timed(on_device, args.warmup, args.repeats, sync),
                     "call": timed(lambda ell=ell: restorer(blur_bgr, ell, 2.0 * ell), args.warmup, args.repeats, sync),
                     "canonical_shape": list(shape), "resampled": bool(abs(ell - cfg.L_star) > 1e-6),
                     "note": f"canonical frame {shape[-1]}x{shape[-2]} px" + ("" if abs(ell - cfg.L_star) > 1e-6 else " (no resampling: the network alone)")}
                out, _, _ = restorer(blur_bgr, ell, 2.0 * ell)
                outs[(prec, ell)] = out.astype(np.float32) / 255.0
                name = f"BeltFold, blur {ell:g} px"
                rows.setdefault(name, {})[prec] = r
                show(name, prec, r)
            del restorer, net, x8
            if cuda:
                torch.cuda.empty_cache()
        for ell in args.blur:
            a, b = outs.get(("FP32", float(ell))), outs.get(("FP16", float(ell)))
            if a is not None and b is not None:
                rows[f"BeltFold, blur {float(ell):g} px"]["fp16_vs_fp32_psnr_db"] = psnr(a, b)

    # ---- the other methods, through their wrappers
    for f in args.restorer:
        stem = Path(f).stem
        name = f"{stem} ({args.tag})" if args.tag else stem
        outs2: dict[str, np.ndarray] = {}
        for half in ((False, True) if cuda else (False,)):
            prec = "FP16" if half else "FP32"
            hook = load_restorer(f)                                                # a fresh copy of the file: its model is loaded on the first call
            if hasattr(hook.module, "HALF"):
                hook.module.HALF = half
            elif half:                                                             # the wrapper has no HALF setting: one precision only
                continue
            applied = {k: v for k, v in extra.items() if hasattr(hook.module, k)}
            for k, v in applied.items():
                setattr(hook.module, k, v)
            frames = [blur_x] if hook.frames == 1 else [blur_x] * hook.frames
            r: dict = {"settings": {k: str(v) for k, v in applied.items()}} if applied else {}
            try:
                hook(frames, blur0)                                                # loads the model on the first call; not timed
                r["call"] = timed(lambda: hook(frames, blur0), args.warmup, args.repeats, sync)
                out = hook(frames, blur0)
                outs2[prec] = out
                r["finite"] = bool(np.isfinite(out).all())
                r["psnr_vs_input_db"] = psnr(out, blur_x)
                try:
                    with OnDevice(hook) as od:
                        r["gpu"] = timed(lambda: od(frames, blur0), args.warmup, args.repeats, sync)
                    del od
                except Exception as e:                                             # noqa: BLE001 - the host-to-host time stands
                    r["gpu_error"] = f"{type(e).__name__}: {str(e)[:160]}"
                common = sys.modules.get("_common")
                tiled = bool(getattr(common, "tiled_last_call", {}).get("tiled", False))
                r["note"] = ", ".join(n for n in (f"{hook.frames} frames in" if hook.frames > 1 else "", "in tiles" if tiled else "",
                                                  "" if r["finite"] else "OUTPUT NOT FINITE") if n)
            except Exception as e:                                                 # noqa: BLE001 - a method that fails is reported, not fatal
                r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"  {name:34s} {prec:5s} failed: {r['error']}", flush=True)
            rows.setdefault(name, {})[prec] = r
            if "call" in r:
                show(name, prec, r)
            del hook
            if cuda:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        if "FP32" in outs2 and "FP16" in outs2:
            rows[name]["fp16_vs_fp32_psnr_db"] = psnr(outs2["FP32"], outs2["FP16"])
            print(f"  {name:34s}       FP16 output against FP32 output: {rows[name]['fp16_vs_fp32_psnr_db']:.1f} dB", flush=True)

    # ---- the segmenter and the shift measurement, as the loop calls them
    if args.segmenter:
        for half in ((False, True) if cuda else (False,)):
            prec = "FP16" if half else "FP32"
            try:
                seg = load_segmenter(args.segmenter, {"HALF": half})
                n_eggs = len(seg(blur_bgr))
                r = {"call": timed(lambda: seg(blur_bgr), args.warmup, args.repeats, sync), "note": f"{n_eggs} masks"}
                rows.setdefault("segmenter", {})[prec] = r
                show("segmenter", prec, r)
            except Exception as e:                                                 # noqa: BLE001
                rows.setdefault("segmenter", {})[prec] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                print(f"  {'segmenter':34s} {prec:5s} failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
    gs = GpuShift(dev)
    moved = np.ascontiguousarray(np.roll(blur_bgr, 20, axis=0 if args.belt_axis == "y" else 1))
    pair = [blur_bgr, moved]
    state = {"i": 0}

    def shift_once() -> None:
        small, _ = reduced_linear(pair[state["i"] % 2])
        state["i"] += 1
        gs(small, min_shift=1.0)

    def reduce_once() -> None:
        reduced_linear(blur_bgr)

    rows["belt shift (reduction on the CPU and phase correlation on the device)"] = {"FP32": {"call": timed(shift_once, args.warmup, args.repeats, sync)}}
    rows["reduction to 640 px alone (CPU)"] = {"FP32": {"call": timed(reduce_once, args.warmup, args.repeats, None)}}
    for k in ("belt shift (reduction on the CPU and phase correlation on the device)", "reduction to 640 px alone (CPU)"):
        print(f"  {k:60s} {rows[k]['FP32']['call']['median_ms']:8.2f} ms", flush=True)
    print("gpu: the restoration alone, frame and result on the device; call: host memory in, host memory out. Both wall clock, "
          "synchronised after every call.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"frame": files[0].name, "width": W, "height": H, "blur": [float(b) for b in args.blur],
                                              "device": where, "torch": torch.__version__, "cudnn": torch.backends.cudnn.version() if cuda else None,
                                              "cudnn_benchmark": bool(torch.backends.cudnn.benchmark), "warmup": args.warmup, "repeats": args.repeats,
                                              "tag": args.tag, "rows": rows}, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
