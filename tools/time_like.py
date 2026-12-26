"""Like for like: every method timed in one process, with the cuDNN autotuner on for all of them, each network in the
memory layout of its own code and in the channels-last layout.

    python tools/time_like.py --sharp-dir tools/data/cv_v2/fold4/test --belt-axis y --blur 9.5 4.4 6 --ckpt runs/cv2_beltfold_4/ckpt.pt --method told=tools/restorers/blind_net.py,WEIGHTS=runs/cv2_told_4/ckpt.pt nafnet32=tools/restorers/nafnet.py --segmenter tools/my_segmenter.py --out experiments/results/rev1/time_like_v2.json

(One line.) tools/time_methods.py times BeltFold through its production path (beltfold.stream.Restorer), which switches
the cuDNN autotuner on and holds the network in the channels-last layout, and every other method through its wrapper as
the wrapper is: in the layout of its own code (channels first), and with the autotuner on only when the same process
had built the BeltFold path before. This tool removes both differences, so that a ratio between two times is a ratio
between two methods and not between two settings:

    the autotuner (torch.backends.cudnn.benchmark) is on from the start, for every method;
    every network is timed twice, as its code holds it ("own layout") and after its weights and its input were
    converted to channels-last ("channels last"); BeltFold is timed in channels-last (its production path) and in
    channels-first.

Only the restoration alone is timed, the 'gpu' time of tools/time_methods.py: the frame is already on the device and the
result stays there, the wall clock runs to the end of torch.cuda.synchronize(), and the time is the median of --repeats
back-to-back calls after --warmup calls. The frame is the one tools/time_methods.py uses (the first image of --sharp-dir,
blurred by the first --blur length and passed through the camera model). After each timing the method is called once
more in the ordinary way, and the output is checked: finite, and for channels-last the same picture as in its own layout.

--method NAME=FILE[,KEY=VALUE ...] names a row and gives the wrapper file with its settings (as --restorer-set on the
scorers); the same file may be given under several names with different weights. A wrapper without a network of its own
(the classical filters) is timed in its own layout only. With --segmenter the line's segmenter is timed too, and the belt
shift measurement always, as the reference of the session.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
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
from time_methods import OnDevice, psnr, timed  # noqa: E402

OWN, LAST, FIRST = "own layout", "channels last", "channels first"


class OnDeviceLayout(OnDevice):
    """OnDevice of tools/time_methods.py, with the cached input frame in channels-last when asked."""

    def __init__(self, hook, channels_last: bool) -> None:
        super().__init__(hook)
        self.channels_last = channels_last

    def _to_tensor(self, img: np.ndarray, dev: torch.device) -> torch.Tensor:
        k = self._key(img)
        if k not in self._cache:
            t = self._real_in(img, dev)                                           # [1, 3, H, W]
            if self.channels_last and t.dim() == 4:
                t = t.contiguous(memory_format=torch.channels_last)
            self._cache[k] = t
        return self._cache[k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sharp-dir", required=True, help="the frame timed is the first image of this folder")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--blur", type=float, nargs="+", default=[9.5],
                    help="blur lengths (px): the frame is degraded with the first, which the other methods are told; BeltFold is timed at each")
    ap.add_argument("--ckpt", default=None, help="BeltFold checkpoint")
    ap.add_argument("--method", nargs="*", default=[], metavar="NAME=FILE[,KEY=VALUE...]", help="a row: its name, the wrapper file and its settings")
    ap.add_argument("--segmenter", default=None, help="time the line's segmenter too (tools/my_segmenter.py)")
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
    if cuda:
        torch.backends.cudnn.benchmark = True                                     # the autotuner, for every method alike
    precisions = (False, True) if cuda else (False,)
    blur0 = float(args.blur[0])
    sharp_x = bgr[..., ::-1].astype(np.float32) / 255.0
    if args.belt_axis == "y":
        sharp_x = np.ascontiguousarray(np.rot90(sharp_x, 1))
    blur_x = np.ascontiguousarray(degrade(sharp_x, blur0, np.random.default_rng(0), False), dtype=np.float32)   # belt along x, as the wrappers want it
    blur_native = np.rot90(blur_x, -1) if args.belt_axis == "y" else blur_x
    blur_bgr = np.ascontiguousarray((np.clip(blur_native, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
    where = torch.cuda.get_device_name(0) if cuda else "CPU"
    print(f"frame {files[0].name}: {W}x{H} px, degraded with a blur of {blur0:g} px, {where}; torch {torch.__version__}"
          + (f", cuDNN {torch.backends.cudnn.version()}, autotuner on" if cuda else "")
          + f"; median of {args.repeats} back-to-back calls after {args.warmup} warm-up calls, restoration alone (frame and result on the device)")
    if not cuda:
        print("WARNING: no CUDA device; these CPU times say nothing about the GPU pipeline (FP16 is not used on a CPU).")
    rows: dict[str, dict] = {}

    def show(name: str, prec: str, layout: str, r: dict) -> None:
        g = r.get("gpu")
        cell = "-" if not g else f"{g['median_ms']:9.2f} ms ({g['min_ms']:.2f} to {g['max_ms']:.2f}, n {g['repeats']})"
        note = f"   {r['note']}" if r.get("note") else ""
        print(f"  {name:28s} {prec:5s} {layout:15s} {cell}{note}", flush=True)

    def free() -> None:
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    # ---- BeltFold: its production path (channels last), then the same network and frame in channels first
    if args.ckpt:
        for half in precisions:
            prec = "FP16" if half else "FP32"
            cfg, net = load_checkpoint(args.ckpt)
            restorer = Restorer(net, cfg, args.belt_axis, dev, half=half)
            dtype = torch.float16 if restorer.half else torch.float32
            x8 = torch.from_numpy(blur_bgr).to(dev)                                # [H, W, 3] uint8 on the device, uploaded once
            ref: dict[float, torch.Tensor] = {}
            for layout in (LAST, FIRST):
                last = layout == LAST
                restorer.net = restorer.net.to(memory_format=torch.channels_last if last else torch.contiguous_format)
                for ell in args.blur:
                    ell = float(ell)

                    @torch.inference_mode()
                    def on_device(ell=ell, last=last):
                        x = x8.permute(2, 0, 1).flip(0)[None].to(dtype) / 255.0    # [1, 3, H, W] RGB, converted on the device as in production
                        c, meta = restorer.can.to_canonical(x, ell)
                        c = c.contiguous(memory_format=torch.channels_last) if last else c.contiguous()
                        y = restorer.can.from_canonical(restorer.net(c)["out"].clamp(0, 1), meta)
                        return (y[0].flip(0).permute(1, 2, 0).float() * 255.0 + 0.5).clamp(0, 255).to(torch.uint8), tuple(c.shape)

                    out, shape = on_device()
                    r = {"gpu": timed(on_device, args.warmup, args.repeats, sync), "canonical_shape": list(shape),
                         "finite": bool(torch.isfinite(out.float()).all())}
                    if last:
                        ref[ell] = out
                    else:                                                          # the same picture in both layouts, to rounding
                        r["max_difference_from_channels_last"] = int((out.int() - ref[ell].int()).abs().max())
                    r["note"] = f"canonical frame {shape[-1]}x{shape[-2]} px" + ("" if abs(ell - cfg.L_star) > 1e-6 else " (no resampling: the network alone)")
                    name = f"BeltFold, blur {ell:g} px"
                    rows.setdefault(name, {}).setdefault(prec, {})[layout] = r
                    show(name, prec, layout, r)
            del restorer, net, x8, ref
            free()

    # ---- the other methods, through their wrappers
    for spec in args.method:
        name, sep, rest = spec.partition("=")
        parts = rest.split(",")
        if not sep or not name or not parts[0]:
            sys.exit(f"--method {spec!r}: expected NAME=FILE[,KEY=VALUE...]")
        file, settings = parts[0], parse_settings(parts[1:])
        for half in precisions:
            prec = "FP16" if half else "FP32"
            ref_out: np.ndarray | None = None
            for layout in (OWN, LAST):
                r: dict = {}
                try:
                    hook = load_restorer(file, settings)                           # a fresh copy of the file: its model is loaded on the first call
                    if hasattr(hook.module, "HALF"):
                        hook.module.HALF = half
                    elif half:                                                     # the wrapper has no HALF setting: one precision only
                        del hook
                        break
                    frames = [blur_x] if hook.frames == 1 else [blur_x] * hook.frames
                    hook(frames, blur0)                                            # loads the model; not timed
                    if layout == LAST:
                        net = getattr(hook.module, "_net", None)
                        if not isinstance(net, torch.nn.Module):                   # a method without a network of its own: nothing to convert
                            del hook
                            break
                        hook.module._net = net.to(memory_format=torch.channels_last)
                    with OnDeviceLayout(hook, layout == LAST) as od:
                        r["gpu"] = timed(lambda: od(frames, blur0), args.warmup, args.repeats, sync)
                    del od
                    out = hook(frames, blur0)                                      # the ordinary call, in the same layout: is the output the same picture?
                    r["finite"] = bool(np.isfinite(out).all())
                    r["psnr_vs_input_db"] = psnr(out, blur_x)
                    if layout == OWN:
                        ref_out = out
                    elif ref_out is not None:
                        r["psnr_vs_own_layout_db"] = psnr(out, ref_out)
                    r["note"] = ", ".join(n for n in (f"{hook.frames} frames in" if hook.frames > 1 else "", "" if r["finite"] else "OUTPUT NOT FINITE",
                                                      f"{r['psnr_vs_own_layout_db']:.0f} dB against its own layout" if "psnr_vs_own_layout_db" in r else "") if n)
                    del hook
                except Exception as e:                                             # noqa: BLE001 - a method that fails is reported, not fatal
                    r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    print(f"  {name:28s} {prec:5s} {layout:15s} failed: {r['error']}", flush=True)
                rows.setdefault(name, {}).setdefault(prec, {})[layout] = r
                if "gpu" in r:
                    show(name, prec, layout, r)
                free()

    # ---- the segmenter and the shift measurement: the reference of the session
    if args.segmenter:
        for half in precisions:
            prec = "FP16" if half else "FP32"
            try:
                seg = load_segmenter(args.segmenter, {"HALF": half})
                n_eggs = len(seg(blur_bgr))
                r = {"call": timed(lambda: seg(blur_bgr), args.warmup, args.repeats, sync), "note": f"{n_eggs} masks"}
                rows.setdefault("segmenter", {})[prec] = r
                print(f"  {'segmenter (whole call)':28s} {prec:5s} {'':15s} {r['call']['median_ms']:9.2f} ms ({r['call']['min_ms']:.2f} to {r['call']['max_ms']:.2f})   {r['note']}",
                      flush=True)
            except Exception as e:                                                 # noqa: BLE001
                rows.setdefault("segmenter", {})[prec] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                print(f"  {'segmenter':28s} {prec:5s} failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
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

    SHIFT, REDUCE = "belt shift (reduction on the CPU and phase correlation on the device)", "reduction to 640 px alone (CPU)"
    rows[SHIFT] = {"FP32": {"call": timed(shift_once, args.warmup, args.repeats, sync)}}
    rows[REDUCE] = {"FP32": {"call": timed(reduce_once, args.warmup, args.repeats, None)}}
    for k in (SHIFT, REDUCE):
        print(f"  {k:60s} {rows[k]['FP32']['call']['median_ms']:8.2f} ms", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"frame": files[0].name, "width": W, "height": H, "blur": [float(b) for b in args.blur], "device": where,
                                              "torch": torch.__version__, "cudnn": torch.backends.cudnn.version() if cuda else None,
                                              "cudnn_benchmark": bool(torch.backends.cudnn.benchmark), "warmup": args.warmup, "repeats": args.repeats,
                                              "time": "restoration alone: frame and result on the device, wall clock to the end of the synchronisation",
                                              "rows": rows}, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
