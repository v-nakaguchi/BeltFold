"""One timing harness for every method: milliseconds per frame, back to back on the GPU, on a frame of your line.

    python tools/time_restorers.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 9.5 --ckpt runs/final_1/ckpt.pt --restorer tools/restorers/rl.py tools/restorers/nafnet.py tools/restorers/deblurganv2.py tools/restorers/fftformer.py tools/restorers/estrnn.py --segmenter tools/my_segmenter.py --out experiments/results/time_restorers_v2.json

tools/evaluate.py prints a time per frame too, but there the calls are separated by the Wiener sweep and
the scoring, so the GPU clocks down between them (README, "Time per frame in the pipeline": idle clocks
make a step 10 times slower). Here every method runs --warmup calls and then --repeats calls with nothing
in between, CUDA-synchronised, and the median is reported, which is the number a latency table should
carry. The BeltFold network runs through the production path (beltfold.stream.Restorer: FP16, the fast
canonicaliser; the shift measurement is not included, it is 1 ms on the GPU). The Wiener filter of the
scorers is timed as well, and with --segmenter the line's segmenter (FP32, and FP16 if the model offers
it), so that the whole per-frame budget of the line can be read off one table.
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
from beltfold.baselines import wiener_fft  # noqa: E402
from beltfold.imfile import check_roi, imread  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.restorers import load_restorer  # noqa: E402
from beltfold.shape import load_segmenter  # noqa: E402
from beltfold.stream import Restorer  # noqa: E402
from evaluate import IMG_EXT, degrade  # noqa: E402


def timed(fn, warmup: int, repeats: int, sync) -> dict:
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
    a = np.array(t)
    return {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "min_ms": float(a.min()), "max_ms": float(a.max()), "repeats": repeats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sharp-dir", required=True, help="the frame timed is the first image of this folder")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--blur", type=float, default=9.5, help="blur length the frame is degraded with and the methods are told")
    ap.add_argument("--ckpt", default=None, help="BeltFold checkpoint (production path)")
    ap.add_argument("--restorer", nargs="*", default=[], metavar="FILE")
    ap.add_argument("--segmenter", default=None, help="time the line's segmenter too (tools/my_segmenter.py)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    files = sorted(p for p in Path(args.sharp_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {args.sharp_dir}")
    bgr = imread(files[0], cv2.IMREAD_COLOR)
    roi = check_roi(args.roi, bgr.shape[1], bgr.shape[0])
    if roi is not None:
        bgr = np.ascontiguousarray(bgr[roi[1] : roi[3], roi[0] : roi[2]])
    H, W = bgr.shape[:2]
    dev = torch.device(args.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else None
    sharp_x = bgr[..., ::-1].astype(np.float32) / 255.0
    if args.belt_axis == "y":
        sharp_x = np.ascontiguousarray(np.rot90(sharp_x, 1))
    blur_x = degrade(sharp_x, args.blur, np.random.default_rng(0), False)                   # belt along x, as the hooks want it
    blur_native = np.rot90(blur_x, -1) if args.belt_axis == "y" else blur_x
    blur_bgr = np.ascontiguousarray((np.clip(blur_native, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
    where = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"frame {files[0].name}: {W}x{H} px, blur {args.blur:g} px, {where}; median of {args.repeats} calls after {args.warmup} warm-up calls")
    rows: dict[str, dict] = {}

    def report(name: str, r: dict, note: str = "") -> None:
        rows[name] = {**r, "note": note}
        print(f"  {name:28s} {r['median_ms']:9.1f} ms   (mean {r['mean_ms']:.1f}, min {r['min_ms']:.1f}, max {r['max_ms']:.1f}){'  ' + note if note else ''}", flush=True)

    if args.ckpt:
        cfg, net = load_checkpoint(args.ckpt)
        restorer = Restorer(net, cfg, args.belt_axis, dev)
        restorer.warmup(H, W, args.blur, args.blur)
        report("BeltFold (production path)", timed(lambda: restorer(blur_bgr, args.blur, 2.0 * args.blur), args.warmup, args.repeats, sync),
               f"preset width {cfg.width}, {cfg.n_blocks} blocks, FP16" if dev.type == "cuda" else "FP32 on the CPU")
    x = torch.from_numpy(np.ascontiguousarray(blur_x)).permute(2, 0, 1)[None].to(dev)
    report("Wiener filter (FFT, one setting)", timed(lambda: wiener_fft(x ** 2.2, args.blur, 0.002, 3.0).clamp(0, 1) ** (1 / 2.2), args.warmup, args.repeats, sync),
           "linear light, prior 3, strength 0.002")
    for f in args.restorer:
        hook = load_restorer(f)
        frames = [blur_x] if hook.frames == 1 else [blur_x] * hook.frames
        try:
            r = timed(lambda: hook(frames, args.blur), args.warmup, args.repeats, sync)
        except Exception as e:                                                             # noqa: BLE001 - a method that fails is reported, not fatal
            print(f"  {hook.name:28s} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            rows[hook.name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        common = sys.modules.get("_common")
        tiled = bool(getattr(common, "tiled_last_call", {}).get("tiled", False))
        report(hook.name, r, f"{hook.frames} frames in" if hook.frames > 1 else ("tiled" if tiled else ""))
    if args.segmenter:
        seg = load_segmenter(args.segmenter)
        report("segmenter (as configured)", timed(lambda: seg(blur_bgr), args.warmup, args.repeats, sync))
        try:
            seg16 = load_segmenter(args.segmenter, {"HALF": True})
            report("segmenter, HALF", timed(lambda: seg16(blur_bgr), args.warmup, args.repeats, sync), "FP16 where the model offers it")
        except AttributeError:
            pass
    print("Median milliseconds per frame, back to back (GPU clocks up), restoration only: the shift measurement adds about 1 ms on the GPU.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"frame": files[0].name, "width": W, "height": H, "blur": args.blur, "device": where,
                                              "warmup": args.warmup, "repeats": args.repeats, "rows": rows}, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
