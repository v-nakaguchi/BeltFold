"""Honest latency benchmark on your GPU.

Published "real-time" deblurring numbers are often wrong because CUDA calls are asynchronous and were
timed without synchronisation. This script synchronises before and after every forward pass, discards
warm-up iterations and reports the median.

    python tools/benchmark.py                               # BeltFold S / M / L at 1080p, FP16
    python tools/benchmark.py --height 720 --width 1280 --models M nafnet nafnet32
    python tools/benchmark.py --height 1080 --width 1920 --belt-axis y --blur 9.5 --L-star 12
    python tools/benchmark.py --no-fp16 --compile

The network sees the canonical frame: the camera frame, turned so that the belt runs along its width,
and resampled along the belt by L* / blur length. Give --blur, --L-star and --belt-axis and the size is
worked out from the camera frame; without them --height and --width are taken as the canonical frame
itself. Only the network is timed: the two
resampling steps (tools/infer_video.py reports them together with the network) and your segmentation
model come on top. The table is also written to benchmark_result.json in the package folder (or --out),
so it can be read back without copying the terminal.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.baselines import NAFNetTiny  # noqa: E402
from beltfold.model import BeltFoldConfig, BeltFoldNet, count_macs  # noqa: E402

PRESETS = {
    "S": dict(width=48, n_blocks=6),
    "M": dict(width=64, n_blocks=8),
    "L": dict(width=96, n_blocks=12),
}


def build(name: str) -> torch.nn.Module:
    if name in PRESETS:
        return BeltFoldNet(BeltFoldConfig(**PRESETS[name]))
    if name == "nafnet":                                         # small NAFNet, about the MACs of S (it works at full resolution)
        return NAFNetTiny(width=16, enc=(1, 1, 2), middle=4, dec=(1, 1, 1))
    if name == "nafnet32":                                       # the published NAFNet-width-32 layout
        return NAFNetTiny(width=32, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1))
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--models", nargs="+", default=["S", "M", "L", "nafnet"])
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model first")
    ap.add_argument("--blur", type=float, default=None, help="blur length on the objects (px), from tools/profile_blur.py")
    ap.add_argument("--L-star", type=float, default=None, dest="L_star", help="canonical blur length the model is trained with")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x", help="image axis the belt runs along (with --blur)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "benchmark_result.json"), help="where to write the table as JSON")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if (args.blur is None) != (args.L_star is None):
        ap.error("give --blur and --L-star together")
    if args.blur is not None and (args.blur <= 0 or args.L_star <= 0):
        ap.error("--blur and --L-star must be positive")

    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    if not cuda:
        print("WARNING: no CUDA device; these CPU timings say nothing about real-time behaviour.")
    else:
        print(f"GPU: {torch.cuda.get_device_name(dev)} | torch {torch.__version__} | FP16 {not args.no_fp16}")
        torch.backends.cudnn.benchmark = True
    height, width, note = args.height, args.width, ""
    if args.blur is not None:                                    # camera frame -> canonical frame
        k = min(max(args.L_star / args.blur, 1.0 / 3.0), 3.0)    # the canonicaliser resamples by at most 3x either way
        if args.belt_axis == "x":
            width = int(round(width * k))
        else:
            height, width = width, int(round(height * k))        # the pipeline turns the frame so that the belt runs along the width
        note = f" (camera frame {args.height}x{args.width}, belt along {args.belt_axis}, resampled x{k:.2f} along the belt)"
    H = height // 8 * 8                                          # divisible by every down-sampling factor used here
    W = width // 8 * 8
    if cuda and not args.no_fp16:
        x = torch.rand(1, 3, H, W, device=dev).half()
    else:
        x = torch.rand(1, 3, H, W, device=dev)

    print(f"input {H}x{W}{note}\n{'model':10s} {'params':>8s} {'GMACs':>8s} {'median ms':>10s} {'p95 ms':>8s} {'FPS':>7s} {'peak MB':>8s}")
    rows = []
    for name in args.models:
        net = build(name).eval().to(dev)
        macs = count_macs(net.float(), torch.rand(1, 3, 72, 240, device=dev)) / (72 * 240) * H * W / 1e9
        n_par = sum(p.numel() for p in net.parameters()) / 1e6
        net = net.to(memory_format=torch.channels_last)
        if cuda and not args.no_fp16:
            net = net.half()
        if args.compile:
            net = torch.compile(net)
        xin = x.contiguous(memory_format=torch.channels_last)
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        times = []
        with torch.inference_mode():
            for i in range(args.warmup + args.iters):
                if cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                net(xin)
                if cuda:
                    torch.cuda.synchronize()
                if i >= args.warmup:
                    times.append((time.perf_counter() - t0) * 1e3)
        med = statistics.median(times)
        p95 = sorted(times)[int(0.95 * (len(times) - 1))]
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if cuda else float("nan")
        print(f"{name:10s} {n_par:7.2f}M {macs:8.1f} {med:10.2f} {p95:8.2f} {1000.0 / med:7.1f} {peak:8.0f}")
        rows.append({"model": name, "params_M": n_par, "GMACs": macs, "median_ms": med, "p95_ms": p95, "fps": 1000.0 / med,
                     "peak_memory_MB": peak if cuda else None})
        del net
        if cuda:
            torch.cuda.empty_cache()
    result = {
        "device": torch.cuda.get_device_name(dev) if cuda else "cpu", "torch": torch.__version__, "fp16": cuda and not args.no_fp16,
        "compiled": bool(args.compile), "input_height": H, "input_width": W, "camera_height": args.height, "camera_width": args.width,
        "blur_px": args.blur, "L_star": args.L_star, "belt_axis": args.belt_axis if args.blur is not None else None,
        "iterations": args.iters, "warmup": args.warmup, "models": rows,
    }
    try:
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"written to {args.out}")
    except OSError as e:
        print(f"(could not write {args.out}: {e})")


if __name__ == "__main__":
    main()
