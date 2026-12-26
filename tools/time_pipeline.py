"""Where does the time per frame go? Times the restoration step by step on real frames of your video.

    python tools/time_pipeline.py --ckpt runs/m6/ckpt.pt --video tools/video_grade_cima_20min.mp4 --start 33500 --frames 90 --roi 0 0 1640 1080 --belt-axis y --duty 0.48

(One line.) The frames are read and their belt shift is measured first, on the CPU, with the time of
each step noted (reading, reduction to 640 px, phase correlation). The same phase correlation then runs
on the device (beltfold/gpu_shift.py) over the same reduced frames, back to back; its time and its
largest difference from the CPU result are printed. The restoration then runs over the frames held in
memory, four times:

    former path   the per-frame code tools/infer_video.py used until now (colour conversion on the CPU,
                  antialiased interpolation, NCHW tensors, no cuDNN algorithm search, every canonical
                  width as it comes)
    current path  beltfold/stream.py: upload of the raw frame from page-locked memory, conversion on the
                  GPU, resampling as a cached matrix product, canonical width padded to a multiple of
                  --bucket px, channels-last FP16 network with cuDNN's algorithm search

each once back to back (as in production, where the next frame is already waiting) and once with a
pause of --gap seconds before every frame (as in tools/infer_video.py, whose loop with video writing and
--check is slower than the camera; an idle GPU lowers its clocks). Stage times come from CUDA events.
Frames whose canonical shape occurs for the first time are counted apart: for them cuDNN searches its
algorithms (current path) or builds new plans.

At 30 frames per second a frame has 33.3 ms, for the restoration and the segmenter together.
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
from beltfold.estimators import QUALITY_MIN, phase_correlation  # noqa: E402
from beltfold.gpu_shift import GpuShift  # noqa: E402
from beltfold.imfile import check_roi  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.stream import STAGES, Restorer, summarise  # noqa: E402
from infer_video import blur_shift, reduced_linear  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=int, default=0, metavar="FRAME", help="first frame to read")
    ap.add_argument("--frames", type=int, default=90, help="frames to read (the moving ones are timed)")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--duty", type=float, required=True, help="exposure duty cycle, from tools/profile_blur.py")
    ap.add_argument("--min-blur", type=float, default=2.0)
    ap.add_argument("--gap", type=float, default=0.25, help="pause before every frame in the paced runs (s)")
    ap.add_argument("--bucket", type=int, default=32, metavar="PX", help="canonical width padded up to a multiple of this (current path)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="also write the results as JSON")
    args = ap.parse_args()
    if args.frames < 3 or args.gap < 0 or args.bucket < 0 or not 0.0 < args.duty <= 1.0:
        ap.error("--frames at least 3, --gap and --bucket not negative, --duty in (0, 1]")
    dev = torch.device(args.device)
    if dev.type != "cuda":
        print("WARNING: no CUDA device; CPU times say nothing about the GPU pipeline.")
    else:
        print(f"GPU: {torch.cuda.get_device_name(dev)} | torch {torch.__version__} | cuDNN {torch.backends.cudnn.version()}")

    # ---- read the frames and measure the belt shift, as tools/infer_video.py does (CPU, timed apart)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    roi = check_roi(args.roi, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames, ells, t_read, t_reduce, t_pc = [], [], [], [], []
    smalls, cpu_pc = [], []                                          # every reduced frame, and the CPU result of each pair
    prev_small, recent = None, []
    while len(frames) < args.frames:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t_read.append(time.perf_counter() - t0)
        if not ok:
            break
        view = np.ascontiguousarray(frame if roi is None else frame[roi[1] : roi[3], roi[0] : roi[2]])
        t0 = time.perf_counter()
        small, s = reduced_linear(view)
        t_reduce.append(time.perf_counter() - t0)
        smalls.append((small, s))
        shift = None
        if prev_small is not None:
            t0 = time.perf_counter()
            dx, dy, q = phase_correlation(prev_small, small, min_shift=1.0)
            t_pc.append(time.perf_counter() - t0)
            cpu_pc.append((dx / s, dy / s, q))
            d = (dx if args.belt_axis == "x" else dy) / s
            if q >= QUALITY_MIN and abs(d) > 1.0:
                shift = abs(d)
        prev_small = small
        recent = (recent + [shift])[-3:] if shift is not None else []
        ell = args.duty * blur_shift(recent) if shift is not None else 0.0
        if ell >= args.min_blur:
            frames.append(view)
            ells.append(ell)
    cap.release()
    if len(frames) < 3:
        sys.exit(f"only {len(frames)} frames with a moving belt (blur of {args.min_blur:g} px or more) were found: try another --start")
    ms = lambda v: 1000.0 * float(np.median(v))                                       # noqa: E731
    print(f"{len(frames)} moving frames from frame {args.start}, blur {min(ells):.1f} to {max(ells):.1f} px, "
          f"{frames[0].shape[1]}x{frames[0].shape[0]} px; on the CPU: reading {ms(t_read):.1f} ms per frame, reducing to "
          f"{smalls[0][0].shape[1]}x{smalls[0][0].shape[0]} px {ms(t_reduce):.1f} ms, phase correlation {ms(t_pc):.1f} ms")

    # ---- the same phase correlation on the device (beltfold/gpu_shift.py), back to back over the same reduced frames
    gs, t_gpu, diff_px, diff_q, n_moving, n_still, n_still_agree = GpuShift(dev), [], 0.0, 0.0, 0, 0, 0
    for i, (small, s) in enumerate(smalls):
        t0 = time.perf_counter()
        r = gs(small, min_shift=1.0)                                 # ends in a synchronisation (the result goes to the CPU)
        if r is None:
            continue
        t_gpu.append(time.perf_counter() - t0)
        cdx, cdy, cq = cpu_pc[i - 1]
        if cq >= QUALITY_MIN:                                        # a belt shift was found: the two must agree
            n_moving += 1
            diff_px = max(diff_px, abs(r[0] / s - cdx), abs(r[1] / s - cdy))
            diff_q = max(diff_q, abs(r[2] - cq) / cq)
        else:                                                        # nothing found: the device must find nothing either
            n_still += 1
            n_still_agree += int(r[2] < QUALITY_MIN)
    print(f"phase correlation on {dev.type.upper()} (PyTorch): {ms(t_gpu[1:] or t_gpu):.2f} ms per frame, back to back; against the CPU "
          f"result: largest difference over {n_moving} pairs with belt motion {diff_px:.4f} px of shift and {100 * diff_q:.4f} % of quality"
          + (f"; {n_still_agree} of {n_still} pairs without motion read as such" if n_still else ""))

    # ---- the restoration, former and current path, back to back and paced
    results = {"device": str(dev), "frames": len(frames), "blur_px": [min(ells), max(ells)], "cpu_read_ms": ms(t_read),
               "cpu_reduce_ms": ms(t_reduce), "cpu_phase_correlation_ms": ms(t_pc), "device_phase_correlation_ms": ms(t_gpu[1:] or t_gpu),
               "device_vs_cpu_shift_px": diff_px, "device_vs_cpu_quality_rel": diff_q, "pairs_moving": n_moving,
               "pairs_still": n_still, "pairs_still_agree": n_still_agree, "runs": {}}
    print("\nmedian ms per frame (frames with a canonical shape seen before; first-time shapes apart)")
    print(f"{'run':38s} " + " ".join(f"{s:>12s}" for s in STAGES) + f" {'total':>8s} {'first-time shapes':>20s}")
    for name, legacy in (("former path", True), ("current path", False)):
        cfg, net = load_checkpoint(args.ckpt)
        restorer = Restorer(net, cfg, args.belt_axis, dev, bucket=args.bucket, legacy=legacy)
        for pace in ("back to back", f"pause {args.gap:g} s"):
            seen, first = [], []
            for view, ell in zip(frames, ells):
                if pace != "back to back":
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    time.sleep(args.gap)
                _, t, new = restorer(view, ell, ell / args.duty)
                (first if new else seen).append(t)
            med = summarise(seen)
            first_tot = [sum(r[s] for s in STAGES) for r in first]
            label = f"{name}, {pace}"
            row = " ".join(f"{med[s]:12.2f}" for s in STAGES) + f" {med['total']:8.2f}" if med else " " * 72
            extra = f"{len(first)} frames, median {np.median(first_tot):.0f} ms" if first else "none"
            print(f"{label:38s} {row} {extra:>20s}")
            results["runs"][label] = {"median_ms": med, "frames_timed": len(seen), "first_time_shapes": len(first),
                                      "first_time_median_ms": float(np.median(first_tot)) if first else None,
                                      "distinct_shapes": len(restorer.shapes_seen)}
        del restorer, net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("\nThe former path saw a new canonical width whenever the belt speed changed by about a pixel; the current path pads "
          f"the width to a multiple of {args.bucket} px. If the paced runs are much slower than the back-to-back ones, the GPU "
          "lowers its clocks while it waits: set the NVIDIA power management mode to 'Prefer maximum performance' for python, "
          "and time again at the camera's pace (--gap 0.03 for 30 frames per second).")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
