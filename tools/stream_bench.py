"""The whole grading loop sustained on consecutive frames of your video, free-running and at the camera's pace.

    python tools/stream_bench.py --video tools/video_grade_cima_20min.mp4 --roi 0 0 1640 1080 --belt-axis y --start 33500 --frames 240 --duty 0.48 --ckpt runs/cv2_beltfold_4/ckpt.pt --segmenter tools/my_segmenter.py --seconds 20 --out experiments/results/rev1/stream_v2.json

(One line.) tools/time_methods.py times one step on one frame. This script runs the loop a grading line would run, for
--seconds at a time, and reports what comes out at the end of it: frames per second, the time from a frame's arrival
to its masks, and the frames that were never processed.

--frames consecutive frames are decoded into memory first (a camera hands over decoded frames; reading a video file is
not part of the loop): the first passage from --start on in which the belt runs. They are then served in order, again
from the start when they run out (the first frame after the restart has no shift and is passed through, as after any
gap). For every frame the loop does what tools/infer_video.py
does, and then segments:

    shift      the frame reduced to 640 px on the CPU, phase correlation against the frame before on the device
    restore    BeltFold through the production path (beltfold.stream.Restorer, FP16 on a GPU) with the blur length
               duty x shift (the rule of tools/infer_video.py); frames without a measured shift or under --min-blur
               are passed through
    segment    the line's segmenter on the restored frame (tools/my_segmenter.py)

Three loops are run: the segmenter alone on the raw frames (the line without restoration), the full loop with the
segmenter in FP16, and the full loop with the segmenter in FP32 (the precision the accuracy of the study was measured
with). Each is run twice:

    free     the next frame is taken as soon as the last is finished: the capacity of the loop in frames per second
    camera   frame k arrives at k / --fps seconds. When the loop is ready it takes the newest frame that has arrived
             and never an older one; frames that arrived in between are skipped and counted. When it is early it waits
             for the next frame. If frames were skipped, the shift measured since the last processed frame covers
             several frame periods and is divided by their number. Latency is the time from a frame's arrival to its
             masks.

Times are wall-clock; every stage ends in a result on the host (the shift, the restored frame, the masks), so each
is complete when the clock is read. The first second of every run is not counted (clocks of an idle GPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.estimators import QUALITY_MIN  # noqa: E402
from beltfold.gpu_shift import GpuShift  # noqa: E402
from beltfold.imfile import check_roi  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.shape import load_segmenter  # noqa: E402
from beltfold.stream import Restorer  # noqa: E402
from infer_video import blur_shift, reduced_linear  # noqa: E402

SKIP_S = 1.0                                                  # the first second of a run is not counted


def dist(v: list[float]) -> dict | None:
    if not v:
        return None
    a = np.asarray(v, np.float64) * 1000.0
    return {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max()), "n": int(len(a))}


class Loop:
    """One pass of the grading loop over a frame; keeps the state the shift rule needs between frames."""

    def __init__(self, restorer: Restorer | None, seg, gshift: GpuShift | None, belt_axis: str, duty: float, min_blur: float) -> None:
        self.restorer, self.seg, self.gshift = restorer, seg, gshift
        self.belt_axis, self.duty, self.min_blur = belt_axis, duty, min_blur
        self.recent: list[float] = []

    def reset(self) -> None:
        self.recent = []
        if self.gshift is not None:
            self.gshift.reset()

    def __call__(self, view: np.ndarray, periods: int = 1) -> dict:
        """view [H, W, 3] uint8 BGR; `periods` frame periods have passed since the frame processed before."""
        t0 = time.perf_counter()
        ell, d_now = 0.0, None
        if self.restorer is not None:
            small, s = reduced_linear(view)
            pc = self.gshift(small, min_shift=1.0)
            if pc is not None:
                dx, dy, q = pc
                d = (dx if self.belt_axis == "x" else dy) / s
                if q >= QUALITY_MIN and abs(d) > 1.0:
                    d_now = abs(d) / max(periods, 1)                       # px per frame period
            self.recent = (self.recent + [d_now])[-3:] if d_now is not None else []
            if d_now is not None:
                ell = self.duty * blur_shift(self.recent)
        t1 = time.perf_counter()
        out = view
        if self.restorer is not None and ell >= self.min_blur:
            out, _, _ = self.restorer(view, ell, d_now or 0.0)
        t2 = time.perf_counter()
        masks = self.seg(out)
        t3 = time.perf_counter()
        return {"shift": t1 - t0, "restore": t2 - t1, "segment": t3 - t2, "total": t3 - t0, "restored": bool(out is not view), "masks": len(masks), "t_end": t3}


def run(loop: Loop, frames: list[np.ndarray], seconds: float, fps: float, paced: bool) -> dict:
    N = len(frames)
    loop.reset()
    rows: list[dict] = []
    latency: list[float] = []
    skipped = 0
    t_start = time.perf_counter()
    j_last = -1
    while True:
        now = time.perf_counter() - t_start
        if now >= seconds:
            break
        if paced:
            j = int(now * fps)                                             # the newest frame the camera has delivered
            if j <= j_last:                                                # early: wait for the next one
                j = j_last + 1
                target = t_start + j / fps
                rest = target - time.perf_counter() - 0.002
                if rest > 0:
                    time.sleep(rest)
                while time.perf_counter() < target:
                    pass
        else:
            j = j_last + 1
        periods = j - j_last if j_last >= 0 else 1
        if j_last >= 0 and j // N != j_last // N:                          # the stored frames start over: no shift across the join
            loop.reset()
            periods = 1
        elif j_last >= 0:
            skipped_now = periods - 1
            if time.perf_counter() - t_start >= SKIP_S:
                skipped += skipped_now
        r = loop(frames[j % N], periods)
        if r["t_end"] - t_start >= SKIP_S:
            rows.append(r)
            if paced:
                latency.append(r["t_end"] - (t_start + j / fps))
        j_last = j
    span = max(time.perf_counter() - t_start - SKIP_S, 1e-9)
    done = len(rows)
    out = {"seconds_counted": span, "processed": done, "processed_per_second": done / span,
           "restored": int(sum(r["restored"] for r in rows)), "masks_median": float(np.median([r["masks"] for r in rows])) if rows else None,
           "total": dist([r["total"] for r in rows]), "shift": dist([r["shift"] for r in rows]) if loop.restorer is not None else None,
           "restore": dist([r["restore"] for r in rows if r["restored"]]), "segment": dist([r["segment"] for r in rows])}
    if paced:
        out.update({"skipped": int(skipped), "skipped_share": skipped / max(done + skipped, 1), "latency": dist(latency)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--belt-axis", choices=["x", "y"], default="y")
    ap.add_argument("--start", type=int, default=0, metavar="FRAME")
    ap.add_argument("--frames", type=int, default=240, help="consecutive frames held in memory and served in turn")
    ap.add_argument("--search", type=int, default=6000, help="look this many frames beyond --start for a passage in which the belt runs")
    ap.add_argument("--duty", type=float, required=True, help="exposure duty cycle of the passage (tools/profile_blur.py, or the audit)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--segmenter", required=True)
    ap.add_argument("--min-blur", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=20.0, help="length of every run")
    ap.add_argument("--fps", type=float, default=0.0, help="frame rate of the camera in the paced runs (default: that of the video)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.frames < 10 or args.seconds <= SKIP_S + 1 or not 0.0 < args.duty <= 1.0:
        ap.error("--frames at least 10, --seconds more than 2, --duty in (0, 1]")
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    roi = check_roi(args.roi, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    # the passage: the first --frames consecutive frames from --start on in which the belt runs (95 % of them with a measured shift)
    held: deque[np.ndarray] = deque(maxlen=args.frames)
    runs_: deque[bool] = deque(maxlen=args.frames)
    finder = GpuShift(dev)
    n_read = 0
    while n_read < args.frames + args.search:
        ok, frame = cap.read()
        if not ok:
            break
        view = np.ascontiguousarray(frame if roi is None else frame[roi[1] : roi[3], roi[0] : roi[2]])
        small, s = reduced_linear(view)
        pc = finder(small, min_shift=1.0)
        held.append(view)
        runs_.append(pc is not None and pc[2] >= QUALITY_MIN and abs((pc[0] if args.belt_axis == "x" else pc[1]) / s) > 1.0)
        n_read += 1
        if len(held) == args.frames and sum(runs_) >= 0.95 * args.frames:
            break
    cap.release()
    frames = list(held)
    if len(frames) < 10:
        sys.exit(f"only {len(frames)} frames could be read from frame {args.start}")
    first = args.start + n_read - len(frames)
    if sum(runs_) < 0.95 * len(frames):
        print(f"note: no passage of {args.frames} frames with the belt running was found within {args.search} frames of frame {args.start}; "
              f"the last {len(frames)} frames read are used ({sum(runs_)} of them with belt motion)", flush=True)
    H, W = frames[0].shape[:2]
    where = torch.cuda.get_device_name(0) if cuda else "CPU"
    print(f"{len(frames)} frames of {W}x{H} px from frame {first} ({sum(runs_)} with belt motion), served at {fps:g} frames per second in the paced runs; "
          f"{where}; torch {torch.__version__}; runs of {args.seconds:g} s, the first {SKIP_S:g} s not counted", flush=True)
    if not cuda:
        print("WARNING: no CUDA device; these CPU times say nothing about the GPU pipeline.")

    cfg, net = load_checkpoint(args.ckpt)
    restorer = Restorer(net, cfg, args.belt_axis, dev)
    restorer.warmup(H, W, 2.0, 12.0)
    gshift = GpuShift(dev)
    results: dict = {"video": args.video, "start": first, "frames": len(frames), "frames_with_belt_motion": int(sum(runs_)), "width": W, "height": H, "fps": fps, "duty": args.duty,
                     "device": where, "torch": torch.__version__, "seconds": args.seconds, "runs": {}}
    plans = [("segmenter alone, FP16", True, False), ("shift, BeltFold and segmenter, segmenter FP16", True, True),
             ("shift, BeltFold and segmenter, segmenter FP32", False, True)]
    for name, half, restore in plans:
        try:
            seg = load_segmenter(args.segmenter, {"HALF": half and cuda})                # on a CPU every loop runs in FP32
            for f in frames[:5]:                                           # the model is loaded and warmed up before the clock starts
                seg(f)
        except Exception as e:                                             # noqa: BLE001 - one loop that cannot run does not stop the others
            print(f"{name}: failed ({type(e).__name__}: {str(e)[:160]})", flush=True)
            results["runs"][name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            continue
        loop = Loop(restorer if restore else None, seg, gshift if restore else None, args.belt_axis, args.duty, args.min_blur)
        for pace in ("free", "camera"):
            r = run(loop, frames, args.seconds, fps, paced=pace == "camera")
            results["runs"][f"{name}; {pace}"] = r
            t = r["total"] or {}
            line = (f"{name:48s} {pace:7s} {r['processed_per_second']:6.1f} frames/s  loop {t.get('median_ms', float('nan')):6.1f} ms "
                    f"(p95 {t.get('p95_ms', float('nan')):.1f}, max {t.get('max_ms', float('nan')):.1f})")
            for stage in ("shift", "restore", "segment"):
                if r[stage]:
                    line += f"  {stage} {r[stage]['median_ms']:.1f}"
            if pace == "camera" and r.get("latency"):
                line += (f"  | latency {r['latency']['median_ms']:.1f} ms (p95 {r['latency']['p95_ms']:.1f}, max {r['latency']['max_ms']:.1f}), "
                         f"skipped {r['skipped']} of {r['skipped'] + r['processed']} frames ({100 * r['skipped_share']:.1f} %)")
            print(line + f"  restored {r['restored']} of {r['processed']}", flush=True)
        del seg, loop
        if cuda:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
