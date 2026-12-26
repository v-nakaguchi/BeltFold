"""Streaming reference pipeline: video or camera in, deblurred frames out.

    python tools/infer_video.py --ckpt runs/m/ckpt.pt --video belt.mp4 --out deblurred.mp4 --duty 0.51
    python tools/infer_video.py --ckpt runs/m/ckpt.pt --video belt.mp4 --out part.mp4 --belt-axis y --start 33000 --max-frames 900 --check 30
    python tools/infer_video.py --ckpt runs/m/ckpt.pt --video 0 --show                # live camera

Per frame: (1) measure the belt displacement by phase correlation against the previous frame,
(2) blur length = duty cycle x displacement, (3) resample to the canonical blur length, (4) network,
(5) resample back. The displacement used is the smaller of the frame's own and the median of the last
three, lowered further while the belt slows down (the exposure sits at the end of the frame interval,
where the belt is slower than its mean since the last frame). The rule errs towards a blur that is too
short, never too long: too long a blur makes any restoration ring. A frame whose displacement cannot
be measured (conveyor standing, or an unclear frame) is passed through untouched. The output for
frame t depends on frames <= t only.

Pass --duty from tools/profile_blur.py whenever you can. Without it the duty cycle is measured on the
conveyed objects (cross-axis referencing, see beltfold/estimators.py), only while the belt speed is
steady (a frame taken while the conveyor starts or stops reads far too long), on frames at least five
apart. It counts as known once three readings agree within 20 %, or after five (their median); it is
then re-measured every --remeasure frames. Nothing is restored before that, and each reading takes a
second or two. The measurement cannot tell conveyed objects from machine parts that move with the belt
and have a texture of their own (a drive chain): keep those out with --roi. The camera is assumed to be
fixed.

--check N takes two readings on every N-th restored frame, before and after restoration: the blur on the
objects, and the excess of power along the belt over power across it. The first reads directional blur
that is left, not fidelity: stripes and ringing read as sharp there, and raise the second instead.

Per restored frame it reports the median time of each step on the device: upload, canonicalisation,
network, resampling back, download (beltfold/stream.py). That is the per-frame cost of the restoration
on its own. The belt shift is measured on the GPU when --device is one (beltfold/gpu_shift.py, the same
result as the NumPy version, which --shift-on cpu selects). cuDNN picks its algorithms once per canonical
shape, which stalls the first frame of each new shape by tens of milliseconds: --warmup LO HI builds
the shapes of blur lengths LO to HI px before the first frame. The loop around it (reading and writing the video, measuring the shift on the CPU, --check)
is not optimised: it runs slower than the camera, and between frames the GPU idles and lowers its clock.
tools/time_pipeline.py times the restoration on frames held in memory, back to back and with pauses.
This script favours clarity over speed (PyTorch, not TensorRT); tools/export_onnx.py prepares TensorRT.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.estimators import (  # noqa: E402
    QUALITY_MIN, along_belt_excess, belt_layer_mask, estimate_blur_length_xref, object_mask, phase_correlation,
)
from beltfold.gpu_shift import GpuShift  # noqa: E402
from beltfold.imfile import check_roi  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.stream import STAGES, Restorer, summarise  # noqa: E402

LUMA_BGR = np.array([0.114, 0.587, 0.299], np.float32)
LUMA_ROW = (LUMA_BGR / 255.0)[None, :]    # [1, 3]: 8-bit BGR -> luminance in [0, 1], for cv2.transform
DUTY_AGREE = 3                           # the duty cycle counts as known once this many readings agree ...
DUTY_SPREAD = 0.20                        # ... within this share of their median,
DUTY_FIRST = 5                            # or once there are this many readings (their median is taken)
DUTY_KEEP = 9                             # readings the running median is taken over
DUTY_GAP = 5                              # frames between two readings while the duty cycle is being established,
DUTY_GAP_MAX = 80                         # growing to this while readings fail
STEADY = 0.10                             # the last three shifts must agree this closely for a duty reading
PROGRESS_S = 10.0                         # seconds between progress lines


def reduced_linear(view: np.ndarray, size: int = 640) -> tuple[np.ndarray, float]:
    """The frame reduced to `size` px along its longer side, as luminance in approximately linear light
    ([h, w] float32), and the reduction factor. The belt shift is measured on it."""
    s = min(1.0, size / max(view.shape[:2]))
    small = cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else view
    return cv2.pow(cv2.transform(small.astype(np.float32), LUMA_ROW), 2.2), s


def blur_shift(recent: list[float]) -> float:
    """The shift (px per frame) to compute the blur from, given the latest shifts along the belt, newest last.

    A shift is the belt's mean speed since the last frame; the blur follows its speed at the exposure,
    half a frame later. While the belt slows down that is less by half the drop in speed (to first
    order), and a blur taken too long makes any restoration ring, so the estimate is lowered. While it
    speeds up nothing is added: too short a blur only leaves a little of it in. The median of the last
    three shifts caps a single outlier.
    """
    s_own = recent[-1]
    if len(recent) >= 2 and s_own < recent[-2]:
        s_own = max(s_own - 0.5 * (recent[-2] - s_own), 0.0)
    return min(s_own, float(np.median(recent)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", required=True, help="file path or camera index")
    ap.add_argument("--out", default=None, help="output .mp4 (input and result side by side)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None, help="belt area to process")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--duty", type=float, default=None, help="exposure duty cycle (exposure time x fps), if known")
    ap.add_argument("--lam-dom", type=float, default=1.0,
                    help="set to the training value of --lam-dom if --duty was calibrated on the belt plane rather than on objects")
    ap.add_argument("--min-blur", type=float, default=2.0, help="frames with less blur than this (px) are passed through")
    ap.add_argument("--remeasure", type=int, default=150, help="re-measure the duty cycle every N frames when --duty is not given")
    ap.add_argument("--bar", type=int, default=0,
                    help="drop belt-layer parts thinner than this along the belt before measuring (rarely needed: rods and slats "
                         "are recognised by the estimator)")
    ap.add_argument("--check", type=int, default=0, metavar="N",
                    help="on every N-th restored frame, measure the blur on the objects before and after restoration (about 2 s each)")
    ap.add_argument("--start", type=int, default=0, metavar="FRAME",
                    help="begin at this frame of a video file (the position can be a frame off in files with a variable frame rate)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bucket", type=int, default=32, metavar="PX",
                    help="pad the canonical width up to a multiple of this, so that the network sees few shapes (0: exact widths)")
    ap.add_argument("--legacy", action="store_true", help="restore with the former per-frame path (to compare timings)")
    ap.add_argument("--shift-on", choices=["auto", "cpu", "gpu"], default="auto",
                    help="where the belt shift is measured: auto = on the GPU when --device is one (beltfold/gpu_shift.py)")
    ap.add_argument("--warmup", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                    help="before the first frame, build every canonical shape for blur lengths LO to HI px (cuDNN picks its "
                         "algorithms once per shape, otherwise on the first frame of that shape)")
    args = ap.parse_args()
    if args.remeasure < 1 or args.check < 0 or args.bar < 0 or args.start < 0:
        ap.error("--remeasure must be at least 1; --check, --bar and --start must not be negative")
    if args.duty is not None and not 0.0 < args.duty <= 1.0:
        ap.error("--duty is the exposure time as a share of the frame period, between 0 and 1")
    if args.start and args.video.isdigit():
        ap.error("--start applies to video files, not to a camera")

    if args.bucket < 0:
        ap.error("--bucket must not be negative")
    if args.warmup is not None and not 0.0 < args.warmup[0] <= args.warmup[1]:
        ap.error("--warmup LO HI: blur lengths in px with 0 < LO <= HI")
    dev = torch.device(args.device)
    cfg, net = load_checkpoint(args.ckpt)
    restorer = Restorer(net, cfg, args.belt_axis, dev, bucket=args.bucket, legacy=args.legacy)
    can = restorer.can

    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    roi = check_roi(args.roi, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if args.warmup is not None:
        vh, vw = ((roi[3] - roi[1], roi[2] - roi[0]) if roi is not None
                  else (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
        t0 = time.perf_counter()
        n_warm = restorer.warmup(vh, vw, args.warmup[0], args.warmup[1])
        print(f"warm-up: {n_warm} canonical shapes for blur lengths of {args.warmup[0]:g} to {args.warmup[1]:g} px built in "
              f"{time.perf_counter() - t0:.1f} s", file=sys.stderr, flush=True)
    gshift = GpuShift(dev) if args.shift_on == "gpu" or (args.shift_on == "auto" and dev.type == "cuda") else None
    shift_times: list[float] = []                                    # seconds per shift measurement (phase correlation)
    writer = None
    prev_small, prev_view = None, None
    n, n_net, n_cross, n_along = 0, 0, 0, 0
    skipped = {"no belt motion measured (conveyor standing or stopping, or an unclear frame)": 0, "blur under --min-blur": 0,
               "duty cycle not yet known": 0}
    stage_times: list[dict[str, float]] = []                         # per restored frame, of frames whose shape was seen before
    n_new_shapes = 0
    t_start = time.perf_counter()
    duty: float | None = args.duty
    duty_samples: list[float] = []
    next_try, gap, tries = 0, DUTY_GAP, 0
    recent: list[float] = []                                         # the latest shifts along the belt (px), while it runs
    checks: list[tuple[float, float, float, float]] = []            # blur before, blur after, excess before, excess after
    n_check = 0
    capped: list[float] = []                                         # blur lengths the canonical resampling could not reach
    ax = 1 if args.belt_axis == "x" else 0
    t_note = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and n >= args.max_frames):
            break
        view = frame if roi is None else frame[roi[1] : roi[3], roi[0] : roi[2]]
        small, s = reduced_linear(view)                                  # the shift is measured on a reduced frame
        full: dict[str, np.ndarray] = {}                                 # full-size luminance, computed only when needed

        def luma_of(v: np.ndarray) -> np.ndarray:
            return (v.astype(np.float32) / 255.0) @ LUMA_BGR             # gamma-encoded, separates the layers best

        def gray_now() -> np.ndarray:
            if "gray" not in full:
                full["luma"] = luma_of(view)
                full["gray"] = full["luma"] ** 2.2                       # approximately linear light
            return full["gray"]

        shift = None
        t0 = time.perf_counter()
        if gshift is not None:
            pc = gshift(small, min_shift=1.0)                           # the previous frame is kept on the device
        else:
            pc = phase_correlation(prev_small, small, min_shift=1.0) if prev_small is not None else None
        if pc is not None:
            shift_times.append(time.perf_counter() - t0)
            dx, dy, q = pc
            d, d_other = ((dx, dy) if args.belt_axis == "x" else (dy, dx))
            d, d_other = d / s, d_other / s
            if q >= QUALITY_MIN and abs(d) > 1.0:
                shift = d                                           # signed: + means the belt moves towards +axis
                n_along += 1
            if q >= QUALITY_MIN and abs(d_other) > 2.0 and abs(d_other) > 3.0 * abs(d):
                n_cross += 1                                        # the scene moves across what --belt-axis says
        prev_small = small
        recent = (recent + [abs(shift)])[-3:] if shift is not None else []
        steady = len(recent) == 3 and max(recent) - min(recent) <= STEADY * float(np.median(recent))
        s_use = blur_shift(recent) if shift is not None else None    # the shift the blur is computed from

        # (blur px, confidence, object mask, centres of the windows measured on, their size) of this frame
        measured: tuple[float, float, np.ndarray, np.ndarray, int] | None = None

        def measure_blur() -> tuple[float, float, np.ndarray, np.ndarray, int]:
            vec = (shift, 0.0) if ax == 1 else (0.0, shift)
            gray = gray_now()
            belt, _ = belt_layer_mask(luma_of(prev_view), full["luma"], vec)
            objects = object_mask(belt, belt_axis=ax, bar=args.bar)
            objects = np.ascontiguousarray(objects if ax == 1 else objects.T)
            ell_m, conf, diag = estimate_blur_length_xref(np.ascontiguousarray(gray if ax == 1 else gray.T), mask=objects)
            return (float(ell_m), (float(conf) if diag.get("n_patches", 0) >= 6 else 0.0), objects,
                    diag.get("centres", np.zeros((0, 2), np.int64)), int(diag.get("window", 64)))

        if args.duty is None and steady and n >= next_try and prev_view is not None:
            measured = measure_blur()
            tries += 1
            if measured[1] >= 0.4 and measured[0] > 0:
                duty_samples = (duty_samples + [float(np.clip(measured[0] / abs(shift), 0.02, 1.0))])[-DUTY_KEEP:]
                med = float(np.median(duty_samples))
                agreed = len(duty_samples) >= DUTY_AGREE and max(abs(v - med) for v in duty_samples) <= DUTY_SPREAD * med
                if len(duty_samples) >= DUTY_FIRST or agreed:
                    if duty is None:
                        print(f"frame {args.start + n}: duty cycle {med:.2f} from {len(duty_samples)} readings "
                              f"({min(duty_samples):.2f} to {max(duty_samples):.2f}); restoring from here on", file=sys.stderr, flush=True)
                    duty = med
                gap = DUTY_GAP
                next_try = n + (args.remeasure if duty is not None else gap)
            else:
                gap = min(2 * gap, DUTY_GAP_MAX)                     # no objects in view, or no clear reading: try less often
                next_try = n + (args.remeasure if duty is not None else gap)
                if duty is None and tries in (5, 20, 80, 320, 1280):
                    print(f"frame {args.start + n}: no usable blur reading in {tries} attempts so far "
                          f"({len(duty_samples)} of the {DUTY_AGREE} to {DUTY_FIRST} needed); --duty skips this measurement", file=sys.stderr, flush=True)

        ell = duty * s_use * args.lam_dom if duty is not None and s_use is not None else None
        out = view
        if s_use is None:
            skipped["no belt motion measured (conveyor standing or stopping, or an unclear frame)"] += 1
        elif duty is None:
            skipped["duty cycle not yet known"] += 1
        elif ell < args.min_blur:
            skipped["blur under --min-blur"] += 1
        else:
            if not 1.0 / can.max_upscale <= cfg.L_star / ell <= can.max_upscale:
                capped.append(ell)
            out, ms, new_shape = restorer(view, ell, abs(shift))
            if new_shape:
                n_new_shapes += 1                                   # a first run of a shape includes cuDNN's algorithm search
            else:
                stage_times.append(ms)
            if args.check > 0 and n_net % args.check == 0 and prev_view is not None:
                n_check += 1
                if measured is None:
                    measured = measure_blur()
                if measured[1] >= 0.4:
                    gray = gray_now()
                    g_in = np.ascontiguousarray(gray if ax == 1 else gray.T)
                    g_out = ((out.astype(np.float32) / 255.0) @ LUMA_BGR) ** 2.2
                    g_out = np.ascontiguousarray(g_out if ax == 1 else g_out.T)
                    e_out, _, d_out = estimate_blur_length_xref(g_out, mask=measured[2])
                    if d_out.get("n_patches", 0) >= 6:              # a reading that could not be formed is not a zero
                        # the excess is read on the windows the blur was measured on: objects, not rods or slats
                        ex = [along_belt_excess(g, patch=measured[4], centres=measured[3]) for g in (g_in, g_out)]
                        checks.append((measured[0], float(e_out), ex[0], ex[1]))
            n_net += 1
        if s_use is None:
            restorer.reset()                                        # a recurrent state does not survive a stop
        prev_view = view
        n += 1
        if time.perf_counter() - t_note >= PROGRESS_S:
            t_note = time.perf_counter()
            print(f"frame {args.start + n}: {n_net} of {n} restored so far", file=sys.stderr, flush=True)

        if args.out or args.show:
            side = np.concatenate([view, out], axis=1 if view.shape[1] <= view.shape[0] * 2 else 0)
            label = f"S={s_use or 0:.1f}px  blur={ell or 0:.1f}px  duty={duty or 0:.2f}"
            cv2.putText(side, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (side.shape[1], side.shape[0]))
                    if not writer.isOpened():
                        sys.exit(f"cannot write {args.out}: check that the folder exists and the name ends in .mp4")
                writer.write(side)
            if args.show:
                cv2.imshow("BeltFold: input | restored", side)
                if cv2.waitKey(1) == 27:
                    break
    cap.release()
    if writer is not None:
        writer.release()
    if n == 0:
        sys.exit("no frame could be read: check the file" + (" and --start (is it beyond the end of the video?)" if args.start else ""))
    loop_fps = n / max(time.perf_counter() - t_start, 1e-9)
    med = summarise(stage_times)
    if med:
        timing = (f"restoration {med['total']:.1f} ms per frame on {dev} (median of {len(stage_times)} frames; "
                  + ", ".join(f"{k} {med[k]:.1f}" for k in STAGES) + ")")
    elif n_net:
        timing = "restoration timed on new shapes only (no frame repeated a canonical shape)"
    else:
        timing = "no frame needed restoring"
    told = f"duty {duty:.2f}" if duty is not None else "duty not measured"
    if args.duty is None and duty is not None:
        told += f" (median of {len(duty_samples)} readings, {min(duty_samples):.2f} to {max(duty_samples):.2f})"
    left = "; ".join(f"{v} {k}" for k, v in skipped.items() if v)
    print(f"{n} frame{'s' if n != 1 else ''}, {n_net} restored" + (f" (not restored: {left})" if left else "") + f"; {told}")
    print(timing + (f"; {n_new_shapes} frames with a canonical shape not seen before were left out of the timing" if n_new_shapes else ""))
    if shift_times:
        print(f"measuring the belt shift: {1000 * float(np.median(shift_times)):.1f} ms per frame on the "
              + ("GPU" if gshift is not None and dev.type == "cuda" else "CPU") + " (median; the reduction to 640 px not included)")
    print(f"the whole loop ran at {loop_fps:.1f} frames per second, reading, measuring" + (", writing" if args.out else "")
          + (", checks" if args.check else "") + " and restoring included; time the restoration alone with tools/time_pipeline.py")
    if n_cross > max(3, n_along):
        other = "y" if args.belt_axis == "x" else "x"
        print(f"the scene moves along {other} in {n_cross} of {n} frames and along {args.belt_axis} in {n_along}: is the belt axis --belt-axis {other}?")
    if args.duty is None and duty is None:
        print(f"the duty cycle could not be established: {len(duty_samples)} usable readings in {tries} attempts (it needs objects with texture "
              f"and frames of steady motion; {DUTY_AGREE} agreeing readings or {DUTY_FIRST} in all). Pass --duty from tools/profile_blur.py.")
    if capped:
        print(f"in {len(capped)} restored frames the blur ({min(capped):.1f} to {max(capped):.1f} px) lay outside L* / {can.max_upscale:g} to "
              f"{can.max_upscale:g} L* (L* = {cfg.L_star}): the resampling is capped there, and the network saw a blur it was not trained for.")
    if args.check:
        if checks:
            c = np.array(checks)
            print(f"blur measured on the objects, {len(c)} of {n_check} checks gave a reading: {c[:, 0].mean():.2f} px before, "
                  f"{c[:, 1].mean():.2f} px after. Excess of power along the belt: {np.nanmean(c[:, 2]):+.1f} dB before, "
                  f"{np.nanmean(c[:, 3]):+.1f} dB after.")
            print("(The first reads directional blur that is left, not fidelity; stripes and ringing read as sharp there and show up "
                  "in the second instead. For scale, on real sharp frames with a known blur added: small test networks that gained "
                  "3 to 4 dB read 2 to 3 px for a 4.4 px input and about 5 px for a 9.5 px input; a sharp frame reads 0 to 1.6 px and "
                  "an excess of -0.3 to +1.8 dB; a result striped by a 5 % error in the blur length read about 3 dB above the sharp "
                  "frame, one striped by a 10 % error about 7 dB above. The excess looks at periods of 5 px and more: it does not see "
                  "the stripes that a blur under 5 px leaves.)")
        else:
            print(f"blur check: none of {n_check} checks gave a reading (it needs textured objects in view on a restored frame).")


if __name__ == "__main__":
    main()
