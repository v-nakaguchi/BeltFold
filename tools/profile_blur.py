"""Measure the real blur of a conveyor video and export small samples for inspection.

Needs only NumPy and OpenCV (matplotlib is optional, PyTorch is not needed), so it runs on any machine
that can open the video.

    python tools/profile_blur.py path/to/video.mp4
    python tools/profile_blur.py path/to/video.mp4 --roi 200 150 1700 950 --positions 16

The belt must move at least about 3 px per frame at full HD to be told from the static background.
At each sampled position two consecutive frames are read and the tool decides whether the conveyor is
running or stopped there. Where it runs, it measures

    1. the displacement of the belt (phase correlation) and of the static background (camera shake),
       and lists any further moving layer (for example the return run of a rod conveyor);
    2. which pixels move with the belt;
    3. the blur length on them by cross-axis referencing: motion blurs along the belt only, so the
       across-belt direction of the same objects shows what they look like without motion. Rods, slats
       and rollers, which are uniform across the belt, are recognised and left out.

Where the conveyor is stopped the frames are sharp. The summary says how many such positions there are;
tools/extract_frames.py --stopped collects those frames as training targets.

The duty cycle reported is the blur divided by the frame-wide shift, the pair of numbers
tools/infer_video.py works with. Objects that stand above the conveyor travel faster in the image
than the frame as a whole (parallax), so the exposure time derived from the duty cycle reads long by
that factor (about 5 % on the first real video).

Keep parts of the machine that move with the belt but are not conveyed objects out of the measurement
with --roi: a drive chain at the edge of the frame has a texture of its own and reads wrong.

Outputs, written to <video name>_blur_profile/ next to the video (a few tens of megabytes):
    report.json          frame size, fps, belt axis and direction, shift S (px/frame), blur length (px),
                         exposure duty cycle, estimated exposure time, per-position measurements
    pair_XX_a/b.jpg      the two frames measured at each position
    layers_XX.jpg        half-size overlay: green = windows used for the blur measurement, red = the rest
                         of the belt layer (rods, belt surface, smooth objects), blue = static
                         background, yellow = a further moving layer
    burst_000..029.png   30 consecutive frames, lossless, taken where the measurement had most to work
                         with (the middle of the video if the belt never moved)
    blur_fit.png         the two fits behind the blur length (if matplotlib is installed)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.estimators import (  # noqa: E402
    QUALITY_MIN, belt_layer_mask, estimate_blur_length, estimate_blur_length_xref, layer_masks, motion_layers, object_mask,
    phase_correlation,
)
from beltfold.imfile import check_roi, imwrite  # noqa: E402

LUMA = np.array([0.114, 0.587, 0.299], np.float32)        # OpenCV frames are BGR
STEADY_PX = 0.75                                          # static-layer shift below this counts as a steady camera
STOP_QUALITY = 4.0 * QUALITY_MIN                          # a stopped conveyor matches the previous frame in place this well
SHARP_PX = 1.0                                            # a stopped frame counts as sharp if the camera moved less than this (px)
                                                          # since the frame before: under half a pixel of blur within an exposure
OUTLIER = 0.30                                            # a position whose duty cycle is this far from the consensus is set aside


def to_luma(frame_bgr: np.ndarray) -> np.ndarray:
    """[H, W, 3] uint8 BGR -> [H, W] float32 luma, gamma-encoded, in [0, 1]."""
    return (frame_bgr.astype(np.float32) / 255.0) @ LUMA


def read_pair(cap: cv2.VideoCapture, index: int) -> tuple[np.ndarray, np.ndarray] | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok1, a = cap.read()
    ok2, b = cap.read()
    return (a, b) if ok1 and ok2 else None


def weighted_median(values: list[float], weights: list[float]) -> float:
    order = np.argsort(values)
    v, w = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    if w.sum() <= 0:
        return float(np.median(v))
    return float(v[int(np.searchsorted(np.cumsum(w), 0.5 * w.sum()))])


def measure_pair(a: np.ndarray, b: np.ndarray, roi: tuple[int, int, int, int] | None, patch: int = 64, bar: int = 0,
                 max_side: int = 960) -> dict:
    """All measurements for one pair of consecutive frames. Lengths are in full-resolution pixels."""
    if roi is not None:
        x0, y0, x1, y1 = roi
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    ya, yb = to_luma(a), to_luma(b)                         # gamma-encoded, for layer separation
    ga, gb = ya ** 2.2, yb ** 2.2                           # approximately linear light, for blur physics
    H, W = ga.shape
    s = min(1.0, max_side / max(H, W))
    small_a = cv2.resize(ga, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else ga
    small_b = cv2.resize(gb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gb

    # 1. layers: belt, static background, anything else
    dx, dy, quality = phase_correlation(small_a, small_b, min_shift=1.5)
    sx, sy, s_quality = phase_correlation(small_a, small_b, min_shift=0.0, max_shift=1.45)
    dx, dy, sx, sy = dx / s, dy / s, sx / s, sy / s
    static_known = s_quality >= max(QUALITY_MIN, 0.2 * quality)       # else: no static content in view, or only a
    if not static_known:                                             # side lobe of the belt peak
        sx = sy = 0.0
    shift = float(np.hypot(dx, dy))
    if quality >= QUALITY_MIN and shift > 2:
        state = "moving"
        if s_quality >= STOP_QUALITY and quality < 0.25 * s_quality:
            # A frame that matches the one before in place this well may simply be standing still: a blurred
            # frame shown twice has side lobes one blur length from zero. A real layer wins part of the frame.
            if belt_layer_mask(ya, yb, (dx, dy), (sx, sy))[0].mean() < 0.01:
                state = "stopped"
    elif quality < QUALITY_MIN and s_quality >= STOP_QUALITY:
        state = "stopped"                                            # the whole frame matches the one before, in place
    else:
        state = "unclear"
    out = {
        "state": state, "dx": float(dx), "dy": float(dy), "shift": shift, "axis": "x" if abs(dx) >= abs(dy) else "y",
        "quality": float(quality), "angle_deg": float(np.degrees(np.arctan2(dy, dx))),
        "static_dx": float(sx) if static_known else None, "static_dy": float(sy) if static_known else None,
        "static_quality": float(s_quality), "other_layers": [],
        "blur_len": 0.0, "blur_conf": 0.0, "blur_method": "none", "blur_usable": False, "window": patch,
        "blur_cross_axis": 0.0, "blur_cross_axis_conf": 0.0, "blur_spectral_ratio": None, "blur_edge_profile": None,
        "blur_fit_rms": None, "blur_spectral_nulls": 0.0, "blur_spectral_nulls_conf": 0.0,
        "n_patches": 0, "n_checked": 0, "n_rodlike": 0,
        "belt_fraction": 0.0, "static_fraction": 1.0 if state == "stopped" else 0.0, "used_fraction": 0.0,
    }
    empty = np.zeros((H, W), bool)
    if state != "moving":
        if state == "stopped":
            out.update({"dx": 0.0, "dy": 0.0, "shift": 0.0, "axis": None, "angle_deg": None})     # the 'belt' peak was noise
            # The whole frame stands, so its displacement can be read at full size to about 0.1 px. (The reduced-frame
            # reading above is three to nine times too low under half a pixel.) Copies: OpenCV windows its inputs in place.
            (cx, cy), _ = cv2.phaseCorrelate(np.array(ya, np.float32), np.array(yb, np.float32), cv2.createHanningWindow((W, H), cv2.CV_32F))
            out.update({"static_dx": float(cx), "static_dy": float(cy)})
        out["_diag"], out["_masks"] = {"n_patches": 0}, (empty, empty, ~empty if state == "stopped" else empty, empty)
        return out

    axis = out["axis"]
    # Further correlation peaks are candidates for more layers (the return run of a rod conveyor, a second
    # belt). They are compared along the belt only, because a rod or roller has no detail along its own
    # length and its peak can sit anywhere across the belt, and they must then win a share of the frame:
    # side lobes of periodic structure win almost nothing.
    v_belt, v_static = (dx, sx) if axis == "x" else (dy, sy)
    cands: list[tuple[float, float, float]] = []
    for lx, ly, lq in motion_layers(small_a, small_b, n=6, min_shift=0.0):
        lx, ly = lx / s, ly / s
        v = lx if axis == "x" else ly
        if lq >= QUALITY_MIN and all(abs(v - u) > 4 for u in [v_belt, v_static] + [(c[0] if axis == "x" else c[1]) for c in cands]):
            cands.append((lx, ly, lq))
    cands = cands[:3]

    # 2. what moves with the belt (two-way test against the static layer; further layers are taken out)
    belt, static = belt_layer_mask(ya, yb, (dx, dy), (sx, sy))
    extra = np.zeros_like(belt)
    if cands:
        masks = layer_masks(ya, yb, [(dx, dy), (sx, sy)] + [(c[0], c[1]) for c in cands])
        for c, m in zip(cands, masks[2:]):
            if m.mean() >= 0.04:
                out["other_layers"].append({"along_belt": float(c[0] if axis == "x" else c[1]), "quality": float(c[2]), "fraction": float(m.mean())})
                extra |= m
        belt &= ~extra
        static &= ~extra
    region = object_mask(belt, belt_axis=1 if axis == "x" else 0, bar=bar)      # holes on smooth parts are filled

    # 3. blur length on the belt layer, belt along the last axis. The estimator leaves out what is uniform
    #    across the belt, so the region does not have to be cleaned of rods first.
    along = np.ascontiguousarray(gb if axis == "x" else gb.T)
    reg_t = np.ascontiguousarray(region if axis == "x" else region.T)
    ell, conf, diag = 0.0, 0.0, {"n_patches": 0}
    for p in dict.fromkeys((patch, 48, 32)):                # smaller windows if the objects are small
        if p > patch:
            continue
        ell, conf, diag = estimate_blur_length_xref(along, mask=reg_t, patch=p)
        if diag.get("n_patches", 0) >= 6:
            break
    lmax = float(np.clip(shift * 1.05, 6.0, 160.0))         # the exposure cannot exceed the frame period
    ell_null, conf_null = 0.0, 0.0
    if along.shape[1] >= 256 and along.shape[0] >= 64:      # on smaller regions the null fit finds "nulls" in anything
        ell_null, conf_null, _ = estimate_blur_length(along, lmax=lmax, step=0.1)
    # Which estimate to report. Cross-axis referencing is preferred when its two readings agree; the null
    # fit is sharper for long blur but is fooled by periodic structure, so alone it is used only when
    # cross-axis referencing has nothing confident to say (small or smooth objects, long blur).
    ell_x, conf_x = ell, conf
    method, usable = "cross-axis", conf_x >= 0.4 and diag.get("n_patches", 0) >= 6
    if conf_x >= 0.55:
        if conf_null >= 0.3 and abs(ell_null - ell_x) <= 0.25 * max(ell_x, 1.0):
            ell, conf, method = float(ell_null), max(conf_x, conf_null), "spectral nulls"
    elif conf_null >= 0.3:
        ell, conf, method, usable = float(ell_null), conf_null, "spectral nulls", True

    used = np.zeros((H, W), bool)                           # the windows the reading rests on, for the overlay
    h = int(diag.get("window", patch)) // 2
    for cy, cx in np.asarray(diag.get("centres", np.zeros((0, 2), int)), int):
        y, x = (cy, cx) if axis == "x" else (cx, cy)        # the estimator saw the transpose for a belt along y
        used[max(y - h, 0) : y + h, max(x - h, 0) : x + h] = True
    used &= region
    out.update({
        "blur_len": float(ell), "blur_conf": float(conf), "blur_method": method, "blur_usable": bool(usable),
        "window": int(diag.get("window", patch)),
        "blur_cross_axis": float(ell_x), "blur_cross_axis_conf": float(conf_x),
        "blur_spectral_ratio": _num(diag.get("ell_spectral")), "blur_edge_profile": _num(diag.get("ell_edge")),
        "blur_fit_rms": _num(diag.get("fit_rms")),
        "blur_spectral_nulls": float(ell_null), "blur_spectral_nulls_conf": float(conf_null),
        "n_patches": int(diag.get("n_patches", 0)), "n_checked": int(diag.get("n_checked", 0)), "n_rodlike": int(diag.get("n_rodlike", 0)),
        "belt_fraction": float(belt.mean()), "static_fraction": float(static.mean()), "used_fraction": float(used.mean()),
        "_diag": diag, "_masks": (used, belt | region, static & ~region, extra),
    })
    return out


def recurring_layers(rows: list[dict], tol: float = 2.5) -> list[float]:
    """Along-belt speeds of further layers that show up at a third of the positions or more (most frequent first)."""
    need = max(2, len(rows) // 3)
    left = [[o["along_belt"] for o in r["other_layers"]] for r in rows]
    found: list[float] = []
    while True:
        best, best_n = None, 0
        for c in (v for vs in left for v in vs):
            n = sum(any(abs(v - c) <= tol for v in vs) for vs in left)
            if n > best_n:
                best, best_n = float(np.median([v for vs in left for v in vs if abs(v - c) <= tol])), n
        if best is None or best_n < need:
            return found
        found.append(best)
        left = [[v for v in vs if abs(v - best) > 2 * tol] for vs in left]


def _num(v: float | None) -> float | None:
    return None if v is None or not np.isfinite(v) else float(v)


def _cam(r: dict) -> float | None:
    """Camera shift of a position in px per frame, None where it could not be measured."""
    return None if r["static_dx"] is None else float(np.hypot(r["static_dx"], r["static_dy"]))


def overlay(frame: np.ndarray, roi: tuple[int, int, int, int] | None, masks: tuple[np.ndarray, ...]) -> np.ndarray:
    used, belt, static, extra = masks
    view = (frame if roi is None else frame[roi[1] : roi[3], roi[0] : roi[2]]).copy()
    for m, colour in ((static, (255, 80, 0)), (extra, (0, 220, 220)), (belt & ~used, (0, 0, 255)), (used, (0, 220, 0))):
        view[m] = (0.55 * view[m] + 0.45 * np.array(colour)).astype(np.uint8)
    return cv2.resize(view, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def plot_fit(path: Path, diag: dict, m: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    f = diag["band_centres"]
    k = diag.get("scale", 1)
    ax[0].semilogy(f, diag["ratio"], "o-", lw=1, label="measured")
    if m["blur_spectral_ratio"] is not None and diag.get("ratio_model") is not None:
        ax[0].semilogy(f, diag["ratio_model"], "--", color="tab:red", label=f"box of {m['blur_spectral_ratio']:.1f} px")
    ax[0].set(xlabel="frequency (cycles / px)", ylabel="power along the belt / power across",
              title=f"spectral ratio, frame {m['frame']}, {m['n_patches']} windows")
    ax[0].legend()
    if diag.get("esf_along") is not None and diag.get("esf_across") is not None:
        g = diag["esf_grid"]
        ax[1].plot(g, diag["esf_across"], lw=1.2, label="edges facing across the belt")
        ax[1].plot(g, diag["esf_along"], lw=1.2, label="edges facing along the belt")
        ax[1].set(xlabel="distance from the edge (px)", ylabel="normalised brightness", xlim=(-6 * k, 6 * k),
                  title=f"mean edge profiles: box of {m['blur_edge_profile'] or float('nan'):.1f} px between them")
        ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="output folder (default: <video>_blur_profile next to the video)")
    ap.add_argument("--positions", type=int, default=12, help="number of places in the video to measure")
    ap.add_argument("--frames", type=int, nargs="+", default=None, metavar="INDEX",
                    help="measure at these frame indices instead of at evenly spaced positions")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None,
                    help="restrict the measurement to the conveyed objects' area (pixels); leave drive chains and guides out")
    ap.add_argument("--burst", type=int, default=30, help="number of consecutive lossless frames to export")
    ap.add_argument("--patch", type=int, default=64, help="analysis window (px); objects must be larger than this")
    ap.add_argument("--bar", type=int, default=0,
                    help="drop belt-layer parts thinner than this along the belt before measuring (rarely needed: "
                         "rods and slats are recognised by the estimator)")
    args = ap.parse_args()
    if args.positions < 1 or args.burst < 0 or args.bar < 0 or args.patch < 16:
        ap.error("--positions must be at least 1, --patch at least 16, --burst and --bar not negative")

    video = Path(args.video)
    out = Path(args.out) if args.out else video.with_name(video.stem + "_blur_profile")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        why = "the file does not exist" if not video.exists() else "OpenCV could not decode it (codec?)"
        sys.exit(f"cannot open {video}: {why}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if n < 2:
        sys.exit(f"{video.name}: OpenCV reports {n} frames; a video with at least two frames is needed")
    roi = check_roi(args.roi, W, H)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{video.name}: {W}x{H}, {fps:.3f} fps, {n} frames ({n / fps / 60:.1f} min)")

    rows, best = [], None
    last = max(n - 2, 0)
    if args.frames:
        where = np.unique(np.clip(args.frames, 0, last))
        if min(args.frames) < 0 or max(args.frames) > last:
            print(f"(--frames outside 0 to {last}, the last frame with a successor, were moved to the nearest end)")
    else:
        where = np.unique(np.linspace(0.05 * n, min(0.95 * n, last), args.positions).astype(int))
    for k, idx in enumerate(where):
        pair = read_pair(cap, int(idx))
        if pair is None:
            continue
        m = measure_pair(pair[0], pair[1], roi, patch=args.patch, bar=args.bar)
        diag, masks = m.pop("_diag"), m.pop("_masks")
        m["frame"] = int(idx)
        m["duty"] = float(min(m["blur_len"] / m["shift"], 1.0)) if m["shift"] > 0 else None
        rows.append(m)
        if m["n_patches"] >= 6 and (best is None or m["blur_cross_axis_conf"] * m["n_patches"] > best[1]["blur_cross_axis_conf"] * best[1]["n_patches"]):
            best = (diag, m)
        imwrite(out / f"pair_{k:02d}_a.jpg", pair[0], [cv2.IMWRITE_JPEG_QUALITY, 97])
        imwrite(out / f"pair_{k:02d}_b.jpg", pair[1], [cv2.IMWRITE_JPEG_QUALITY, 97])
        imwrite(out / f"layers_{k:02d}.jpg", overlay(pair[1], roi, masks), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cam = _cam(m)
        cam_txt = "camera   ?  px" if cam is None else f"camera {cam:4.2f} px"
        if m["state"] == "stopped":
            sharp = "sharp frame" if cam is not None and cam <= SHARP_PX else "the camera moved"
            print(f"  frame {idx:7d}: conveyor stopped ({sharp})".ljust(68) + cam_txt)
            continue
        if m["state"] == "unclear":
            print(f"  frame {idx:7d}: no clear motion (q={m['quality']:.0f}, in place q={m['static_quality']:.0f})")
            continue
        if m["blur_usable"]:
            how = f"{m['n_patches']} windows" if m["blur_method"] == "cross-axis" else "null fit"
            blur = f"blur {m['blur_len']:5.2f} px ({how}, conf {m['blur_conf']:.2f})  duty {m['duty']:.2f}"
        elif m["n_checked"] and m["n_rodlike"] >= 0.9 * m["n_checked"]:
            blur = "blur not measurable here (conveyor structure only, no textured objects)"
        else:
            blur = "blur not measurable here"
        print(f"  frame {idx:7d}: shift {m['shift']:6.2f} px ({m['axis']}, {m['angle_deg']:+7.2f} deg, q={m['quality']:.0f})"
              f"  {cam_txt}  {blur}"
              + "".join(f"  +layer {o['along_belt']:+.0f} px ({100 * o['fraction']:.0f} %)" for o in m["other_layers"]))

    moving = [r for r in rows if r["state"] == "moving"]
    stopped = [r for r in rows if r["state"] == "stopped"]
    report: dict = {"video": video.name, "width": W, "height": H, "fps": fps, "frames": n, "roi": list(roi) if roi else None,
                    "n_positions": len(rows), "n_moving": len(moving), "n_stopped": len(stopped),
                    "stopped_frames": [r["frame"] for r in stopped], "measurements": rows}
    notes: list[str] = []
    good = moving
    if good:                                                  # the positions must tell one story before any of it is reported
        axis = max(("x", "y"), key=lambda a: sum(r["axis"] == a for r in good))
        sign = float(np.sign(np.median([r["dx"] if axis == "x" else r["dy"] for r in good])))
        same = [r for r in good if r["axis"] == axis and np.sign(r["dx"] if axis == "x" else r["dy"]) == sign]
        S = float(np.median([r["shift"] for r in same])) if same else 0.0
        spread = float(np.median([abs(r["shift"] - S) for r in same])) / max(S, 1e-6) if same else 1.0
        if len(same) < max(1, int(np.ceil(2 * len(good) / 3))) or (len(same) >= 3 and spread > 0.35):
            print(f"\nthe {len(good)} positions with motion disagree about it (direction or speed), so none of it is reported.")
            notes.append("no consistent belt motion: check that the belt runs for most of the video and consider --roi around it.")
            good = []
        else:
            good = same
    sharp = [r for r in stopped if _cam(r) is not None and _cam(r) <= SHARP_PX]
    if stopped:
        cam_stop = [c for c in (_cam(r) for r in stopped) if c is not None]
        report["camera_motion_while_stopped_px_per_frame_max"] = float(np.max(cam_stop)) if cam_stop else None
        report["n_stopped_sharp"] = len(sharp)
    if good:
        cam_all = [c for c in (_cam(r) for r in good) if c is not None]
        report.update({"belt_axis": axis, "direction": "+" if sign > 0 else "-", "shift_px_per_frame": S,
                       "angle_deg_median": float(np.median([r["angle_deg"] for r in good])),
                       "camera_motion_px_per_frame_median": float(np.median(cam_all)) if cam_all else None,
                       "camera_motion_px_per_frame_max": float(np.max(cam_all)) if cam_all else None})
        print(f"\nbelt along {axis}{report['direction']}, shift {S:.1f} px/frame "
              f"(range {min(r['shift'] for r in good):.1f} to {max(r['shift'] for r in good):.1f}), "
              f"running at {len(good)} of {len(rows)} positions")
        conf_rows = [r for r in good if r["blur_usable"]]
        steady = [r for r in conf_rows if _cam(r) is not None and _cam(r) <= STEADY_PX]
        steady_only = len(steady) >= max(2, len(conf_rows) // 4) and len(steady) < len(conf_rows)
        use = steady if steady_only else conf_rows
        if len(cam_all) >= 2 and np.percentile(cam_all, 75) > STEADY_PX:      # one stray reading is not a moving camera
            notes.append(f"the camera moves while the belt runs: the static background shifts up to {np.max(cam_all):.1f} px per frame "
                         f"(median {np.median(cam_all):.1f}). Blur then also comes from the camera"
                         + (", and the duty cycle reported here uses only the steadier positions" if steady_only else "")
                         + "; mount it on something that does not shake with the machine.")
        elif not cam_all:
            notes.append("camera motion could not be measured while the belt runs (too little static background in view)"
                         + (f"; at the stopped positions the frame moved at most {report['camera_motion_while_stopped_px_per_frame_max']:.2f} px between frames."
                            if stopped and report.get("camera_motion_while_stopped_px_per_frame_max") is not None else "."))
        extra = recurring_layers(good)
        if extra:
            report["other_layers_px_per_frame"] = extra
            share = [float(np.median([o["fraction"] for r in good for o in r["other_layers"] if abs(o["along_belt"] - v) <= 2.5])) for v in extra]
            notes.append("a further moving layer is visible: " + "; ".join(f"{v:+.1f} px/frame along the belt, about {100 * f:.0f} % of the frame" for v, f in zip(extra, share))
                         + f" (the belt itself: {sign * S:+.1f} px/frame). On a rod or roller conveyor this is the return run seen through "
                         "the top run. It is excluded from the blur measurement (yellow in layers_XX.jpg).")
        rod_share = [r["n_rodlike"] / r["n_checked"] for r in good if r["n_checked"]]
        if rod_share and np.median(rod_share) > 0.5:
            notes.append(f"most of the belt layer is conveyor structure that runs across the belt (rods, slats: {100 * np.median(rod_share):.0f} % "
                         "of the windows). It is left out of the measurement (red in layers_XX.jpg).")
        if use:
            weights = [r["n_patches"] * r["blur_conf"] for r in use]          # positions with more to measure count for more
            duty = weighted_median([r["duty"] for r in use], weights)
            agree = [r for r in use if abs(r["duty"] - duty) <= OUTLIER * duty]
            if duty * S >= 1.5 and len(agree) < len(use) and len(agree) >= max(1, len(use) // 2):
                notes.append(f"{len(use) - len(agree)} of {len(use)} measured positions disagree with the others by more than {100 * OUTLIER:.0f} % "
                             f"(frames {', '.join(str(r['frame']) for r in use if r not in agree)}) and were set aside: few or unsuitable objects there, "
                             "or the exposure changed.")
                use = agree
                duty = weighted_median([r["duty"] for r in use], [r["n_patches"] * r["blur_conf"] for r in use])
            duties = [r["duty"] for r in use]
            report.update({"duty_cycle": duty, "duty_cycle_range": [float(min(duties)), float(max(duties))],
                           "blur_len_px": duty * S, "exposure_ms": 1000.0 * duty / fps, "n_used": len(use),
                           "n_measurable": len(conf_rows), "n_steady": len(steady)})
            if duty * S < 1.5:
                print(f"no measurable blur on the objects (under 1.5 px): the exposure is shorter than about 1/{fps * S / 1.5:.0f} s "
                      f"({len(use)} position{'s' if len(use) != 1 else ''})")
            else:
                print(f"blur on the objects {duty * S:.1f} px, duty {duty:.2f} (range {min(duties):.2f} to {max(duties):.2f}), "
                      f"exposure about 1/{fps / max(duty, 1e-3):.0f} s, from {len(use)} position{'s' if len(use) != 1 else ''}")
            n_null = sum(r["blur_method"] == "spectral nulls" for r in use)
            print("accuracy: about +-10 % on a steady camera for objects larger than about 100 px; single positions scatter by up to 15 %"
                  + (f" ({n_null} of {len(use)} positions measured by the null fit, which periodic belts can fool)." if n_null else
                     " (two independent estimates are averaged; see blur_fit.png)."))
            if duty * S >= 1.5 and max(duties) > 1.4 * min(duties):
                notes.append(f"the duty cycle scatters between positions ({min(duties):.2f} to {max(duties):.2f}). Part of that is "
                             "measurement error (about 10 %, more for blur under 3 px); the rest is the camera's automatic exposure. "
                             "Lock the exposure for production, or let tools/infer_video.py re-measure it.")
            if 1.5 <= duty * S < 4.0:
                notes.append("short blur on small objects reads low: on 50 px eggs in the test footage a true 3 px read as 2.5 px. "
                             "Take the figure as a lower bound.")
            if duty * S < 3.0:
                notes.append("the blur is under 3 px: deblurring has little to add; compression and focus limit sharpness more. "
                             "If you train for it all the same, use --L-star 6.")
            elif duty * S < 11.0:
                notes.append(f"for this blur ({duty * S:.1f} px) train with --L-star 6 rather than the default 12: on the test footage it "
                             "restored 4.4 and 9.5 px of blur as well as 12 did, on a frame half as wide. (Only 6 and 12 have been tested.)")
        else:
            print("blur length could not be measured with confidence: no conveyed objects with enough texture, and no clear spectral nulls.")
            notes.append("check layers_XX.jpg: the objects should be green. If they are not, try a smaller --patch or --roi around the objects.")
    elif not notes:
        print("\nno position with reliable belt motion; check that the belt runs in this video and consider --roi."
              if not stopped else f"\nthe conveyor is stopped at all {len(stopped)} positions that could be read.")
    if stopped:
        report["n_stopped"] = len(stopped)
        notes.append(f"the conveyor is stopped at {len(stopped)} of {len(rows)} positions (frames {', '.join(str(r['frame']) for r in stopped)})"
                     + (f"; at {len(stopped) - len(sharp)} of them the camera moved more than {SHARP_PX:g} px between frames" if len(sharp) < len(stopped) else "")
                     + (f" (camera displacement there: {min(cam_stop):.2f} to {max(cam_stop):.2f} px between frames)" if cam_stop else "")
                     + ". Frames taken while it is stopped and the camera is still are sharp: "
                     "`python tools/extract_frames.py VIDEO --stopped --out sharp_frames` collects them, "
                     "and train.py --sharp-dir uses them as training targets.")
    for t in notes:
        print("note: " + t)
    report["notes"] = notes
    start = max(n // 2 - args.burst // 2, 0)
    if best is not None:                                      # where the measurement had most to work with
        start = int(np.clip(best[1]["frame"], 0, max(n - args.burst, 0)))
    report["burst_start_frame"] = start
    (out / "report.json").write_text(json.dumps(report, indent=1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(args.burst):
        ok, f = cap.read()
        if not ok:
            break
        imwrite(out / f"burst_{i:03d}.png", f)
    cap.release()

    if best is not None:
        try:
            plot_fit(out / "blur_fit.png", *best)
        except Exception as e:                                   # plotting is optional
            print(f"(plot skipped: {e})")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
