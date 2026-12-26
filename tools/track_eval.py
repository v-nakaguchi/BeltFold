"""Real blur with an at-rest reference: the eggs of the moving frames around a conveyor stop, judged against the same
eggs standing still a moment later (or earlier).

    python tools/track_eval.py --video tools/video_grade_cima_20min.mp4 --ckpt runs/final_1/ckpt.pt --stops 34110 41490 --belt-axis y --duty 0.48 --roi 0 0 1640 1080 --segmenter tools/my_segmenter.py --object-size 150 --out experiments/results/track_v2_final_1.json
    python tools/track_eval.py --video tools/20260822_080132.mp4 --ckpt runs/final_1/ckpt.pt --stops-dir tools/data/sharp_v3 --belt-axis y --duty 0.5 --roi 330 0 980 720 --segmenter tools/my_segmenter.py --object-size 51 --out experiments/results/track_v3_final_1.json
    python tools/track_eval.py ... --restorer tools/restorers/rl.py      (another method on the same frames; with or without --ckpt)

The synthetic tests (tools/evaluate.py, tools/shape_eval.py) blur a sharp frame with a known box. This one
uses the blur the camera really made. The conveyor stops now and then; an egg standing in the stop frame
was moving, and blurred, in the frames before the belt came to rest and in the frames after it started
again. The belt shift of every frame is measured as in production (phase correlation on the reduced frame,
tools/infer_video.py), so the egg's position in every moving frame follows from its standing position and
the shifts in between; the silhouette the segmenter draws there, on the raw frame and on the restored one,
is compared with the standing silhouette moved to that place. Frames are restored exactly as the production
path restores them (beltfold.stream.Restorer with the blur length duty x shift, the shift lowered while the
belt slows; frames without a measured shift, or with less than --min-blur, are passed through).

Every standing egg is tracked through the moving frames: the whole-frame shift predicts where it went, the
egg the segmenter finds there in the raw frame says where it is, so the camera's sway and, on an oblique
view, the shift that grows down the frame do not pile up over twenty frames; the standing silhouette is
moved to the tracked place. --clips DIR writes one .mp4 per stop with every scored frame, the methods side
by side, the moved standing outline in green and the found one in red (slow motion, --clip-fps).

For each stop: --before moving frames before the belt came to rest and --after moving frames after it
started again (the restart is looked for within --max-still frames). Reported per blur class (the
production estimate of the blur, rounded to whole px) and over all moving frames: the number of matched
eggs, IoU and mean contour distance against the moved standing silhouette, the signed errors of the
extents along and across the belt, of length, width, shape index and area, for the raw frame (input) and
the restored frame, and the paired difference per egg. The standing frames between the rest and the stop
frame give the floor ("standing"): segmenter noise and camera sway without any blur. PSNR of the moving
frames against the moved standing frame on the egg masks is printed too; it is compressed by the change of
view along the belt (perspective, rolling shutter, re-encoding) and ranks methods rather than measuring
them.

An egg at rest is not quite the egg that moved: it may have turned on the rods, it settles when the belt
stops, and away from its rest place the camera sees it from another angle. The across-belt extent, which
blur along the belt changes by half a pixel at most, shows how much: on video 2 its mean error ranges
from -3.7 to +1.3 px from stop to stop. Such changes affect the raw and the restored frame alike, so the paired differences (method
minus input on the same egg in the same frame) are the robust numbers, and the absolute errors are
broken down by the distance from the rest place. --perspective scales the standing silhouette by the
along-belt magnification fitted per stop from the tracked displacements (a flat-belt model; the
gradient is printed either way); eggs are not flat, and on video 2 it made the errors larger.

The blur itself is measured on the eggs (--kernel-dist, default half an object size from the rest
place, where the egg at rest stands in best for the moving one): the egg at rest, moved to where the
egg is found, is fitted to the moving frame with a non-negative kernel along the belt by least squares
on the egg's interior (fit_kernel), in linear light. Its equivalent box length sqrt(12 var), with the
floor of standing frames removed, is compared with the length production tells the restorer (duty x
shift); the same fit on the restored frames gives the blur that is left. Farther out (fits run to three
object sizes) the egg at rest stands in less well and the fitted kernel widens with the distance, so the
length is also fitted against the distance on the frames at full speed and read at the rest place.
--records writes every per-egg comparison and kernel fit for further analysis. Needs scipy (installed
with scikit-image).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.estimators import QUALITY_MIN, belt_layer_mask, estimate_blur_length_xref, object_mask, phase_correlation  # noqa: E402
from beltfold.imfile import check_roi  # noqa: E402
from beltfold.metrics import psnr  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.restorers import load_restorer, parse_settings, run_restorer  # noqa: E402
from beltfold.shape import Egg, compare, describe, egg_silhouettes, eggs_from_instances, load_segmenter, match_indices  # noqa: E402
from beltfold.stream import Restorer  # noqa: E402
from infer_video import LUMA_BGR, STEADY, blur_shift, reduced_linear  # noqa: E402

KEYS = ("iou", "boundary_px", "extent_along", "extent_across", "length", "width", "shape_index", "area_pct")
LEAD = 3                                                   # frames decoded before the first scored one: shift history and sequence context
STANDING_MAX = 5                                           # standing frames scored for the floor


@dataclass
class Frame:
    index: int
    view: np.ndarray                                       # BGR uint8, the --roi area
    shift: float | None                                    # signed belt shift since the previous frame (px), None if none measured
    kind: str = "context"                                  # "before", "standing", "after" (scored) or "context"
    ell: float | None = None                               # the production estimate of the blur (px), None = passed through
    offset: float = 0.0                                    # where the standing content sits in this frame: + px along the belt axis
    blur_read: float | None = None                         # blur read on this frame's objects (px), where a reading was taken


def linear_luma(bgr8: np.ndarray) -> np.ndarray:
    """[H, W] float32 luminance in approximately linear light (the decoding the production path uses)."""
    return np.power((bgr8.astype(np.float32) / 255.0) @ LUMA_BGR, 2.2).astype(np.float32)


def box_along0(img: np.ndarray, length: float) -> np.ndarray:
    """A box blur of `length` px (fractional ends) along axis 0."""
    if length < 1.0:
        return img
    n = int(np.ceil(length)) | 1
    k = np.ones(n, np.float32)
    k[0] = k[-1] = 0.5 * (length - (n - 2))
    k /= k.sum()
    return cv2.filter2D(img, -1, k.reshape(-1, 1), borderType=cv2.BORDER_REPLICATE)


def synthetic_blur(bgr8: np.ndarray, length: float, belt_axis: str, jpeg: int = 90) -> np.ndarray:
    """The frame blurred along the belt by a box of `length` px in linear light, as the training pairs are made, and
    re-encoded (JPEG at `jpeg`) as a stand-in for the video coding of the real moving frames."""
    lin = np.power(bgr8.astype(np.float32) / 255.0, 2.2)
    lin = box_along0(lin, length) if belt_axis == "y" else np.ascontiguousarray(box_along0(np.ascontiguousarray(lin.transpose(1, 0, 2)), length).transpose(1, 0, 2))
    out = np.clip(np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else out


def fit_kernel(ref: np.ndarray, test: np.ndarray, mask: np.ndarray, offset: tuple[int, int], half: int,
               search: int = 6, ell: float = 0.0, method_tests: dict[str, np.ndarray] | None = None) -> dict | None:
    """The blur kernel along the belt that takes an egg at rest to the same egg in another frame.

    ref, test: [H, W] linear luminance with the belt along axis 0; mask: the egg's silhouette in `ref`; offset: (rows,
    cols) where the egg went in `test`, refined here by template matching (the standing egg blurred by a box of `ell`)
    within +-search px. A non-negative kernel of 2 * half + 1 taps along the belt and an offset are fitted by least
    squares on the egg's interior (the silhouette eroded by half a kernel along the belt, so only the egg's own shell
    enters), where a translation and a blur are all that separate the two frames when the egg has not turned. Its
    spread is summarised as the equivalent box length sqrt(12 var): a box of L px gives L, a frame against itself about
    1 px (sub-pixel misalignment). `method_tests` fits the same egg, at the same place, in other frames (the restored
    ones): {name: [H, W]}. Returns {"input": fit, name: fit, ..., "ncc": template correlation} or None."""
    from scipy.optimize import nnls
    H, W = ref.shape
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    sy0, sx0 = y0 + offset[0] - search, x0 + offset[1] - search
    sy1, sx1 = y1 + offset[0] + search, x1 + offset[1] + search
    if sy0 < 0 or sx0 < 0 or sy1 > H or sx1 > W:
        return None
    tpl = box_along0(ref[y0:y1, x0:x1], ell)
    r = cv2.matchTemplate(test[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
    _, ncc, _, loc = cv2.minMaxLoc(r)
    o0, o1 = offset[0] + loc[1] - search, offset[1] + loc[0] - search
    inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 2 * half + 5))) > 0
    iy, ix = np.nonzero(inner)
    my, mx = iy + o0, ix + o1
    ok = (my >= 0) & (my < H) & (mx >= 0) & (mx < W) & (iy - half >= 0) & (iy + half < H)
    iy, ix, my, mx = iy[ok], ix[ok], my[ok], mx[ok]
    if len(iy) < 200:
        return None
    A = np.stack([ref[iy - t, ix] for t in range(-half, half + 1)], axis=1).astype(np.float64)
    A = np.concatenate([A, np.ones((len(iy), 1)), -np.ones((len(iy), 1))], axis=1)
    t = np.arange(-half, half + 1, dtype=np.float64)
    out: dict = {"ncc": float(ncc), "n_px": int(len(iy))}
    for name, img in [("input", test)] + list((method_tests or {}).items()):
        b = img[my, mx].astype(np.float64)
        sol, _ = nnls(A, b)
        k = sol[: 2 * half + 1]
        gain = float(k.sum())
        if gain <= 1e-6:
            continue
        k = k / gain
        mu = float((k * t).sum())
        var = float((k * (t - mu) ** 2).sum())
        resid = b - A @ sol
        out[name] = {"box_eq": float(np.sqrt(12.0 * var)), "centre": mu, "gain": gain, "rms": float(np.sqrt(np.mean(resid ** 2))),
                     "kernel": [round(float(v), 5) for v in k]}
    return out if "input" in out else None


def kernel_report(kfits: list[dict], methods: list[str], kernel_dist: float, min_blur: float, object_size: float) -> dict:
    """Prints the kernel measured against the eggs at rest, per blur class, and returns it for the JSON report.

    The floor is the same fit between standing frames and the stop frame (sub-pixel misalignment, re-encoding); it adds
    in quadrature, so sqrt(L^2 - floor^2) is compared with the blur length production tells (duty x shift)."""
    near = [f for f in kfits if abs(f["dist"]) <= kernel_dist]
    floor_v = [f["input"]["box_eq"] for f in near if f["kind"] == "standing"]
    floor = float(np.median(floor_v)) if floor_v else 0.0
    moving = [f for f in near if f["kind"] in ("before", "after") and f["ell"] is not None]
    out: dict = {"dist_max": kernel_dist, "floor": floor, "floor_n": len(floor_v), "classes": {}, "shapes": {}, "by_distance": {}}
    print(f"\nblur kernel along the belt, measured on every egg against the same egg at rest (eggs within {kernel_dist:g} px of their rest "
          "place): equivalent box length sqrt(12 var) in px, median over the eggs, for the raw frame and each restored one; the standing row "
          "is the floor (a standing frame against the stop frame); 'measured' is the raw frame's length with the floor removed in quadrature")
    print(f"  {'told blur':>10s} {'eggs':>5s} " + " ".join(f"{m[:10]:>10s}" for m in methods) + f" {'measured':>9s} {'/ told':>7s}")
    if floor_v:
        print(f"  {'standing':>10s} {len(floor_v):5d} {floor:10.2f}")
    grid = np.arange(-18, 19, dtype=np.float64)
    ratios: list[float] = []
    for c in sorted({int(round(f["ell"])) for f in moving}):
        sel = [f for f in moving if int(round(f["ell"])) == c]
        told = float(np.mean([f["ell"] for f in sel]))
        row: dict = {"n": len(sel), "told": told}
        cells = []
        for m in methods:
            v = [f[m]["box_eq"] for f in sel if m in f]
            row[m] = float(np.median(v)) if v else None
            cells.append(f"{row[m]:10.2f}" if v else f"{'-':>10s}")
        leq = np.array([f["input"]["box_eq"] for f in sel])
        meas = np.sqrt(np.maximum(leq ** 2 - floor ** 2, 0.0))
        rat = meas / np.array([f["ell"] for f in sel])
        row["measured"] = float(np.median(meas))
        row["ratio"] = float(np.median(rat))
        if told >= min_blur:
            ratios.extend(rat.tolist())
        out["classes"][str(c)] = row
        print(f"  {told:7.1f} px {len(sel):5d} " + " ".join(cells) + f" {row['measured']:9.2f} {row['ratio']:7.2f}")
        shapes = []                                                                    # the raw frames' kernels, each centred on its centroid
        for f in sel:
            k = np.asarray(f["input"]["kernel"], np.float64)
            t = np.arange(len(k), dtype=np.float64) - len(k) // 2
            shapes.append(np.interp(grid + f["input"]["centre"], t, k, left=0.0, right=0.0))
        out["shapes"][str(c)] = [round(float(v), 5) for v in np.mean(shapes, axis=0)]
    if ratios:
        r = np.array(ratios)
        q1, q2, q3 = np.percentile(r, [25, 50, 75])
        out["ratio_all"] = {"median": float(q2), "q1": float(q1), "q3": float(q3), "n": len(r)}
        print(f"  all eggs told {min_blur:g} px or more: measured / told {q2:.2f} (quartiles {q1:.2f} to {q3:.2f}, {len(r)} eggs)")
    syn = [f for f in kfits if f["kind"] == "synthetic"]
    if syn:
        told = float(np.mean([f["ell"] for f in syn]))
        row = {"n": len(syn), "told": told}
        cells = []
        for m in methods:
            v = [f[m]["box_eq"] / f["ell"] for f in syn if m in f]
            row[m] = float(np.median(v)) if v else None
            if v:
                cells.append(f"{m} {row[m]:.2f}")
        out["synthetic"] = row
        print(f"  synthetic: the stop frames blurred by the length told at full speed (an exact box in linear light, JPEG 90), mean {told:.1f} px, "
              f"{len(syn)} eggs: length over told " + ", ".join(cells) + "  (no floor: the egg is its own reference)")
    far = [f for f in kfits if f["kind"] in ("before", "after") and f["ell"] is not None and f["ell"] >= min_blur]
    # The egg at rest stands in less well the farther the egg is from its rest place (it turns, it is seen from another
    # angle), and the fitted kernel widens with the distance; the belt runs at full speed only from some distance on. So
    # the squared length over the squared told length, (L^2 - floor^2) / ell^2, is fitted linearly against the distance
    # on the frames told at full speed (medians in distance bins) and read at the rest place.
    if far:
        thr = 0.85 * float(np.percentile([f["ell"] for f in far], 75))
        full = [f for f in far if f["ell"] >= thr]
        d_all = np.array([abs(f["dist"]) for f in full])
        if len(full) >= 12 and np.ptp(d_all) >= 0.5 * object_size:
            out["at_rest_place"] = {"told_min": thr, "told_mean": float(np.mean([f["ell"] for f in full])), "n": len(full)}
            cells = []
            for m in methods:
                sel = [f for f in full if m in f]
                if len(sel) < 12:
                    continue
                d = np.array([abs(f["dist"]) for f in sel])
                r2 = np.array([(f[m]["box_eq"] ** 2 - floor ** 2) / f["ell"] ** 2 for f in sel])
                qs = np.unique(np.quantile(d, np.linspace(0, 1, 7)))
                cx, cy, cw = [], [], []
                for lo, hi in zip(qs[:-1], qs[1:]):
                    k = (d >= lo) & (d <= hi)
                    if k.sum() >= 3:
                        cx.append(float(np.median(d[k])))
                        cy.append(float(np.median(r2[k])))
                        cw.append(float(np.sqrt(k.sum())))
                if len(cx) < 3:
                    continue
                b, a = np.polyfit(cx, cy, 1, w=cw)
                r0 = float(np.sqrt(max(a, 0.0)))
                out["at_rest_place"][m] = {"ratio": r0, "slope_per_100px": float(100.0 * b), "bins": len(cx)}
                cells.append(f"{m} {r0:.2f}")
            print(f"  read at the rest place (frames told {thr:.1f} px or more, mean {out['at_rest_place']['told_mean']:.1f} px, {len(full)} eggs; "
                  f"(L^2 - floor^2) / told^2 fitted against the distance): length over told " + ", ".join(cells)
                  + "  (raw frame: the real blur over the told one; restored: the share of the blur left)")
    if far and max(abs(f["dist"]) for f in far) > kernel_dist:
        print("  the same by distance from the rest place (raw frame; how far the egg at rest can stand in for the moving one):")
        edges = [0.0, 0.35, 0.7, 1.4, 2.8, np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [f for f in far if lo <= abs(f["dist"]) / object_size < hi]
            if not sel:
                continue
            leq = np.array([f["input"]["box_eq"] for f in sel])
            rat = np.sqrt(np.maximum(leq ** 2 - floor ** 2, 0.0)) / np.array([f["ell"] for f in sel])
            label = f"{lo:g}-{hi:g} x size" if np.isfinite(hi) else f"over {lo:g} x size"
            ncc = float(np.median([f["ncc"] for f in sel]))
            out["by_distance"][label] = {"n": len(sel), "ratio": float(np.median(rat)), "ncc": ncc}
            print(f"    {label:18s} measured / told {np.median(rat):.2f}, template correlation {ncc:.3f} ({len(sel)} eggs)")
    return out


def moved(egg: Egg, dx: float, dy: float, scale: float = 1.0, belt_axis: str = "y") -> Egg | None:
    """The standing silhouette moved by (dx, dy) and scaled about its centroid for the comparison in the moving frame:
    by `scale` along the belt (the magnification of the place it moved to, relative to where it stood) and by its
    square root across, as the view of a plane under a camera tilted about the across-belt axis scales (the
    along-belt derivative of the projection is the square of the across-belt one). Whole pixels when scale is 1."""
    H, W = egg.mask.shape
    if scale == 1.0:
        dx, dy = int(round(dx)), int(round(dy))
        m = np.zeros_like(egg.mask)
        ys, xs = np.nonzero(egg.mask)
        ys, xs = ys + dy, xs + dx
        keep = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        m[ys[keep], xs[keep]] = True
        return Egg(egg.contour + np.array([dx, dy], np.int32), m, (egg.centroid[0] + dx, egg.centroid[1] + dy), egg.area, egg.descriptors)
    cx, cy = egg.centroid
    sx, sy = (scale, float(np.sqrt(scale))) if belt_axis == "x" else (float(np.sqrt(scale)), scale)
    M = np.float32([[sx, 0.0, cx * (1.0 - sx) + dx], [0.0, sy, cy * (1.0 - sy) + dy]])
    m8 = cv2.warpAffine(egg.mask.astype(np.uint8) * 255, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0) > 127
    if not m8.any():
        return None
    cnts, _ = cv2.findContours(m8.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return None
    mom = cv2.moments(m8.astype(np.uint8), binaryImage=True)
    out = Egg(c.reshape(-1, 2).astype(np.int32), m8, (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]), float(m8.sum()))
    out.descriptors = describe(m8, belt_axis)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", default=None, help="the network (production path); optional if --restorer is given")
    ap.add_argument("--restorer", default=None, metavar="FILE", help="another method on the same frames (tools/restorers/template.py)")
    ap.add_argument("--restorer-set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting of the --restorer file (one of its upper-case constants), e.g. TABLE=classical.json; may be repeated")
    ap.add_argument("--stops", type=int, nargs="*", default=[], help="frame indices of standing frames, one per stop")
    ap.add_argument("--stops-dir", default=None, help="folder of standing frames written by extract_frames.py --stopped (indices read from the names)")
    ap.add_argument("--belt-axis", choices=["x", "y"], required=True)
    ap.add_argument("--duty", type=float, default=None,
                    help="exposure duty cycle (tools/profile_blur.py); without it the blur is read on the moving frames of every stop and the "
                         "duty cycle follows from blur / shift, as tools/infer_video.py does without --duty (a camera on automatic exposure drifts)")
    ap.add_argument("--duty-fallback", type=float, default=0.5, help="duty cycle for a stop whose frames give no reading (only without --duty)")
    ap.add_argument("--duty-readings", type=int, default=6, help="blur readings per stop at most (only without --duty)")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None, help="belt area, as given to extract_frames.py")
    ap.add_argument("--segmenter", default=None, help="the line's segmenter (tools/my_segmenter.py); default: the classical one")
    ap.add_argument("--object-size", type=float, default=150.0, help="rough length of an egg (px)")
    ap.add_argument("--threshold", type=float, default=30.0, help="classical segmenter threshold")
    ap.add_argument("--before", type=int, default=20, help="moving frames to score before each stop")
    ap.add_argument("--after", type=int, default=20, help="moving frames to score after each restart")
    ap.add_argument("--max-still", type=int, default=900, help="look for the restart within this many frames after the stop")
    ap.add_argument("--min-blur", type=float, default=2.0, help="as tools/infer_video.py: frames with less blur are passed through")
    ap.add_argument("--match-radius", type=float, default=0.0, help="an egg is the same egg within this distance of its predicted place (px; default 0.3 x object size)")
    ap.add_argument("--lam-dom", type=float, default=1.0, help="as tools/infer_video.py")
    ap.add_argument("--perspective", action="store_true",
                    help="scale the standing silhouette by the along-belt magnification of the place the egg moved to (a flat-belt model fitted per stop "
                         "from the tracked displacements; the gradient is printed either way). Off by default: eggs are not flat, and on video 2 it "
                         "made the errors larger, not smaller")
    ap.add_argument("--kernel-dist", type=float, default=None, metavar="PX",
                    help="measure the blur kernel on every egg within this distance of its rest place, against the egg at rest, in the raw and the "
                         "restored frames (default 0.5 x object size; 0 switches it off)")
    ap.add_argument("--records", default=None, metavar="FILE", help="also write every per-egg comparison and kernel fit to this JSON file")
    ap.add_argument("--save", default=None, metavar="DIR", help="overlays of the first scored frame of each stretch, per method")
    ap.add_argument("--clips", default=None, metavar="DIR", help="write one .mp4 per stop: every scored moving frame, the methods side by side, outlines drawn")
    ap.add_argument("--clip-fps", type=float, default=5.0, help="frame rate of the clips (slow motion; the video runs at 30)")
    ap.add_argument("--clip-scale", type=float, default=1.0, help="scale the clip frames (0.5 halves a 1640 px panel)")
    ap.add_argument("--out", default=None, help="JSON report")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.ckpt and not args.restorer:
        ap.error("give --ckpt and/or --restorer")
    if args.duty is not None and not 0.0 < args.duty <= 1.0:
        ap.error("--duty is between 0 and 1")
    stops = list(args.stops)
    if args.stops_dir:
        for p in sorted(Path(args.stops_dir).iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.stem.rsplit("_", 1)[-1].isdigit():
                stops.append(int(p.stem.rsplit("_", 1)[-1]))
    stops = sorted(set(stops))
    if not stops:
        ap.error("no stops: give --stops or --stops-dir")
    radius = args.match_radius or 0.3 * args.object_size
    dev = torch.device(args.device)
    methods = ["input"]
    restorer = None
    if args.ckpt:
        cfg, net = load_checkpoint(args.ckpt)
        restorer = Restorer(net, cfg, args.belt_axis, dev)
        methods.append("network")
    hook = load_restorer(args.restorer, parse_settings(args.restorer_set)) if args.restorer else None
    if hook is not None:
        methods.append(hook.name)
    seg = load_segmenter(args.segmenter) if args.segmenter else None
    sync = torch.cuda.synchronize if dev.type == "cuda" else None

    def silhouettes(bgr8: np.ndarray) -> list[Egg]:
        if seg is not None:
            return eggs_from_instances(seg(bgr8), args.belt_axis, args.object_size)
        return egg_silhouettes(bgr8, args.belt_axis, args.object_size, args.threshold)

    def along_x(bgr8: np.ndarray) -> np.ndarray:                                    # for a --restorer: RGB float, belt along x
        rgb = bgr8[..., ::-1].astype(np.float32) / 255.0
        return np.ascontiguousarray(np.rot90(rgb, 1)) if args.belt_axis == "y" else np.ascontiguousarray(rgb)

    def to_native(rgb: np.ndarray) -> np.ndarray:
        rgb = np.rot90(rgb, -1) if args.belt_axis == "y" else rgb
        return np.ascontiguousarray((np.clip(rgb, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    roi = None

    def read_from(start: int):
        """Frames from `start` on, as (index, view)."""
        nonlocal roi
        start = max(start, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        while pos < start:                                                          # some decoders land on the key frame before
            if not cap.grab():
                return
            pos += 1
        idx = start
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if roi is None:
                roi = check_roi(args.roi, frame.shape[1], frame.shape[0])
            yield idx, (frame if roi is None else np.ascontiguousarray(frame[roi[1] : roi[3], roi[0] : roi[2]]))
            idx += 1

    def measure(prev_small: np.ndarray | None, small: np.ndarray, s: float) -> float | None:
        if prev_small is None:
            return None
        pc = phase_correlation(prev_small, small, min_shift=1.0)
        if pc is None:
            return None
        dx, dy, q = pc
        d = (dx if args.belt_axis == "x" else dy) / s
        return float(d) if q >= QUALITY_MIN and abs(d) > 1.0 else None

    def rest_before(stop: int) -> int | None:
        """The last frame before `stop` in which the belt still moved (None if none within --max-still frames)."""
        end = stop
        while end > 0 and stop - end < args.max_still:
            start = max(end - 150, 0)
            prev_small, last_moving = None, None
            for idx, view in read_from(start):
                if idx > end:
                    break
                small, s = reduced_linear(view)
                if measure(prev_small, small, s) is not None and idx < stop:
                    last_moving = idx
                prev_small = small
            if last_moving is not None:
                return last_moving
            end = start
        return None

    # ---- the timeline of every stop ------------------------------------------------------------------------------
    timelines: list[tuple[int, list[Frame], int]] = []                                # (stop index, frames in order, position of the stop)
    duties: dict[int, dict] = {}
    t_read = time.perf_counter()
    for stop in stops:
        if not 0 <= stop < n_frames:
            print(f"stop {stop}: outside the video ({n_frames} frames), skipped")
            continue
        rest = rest_before(stop)
        if rest is None:
            print(f"stop {stop}: no belt motion within {args.max_still} frames before it; is it a standing frame of a stop? Skipped.")
            continue
        frames: list[Frame] = []
        pending: deque[Frame] = deque(maxlen=LEAD)                                     # the last standing frames before the restart (context)
        prev_small = None
        n_after = still = 0
        started = False
        for idx, view in read_from(rest - args.before - LEAD + 1):
            small, s = reduced_linear(view)
            d = measure(prev_small, small, s)
            prev_small = small
            fr = Frame(idx, view, d)
            if idx < stop:
                if idx <= rest or still < STANDING_MAX:
                    frames.append(fr)
                else:
                    pending.append(fr)                                                 # a long rest before the stop frame is not kept either
                still += idx > rest
                continue
            if idx == stop:
                frames.extend(pending)
                pending.clear()
                still = 0
                frames.append(fr)
                if d is not None:
                    break
                continue
            if not started:                                                            # waiting for the restart
                if d is not None:
                    started = True
                    n_after = 1
                    frames.extend(pending)
                    frames.append(fr)
                else:
                    still += 1
                    if still <= STANDING_MAX:
                        frames.append(fr)                                              # scored as standing
                    else:
                        pending.append(fr)                                             # a long rest is not kept in memory
                    if still > args.max_still:
                        break
            else:
                frames.append(fr)
                n_after += 1 if d is not None else 0
                if d is None or n_after > args.after + LEAD:
                    break                                                              # the quota and LEAD context frames beyond it
        pos = next((i for i, f in enumerate(frames) if f.index == stop), None)
        if pos is None:
            print(f"stop {stop}: could not be read, skipped")
            continue
        if frames[pos].shift is not None:
            print(f"stop {stop}: the belt moves in this frame ({frames[pos].shift:+.1f} px); give a standing frame. Skipped.")
            continue
        # kinds: walk back from the stop through the standing frames, then the moving frames before the rest
        k = pos
        while k > 0 and frames[k - 1].shift is None:
            k -= 1
        for f in frames[k:pos]:
            f.kind = "standing"
        n_before = 0
        j = k - 1
        while j >= 0 and frames[j].shift is not None and n_before < args.before:
            frames[j].kind = "before"
            n_before += 1
            j -= 1
        n_aft = 0
        j = pos + 1
        while j < len(frames) and frames[j].shift is None:
            frames[j].kind = "standing"                                                # standing frames after the stop frame count too
            j += 1
        while j < len(frames) and frames[j].shift is not None and n_aft < args.after:
            frames[j].kind = "after"
            n_aft += 1
            j += 1
        # the duty cycle of this stop: given, or read on the steadily moving frames as tools/infer_video.py reads it
        duty = args.duty
        readings: list[tuple[int, float, float, float]] = []                           # (frame, blur, conf, |shift|)
        if duty is None:
            ax = 1 if args.belt_axis == "x" else 0
            recent_s: list[float] = []
            for j, f in enumerate(frames):
                recent_s = (recent_s + [abs(f.shift)])[-3:] if f.shift is not None else []
                steady = len(recent_s) == 3 and max(recent_s) - min(recent_s) <= STEADY * float(np.median(recent_s))
                if not steady or f.kind not in ("before", "after") or j == 0 or frames[j - 1].index != f.index - 1 or len(readings) >= args.duty_readings:
                    continue
                luma_prev = (frames[j - 1].view.astype(np.float32) / 255.0) @ LUMA_BGR
                luma = (f.view.astype(np.float32) / 255.0) @ LUMA_BGR
                vec = (f.shift, 0.0) if ax == 1 else (0.0, f.shift)
                belt, _ = belt_layer_mask(luma_prev, luma, vec)
                objects = object_mask(belt, belt_axis=ax)
                gray = luma ** 2.2
                ell_m, conf, diag = estimate_blur_length_xref(np.ascontiguousarray(gray if ax == 1 else gray.T),
                                                              mask=np.ascontiguousarray(objects if ax == 1 else objects.T))
                if diag.get("n_patches", 0) >= 6 and conf >= 0.4 and ell_m > 0:
                    readings.append((f.index, float(ell_m), float(conf), abs(f.shift)))
                    f.blur_read = float(ell_m)
            if len(readings) >= 2:
                duty = float(np.clip(np.median([b / sh for _, b, _, sh in readings]), 0.02, 1.0))
        # the production blur estimate, in time order (the recent shifts restart at every frame without a shift)
        recent: list[float] = []
        for f in frames:
            recent = (recent + [abs(f.shift)])[-3:] if f.shift is not None else []
            s_use = blur_shift(recent) if f.shift is not None else None
            f.ell = (duty if duty is not None else args.duty_fallback) * s_use * args.lam_dom if s_use is not None else None
        duties[stop] = {"duty": duty if duty is not None else args.duty_fallback, "given": args.duty is not None,
                        "readings": [{"frame": fi, "blur_px": b, "conf": c, "shift_px": sh} for fi, b, c, sh in readings]}
        cum = np.cumsum([f.shift or 0.0 for f in frames])                               # where the belt is, relative to the first frame
        for f, c in zip(frames, cum):
            f.offset = float(c - cum[pos])                                             # standing content sits here in this frame
        n_stand = sum(f.kind == "standing" for f in frames)
        timelines.append((stop, frames, pos))
        d = duties[stop]
        told = (f"duty {d['duty']:.2f} given" if d["given"] else
                (f"duty {d['duty']:.2f} read from {len(d['readings'])} frames (blur {np.median([r['blur_px'] for r in d['readings']]):.1f} px at "
                 f"{np.median([r['shift_px'] for r in d['readings']]):.1f} px/frame)" if d["readings"] and len(d["readings"]) >= 2 else
                 f"no reading, duty {d['duty']:.2f} assumed"))
        print(f"stop {stop}: {n_before} moving frames before the rest, {n_stand} standing, {n_aft} after the restart; {told}"
              + (f" (no restart within {args.max_still} frames)" if n_aft == 0 and not started else ""), flush=True)
    cap.release()
    if not timelines:
        sys.exit("no usable stop")
    print(f"decoding and shift measurement: {time.perf_counter() - t_read:.0f} s", flush=True)

    # ---- track every standing egg through the moving frames ----------------------------------------------------
    # The whole-frame shift predicts where an egg went; the egg found there in the raw frame says where it is. Tracking
    # each egg on its own absorbs what one shift per frame cannot: the camera's sway across the belt and, on an oblique
    # view, the shift that grows down the frame. The standing silhouette is then moved to the tracked place.
    def track(frames: list[Frame], pos: int, ref: list[Egg], dets: dict[int, list[Egg]]) -> dict[int, dict[int, tuple[float, float]]]:
        """{frame position: {standing egg index: (cx, cy)}} for every frame that may be scored, the stop frame included."""
        where: dict[int, dict[int, tuple[float, float]]] = {pos: {i: e.centroid for i, e in enumerate(ref)}}
        measured: set[tuple[int, int]] = set()
        for direction in (-1, 1):
            misses: dict[int, int] = {}
            j = pos + direction
            while 0 <= j < len(frames) and frames[j].kind != "context":
                prev = where[j - direction]
                fr = frames[j]
                if fr.shift is None:                                                   # standing: nothing moved
                    where[j] = dict(prev)
                    j += direction
                    continue
                # content at frame j relative to the frame next to it on the stop's side:
                #   forward: c_j = c_{j-1} + shift_j;   backward: c_j = c_{j+1} - shift_{j+1}
                d = fr.shift if direction > 0 else -(frames[j + 1].shift or 0.0)
                vec = (d, 0.0) if args.belt_axis == "x" else (0.0, d)
                found = dets.get(j, [])
                used: set[int] = set()
                cur: dict[int, tuple[float, float]] = {}
                for i, (cx, cy) in prev.items():
                    px, py = cx + vec[0], cy + vec[1]
                    best, bd = None, radius
                    for n, e in enumerate(found):
                        dd = float(np.hypot(e.centroid[0] - px, e.centroid[1] - py))
                        if dd < bd and n not in used:
                            best, bd = n, dd
                    if best is not None:
                        used.add(best)
                        cur[i] = found[best].centroid
                        measured.add((j, i))
                        misses[i] = 0
                    else:
                        misses[i] = misses.get(i, 0) + 1
                        if misses[i] <= 2:                                             # coast on the prediction for two frames
                            cur[i] = (px, py)
                where[j] = cur
                j += direction
        return where, measured

    def magnification(frames: list[Frame], where: dict, measured: set, ax_i: int) -> tuple[float, float, int]:
        """Linear fit of the local magnification along the belt axis: an egg's own displacement over the frame's shift,
        against its position; returns (a, b, n) for mag(p) = a + b * p (1 at the frame's average). The view of a camera
        that is not square to the belt magnifies one end of the frame more than the other, and an egg standing there
        is not the size it had while moving elsewhere; the shift of the belt measures that magnification directly."""
        ps, rs = [], []
        for j, fr in enumerate(frames):
            if fr.shift is None or j - 1 not in where or j not in where:
                continue
            for i, c in where[j].items():
                if (j, i) in measured and (j - 1, i) in measured and i in where[j - 1]:
                    d = c[ax_i] - where[j - 1][i][ax_i]
                    r = d / fr.shift
                    if 0.5 < r < 1.5:
                        ps.append(0.5 * (c[ax_i] + where[j - 1][i][ax_i]))
                        rs.append(r)
        if len(ps) < 20 or (max(ps) - min(ps)) < 80:
            return 1.0, 0.0, len(ps)
        b, a = np.polyfit(np.array(ps), np.array(rs), 1)
        if abs(b) * (max(ps) - min(ps)) < 0.005:                                        # under half a per cent across the frame: nothing to correct
            return 1.0, 0.0, len(ps)
        return float(a), float(b), len(ps)

    # ---- restore, segment, compare -------------------------------------------------------------------------------
    per_egg: dict[str, list[dict]] = {m: [] for m in methods}                        # one record per matched egg
    per_egg["standing"] = []
    kfits: list[dict] = []                                                             # kernel fits against the egg at rest
    kernel_dist = 0.5 * args.object_size if args.kernel_dist is None else args.kernel_dist
    kernel_limit = max(kernel_dist, 3.0 * args.object_size) if kernel_dist > 0 else 0.0   # fitted out to here; the table is within kernel_dist
    mags: dict[int, dict] = {}
    psnr_rows: list[dict] = []
    unmatched = {m: 0 for m in methods}
    passed_through = n_moving = 0
    clip_writers: dict[int, cv2.VideoWriter] = {}
    for stop, frames, pos in timelines:
        ref = silhouettes(frames[pos].view)
        if not ref:
            print(f"stop {stop}: no egg in the standing frame, skipped")
            continue
        if restorer is not None:
            restorer.reset()
        scored = [j for j, f in enumerate(frames) if f.kind != "context"]
        dets = {j: silhouettes(frames[j].view) for j in scored if frames[j].shift is not None}   # the raw moving frames, once
        where, measured = track(frames, pos, ref, dets)
        ax_i = 0 if args.belt_axis == "x" else 1
        mag_a, mag_b, mag_n = magnification(frames, where, measured, ax_i)               # a diagnostic; applied only with --perspective
        mags[stop] = {"a": mag_a, "b": mag_b, "samples": mag_n, "applied": bool(args.perspective and mag_b != 0.0)}
        if mag_b != 0.0:
            print(f"stop {stop}: egg displacement over belt shift changes by {1e4 * mag_b / mag_a:+.2f} % per 100 px along the belt axis "
                  f"({mag_n} samples){'; the standing silhouettes are scaled by it' if args.perspective else ''}", flush=True)
        if not args.perspective:
            mag_b = 0.0
        # the blur kernel against the egg at rest: linear light, the belt along axis 0 of every array
        along0 = (lambda a: a) if args.belt_axis == "y" else (lambda a: np.ascontiguousarray(a.T))
        ref_lin = along0(linear_luma(frames[pos].view)) if kernel_limit > 0 else None
        ref_masks = [along0(e.mask) for e in ref] if kernel_limit > 0 else []
        ells = [f.ell for f in frames if f.ell]
        half = int(np.clip(np.ceil(0.75 * max(ells)) + 4, 5, 18)) if ells else 5
        if kernel_limit > 0 and ells and max(ells) >= args.min_blur:
            # the same measurement on the stop frame blurred synthetically by the length told at full speed: what each
            # method leaves when the blur is exactly the box it is told, on the very eggs of this stop
            full = [e for e in ells if e >= 0.85 * float(np.percentile(ells, 75))]
            L_syn = float(np.median(full))
            syn = synthetic_blur(frames[pos].view, L_syn, args.belt_axis)
            syn_out: dict[str, np.ndarray] = {}
            if restorer is not None:
                restorer.reset()
                syn_out["network"], _, _ = restorer(syn, L_syn, L_syn / max(duties[stop]["duty"], 1e-3))
                restorer.reset()
            if hook is not None:
                out_x, _ = run_restorer(hook, [along_x(syn)] * hook.frames, L_syn, sync)
                syn_out[hook.name] = to_native(out_x)
            syn_lin = {m: along0(linear_luma(v)) for m, v in syn_out.items()}
            syn_in = along0(linear_luma(syn))
            for i in range(len(ref)):
                fit = fit_kernel(ref_lin, syn_in, ref_masks[i], (0, 0), half, ell=L_syn, method_tests=syn_lin)
                if fit is not None:
                    kfits.append({"stop": stop, "frame": frames[pos].index, "kind": "synthetic", "ell": L_syn, "egg": i, "dist": 0.0, "half": half, **fit})
        n_stand_done = 0
        writer = None
        for j, fr in enumerate(frames):
            if fr.kind == "context" or (fr.kind == "standing" and n_stand_done >= STANDING_MAX):
                continue
            n_stand_done += fr.kind == "standing"
            places = where.get(j, {})
            moved_ref, moved_idx = [], []
            dists: dict[int, float] = {}
            for i, e in enumerate(ref):
                if i not in places:
                    continue                                                           # lost by the tracker
                dx, dy = places[i][0] - e.centroid[0], places[i][1] - e.centroid[1]
                dists[i] = dx if args.belt_axis == "x" else dy                         # along the belt, from the rest place
                scale = 1.0
                if mag_b != 0.0:
                    scale = float(np.clip((mag_a + mag_b * places[i][ax_i]) / (mag_a + mag_b * e.centroid[ax_i]), 0.8, 1.25))
                m_e = moved(e, dx, dy, scale, args.belt_axis)
                if m_e is not None and m_e.mask.sum() >= 0.98 * e.area * scale ** 1.5:    # still whole in the frame
                    moved_ref.append(m_e)
                    moved_idx.append(i)
            outputs: dict[str, np.ndarray] = {"input": fr.view}
            if fr.kind != "standing":
                n_moving += 1
                if fr.ell is None or fr.ell < args.min_blur:
                    passed_through += 1                                               # production passes such frames through
                else:
                    if restorer is not None:
                        outputs["network"], _, _ = restorer(fr.view, fr.ell, abs(fr.shift or 0.0))
                    if hook is not None:
                        seq = [along_x(fr.view)]
                        if hook.frames > 1:                                           # the real neighbours, replicated at the ends
                            h = hook.frames // 2
                            seq = [along_x(frames[min(max(j + k, 0), len(frames) - 1)].view) for k in range(-h, h + 1)]
                        out_x, _ = run_restorer(hook, seq, fr.ell, sync)
                        outputs[hook.name] = to_native(out_x)
            if kernel_limit > 0 and j != pos and (fr.kind == "standing" or fr.ell is not None):
                # the kernel that takes each egg at rest to the same egg here, in the raw frame and in every restored one
                lin = {m: along0(linear_luma(im)) for m, im in outputs.items()}
                for i in moved_idx:
                    if abs(dists[i]) > kernel_limit or (fr.kind != "standing" and (j, i) not in measured):
                        continue
                    o = (int(round(places[i][1] - ref[i].centroid[1])), int(round(places[i][0] - ref[i].centroid[0])))
                    o = o if args.belt_axis == "y" else (o[1], o[0])
                    fit = fit_kernel(ref_lin, lin["input"], ref_masks[i], o, half, ell=fr.ell or 0.0,
                                     method_tests={m: v for m, v in lin.items() if m != "input"})
                    if fit is not None:
                        kfits.append({"stop": stop, "frame": fr.index, "kind": fr.kind, "ell": fr.ell, "egg": i, "dist": round(float(dists[i]), 1),
                                      "half": half, **fit})
            panels: list[np.ndarray] = []
            for m in (methods if fr.kind != "standing" else ["input"]):
                if m not in outputs:
                    continue
                eggs = dets[j] if (m == "input" and j in dets) else silhouettes(outputs[m])
                pairs = match_indices(moved_ref, eggs, radius)
                res = compare(moved_ref, eggs, pairs=[(moved_ref[a], eggs[b]) for a, b in pairs])
                key = "standing" if fr.kind == "standing" else m
                for n, (a, b) in enumerate(pairs):
                    i = moved_idx[a]
                    rd, td = ref[i].descriptors, eggs[b].descriptors
                    per_egg[key].append({"stop": stop, "frame": fr.index, "kind": fr.kind, "ell": fr.ell, "egg": i, "dist": round(float(dists[i]), 1),
                                         "ref_along": rd.get("extent_along"), "ref_across": rd.get("extent_across"),
                                         # the egg at rest and the egg in this frame as a grader reads them (absolute values, px and px^2)
                                         "ref_area": float(ref[i].area), "ref_length": rd.get("length"), "ref_width": rd.get("width"), "ref_shape_index": rd.get("shape_index"),
                                         "test_area": float(eggs[b].area), "test_length": td.get("length"), "test_width": td.get("width"), "test_shape_index": td.get("shape_index"),
                                         **{k: res[k][n] for k in KEYS}})
                if key != "standing":
                    unmatched[m] += len(moved_ref) - len(pairs)
                want_still = args.save and fr.kind != "standing" and all(f.kind != fr.kind for f in frames[:j])
                if (want_still or args.clips) and fr.kind != "standing":
                    vis = outputs[m].copy()
                    for e in moved_ref:
                        cv2.polylines(vis, [e.contour.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
                    for e in eggs:
                        cv2.polylines(vis, [e.contour.reshape(-1, 1, 2)], True, (0, 0, 255), 2)
                    along = float(np.mean(res["extent_along"])) if res["extent_along"] else float("nan")
                    fs = float(np.clip(vis.shape[1] / 1400.0, 0.45, 0.9))                 # text that fits the panel
                    cv2.putText(vis, f"{m}  frame {fr.index}  blur {fr.ell or 0:.1f} px  along {along:+.1f} px  ({len(pairs)} eggs)", (10, int(14 + 26 * fs)),
                                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2 if fs > 0.6 else 1, cv2.LINE_AA)
                    if want_still:
                        Path(args.save).mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(Path(args.save) / f"track_{stop}_{fr.kind}_{m.replace(' ', '_')}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if args.clips:
                        panels.append(vis)
            if args.clips and panels:
                Path(args.clips).mkdir(parents=True, exist_ok=True)
                while len(panels) < len(methods):                                     # a passed-through frame: the input stands in
                    panels.append(panels[0])
                frame_out = np.concatenate(panels, axis=1)
                if args.clip_scale != 1.0:
                    frame_out = cv2.resize(frame_out, None, fx=args.clip_scale, fy=args.clip_scale, interpolation=cv2.INTER_AREA)
                if writer is None:
                    path = Path(args.clips) / f"track_{stop}.mp4"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.clip_fps, (frame_out.shape[1], frame_out.shape[0]))
                    clip_writers[stop] = writer
                fs = float(np.clip(frame_out.shape[1] / 2400.0, 0.4, 0.7))
                cv2.putText(frame_out, f"stop {stop}: {fr.kind} the rest; green = standing silhouette moved to the tracked place, red = found", (10, frame_out.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), 1, cv2.LINE_AA)
                writer.write(frame_out)
            if fr.kind != "standing" and moved_ref and len(outputs) > 1:              # PSNR on the egg masks against the moved standing frame
                src = frames[pos].view
                H, W = src.shape[:2]
                ref_view = np.zeros_like(src)
                dxs = [int(round(places[i][0] - ref[i].centroid[0])) for i in moved_idx]
                dys = [int(round(places[i][1] - ref[i].centroid[1])) for i in moved_idx]
                dx, dy = int(np.median(dxs)), int(np.median(dys))
                ys, xs, ye, xe = max(dy, 0), max(dx, 0), H + min(dy, 0), W + min(dx, 0)
                ref_view[ys:ye, xs:xe] = src[ys - dy : ye - dy, xs - dx : xe - dx]
                mask = np.zeros((H, W), bool)
                for e in moved_ref:
                    mask |= e.mask
                row = {"stop": stop, "frame": fr.index, "kind": fr.kind, "ell": fr.ell}
                for m, im in outputs.items():
                    row[m] = psnr(im.astype(np.float32) / 255.0, ref_view.astype(np.float32) / 255.0, mask)
                psnr_rows.append(row)
        if writer is not None:
            writer.release()
    if clip_writers:
        print(f"clips written: {', '.join(f'track_{s}.mp4' for s in clip_writers)} in {args.clips} ({args.clip_fps} frames per second: slow motion)")

    # ---- report --------------------------------------------------------------------------------------------------
    def stats(recs: list[dict]) -> dict:
        out = {"n": len(recs)}
        for k in KEYS:
            v = np.array([r[k] for r in recs], np.float64)
            out[k] = {"mean": float(v.mean()) if len(v) else None, "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None}
        return out

    def paired(a: list[dict], b: list[dict]) -> dict:
        """b minus a per egg (the same stop, frame and standing egg)."""
        ia = {(r["stop"], r["frame"], r["egg"]): r for r in a}
        diffs: dict[str, list[float]] = {k: [] for k in KEYS}
        for r in b:
            q = ia.get((r["stop"], r["frame"], r["egg"]))
            if q is None:
                continue
            for k in KEYS:
                diffs[k].append(r[k] - q[k])
        return {k: {"mean": float(np.mean(v)) if v else None, "se": float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": len(v)}
                for k, v in diffs.items()}

    def fmt(s: dict, k: str, f: str = "+.2f") -> str:
        v = s[k]["mean"]
        return "-" if v is None else format(v, f)

    def line(name: str, s: dict, n: int, iou_f: str = ".3f", extra: str = "") -> str:
        return (f"  {name[:12]:12s} {n:5d} {fmt(s, 'iou', iou_f):>6s} {fmt(s, 'boundary_px', '.2f' if iou_f == '.3f' else '+.2f'):>10s} "
                f"{fmt(s, 'extent_along'):>9s} {fmt(s, 'extent_across'):>10s} {fmt(s, 'length'):>10s} {fmt(s, 'width'):>9s} "
                f"{fmt(s, 'shape_index', '+.3f'):>10s} {fmt(s, 'area_pct'):>7s}{extra}")

    moving_recs = {m: [r for r in per_egg[m] if r["ell"] is not None and r["ell"] >= args.min_blur] for m in methods}   # the frames production restores
    bins = sorted({int(round(r["ell"])) for r in moving_recs["input"]})
    report = {"video": args.video, "ckpt": args.ckpt, "restorer": args.restorer, "restorer_settings": args.restorer_set, "duty": args.duty, "duty_per_stop": duties, "magnification_per_stop": mags,
              "perspective": bool(args.perspective), "belt_axis": args.belt_axis,
              "segmenter": args.segmenter or "classical", "stops": [s for s, _, _ in timelines], "before": args.before, "after": args.after,
              "moving_frames": n_moving, "passed_through": passed_through, "unmatched": unmatched, "rows": {}, "psnr": {}}
    print(f"\n{len(timelines)} stops, {n_moving} moving frames ({passed_through} passed through by the production rule), "
          f"segmenter: {'yours, ' + args.segmenter if seg else 'classical'}; errors are test minus the standing silhouette moved to the frame")
    if args.duty is None:
        read = [d["duty"] for d in duties.values() if len(d["readings"]) >= 2]
        print(f"duty cycle read per stop: {len(read)} of {len(duties)} stops gave a reading"
              + (f", {min(read):.2f} to {max(read):.2f} (median {float(np.median(read)):.2f}); the others use {args.duty_fallback:.2f}" if read else ""))
    head = (f"  {'':12s} {'eggs':>5s} {'IoU':>6s} {'contour px':>10s} {'along px':>9s} {'across px':>10s} {'length px':>10s} {'width px':>9s} "
            f"{'shape idx':>10s} {'area %':>7s}")
    for label, pick in [("standing frames (floor)", None)] + [(f"blur {b} px", b) for b in bins] + [("all moving frames", -1)]:
        print(f"\n{label}")
        print(head)
        row = {}
        if pick is None:
            s = stats(per_egg["standing"])
            row["standing"] = s
            print(line("standing", s, s["n"]))
        else:
            sel = {m: [r for r in moving_recs[m] if pick == -1 or int(round(r["ell"])) == pick] for m in methods}
            for m in methods:
                s = stats(sel[m])
                row[m] = s
                print(line(m, s, s["n"]))
            for m in methods[1:]:
                d = paired(sel["input"], sel[m])
                row[f"{m} minus input"] = d
                se = d["boundary_px"]["se"]
                print(line("d " + m, d, d["boundary_px"]["n"], "+.3f", f"   (contour +- {se:.2f})" if se is not None else ""))
        report["rows"][label] = row
    # by distance from the rest place: how far the standing silhouette can stand in for the moving egg
    report["by_distance"] = {}
    edges = [0.0, 0.35, 0.7, 1.4, 2.8, np.inf]
    print(f"\nby distance along the belt from the rest place (object size {args.object_size:g} px; along, across, area; "
          f"'d' = paired difference, method minus input; n in brackets):")
    for lo, hi in zip(edges[:-1], edges[1:]):
        pick = (lambda r, lo=lo, hi=hi: lo <= abs(r.get("dist", 0.0)) / args.object_size < hi)
        sel = {m: [r for r in moving_recs[m] if pick(r)] for m in methods}
        if not sel["input"]:
            continue
        label = f"{lo:g}-{hi:g} x size" if np.isfinite(hi) else f"over {lo:g} x size"
        store = {"told_ell": float(np.mean([r["ell"] for r in sel["input"]]))}
        cells = []
        for m in methods:
            st = stats(sel[m])
            store[m] = st
            if st["n"]:
                cells.append(f"{m[:8]} {st['extent_along']['mean']:+.1f} {st['extent_across']['mean']:+.1f} {st['area_pct']['mean']:+.1f}%")
        for m in methods[1:]:
            d = paired(sel["input"], sel[m])
            store[f"{m} minus input"] = d
            if d["extent_along"]["mean"] is not None:
                cells.append(f"d {m[:8]} {d['extent_along']['mean']:+.1f}")
        report["by_distance"][label] = store
        print(f"  {label:18s} told {store['told_ell']:4.1f} px ({len(sel['input'])}) " + " | ".join(cells))
    # the blur kernel measured on the eggs themselves, against the same eggs at rest
    if kernel_dist > 0 and kfits:
        report["kernel"] = kernel_report(kfits, methods, kernel_dist, args.min_blur, args.object_size)
    # the same, broken down by stop and by side of the rest: where a bias comes from, and whether slowing down and speeding up differ
    report["by_stop"] = {}
    report["by_kind"] = {}
    print("\nby stop and by side of the rest (all moving frames; along, width, area, shape index; n in brackets):")
    groups = [(f"stop {st}", lambda r, st=st: r["stop"] == st) for st, _, _ in timelines] + \
             [("before the rest", lambda r: r["kind"] == "before"), ("after the restart", lambda r: r["kind"] == "after")]
    for label, pick in groups:
        sel = {m: [r for r in moving_recs[m] if pick(r)] for m in methods}
        if not sel["input"]:
            continue
        cells = []
        store = {}
        for m in methods:
            st = stats(sel[m])
            store[m] = st
            if st["n"]:
                cells.append(f"{m[:8]} {st['extent_along']['mean']:+.1f} {st['width']['mean']:+.1f} {st['area_pct']['mean']:+.1f}% {st['shape_index']['mean']:+.3f} ({st['n']})")
        (report["by_stop"] if label.startswith("stop") else report["by_kind"])[label] = store
        print(f"  {label:18s} " + " | ".join(cells))
    if psnr_rows:
        print("\nPSNR on the egg masks against the moved standing frame (dB, mean over the restored moving frames):")
        for m in methods:
            v = [r[m] for r in psnr_rows if m in r]
            report["psnr"][m] = float(np.mean(v)) if v else None
            print(f"  {m[:12]:12s} {np.mean(v):6.2f}" if v else f"  {m[:12]:12s}   -")
        for m in methods[1:]:
            d = [r[m] - r["input"] for r in psnr_rows if m in r]
            if d:
                report["psnr"][f"{m} minus input"] = float(np.mean(d))
                print(f"  {m[:12]:12s} minus input {np.mean(d):+.2f} +- {(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0:.2f}")
    print(f"\nunmatched standing eggs per method (left the frame, cut by its edge, or not found): {unmatched}")
    print("Errors are means over the matched eggs; 'd <method>' is the paired difference method minus input on the same eggs (+- the standard "
          "error of the contour difference). The standing row is the floor: the segmenter on standing frames against the stop frame.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"written to {args.out}")
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        Path(args.records).write_text(json.dumps({"video": args.video, "object_size": args.object_size, "belt_axis": args.belt_axis,
                                                  "duty_per_stop": duties, "silhouettes": per_egg, "kernels": kfits}))
        print(f"per-egg records written to {args.records}")


if __name__ == "__main__":
    main()
