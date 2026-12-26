"""Does restoration give the grader back the shape of the egg? Silhouette errors on sharp frames with a known blur.

    python tools/shape_eval.py --ckpt runs/m6/ckpt.pt --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150 --out experiments/results/shape_m6.json

(One line.) Every sharp frame is blurred with a known box along the belt and passed through the camera
model, as in tools/evaluate.py. One fixed classical segmenter (beltfold/shape.py: background by a median
along the rods, difference threshold, morphology, convex hull) extracts the egg silhouettes of the sharp
frame (the truth), of the blurred frame, of the frame restored by the network, and of the frame restored
by a Wiener filter that is told the blur length (--wiener domain:strength:prior; default the filter that
was best for the eggs of video 2 at 9.5 px with the camera model). A network trained with an occupancy
head (train.py --occ-dir) is also judged by that head's own silhouette map, through the same rules. Each
silhouette is matched to the truth egg at the same place and its errors are reported: IoU, mean contour
distance, the signed error of the extents along and across the belt, of the length, width, shape index
and asymmetry, and the RMS difference of the normalised elliptic Fourier coefficients. Eggs that touch
each other or the frame edge are not used.

Your own instance segmenter instead of the classical one: --segmenter my_segmenter.py, a filled-in copy
of tools/segmenter_template.py that defines segment(bgr) -> list of masks. It then draws the truth from
the sharp frame and the silhouettes of every test frame, and is judged on its own outline (no convex
hull). The classical segmenter is a transparent stand-in; the segmenter of the grading line is the
instrument that matters.

What to expect: a box blur turns the ends of a silhouette along the belt into occupancy ramps of the
blur length, so a threshold segmenter sees the extent along the belt grow or shrink by (1 - 2 c0) L for a
threshold at occupancy c0 (beltfold.shape.ramp_extent_bias); across the belt nothing changes. The report
prints that prediction for c0 = 0.5 and 0.3 beside the measured along-belt errors.

--restorer FILE judges another method instead of the network (a file defining restore(img, blur_px); see
tools/restorers/template.py and the wrappers beside it); --ckpt is not needed then. Video methods get the
sharp frame moving along the belt by --restorer-shift px per frame (default twice the blur).

--truth adds a second table against outlines drawn by hand: labelme JSON files named like the frames,
beside them (plain --truth) or in a folder (--truth DIR). Every method's silhouettes, and the segmenter's
own silhouettes of the sharp frame, are scored against them: IoU, mean contour distance, Boundary IoU and
boundary F-score within 1 and 2 px (Cheng et al. 2021; Perazzi et al. 2016), and the signed errors of
length, width, shape index and area. The first table says what restoration gives back of the at-rest
outline; this one says how far each outline is from a reference that does not come from the segmenter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.imfile import check_roi, imread  # noqa: E402
from beltfold.kinematics import Canonicalizer  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.restorers import load_restorer, parse_settings, run_restorer, translated_sequence  # noqa: E402
from beltfold.shape import (  # noqa: E402
    compare, egg_silhouettes, eggs_from_instances, eggs_from_mask, load_segmenter, masks_from_labelme, match_indices, ramp_extent_bias,
)
from evaluate import IMG_EXT, degrade, wiener_one  # noqa: E402

KEYS = ("iou", "boundary_px", "extent_along", "extent_across", "length", "width", "shape_index", "asymmetry", "efd_rms")
TRUTH_TOL = (1.0, 2.0)                                                            # px: Boundary IoU and boundary F-score tolerances
TRUTH_KEYS = ("iou", "boundary_px", "biou_1px", "bf_1px", "biou_2px", "bf_2px", "length", "width", "shape_index", "area_pct")


def to_bgr8(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((np.clip(rgb, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))


def mean_se(v: list[float]) -> tuple[float, float]:
    a = np.array(v, np.float64)
    if len(a) > 1:
        return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))
    return (float(a.mean()) if len(a) else float("nan")), float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="checkpoint of the network (not needed with --restorer)")
    ap.add_argument("--restorer", default=None, metavar="FILE", help="judge this method instead of the network (tools/restorers/template.py)")
    ap.add_argument("--restorer-set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting of the --restorer file (one of its upper-case constants), e.g. TABLE=classical.json; may be repeated")
    ap.add_argument("--restorer-shift", type=float, default=0.0, metavar="PX", help="video methods: belt shift per frame of the synthetic sequence (default 2 x blur)")
    ap.add_argument("--truth", nargs="?", const="beside", default=None, metavar="DIR",
                    help="labelme outlines of the sharp frames (<frame>.json beside them, or in DIR): adds a table against them")
    ap.add_argument("--sharp-dir", required=True)
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--blur", type=float, nargs="+", default=[4.4, 9.5], help="blur lengths to add (px)")
    ap.add_argument("--object-size", type=float, default=150.0, help="rough length of an egg (px)")
    ap.add_argument("--threshold", type=float, default=30.0, help="classical segmenter: colour distance from the rod background that marks a pixel")
    ap.add_argument("--segmenter", default=None, help="Python file defining segment(bgr) -> list of masks: your own instance segmenter (tools/segmenter_template.py)")
    ap.add_argument("--wiener", default="linear:0.002:3", help="domain:strength:prior of the Wiener reference, or 'none'")
    ap.add_argument("--plain", action="store_true", help="box blur only, no camera model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save", default=None, help="folder for overlays of the silhouettes (first frame per blur length)")
    ap.add_argument("--out", default=None, help="JSON report")
    ap.add_argument("--records", default=None, metavar="FILE",
                    help="also write every egg's descriptors (area, length, width, shape index, extents) in the sharp frame, in the hand-drawn "
                         "outline if any, and in every method's frame, per blur length: the input of tools/grading_eval.py")
    args = ap.parse_args()
    if not args.ckpt and not args.restorer:
        ap.error("give --ckpt (the network) or --restorer (another method)")
    files = sorted(p for p in Path(args.sharp_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {args.sharp_dir}")
    dev = torch.device(args.device)
    hook = load_restorer(args.restorer, parse_settings(args.restorer_set)) if args.restorer else None
    if hook is None:
        cfg, net = load_checkpoint(args.ckpt)
        net = net.eval().to(dev)
        half = dev.type == "cuda"
        if half:
            net = net.half()
        can = Canonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y)
    else:
        cfg = net = can = None
        half = False
    method = hook.name if hook else "network"
    sync = torch.cuda.synchronize if torch.cuda.is_available() else None
    wkey = None
    if args.wiener != "none":
        dom, eps, prior = args.wiener.split(":")
        wkey = (dom, float(eps), float(prior))
    seg = load_segmenter(args.segmenter) if args.segmenter else None

    def silhouettes(bgr8: np.ndarray):                                                 # the one instrument for truth and test frames
        if seg is not None:
            return eggs_from_instances(seg(bgr8), args.belt_axis, args.object_size)
        return egg_silhouettes(bgr8, args.belt_axis, args.object_size, args.threshold)

    def along_x(img: np.ndarray) -> np.ndarray:                                       # the network and the blur work with the belt along x
        return np.ascontiguousarray(np.rot90(img, 1)) if args.belt_axis == "y" else img

    def native(img: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.rot90(img, -1)) if args.belt_axis == "y" else img

    def truth_file(path: Path) -> Path | None:
        if args.truth is None:
            return None
        p = path.with_suffix(".json") if args.truth == "beside" else Path(args.truth) / (path.stem + ".json")
        return p if p.is_file() else None

    methods = ["blurred", method] + (["Wiener filter"] if wkey else []) + (["occupancy head"] if cfg is not None and cfg.occ_head else [])
    report = {"ckpt": args.ckpt, "restorer": args.restorer, "restorer_settings": args.restorer_set, "method": method, "frames": len(files), "plain": bool(args.plain), "wiener": args.wiener,
              "segmenter": args.segmenter or "classical (beltfold/shape.py)", "truth": args.truth, "rows": {}}
    truth_frames = sum(truth_file(p) is not None for p in files) if args.truth else 0
    if args.truth and truth_frames == 0:
        sys.exit(f"--truth: no labelme JSON found for any frame of {args.sharp_dir}"
                 + (" (expected <frame>.json beside each frame)" if args.truth == "beside" else f" in {args.truth}"))

    def desc(e) -> dict[str, float]:                                                   # what a grader reads off one silhouette
        d = e.descriptors
        return {"area": float(e.area), "length": float(d["length"]), "width": float(d["width"]), "shape_index": float(d["shape_index"]),
                "extent_along": float(d["extent_along"]), "extent_across": float(d["extent_across"]), "cx": float(e.centroid[0]), "cy": float(e.centroid[1])}

    records: dict[str, list[dict]] = {}                                                  # per blur length: one entry per egg of the sharp frames
    for ell in args.blur:
        rng = np.random.default_rng(args.seed)
        acc: dict[str, dict[str, list[float]]] = {m: {k: [] for k in KEYS + ("area_pct", "found", "matched", "truth")} for m in methods}
        acc_h: dict[str, dict[str, list[float]]] = {m: {} for m in ["sharp frame"] + methods}   # against the hand-drawn outlines
        n_truth = n_human = 0
        recs: list[dict] = []
        for n, path in enumerate(files):
            bgr = imread(path, cv2.IMREAD_COLOR)
            roi = check_roi(args.roi, bgr.shape[1], bgr.shape[0])
            full_hw = bgr.shape[:2]
            if roi is not None:
                bgr = np.ascontiguousarray(bgr[roi[1] : roi[3], roi[0] : roi[2]])
            truth = silhouettes(bgr)
            n_truth += len(truth)
            frame_recs = [{"frame": path.name, "egg": i, "truth": desc(e), "human": None, "methods": {}} for i, e in enumerate(truth)]
            human = None
            tf = truth_file(path)
            if tf is not None:
                human = eggs_from_instances(masks_from_labelme(tf, full_hw, roi), args.belt_axis, args.object_size)
                n_human += len(human)
                for k, v in compare(human, truth, boundary_tol=TRUTH_TOL).items():
                    acc_h["sharp frame"].setdefault(k, []).extend(v)
                for a, b in match_indices(truth, human):
                    frame_recs[a]["human"] = desc(human[b])
            sharp_x = along_x(bgr[..., ::-1].astype(np.float32) / 255.0)
            blur_x = degrade(sharp_x, ell, rng, args.plain)
            frames = {"blurred": blur_x}
            x = torch.from_numpy(np.ascontiguousarray(blur_x)).permute(2, 0, 1)[None].to(dev)
            occ = None
            if hook is not None:
                seq = [blur_x]
                if hook.frames > 1:
                    rng_n = np.random.default_rng([args.seed, n, int(round(ell * 100))])
                    seq = [blur_x if i == hook.frames // 2 else degrade(f, ell, rng_n, args.plain)
                           for i, f in enumerate(translated_sequence(sharp_x, hook.frames, args.restorer_shift or 2.0 * ell))]
                frames[method], _ = run_restorer(hook, seq, ell, sync)
            with torch.inference_mode():
                if hook is None:
                    c, meta = can.to_canonical(x.float(), ell)
                    o = net(c.half() if half else c)
                    y = can.from_canonical(o["out"].float().clamp(0, 1), meta)
                    frames["network"] = y[0].permute(1, 2, 0).cpu().numpy()
                    if "occ_logits" in o:                                          # the network's own silhouette map
                        prob = can.from_canonical(torch.sigmoid(o["occ_logits"].float()), meta, clamp=False)[0, 0].cpu().numpy()
                        occ = native(prob[..., None])[..., 0] > 0.5
                if wkey:
                    frames["Wiener filter"] = wiener_one(x.float(), ell, wkey)[0].permute(1, 2, 0).cpu().numpy()
            if occ is not None:
                frames["occupancy head"] = frames["network"]
            overlays = {}
            for m, fx in frames.items():
                test_bgr = to_bgr8(native(fx))
                if m == "occupancy head":
                    eggs = eggs_from_mask(occ, args.belt_axis, args.object_size)
                else:
                    eggs = silhouettes(test_bgr)
                pairs = match_indices(truth, eggs)
                res = compare(truth, eggs, pairs=[(truth[a], eggs[b]) for a, b in pairs])
                for k, v in res.items():
                    acc[m][k].extend(v)
                for a, b in pairs:
                    frame_recs[a]["methods"][m] = desc(eggs[b])
                if human is not None:
                    for k, v in compare(human, eggs, boundary_tol=TRUTH_TOL).items():
                        acc_h[m].setdefault(k, []).extend(v)
                if args.save and n == 0:
                    vis = test_bgr.copy()
                    for e in truth:
                        cv2.polylines(vis, [e.contour.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
                    for e in (human or []):
                        cv2.polylines(vis, [e.contour.reshape(-1, 1, 2)], True, (255, 128, 0), 2)
                    for e in eggs:
                        cv2.polylines(vis, [e.contour.reshape(-1, 1, 2)], True, (0, 0, 255), 2)
                    overlays[m] = vis
            if args.save and n == 0:
                Path(args.save).mkdir(parents=True, exist_ok=True)
                for m, vis in overlays.items():
                    cv2.imwrite(str(Path(args.save) / f"shape_{ell:g}px_{m.replace(' ', '_')}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            recs.extend(frame_recs)
        records[f"{ell:g}"] = recs
        row = {}
        print(f"\nblur {ell:g} px, {len(files)} frames, {n_truth} eggs in the sharp frames (truth = green in --save overlays, test = red"
              f"{', hand-drawn = blue' if args.truth else ''}; segmenter: {'yours, ' + args.segmenter if seg else 'classical'}"
              f"{'; method: ' + args.restorer if hook else ''})")
        print(f"  {'':14s} {'matched':>8s} {'IoU':>6s} {'contour px':>10s} {'along px':>9s} {'across px':>10s} {'length px':>10s} {'width px':>9s} "
              f"{'shape idx':>10s} {'asym':>7s} {'EFD rms':>8s}")
        for m in methods:
            a = acc[m]
            stats = {k: mean_se(a[k]) for k in KEYS}
            row[m] = {k: {"mean": stats[k][0], "se": stats[k][1]} for k in KEYS}
            row[m]["matched"] = int(sum(a["matched"]))
            row[m]["found"] = int(sum(a["found"]))
            if row[m]["matched"] == 0:
                print(f"  {m[:14]:14s} {0:5d}/{n_truth:<3d}  (no silhouette matched a truth egg; {row[m]['found']} found)")
                continue
            print(f"  {m[:14]:14s} {row[m]['matched']:5d}/{n_truth:<3d}" + f" {stats['iou'][0]:6.3f} {stats['boundary_px'][0]:10.2f} "
                  f"{stats['extent_along'][0]:+9.2f} {stats['extent_across'][0]:+10.2f} {stats['length'][0]:+10.2f} {stats['width'][0]:+9.2f} "
                  f"{stats['shape_index'][0]:+10.3f} {stats['asymmetry'][0]:+7.3f} {stats['efd_rms'][0]:8.4f}")
        row["ramp_prediction_along_px"] = {"c0=0.5": ramp_extent_bias(ell, 0.5), "c0=0.3": ramp_extent_bias(ell, 0.3), "c0=0.7": ramp_extent_bias(ell, 0.7)}
        print(f"  (ramp theory: the extent along the belt changes by {ramp_extent_bias(ell, 0.3):+.1f} px for a segmenter that marks pixels from "
              f"30 % occupancy, {ramp_extent_bias(ell, 0.7):+.1f} px from 70 %, 0 from 50 %; across the belt nothing)")
        if args.truth:
            print(f"\n  against the hand-drawn outlines: {n_human} eggs in {truth_frames} of {len(files)} frames (signed errors are test minus hand-drawn)")
            print(f"  {'':14s} {'matched':>8s} {'IoU':>6s} {'contour px':>10s} {'B-IoU 1px':>10s} {'B-F 1px':>8s} {'B-IoU 2px':>10s} {'B-F 2px':>8s} "
                  f"{'length px':>10s} {'width px':>9s} {'shape idx':>10s} {'area %':>7s}")
            row["against_truth"] = {}
            for m in ["sharp frame"] + methods:
                a = acc_h[m]
                stats = {k: mean_se(a.get(k, [])) for k in TRUTH_KEYS}
                r = {k: {"mean": stats[k][0], "se": stats[k][1]} for k in TRUTH_KEYS}
                r["matched"] = int(sum(a.get("matched", [])))
                r["found"] = int(sum(a.get("found", [])))
                row["against_truth"][m] = r
                if r["matched"] == 0:
                    print(f"  {m[:14]:14s} {0:5d}/{n_human:<3d}  (no silhouette matched a hand-drawn egg; {r['found']} found)")
                    continue
                print(f"  {m[:14]:14s} {r['matched']:5d}/{n_human:<3d} {stats['iou'][0]:6.3f} {stats['boundary_px'][0]:10.2f} {stats['biou_1px'][0]:10.3f} "
                      f"{stats['bf_1px'][0]:8.3f} {stats['biou_2px'][0]:10.3f} {stats['bf_2px'][0]:8.3f} {stats['length'][0]:+10.2f} {stats['width'][0]:+9.2f} "
                      f"{stats['shape_index'][0]:+10.3f} {stats['area_pct'][0]:+7.2f}")
        report["rows"][f"{ell:g}"] = row
    print("\nSigned errors are test minus truth, mean over the matched eggs; IoU and contour distance are against the truth silhouette.")
    if args.truth:
        print("B-IoU and B-F: Boundary IoU and boundary F-score within the given tolerance, 1 for identical outlines. The 'sharp frame' row is "
              "the segmenter on the undegraded frame: the floor that restoration can reach.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"written to {args.out}")
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        Path(args.records).write_text(json.dumps({"sharp_dir": args.sharp_dir, "method": method, "methods": methods, "segmenter": report["segmenter"],
                                                  "truth": args.truth, "belt_axis": args.belt_axis, "object_size": args.object_size,
                                                  "blur": records}))
        print(f"per-egg records written to {args.records}")


if __name__ == "__main__":
    main()
