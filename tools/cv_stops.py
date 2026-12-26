"""Cross-validation by stops, one camera at a time: every stop is tested by networks trained on the other stops of the same
camera, never on its own. Step 26 runs it on both cameras: video 3 (20 stops, five folds of four consecutive stops) and
video 2 (eight stops with eggs, five folds of one or two consecutive stops; the stop frame of the empty conveyor always trains).

    python tools/cv_stops.py folds --frames tools/data/sharp_v3 --masks tools/data/sharp_v3_masks --folds 5 --out tools/data/cv_v3 --belt-axis y --object-size 51 --check --require-truth
    python tools/cv_stops.py folds --frames tools/data/sharp_clean tools/data/sharp_test --masks tools/data/sharp_masks_clean tools/data/sharp_masks_test --folds 5 --out tools/data/cv_v2 --belt-axis y --object-size 150 --check --track-exclude 15
    python tools/cv_stops.py done runs/cv3_beltfold_1/ckpt.pt --iters 40000
    python tools/cv_stops.py pool --folds-json tools/data/cv_v3/folds.json --results experiments/results/cv3 --own-label "trained v3" --other-label "trained v2" --out experiments/results/cv3_summary.json

(One line each.)

folds: the sharp stop frames of one camera (named <video>_<frame index>.png, in one or more --frames folders, labelme
outlines <name>.json beside them where they were drawn) and their egg masks of the same names (in the --masks folders). A
frame whose mask holds no egg (the empty conveyor) cannot be tested and always trains. The frames with eggs are sorted by
frame index and cut into --folds blocks of consecutive stops. Fold k tests the k-th block and trains on all other frames:
<out>/fold<k>/train (frames), train_masks (their egg masks, for train.py --occ-dir and --w-egg), test (frames with their
outlines, for --truth) and track (the test frames whose real blur can be measured, for tools/track_eval.py --stops-dir: all
of them except the stops named by --track-exclude, such as a stop at the very start of a video, into which the belt carries
no egg). Whole stops, in time order, so that no egg and no stretch of time is on both sides. --check matches SIFT features on
the eggs of every training frame against every test frame of each fold (as tools/check_overlap.py does) and refuses to write
the folds if any pair shares eggs. The assignment is written to <out>/folds.json last, so its presence means the folds are
complete.

done: exit status 0 if the checkpoint exists and holds at least --iters iterations, 1 otherwise; lets a batch file skip a
finished training run and restart an interrupted one.

pool: gathers the per-fold reports of one camera written by the step 26 batch file in --results and pools them over the
folds, so that every stop counts once, scored by networks that never saw it. Expected names, for fold k and model m in
beltfold (trained on the other stops of this camera), blind (the blind network of the same size, trained likewise),
beltfold_other and blind_other (the same two trained on the other camera, scored on identical inputs for a paired
comparison): eval_<m>_f<k>.json (tools/evaluate.py), shape_<m>_f<k>.json and records_<m>_f<k>.json (tools/shape_eval.py
--records, with --truth where the test frames have outlines), and for the real blur at the fold's track stops
track_own_f<k>[_records].json and track_other_f<k>[_records].json (tools/track_eval.py with --ckpt and --restorer
blind_net.py). Means and standard errors are pooled exactly from each fold's mean, standard error and count (the
within-fold and between-fold sums of squares); the PSNR of the best Wiener filter is the mean of each fold's best filter.
Writes the summary (--out) and, beside the per-fold files, pooled_<m>_records.json and pooled_track_<own|other>_records.json
in the formats that tools/grading_eval.py reads (with pooled_track_<own|other>.json beside them for --perspective).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TRACK_KEYS = ("iou", "boundary_px", "extent_along", "extent_across", "length", "width", "shape_index", "area_pct")


def _paths() -> None:
    for p in (str(ROOT), str(ROOT / "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------------------------------- folds
def frame_index(p: Path) -> int:
    tail = p.stem.rsplit("_", 1)[-1]
    if not tail.isdigit():
        raise ValueError(f"{p.name}: expected <video>_<frame index>{p.suffix}")
    return int(tail)


def stop_frames(folders: list[str | Path]) -> list[Path]:
    """The stop frames of all folders, sorted by frame index; a name or a frame index found twice is an error."""
    found: dict[int, Path] = {}
    for folder in map(Path, folders):
        if not folder.is_dir():
            raise SystemExit(f"no folder {folder}")
        for p in folder.iterdir():
            if p.suffix.lower() not in IMG_EXT:
                continue
            i = frame_index(p)
            if i in found:
                raise SystemExit(f"frame {i} is given twice: {found[i]} and {p}")
            found[i] = p
    if not found:
        raise SystemExit(f"no frames in {', '.join(map(str, folders))}")
    return [found[i] for i in sorted(found)]


def find_mask(name: str, folders: list[Path]) -> Path | None:
    for d in folders:
        if (d / name).is_file():
            return d / name
    return None


def mask_has_egg(path: Path) -> bool:
    import cv2
    _paths()
    from beltfold.imfile import imread
    m = imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"cannot read the egg mask {path}")
    return bool(m.max() > 0)


def assign_folds(n: int, k: int) -> list[list[int]]:
    """Positions 0..n-1 (frames in time order) cut into k blocks of consecutive positions, sizes differing by one at most."""
    if not 2 <= k <= n:
        raise ValueError(f"need 2 <= folds <= frames, got {k} folds for {n} frames")
    return [list(map(int, b)) for b in np.array_split(np.arange(n), k)]


def shared_eggs(train: list[Path], test: list[Path], belt_axis: str, object_size: float) -> list[tuple[int, str, str]]:
    """(consistent matches, training frame, test frame) for every pair, most consistent first (tools/check_overlap.py)."""
    import cv2
    _paths()
    from beltfold.imfile import imread
    from beltfold.metrics import textured_object_mask
    from check_overlap import consistent_matches
    sift = cv2.SIFT_create(nfeatures=6000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    feats = {}
    for p in dict.fromkeys(train + test):
        bgr = imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {p}")
        mask = (textured_object_mask(bgr, object_size, belt_axis) > 0).astype(np.uint8) * 255
        kp, des = sift.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), mask)
        feats[p] = (np.array([q.pt for q in kp], np.float32), des) if des is not None and len(kp) >= 10 else None
    rows = []
    for a, b in product(train, test):
        if feats[a] is None or feats[b] is None:
            continue
        rows.append((consistent_matches(feats[a], feats[b], matcher)[1], a.name, b.name))
    return sorted(rows, reverse=True)


def cmd_folds(args: argparse.Namespace) -> None:
    frames = stop_frames(args.frames)
    mask_dirs = [Path(d) for d in args.masks]
    masks = {p.name: find_mask(p.name, mask_dirs) for p in frames}
    missing = [n for n, m in masks.items() if m is None]
    if missing:
        raise SystemExit(f"no egg mask in {', '.join(args.masks)} for: {', '.join(missing)}")
    eggs = [p for p in frames if mask_has_egg(masks[p.name])]
    empty = [p for p in frames if p not in eggs]
    if empty:
        print(f"no egg in the mask of {', '.join(p.name for p in empty)}: always trains, never tested")
    blocks = assign_folds(len(eggs), args.folds)
    exclude = set(args.track_exclude or [])
    unknown = sorted(exclude - {frame_index(p) for p in eggs})
    if unknown:
        raise SystemExit(f"--track-exclude: no stop frame with eggs at {', '.join(map(str, unknown))}")
    out = Path(args.out)
    (out / "folds.json").unlink(missing_ok=True)
    folds = []
    worst = []
    for k, block in enumerate(blocks, 1):
        test = [eggs[i] for i in block]
        train = sorted([p for i, p in enumerate(eggs) if i not in block] + empty, key=frame_index)
        track = [p for p in test if frame_index(p) not in exclude]
        if args.check:
            rows = shared_eggs(train, test, args.belt_axis, args.object_size)
            top = rows[0] if rows else (0, "-", "-")
            worst.append(top)
            print(f"fold {k}: most consistent training/test pair {top[1]} / {top[2]}: {top[0]} matches with one displacement")
            if top[0] >= args.min_consistent:
                raise SystemExit(f"fold {k}: {top[1]} and {top[2]} share eggs ({top[0]} >= {args.min_consistent} consistent matches); "
                                 "the folds were not written")
        d = out / f"fold{k}"
        for sub in ("train", "train_masks", "test", "track"):
            if (d / sub).exists():
                shutil.rmtree(d / sub)
            (d / sub).mkdir(parents=True)
        for p in train:
            shutil.copy2(p, d / "train" / p.name)
            shutil.copy2(masks[p.name], d / "train_masks" / p.name)
        for p in test:
            shutil.copy2(p, d / "test" / p.name)
            js = p.with_suffix(".json")
            if js.is_file():
                shutil.copy2(js, d / "test" / js.name)
            elif args.require_truth:
                raise SystemExit(f"{p.name}: no labelme outlines {js.name} beside it")
        for p in track:
            shutil.copy2(p, d / "track" / p.name)
        folds.append({"fold": k, "test": [p.name for p in test], "test_stops": [frame_index(p) for p in test],
                      "track_stops": [frame_index(p) for p in track], "train": [p.name for p in train],
                      "outlined": [p.name for p in test if p.with_suffix(".json").is_file()]})
        print(f"fold {k}: test stops {', '.join(str(frame_index(p)) for p in test)}"
              f" (real blur at {', '.join(str(frame_index(p)) for p in track) or 'none'}); {len(train)} training frames")
    report = {"frames": list(args.frames), "masks": list(args.masks), "belt_axis": args.belt_axis, "object_size": args.object_size,
              "train_only": [p.name for p in empty], "track_exclude": sorted(exclude), "folds": folds, "checked": bool(args.check),
              "min_consistent": args.min_consistent,
              "most_consistent_pair_per_fold": [{"matches": int(m), "train": a, "test": b} for m, a, b in worst]}
    (out / "folds.json").write_text(json.dumps(report, indent=1))
    print(f"{len(folds)} folds written to {out} (assignment in {out / 'folds.json'})")


# ---------------------------------------------------------------------------------------------------- done
def cmd_done(args: argparse.Namespace) -> None:
    p = Path(args.ckpt)
    if not p.is_file():
        print(f"{p}: not trained yet")
        sys.exit(1)
    import torch
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    it = int(ck.get("iter", 0)) if isinstance(ck, dict) else 0
    if it >= args.iters:
        print(f"{p}: complete ({it} iterations), training skipped")
        sys.exit(0)
    print(f"{p}: stopped at {it} of {args.iters} iterations, training again")
    sys.exit(1)


# ---------------------------------------------------------------------------------------------------- pooling
def models(own: str, other: str) -> tuple[tuple[str, str, str], ...]:
    """(file key, method name in the reports, label) of the four networks scored in every fold."""
    return (("beltfold", "network", f"BeltFold ({own})"), ("blind", "blind_net", f"Blind net ({own})"),
            ("beltfold_other", "network", f"BeltFold ({other})"), ("blind_other", "blind_net", f"Blind net ({other})"))


def pool_mean_se(parts: list[tuple[float, float | None, float | None]]) -> dict | None:
    """Exact mean and standard error of the union of groups given as (count, mean, standard error with ddof 1)."""
    parts = [(float(n), float(m), None if s is None else float(s)) for n, m, s in parts
             if n and m is not None and not (isinstance(m, float) and math.isnan(m))]
    if not parts:
        return None
    n_all = sum(n for n, _, _ in parts)
    mean = sum(n * m for n, m, _ in parts) / n_all
    ss = 0.0
    for n, m, s in parts:
        var = (s * s * n) if (s is not None and not math.isnan(s) and n > 1) else 0.0     # sample variance of the group
        ss += (n - 1.0) * var + n * (m - mean) ** 2
    se = math.sqrt(ss / (n_all - 1.0) / n_all) if n_all > 1 else None
    return {"mean": mean, "se": se, "n": int(n_all)}


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def pool_eval(reports: list[dict]) -> dict:
    """tools/evaluate.py reports (one per fold) -> {region: {blur: pooled row}} for the exact told length."""
    out: dict[str, dict[str, dict]] = {}
    keys = {(r["region"], float(r["blur_px"])) for rep in reports for r in rep["rows"] if float(r.get("length_error_pct", 0.0)) == 0.0}
    for region, ell in sorted(keys):
        rows = [r for rep in reports for r in rep["rows"]
                if r["region"] == region and float(r["blur_px"]) == ell and float(r.get("length_error_pct", 0.0)) == 0.0]
        n = sum(int(r["frames"]) for r in rows)
        row = {"frames": n, "folds": len(rows)}
        for k in ("input_psnr", "wiener_psnr", "network_psnr"):
            row[k] = sum(int(r["frames"]) * float(r[k]) for r in rows) / n if n else None
        for k in ("gain_over_input_db", "gain_over_wiener_db"):
            row[k] = pool_mean_se([(int(r["frames"]), r[k], r.get(k.replace("_db", "_se_db"))) for r in rows])
        out.setdefault(region, {})[f"{ell:g}"] = row
    return out


def _pool_rows(per_fold: list[dict], methods: list[str], keys: list[str]) -> dict:
    out = {}
    for m in methods:
        cell = {}
        present = [f[m] for f in per_fold if m in f]
        for k in keys:
            p = pool_mean_se([(f.get("matched", 0), f[k]["mean"], f[k]["se"]) for f in present if k in f])
            if p is not None:
                cell[k] = p
        cell["matched"] = int(sum(f.get("matched", 0) for f in present))
        cell["found"] = int(sum(f.get("found", 0) for f in present))
        out[m] = cell
    return out


def pool_shape(reports: list[dict]) -> dict:
    """tools/shape_eval.py reports (one per fold) -> {blur: {"own": {method: pooled}, "hand": {method: pooled}}}; "hand" pools
    the folds whose test frames have hand-drawn outlines."""
    out = {}
    for ell in sorted({e for rep in reports for e in rep["rows"]}, key=float):
        rows = [rep["rows"][ell] for rep in reports if ell in rep["rows"]]
        methods = list(dict.fromkeys(m for r in rows for m in r if m not in ("ramp_prediction_along_px", "against_truth")))
        keys = list(dict.fromkeys(k for r in rows for m in methods if m in r for k, v in r[m].items() if isinstance(v, dict)))
        entry = {"own": _pool_rows([{m: r[m] for m in methods if m in r} for r in rows], methods, keys)}
        hand = [r["against_truth"] for r in rows if "against_truth" in r]
        if hand:
            hmethods = list(dict.fromkeys(m for h in hand for m in h))
            hkeys = list(dict.fromkeys(k for h in hand for m in hmethods if m in h for k, v in h[m].items() if isinstance(v, dict)))
            entry["hand"] = _pool_rows(hand, hmethods, hkeys)
            entry["hand_folds"] = len(hand)
        out[ell] = entry
    return out


def concat_shape_records(files: list[dict]) -> dict:
    out = dict(files[0])
    out["blur"] = {}
    for f in files:
        for ell, recs in f["blur"].items():
            out["blur"].setdefault(ell, []).extend(recs)
    out["sharp_dir"] = "pooled over the folds: " + ", ".join(str(f.get("sharp_dir")) for f in files)
    return out


def concat_track_records(files: list[dict]) -> dict:
    out = {"video": files[0].get("video"), "object_size": files[0].get("object_size"), "belt_axis": files[0].get("belt_axis"),
           "duty_per_stop": {}, "silhouettes": {}, "kernels": []}
    for f in files:
        out["duty_per_stop"].update(f.get("duty_per_stop", {}))
        for m, recs in f["silhouettes"].items():
            out["silhouettes"].setdefault(m, []).extend(recs)
        out["kernels"].extend(f.get("kernels", []))
    return out


def track_stats(recs: list[dict]) -> dict:
    out = {"n": len(recs)}
    for k in TRACK_KEYS:
        v = np.array([r[k] for r in recs if r.get(k) is not None], np.float64)
        out[k] = {"mean": float(v.mean()) if len(v) else None, "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None}
    return out


def track_paired(a: list[dict], b: list[dict]) -> dict:
    """b minus a on the same egg in the same frame of the same stop (as tools/track_eval.py)."""
    ia = {(r["stop"], r["frame"], r["egg"]): r for r in a}
    diffs: dict[str, list[float]] = {k: [] for k in TRACK_KEYS}
    for r in b:
        q = ia.get((r["stop"], r["frame"], r["egg"]))
        if q is None:
            continue
        for k in TRACK_KEYS:
            if r.get(k) is not None and q.get(k) is not None:
                diffs[k].append(r[k] - q[k])
    return {k: {"mean": float(np.mean(v)) if v else None, "se": float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": len(v)}
            for k, v in diffs.items()}


def pool_track(rec: dict, min_blur: float) -> dict:
    sil = rec["silhouettes"]
    methods = [m for m in sil if m != "standing"]
    moving = {m: [r for r in sil[m] if r.get("ell") is not None and r["ell"] >= min_blur] for m in methods}
    out = {"stops": sorted({int(r["stop"]) for m in sil for r in sil[m]}), "standing": track_stats(sil.get("standing", [])), "moving": {}}
    for m in methods:
        out["moving"][m] = track_stats(moving[m])
        if m != "input" and "input" in moving:
            out["moving"][f"{m} minus input"] = track_paired(moving["input"], moving[m])
    return out


def parse_model_spec(spec: str) -> tuple[str, str, str]:
    """"key:method:label" -> (key, method, label); the label may contain colons."""
    key, method, label = (spec.split(":", 2) + ["", ""])[:3]
    if not key or not method:
        raise SystemExit(f"--model {spec!r}: expected KEY:METHOD:LABEL")
    return key, method, label or key


def parse_track_spec(spec: str) -> tuple[str, str]:
    key, _, label = spec.partition(":")
    if not key:
        raise SystemExit(f"--track {spec!r}: expected KEY:LABEL")
    return key, label or key


def cmd_pool(args: argparse.Namespace) -> None:
    folds = json.loads(Path(args.folds_json).read_text())["folds"]
    res = Path(args.results)
    model_specs = [parse_model_spec(m) for m in args.model] if args.model else list(models(args.own_label, args.other_label))
    track_specs = [parse_track_spec(t) for t in args.track] if args.track else [("own", args.own_label), ("other", args.other_label)]
    summary: dict = {"folds": folds, "results": str(res), "min_blur": args.min_blur, "own_label": args.own_label,
                     "other_label": args.other_label, "models": {}, "real_blur": {}, "missing": []}

    def gather(pattern: str, only_tracked: bool = False, note: bool = True) -> list[dict]:
        found = []
        for f in folds:
            if only_tracked and not f.get("track_stops", f["test_stops"]):
                continue                                                        # no stop of this fold has a real blur to measure
            p = res / pattern.format(k=f["fold"])
            d = load(p)
            if d is None:
                if note:
                    summary["missing"].append(p.name)
            else:
                found.append(d)
        return found

    for key, method, label in model_specs:
        ev, sh, rc = gather(f"eval_{key}_f{{k}}.json"), gather(f"shape_{key}_f{{k}}.json"), gather(f"records_{key}_f{{k}}.json")
        entry = {"label": label, "method": method, "folds_eval": len(ev), "folds_shape": len(sh), "folds_records": len(rc)}
        if ev:
            entry["psnr"] = pool_eval(ev)
        if sh:
            entry["silhouettes"] = pool_shape(sh)
        if rc:
            pooled = concat_shape_records(rc)
            (res / f"pooled_{key}_records.json").write_text(json.dumps(pooled))
            entry["pooled_records"] = str(res / f"pooled_{key}_records.json")
            entry["eggs"] = {ell: len(v) for ell, v in pooled["blur"].items()}
        summary["models"][key] = entry
    for key, label in track_specs:
        tr = gather(f"track_{key}_f{{k}}_records.json", only_tracked=True, note=False)
        reports = [load(res / f"track_{key}_f{f['fold']}.json") for f in folds]
        if not tr and (res / f"track_{key}_all_records.json").is_file():
            tr = [load(res / f"track_{key}_all_records.json")]                  # one run over every track stop (a method not trained per fold)
            reports = [load(res / f"track_{key}_all.json")]
        if not tr:
            summary["missing"].append(f"track_{key}_f<k>_records.json or track_{key}_all_records.json")
            continue
        pooled = concat_track_records(tr)
        (res / f"pooled_track_{key}_records.json").write_text(json.dumps(pooled))
        mags = {}
        for rep in reports:
            if rep:
                mags.update(rep.get("magnification_per_stop", {}))
        (res / f"pooled_track_{key}.json").write_text(json.dumps({"pooled_over_folds": True, "magnification_per_stop": mags}))
        summary["real_blur"][key] = {"label": label, "folds": len(tr), "pooled_records": str(res / f"pooled_track_{key}_records.json"),
                                     **pool_track(pooled, args.min_blur)}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=1))
    print_summary(summary)
    if args.out:
        print(f"\nwritten to {args.out}")


def _f(d: dict | None, fmt: str = ".2f", sign: bool = False) -> str:
    if not d or d.get("mean") is None:
        return "-"
    return format(d["mean"], ("+" if sign else "") + fmt)


def print_summary(s: dict) -> None:
    folds = s["folds"]
    print(f"{len(folds)} folds: " + "; ".join(f"fold {f['fold']} tests stops {', '.join(map(str, f['test_stops']))}" for f in folds))
    if s["missing"]:
        print(f"missing (left out of the pooling): {', '.join(s['missing'])}")
    models_ = s["models"]
    base = models_.get("beltfold") or next(iter(models_.values()), None)
    if base and "psnr" in base:
        reg = "objects" if "objects" in base["psnr"] else "frame"
        print(f"\nPSNR on the {'eggs' if reg == 'objects' else 'whole frame'} (dB), pooled over the folds; best Wiener filter chosen per fold")
        blurs = list(base["psnr"][reg])
        print(f"  {'':34s}" + "".join(f"{b + ' px':>10s}" for b in blurs))
        print(f"  {'blurred frame':34s}" + "".join(f"{base['psnr'][reg][b]['input_psnr']:10.2f}" for b in blurs))
        print(f"  {'Wiener filter (told)':34s}" + "".join(f"{base['psnr'][reg][b]['wiener_psnr']:10.2f}" for b in blurs))
        for key, m in models_.items():
            if "psnr" in m and reg in m["psnr"]:
                print(f"  {m['label']:34s}" + "".join(f"{m['psnr'][reg][b]['network_psnr']:10.2f}" if b in m["psnr"][reg] else f"{'-':>10s}" for b in blurs))
    if base and "silhouettes" in base:
        blurs = list(base["silhouettes"])
        print("\nOutlines against the segmenter's outline of the sharp frame: contour distance (px) | growth along the belt (px)")
        print(f"  {'':34s}" + "".join(f"{b + ' px':>18s}" for b in blurs))
        rows = [("blurred frame", "beltfold", "blurred"), ("Wiener filter (told)", "beltfold", "Wiener filter")] + \
               [(m["label"], key, m["method"]) for key, m in models_.items()]
        for name, key, meth in rows:
            sil = models_.get(key, {}).get("silhouettes", {})
            cells = []
            for b in blurs:
                c = sil.get(b, {}).get("own", {}).get(meth, {})
                cells.append(f"{_f(c.get('boundary_px')):>8s} | {_f(c.get('extent_along'), sign=True):>6s}")
            print(f"  {name:34s}" + "".join(f"{c:>18s}" for c in cells))
        if any("hand" in v for v in base["silhouettes"].values()):
            print("\nAgainst the hand-drawn outlines: contour distance (px) | boundary F within 2 px | area error (%)")
            print(f"  {'':34s}" + "".join(f"{b + ' px':>26s}" for b in blurs))
            rows = [("sharp frame (the floor)", "beltfold", "sharp frame")] + rows
            for name, key, meth in rows:
                sil = models_.get(key, {}).get("silhouettes", {})
                cells = []
                for b in blurs:
                    c = sil.get(b, {}).get("hand", {}).get(meth, {})
                    cells.append(f"{_f(c.get('boundary_px')):>7s} | {_f(c.get('bf_2px'), '.3f'):>6s} | {_f(c.get('area_pct'), sign=True):>6s}")
                print(f"  {name:34s}" + "".join(f"{c:>26s}" for c in cells))
            n = {b: base["silhouettes"][b].get("hand", {}).get("sharp frame", {}).get("matched") for b in blurs}
            nf = {b: base["silhouettes"][b].get("hand_folds") for b in blurs}
            print(f"  (eggs outlined by hand and found: {', '.join(f'{b} px {v}' for b, v in n.items())};"
                  f" folds with outlines: {', '.join(f'{b} px {v}' for b, v in nf.items())})")
    for key, r in s["real_blur"].items():
        mv = r["moving"]
        print(f"\nReal blur at the conveyor stops, networks {r['label']} ({len(r['stops'])} stops, {mv.get('input', {}).get('n', 0)} egg frames "
              f"at a blur of at least {s['min_blur']:g} px): along the belt | width (px) | area (%); paired change along the belt")
        st = r["standing"]
        print(f"  {'standing frames (the floor)':30s} {_f(st.get('extent_along'), sign=True):>7s} | {_f(st.get('width'), sign=True):>6s} | {_f(st.get('area_pct'), sign=True):>6s}")
        for m, v in mv.items():
            if m.endswith("minus input"):
                continue
            d = mv.get(f"{m} minus input", {}).get("extent_along")
            pair = f"   paired {d['mean']:+.2f} +- {d['se']:.2f}" if d and d.get("mean") is not None and d.get("se") is not None else ""
            name = {"input": "raw frame", "network": "BeltFold", "blind_net": "blind net"}.get(m, m)
            print(f"  {name:30s} {_f(v.get('extent_along'), sign=True):>7s} | {_f(v.get('width'), sign=True):>6s} | {_f(v.get('area_pct'), sign=True):>6s}{pair}")


# ---------------------------------------------------------------------------------------------------- sync-truth
def cmd_sync_truth(args: argparse.Namespace) -> None:
    """Copy labelme outlines drawn after the folds were made into the folds' test folders; the reports of a fold that gains
    outlines were scored without them, so they are moved aside and the batch file scores the fold again."""
    import os
    jpath = Path(args.folds_json)
    rep = json.loads(jpath.read_text())
    srcs = [Path(d) for d in rep["frames"]]
    gained = []
    for f in rep["folds"]:
        k = f["fold"]
        test = jpath.parent / f"fold{k}" / "test"
        new = []
        for name in f["test"]:
            stem = Path(name).stem
            src = next((d / f"{stem}.json" for d in srcs if (d / f"{stem}.json").is_file()), None)
            if src is None:
                continue
            dst = test / f"{stem}.json"
            if not dst.is_file() or dst.read_bytes() != src.read_bytes():
                shutil.copy2(src, dst)
                new.append(name)
        if not new:
            continue
        gained.append(k)
        f["outlined"] = sorted(set(f.get("outlined", [])) | set(new))
        print(f"fold {k}: hand-drawn outlines added for {', '.join(new)}")
        for res in args.results:
            r = Path(res)
            if not r.is_dir():
                continue
            aside = r / "superseded_without_outlines"
            for pat in (f"shape_*_f{k}.json", f"records_*_f{k}.json"):
                for q in sorted(r.glob(pat)):
                    aside.mkdir(exist_ok=True)
                    os.replace(q, aside / q.name)
                    print(f"  {q.name} moved to {aside.name}: scored without these outlines, it is scored again")
    if gained:
        jpath.write_text(json.dumps(rep, indent=1))
    else:
        print("no outlines to add")


# ---------------------------------------------------------------------------------------------------- pick-lr
def cmd_pick_lr(args: argparse.Namespace) -> None:
    """The learning rate whose short validation run scored the highest mean PSNR on the eggs (tools/evaluate.py reports)."""
    scores: dict[str, float] = {}
    for spec in args.candidates:
        lr, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"{spec!r}: expected LR=REPORT")
        rep = load(Path(path))
        if rep is None:
            print(f"{path}: missing, left out")
            continue
        vals = [float(r["network_psnr"]) for r in rep["rows"]
                if r["region"] == args.region and float(r.get("length_error_pct", 0.0)) == 0.0]
        if vals:
            scores[lr] = float(np.mean(vals))
    if not scores:
        raise SystemExit("no candidate report could be read")
    best = max(scores, key=lambda k: scores[k])
    for lr, v in scores.items():
        print(f"  lr {lr:>8s}: {v:.3f} dB{'   <- chosen' if lr == best else ''}")
    Path(args.out_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_txt).write_bytes((best + "\r\n").encode())                         # one word and CR LF: read by the batch file's set /p
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"region": args.region, "scores_db": scores, "chosen": best}, indent=1))


# ---------------------------------------------------------------------------------------------------- report
def cluster_se(x, groups) -> float | None:
    """Standard error of the mean of x with one cluster per group (the stop), with the S / (S - 1) correction."""
    x = np.asarray(x, np.float64)
    g = np.asarray(groups)
    labels = sorted(set(g.tolist()))
    S = len(labels)
    if S < 2 or len(x) < 2:
        return None
    m = x.mean()
    tot = sum(float((x[g == s] - m).sum()) ** 2 for s in labels)
    return float(np.sqrt(tot * S / (S - 1)) / len(x))


def paired_p(diff: float, se: float | None, clusters: int) -> float | None:
    """Two-sided p-value of a paired difference with a stop-clustered standard error, against Student's t with one
    degree of freedom fewer than the stops (the normal distribution if SciPy is missing)."""
    if se is None or se <= 0 or clusters < 2:
        return None
    t = abs(diff) / se
    try:
        from scipy.stats import t as student
        return float(2.0 * student.sf(t, clusters - 1))
    except ImportError:                                                               # pragma: no cover - SciPy is optional
        return float(math.erfc(t / math.sqrt(2.0)))


def holm(pvalues: dict[str, float | None]) -> dict[str, float | None]:
    """Holm's step-down adjustment of a family of p-values (None stays None)."""
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None))
    m = len(items)
    out: dict[str, float | None] = {k: None for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def _area(d: dict | None) -> float | None:
    try:
        v = float(d["area"])
        return v if v > 0 else None
    except (KeyError, TypeError, ValueError):
        return None


def _quantile_bounds(values, k: int) -> np.ndarray:
    return np.quantile(np.asarray(values, np.float64), np.arange(1, k) / k)


def synthetic_grading(recs: dict[str, list[dict]], methods: dict[str, str], ref_key: str, human: bool, k: int,
                      fold_of: dict[str, int]) -> dict:
    """Misgrading in k equal-count classes of the area, per method, with stop-clustered errors, per-fold rates and the
    paired difference against the reference; boundaries from the eggs read in the blurred frame (as tools/grading_eval.py)."""
    base = recs[ref_key]
    idx = {(r["frame"], r["egg"]): r for r in base}
    truth = {key: _area(r["human"] if human else r["truth"]) for key, r in idx.items()}
    blurred = {key: _area(r["methods"].get("blurred")) for key, r in idx.items()}
    pool = [truth[q] for q in idx if truth[q] is not None and blurred[q] is not None]
    if len(pool) < k:
        return {}
    bnd = _quantile_bounds(pool, k)
    cls = lambda v: int(np.searchsorted(bnd, v, side="right"))
    series: dict[str, dict] = {"blurred": blurred}
    if human:
        series["sharp frame"] = {q: _area(r["truth"]) for q, r in idx.items()}
    for key, meth in methods.items():
        if key not in recs:
            continue
        series[key] = {(r["frame"], r["egg"]): _area(r["methods"].get(meth)) for r in recs[key]}
    mis: dict[str, dict] = {}
    err: dict[str, dict] = {}
    for name, vals in series.items():
        ok = [q for q in vals if q in truth and truth[q] is not None and vals[q] is not None]
        mis[name] = {q: float(cls(vals[q]) != cls(truth[q])) for q in ok}
        err[name] = {q: 100.0 * abs(vals[q] / truth[q] - 1.0) for q in ok}                 # absolute area error, % of the truth
    out = {"boundaries": bnd.tolist(), "eggs": len(pool), "methods": {}}
    for name, m in mis.items():
        qs = list(m)
        x = np.array([m[q] for q in qs])
        a = np.array([err[name][q] for q in qs])
        frames = [q[0] for q in qs]
        per_fold = {}
        for fk in sorted(set(fold_of.get(fr, 0) for fr in frames)):
            sel = [m[q] for q in qs if fold_of.get(q[0], 0) == fk]
            per_fold[str(fk)] = 100.0 * float(np.mean(sel)) if sel else None
        se, sea = cluster_se(x, frames), cluster_se(a, frames)
        row = {"n": len(x), "stops": len(set(frames)), "misgraded_pct": 100.0 * float(x.mean()),
               "se_stop_clustered": None if se is None else 100.0 * se, "per_fold": per_fold,
               "abs_area_error_pct": float(a.mean()), "abs_area_error_se": sea}
        ref = mis.get(ref_key)
        if ref is not None and name != ref_key:
            common = [q for q in qs if q in ref]
            if common:
                groups = [q[0] for q in common]
                d = np.array([m[q] - ref[q] for q in common])
                sed = cluster_se(d, groups)
                row["minus_reference_points"] = 100.0 * float(d.mean())
                row["minus_reference_se"] = None if sed is None else 100.0 * sed
                row["minus_reference_p"] = paired_p(float(d.mean()), sed, len(set(groups)))
                da = np.array([err[name][q] - err[ref_key][q] for q in common])
                seda = cluster_se(da, groups)
                row["abs_area_error_minus_reference"] = float(da.mean())
                row["abs_area_error_minus_reference_se"] = seda
                row["abs_area_error_minus_reference_p"] = paired_p(float(da.mean()), seda, len(set(groups)))
        out["methods"][name] = row
    for key in ("minus_reference_p", "abs_area_error_minus_reference_p"):                # one family per table: every method against the reference
        adj = holm({n: r.get(key) for n, r in out["methods"].items() if key in r})
        for n, v in adj.items():
            out["methods"][n][key.replace("_p", "_p_holm")] = v
    return out


def real_tables(rec: dict, max_dist: float, min_blur: float, band: tuple[float, float], k: int) -> dict:
    """Real blur from pooled track_eval records: near the rest place, the area bias against the egg at rest and the
    misgrading in k classes, stop-clustered; and the along-belt change each method makes on the raw frame within a band
    of told lengths, stop-clustered."""
    size = float(rec.get("object_size", 150.0))
    sil = rec["silhouettes"]
    near: dict[str, dict] = {}
    for m, recs in sil.items():
        sel = {}
        for r in recs:
            if m != "standing":
                if abs(float(r.get("dist", 0.0))) > max_dist * size or r.get("ell") is None or float(r["ell"]) < min_blur:
                    continue
            if r.get("ref_area") is None or r.get("test_area") is None:
                continue
            sel[(int(r["stop"]), int(r["frame"]), int(r["egg"]))] = (float(r["ref_area"]), float(r["test_area"]))
        near[m] = sel
    out: dict = {"near_rest": {}, "along_change": {}, "object_size": size}
    if near.get("input"):
        eggs: dict[tuple[int, int], float] = {}
        for (s, f, e), (ra, _) in near["input"].items():
            eggs.setdefault((s, e), ra)
        bnd = _quantile_bounds(list(eggs.values()), k)
        cls = lambda v: int(np.searchsorted(bnd, v, side="right"))
        for m, sel in near.items():
            keys = list(sel)
            if not keys:
                continue
            bias = np.array([100.0 * (sel[q][1] / sel[q][0] - 1.0) for q in keys])
            mis = np.array([float(cls(sel[q][1]) != cls(sel[q][0])) for q in keys])
            stops = [q[0] for q in keys]
            sb, sm = cluster_se(bias, stops), cluster_se(mis, stops)
            out["near_rest"][m] = {"n": len(keys), "eggs": len({(q[0], q[2]) for q in keys}), "stops": len(set(stops)),
                                   "area_bias_pct": float(bias.mean()), "area_bias_se": sb,
                                   "misgraded_pct": 100.0 * float(mis.mean()), "misgraded_se": None if sm is None else 100.0 * sm}
    lo, hi = band
    inp = {(r["stop"], r["frame"], r["egg"]): r for r in sil.get("input", []) if r.get("ell") is not None and lo <= float(r["ell"]) < hi}
    for m, recs in sil.items():
        if m in ("input", "standing"):
            continue
        d, stops, ells = [], [], []
        for r in recs:
            q = inp.get((r["stop"], r["frame"], r["egg"]))
            if q is not None and r.get("extent_along") is not None and q.get("extent_along") is not None:
                d.append(float(r["extent_along"]) - float(q["extent_along"]))
                stops.append(r["stop"])
                ells.append(float(q["ell"]))
        if d:
            out["along_change"][m] = {"n": len(d), "stops": len(set(stops)), "mean_told_px": float(np.mean(ells)),
                                      "px": float(np.mean(d)), "se": cluster_se(d, stops)}
    return out


def cmd_report(args: argparse.Namespace) -> None:
    summary = json.loads(Path(args.summary).read_text())
    folds = summary["folds"]
    fold_of = {name: f["fold"] for f in folds for name in f["test"]}
    models_ = summary["models"]
    ref = args.reference if args.reference in models_ else next(iter(models_))
    recs = {k: json.loads(Path(m["pooled_records"]).read_text())["blur"] for k, m in models_.items() if m.get("pooled_records")}
    if ref not in recs:
        raise SystemExit(f"no pooled records for the reference model {ref}")
    methods = {k: m["method"] for k, m in models_.items()}
    labels = {k: m["label"] for k, m in models_.items()}
    res = Path(summary["results"])
    report: dict = {"summary": args.summary, "reference": ref, "classes": args.classes, "synthetic": {}, "real": {}, "ratios": []}
    for ell in sorted(recs[ref], key=float):
        per = {key: r[ell] for key, r in recs.items() if ell in r}
        entry: dict = {"psnr_eggs_db": {}, "contour_px": {}, "contour_hand_px": {}, "area_error_hand_pct": {}, "contour_fold_range": {}}
        for key, m in models_.items():
            ps = m.get("psnr", {}).get("objects", {}).get(ell)
            if ps:
                entry["psnr_eggs_db"][key] = ps["network_psnr"]
                entry["psnr_eggs_db"].setdefault("blurred", ps["input_psnr"])
                entry["psnr_eggs_db"].setdefault("Wiener filter, best on the test frames", ps["wiener_psnr"])
            sh = m.get("silhouettes", {}).get(ell, {})
            c = sh.get("own", {}).get(m["method"], {})
            if c.get("boundary_px"):
                entry["contour_px"][key] = c["boundary_px"]["mean"]
            h = sh.get("hand", {}).get(m["method"], {})
            if h.get("boundary_px"):
                entry["contour_hand_px"][key] = h["boundary_px"]["mean"]
            if h.get("area_pct"):
                entry["area_error_hand_pct"][key] = h["area_pct"]["mean"]
            vals = []
            for f in folds:
                rep = load(res / f"shape_{key}_f{f['fold']}.json")
                cell = (rep or {}).get("rows", {}).get(ell, {}).get(m["method"], {})
                if cell.get("boundary_px"):
                    vals.append(cell["boundary_px"]["mean"])
            if vals:
                entry["contour_fold_range"][key] = [min(vals), max(vals)]
        base = models_[ref].get("silhouettes", {}).get(ell, {})
        for name, meth in (("blurred", "blurred"), ("sharp frame", "sharp frame")):
            c = base.get("own", {}).get(meth, {})
            if c.get("boundary_px"):
                entry["contour_px"][name] = c["boundary_px"]["mean"]
            h = base.get("hand", {}).get(meth, {})
            if h.get("boundary_px"):
                entry["contour_hand_px"][name] = h["boundary_px"]["mean"]
                entry["area_error_hand_pct"][name] = h["area_pct"]["mean"] if h.get("area_pct") else None
        entry["grading_segmenter_truth"] = synthetic_grading(per, methods, ref, False, args.classes, fold_of)
        entry["grading_hand_truth"] = synthetic_grading(per, methods, ref, True, args.classes, fold_of)
        report["synthetic"][ell] = entry
    for tkey, t in summary.get("real_blur", {}).items():
        rec = json.loads(Path(t["pooled_records"]).read_text())
        report["real"][tkey] = {"label": t["label"], **real_tables(rec, args.max_dist, args.min_blur_near, tuple(args.band), args.classes)}
    for spec in args.ratio:
        left, _, mkey = spec.partition("=")
        tkey, _, tmeth = left.partition(":")
        ch = report["real"].get(tkey, {}).get("along_change", {}).get(tmeth)
        r = recs.get(mkey, {}).get(args.ratio_blur)
        if not ch or not r:
            continue
        meth = methods[mkey]
        d = [x["methods"][meth]["extent_along"] - x["methods"]["blurred"]["extent_along"] for x in r
             if x["methods"].get(meth) and x["methods"].get("blurred")]
        g = [x["frame"] for x in r if x["methods"].get(meth) and x["methods"].get("blurred")]
        syn = float(np.mean(d)) if d else None
        report["ratios"].append({"track": tkey, "method": tmeth, "model": mkey, "label": labels.get(mkey, mkey),
                                 "real_px": ch["px"], "real_se": ch["se"], "real_n": ch["n"], "real_stops": ch["stops"],
                                 "real_mean_told_px": ch["mean_told_px"], "synthetic_blur_px": float(args.ratio_blur),
                                 "synthetic_px": syn, "synthetic_se": cluster_se(d, g) if d else None,
                                 "ratio": (ch["px"] / syn) if syn else None})
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    print_report(report, labels)
    if args.out:
        print(f"\nwritten to {args.out}")


def print_report(rep: dict, labels: dict[str, str]) -> None:
    name = lambda k: labels.get(k, k)
    def pm(v, se, fmt=".1f"):
        return "-" if v is None else (format(v, fmt) + ("" if se is None else f" +- {format(se, fmt.replace('+', ''))}"))
    for ell, e in rep["synthetic"].items():
        print(f"\n=== synthetic blur {ell} px")
        keys = list(dict.fromkeys(list(e["psnr_eggs_db"]) + list(e["contour_px"]) + list(e["contour_hand_px"])))
        print(f"  {'':40s} {'PSNR eggs':>9s} {'contour':>8s} {'folds':>13s} {'hand':>6s} {'area':>7s}")
        for k in keys:
            fr = e["contour_fold_range"].get(k)
            print(f"  {name(k)[:40]:40s} {e['psnr_eggs_db'].get(k, float('nan')):9.2f} {e['contour_px'].get(k, float('nan')):8.3f} "
                  f"{(f'{fr[0]:.3f}-{fr[1]:.3f}' if fr else '-'):>13s} {e['contour_hand_px'].get(k, float('nan')):6.3f} "
                  f"{(e['area_error_hand_pct'].get(k) if e['area_error_hand_pct'].get(k) is not None else float('nan')):+7.2f}")
        for truth in ("grading_segmenter_truth", "grading_hand_truth"):
            g = e.get(truth)
            if not g:
                continue
            print(f"  misgraded in {rep['classes']} classes, {'hand-drawn' if 'hand' in truth else 'segmenter'} truth ({g['eggs']} eggs): "
                  f"% +- stop-clustered SE | minus {name(rep['reference'])} (Holm p) | per fold | absolute area error %")
            for k, r in g["methods"].items():
                diff = pm(r.get("minus_reference_points"), r.get("minus_reference_se")) if "minus_reference_points" in r else ""
                ph = r.get("minus_reference_p_holm")
                diff += "" if ph is None else f" ({ph:.3f})"
                folds = " ".join("-" if v is None else f"{v:4.1f}" for v in r["per_fold"].values())
                print(f"    {name(k)[:38]:38s} {pm(r['misgraded_pct'], r['se_stop_clustered']):>14s} {diff:>22s}   {folds:30s} "
                      f"{pm(r.get('abs_area_error_pct'), r.get('abs_area_error_se'), '.2f')}")
    for tkey, t in rep["real"].items():
        print(f"\n=== real blur, {t['label']} ({tkey})")
        for m, r in t["near_rest"].items():
            print(f"  near rest {m:16s} n {r['n']:5d} ({r['eggs']} eggs, {r['stops']} stops)  area bias {pm(r['area_bias_pct'], r['area_bias_se'], '+.2f')} %"
                  f"   misgraded {pm(r['misgraded_pct'], r['misgraded_se'])} %")
        for m, r in t["along_change"].items():
            print(f"  along-belt change {m:16s} {pm(r['px'], r['se'], '+.2f')} px  (n {r['n']}, {r['stops']} stops, told {r['mean_told_px']:.2f} px)")
    for r in rep["ratios"]:
        if r["ratio"] is not None:
            print(f"  real / synthetic correction, {r['label']}: {r['real_px']:+.2f} / {r['synthetic_px']:+.2f} px = {r['ratio']:.2f}")


# ---------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("folds", help="cut the stop frames of one camera into folds of consecutive stops")
    a.add_argument("--frames", nargs="+", required=True, help="folders of sharp stop frames, labelme outlines beside them")
    a.add_argument("--masks", nargs="+", required=True, help="folders of the egg masks of the same names (tools/make_masks.py)")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--out", required=True)
    a.add_argument("--belt-axis", choices=["x", "y"], default="y")
    a.add_argument("--object-size", type=float, default=51.0)
    a.add_argument("--check", action="store_true", help="refuse folds whose training and test frames share eggs (SIFT)")
    a.add_argument("--min-consistent", type=int, default=12, help="matches with one displacement that mark shared eggs")
    a.add_argument("--require-truth", action="store_true", help="every test frame must have its labelme outlines")
    a.add_argument("--track-exclude", type=int, nargs="*", default=[], metavar="FRAME",
                   help="stops tested on their frames but left out of the real blur (no egg moves into them)")
    a.set_defaults(func=cmd_folds)
    d = sub.add_parser("done", help="exit 0 if a checkpoint is complete")
    d.add_argument("ckpt")
    d.add_argument("--iters", type=int, required=True)
    d.set_defaults(func=cmd_done)
    p = sub.add_parser("pool", help="pool the per-fold reports of one camera")
    p.add_argument("--folds-json", required=True)
    p.add_argument("--results", required=True, help="folder of the per-fold reports")
    p.add_argument("--own-label", default="trained on this camera", help="label of the networks trained on the other stops of this camera")
    p.add_argument("--other-label", default="trained on the other camera", help="label of the networks trained on the other camera")
    p.add_argument("--model", action="append", default=[], metavar="KEY:METHOD:LABEL",
                   help="a scored model: files eval_KEY_f<k>.json, shape_KEY_f<k>.json, records_KEY_f<k>.json; METHOD is its name in "
                        "the reports (network, blind_net, nafnet, ...); may be repeated (default: the four networks of step 26)")
    p.add_argument("--track", action="append", default=[], metavar="KEY:LABEL",
                   help="real blur: files track_KEY_f<k>[_records].json, or track_KEY_all[_records].json for one run over every "
                        "track stop; may be repeated (default: own and other of step 26)")
    p.add_argument("--min-blur", type=float, default=2.0, help="real blur: moving frames with at least this told blur (as track_eval)")
    p.add_argument("--out", default=None, help="summary JSON")
    p.set_defaults(func=cmd_pool)
    t = sub.add_parser("sync-truth", help="copy outlines drawn after the folds were made into the folds' test folders")
    t.add_argument("--folds-json", required=True)
    t.add_argument("--results", nargs="*", default=[], help="folders of per-fold reports: those of a fold that gains outlines are moved aside")
    t.set_defaults(func=cmd_sync_truth)
    l = sub.add_parser("pick-lr", help="the learning rate of the best validation run")
    l.add_argument("--candidates", nargs="+", required=True, metavar="LR=REPORT", help="tools/evaluate.py reports of the validation runs")
    l.add_argument("--region", default="objects", help="evaluate.py region scored (objects: the eggs)")
    l.add_argument("--out-txt", required=True, help="the chosen learning rate, one word")
    l.add_argument("--out-json", default=None)
    l.set_defaults(func=cmd_pick_lr)
    r = sub.add_parser("report", help="tables of a pooled summary: fold ranges, stop-clustered errors, paired differences, real blur")
    r.add_argument("--summary", required=True, help="a summary written by the pool command")
    r.add_argument("--reference", default="beltfold", help="model key the paired differences are taken against")
    r.add_argument("--classes", type=int, default=3)
    r.add_argument("--max-dist", type=float, default=0.7, help="real blur near rest: within this many egg lengths of the rest place")
    r.add_argument("--min-blur-near", type=float, default=2.0, help="real blur near rest: told blur of at least this (px)")
    r.add_argument("--band", type=float, nargs=2, default=[2.0, 11.0], metavar=("LO", "HI"), help="told lengths of the along-belt change (px)")
    r.add_argument("--ratio", action="append", default=[], metavar="TRACKKEY:METHOD=MODELKEY",
                   help="real over synthetic along-belt correction of one method (may be repeated)")
    r.add_argument("--ratio-blur", default="", help="the synthetic blur (px, as in the records) the real change is divided by")
    r.add_argument("--out", default=None)
    r.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
