"""What blur and restoration do to the grading decision: the share of eggs that a grader would put in another size class
when it reads them off a blurred frame, and off each method's restored frame, than off the sharp reference.

    python tools/grading_eval.py --synthetic "video 2=experiments/results/grading_v2_clean_1_records.json;network=BeltFold" "video 2=experiments/results/grading_v2_rl_records.json;rl=Richardson-Lucy" --real "video 2 stops=experiments/results/track_v2_grading_records.json;network=BeltFold;rl=Richardson-Lucy" --measure area --quantiles 3 --out experiments/results/grading_eval.json --plot experiments/results/grading_eval.png

(One line.) Inputs are the per-egg records of tools/shape_eval.py --records (synthetic blur on the held-out sharp frames: the
truth is the segmenter's outline of the sharp frame, or the hand-drawn outline with --human) and of tools/track_eval.py
--records (real blur at the conveyor stops: the truth is the same egg at rest; the standing frames of the same stops give
the floor). Each entry is "label=FILE", optionally followed by ";old=new" pairs that rename the methods in that file
(several files of the same label are merged into one dataset: a method that several files carry, such as the blurred
frame or the Wiener filter, is taken from the first). The size measure is the projected area of the silhouette (--measure
area, what the line grades by), or its length, width or length x width^2 (a volume proxy).

Classes: --quantiles K puts K equal-count classes on the truth values of the distinct eggs of each dataset (small / medium /
large for K = 3), or --bounds gives the class boundaries as multiples of the median truth value (0.9 1.1, say). For every
method the eggs are classed twice, from the truth and from the test silhouette, and the report gives the share that
changed class (misgraded), split into upgrades and downgrades, Cohen's kappa, the confusion matrix, and the mean and
standard deviation of the relative error of the measure (the bias that moves every egg the same way, and the noise).
Because the line's own class boundaries may sit anywhere, every boundary is also swept over the truth distribution
(--sweep points between the 5th and 95th percentile): the share of eggs that cross a boundary placed at that quantile,
measured, and the share that the mean bias alone would move (the eggs whose truth lies within the bias of the boundary),
which separates the systematic misgrading from the noise. --plot draws that sweep per dataset.

Several class counts at once (--quantiles 2 3 4 5 6) score every count on the same records: the report's "datasets" are
those of the first count, "by_classes" holds every count (without the sweep, which does not depend on the classes) and
"effect_by_classes" the misgrading of the blurred frame, of each method and of the floor against the count, with the
points of misgrading each method removes and the share of the blur's excess over the floor it removes; --plot then adds a
panel of misgrading against the number of classes per dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

MEASURES = ("area", "length", "width", "volume")


def measure_of(d: dict, which: str) -> float | None:
    """The grading measure of one silhouette record (keys area, length, width); None if the record lacks it."""
    if d is None:
        return None
    try:
        if which == "volume":
            return float(d["length"]) * float(d["width"]) ** 2
        return float(d[which])
    except (KeyError, TypeError):
        return None


def load_synthetic(path: Path, which: str, human: bool) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """{blur: {method: (truth values, test values, egg ids)}} from a shape_eval records file."""
    d = json.loads(path.read_text())
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for ell, recs in d["blur"].items():
        per: dict[str, tuple[list[float], list[float], list[int]]] = {}
        for k, r in enumerate(recs):
            ref = measure_of(r["human"] if human else r["truth"], which)
            if ref is None:
                continue
            tests = dict(r["methods"])
            if human:
                tests["sharp frame"] = r["truth"]                                   # the segmenter on the sharp frame, against the hand-drawn outline
            for m, td in tests.items():
                v = measure_of(td, which)
                if v is None:
                    continue
                a, b, ids = per.setdefault(m, ([], [], []))
                a.append(ref)
                b.append(v)
                ids.append(k)
        out[ell] = {m: (np.array(a), np.array(b), np.array(ids)) for m, (a, b, ids) in per.items()}
    return out


def magnification_gradients(records_path: Path) -> dict[int, float]:
    """The per-stop along-belt magnification gradient b (per px) that track_eval fitted, from the report written beside the
    records file (<name>_records.json -> <name>.json); {} if there is none."""
    report = records_path.with_name(records_path.name.replace("_records.json", ".json"))
    if report == records_path or not report.is_file():
        return {}
    mags = json.loads(report.read_text()).get("magnification_per_stop", {})
    return {int(s): float(v.get("b", 0.0)) for s, v in mags.items()}


def load_real(path: Path, which: str, stops: list[int] | None, max_dist: float | None = None, min_blur: float | None = None,
              perspective: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{method: (at-rest values, moving-frame values, egg ids)} from a track_eval records file; the standing frames of the
    same stops (the same egg standing, read in another frame) are the method 'standing frames (floor)'. `max_dist` (object
    sizes from the rest place) and `min_blur` (told px) select the moving readings; with `perspective` the at-rest value is
    scaled to the place the egg moved to by the per-stop magnification gradient (lengths by 1 + b d, areas and volumes by its
    square and cube), which an oblique view needs and a top view does not."""
    d = json.loads(path.read_text())
    size = float(d.get("object_size", 150.0))
    grads = magnification_gradients(path) if perspective else {}
    if perspective and not grads:
        print(f"{path}: no magnification_per_stop in the report beside it; --perspective has no effect", file=sys.stderr)
    power = {"area": 2.0, "length": 1.0, "width": 1.0, "volume": 3.0}[which]
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    stop_ids: dict[tuple[int, int], int] = {}
    for m, recs in d["silhouettes"].items():
        a, b, ids = [], [], []
        for r in recs:
            if stops and int(r["stop"]) not in stops:
                continue
            if m != "standing":
                if max_dist is not None and abs(float(r.get("dist", 0.0))) > max_dist * size:
                    continue
                if min_blur is not None and (r.get("ell") is None or float(r["ell"]) < min_blur):
                    continue
            if "ref_area" not in r:
                sys.exit(f"{path}: the records carry no ref_area / test_area; re-run tools/track_eval.py --records with the current code")
            ref = measure_of({"area": r["ref_area"], "length": r["ref_length"], "width": r["ref_width"]}, which)
            tst = measure_of({"area": r["test_area"], "length": r["test_length"], "width": r["test_width"]}, which)
            if ref is None or tst is None:
                continue
            g = grads.get(int(r["stop"]), 0.0)
            if g:
                ref *= (1.0 + g * float(r.get("dist", 0.0))) ** power
            a.append(ref)
            b.append(tst)
            ids.append(stop_ids.setdefault((int(r["stop"]), int(r["egg"])), len(stop_ids)))
        if a:
            out[{"input": "raw frame", "standing": "standing frames (floor)"}.get(m, m)] = (np.array(a), np.array(b), np.array(ids))
    return out


def parse_spec(spec: str) -> tuple[str, Path, dict[str, str]] | None:
    """"label=FILE;old=new;..." -> (label, path, renames); a bare FILE takes its stem as the label. None if the file is missing."""
    head, *renames = spec.split(";")
    label, _, path = head.partition("=")
    if not path:
        label, path = Path(head).stem, head
    if not Path(path).is_file():
        print(f"records file not found, skipped: {path}", file=sys.stderr)
        return None
    ren = {}
    for r in renames:
        old, _, new = r.partition("=")
        if not new:
            sys.exit(f"bad rename {r!r} in {spec!r}: expected old=new")
        ren[old.strip()] = new.strip()
    return label, Path(path), ren


def merge(into: dict[str, dict], label: str, per: dict[str, tuple], ren: dict[str, str]) -> None:
    """Add the methods of one file to the dataset `label`, renamed; a method already there (the blurred frame, the Wiener
    filter, the raw frame, the floor, which every file of a dataset carries alike) is kept from the first file."""
    target = into.setdefault(label, {})
    for m, v in per.items():
        name = ren.get(m, m)
        if name not in target:
            target[name] = v


def boundaries(truth: np.ndarray, ids: np.ndarray, quantiles: int | None, bounds: list[float] | None) -> np.ndarray:
    """Class boundaries from the truth values of the distinct eggs (one value per egg id)."""
    first = {}
    for v, i in zip(truth, ids):
        first.setdefault(int(i), float(v))
    vals = np.array(sorted(first.values()))
    if bounds:
        return np.median(vals) * np.array(sorted(bounds), np.float64)
    q = np.arange(1, quantiles) / quantiles
    return np.quantile(vals, q)


def classify(v: np.ndarray, bnd: np.ndarray) -> np.ndarray:
    return np.searchsorted(bnd, v, side="right")


def kappa(ct: np.ndarray, cp: np.ndarray, k: int) -> float:
    """Cohen's kappa between two class labellings in 0..k-1."""
    n = len(ct)
    if n == 0:
        return float("nan")
    po = float(np.mean(ct == cp))
    pe = float(sum(np.mean(ct == c) * np.mean(cp == c) for c in range(k)))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def score(truth: np.ndarray, test: np.ndarray, bnd: np.ndarray) -> dict:
    """Misgrading of one method against the truth for fixed class boundaries, plus the bias and noise of the measure."""
    k = len(bnd) + 1
    ct, cp = classify(truth, bnd), classify(test, bnd)
    conf = np.zeros((k, k), int)
    for a, b in zip(ct, cp):
        conf[a, b] += 1
    rel = test / truth - 1.0
    up, down = float(np.mean(cp > ct)), float(np.mean(cp < ct))
    n = len(truth)
    return {"n": int(n), "agreement_pct": 100.0 * (1.0 - up - down), "misgraded_pct": 100.0 * (up + down),
            "se_misgraded_pct": 100.0 * float(np.sqrt(max((up + down) * (1 - up - down), 0.0) / max(n, 1))),
            "upgraded_pct": 100.0 * up, "downgraded_pct": 100.0 * down, "kappa": kappa(ct, cp, k),
            "bias_pct": 100.0 * float(rel.mean()), "noise_pct": 100.0 * float(rel.std(ddof=1)) if n > 1 else float("nan"),
            "confusion": conf.tolist(), "per_class_misgraded_pct": [100.0 * float(np.mean(cp[ct == c] != c)) if np.any(ct == c) else float("nan") for c in range(k)]}


def sweep(truth: np.ndarray, test: np.ndarray, ids: np.ndarray, points: int) -> dict:
    """The share of eggs that cross one class boundary placed at each quantile of the truth distribution, measured, and the
    share that the mean bias alone would move (truth within the bias of the boundary)."""
    first = {}
    for v, i in zip(truth, ids):
        first.setdefault(int(i), float(v))
    vals = np.array(sorted(first.values()))
    qs = np.linspace(0.05, 0.95, points)
    ts = np.quantile(vals, qs)
    b = float(np.mean(test / truth - 1.0))
    meas, pred = [], []
    for t in ts:
        meas.append(100.0 * float(np.mean((truth < t) != (test < t))))
        lo, hi = (t / (1.0 + b), t) if b >= 0 else (t, t / (1.0 + b))
        pred.append(100.0 * float(np.mean((truth >= lo) & (truth < hi))))
    return {"quantile": qs.tolist(), "boundary": ts.tolist(), "crossed_pct": meas, "crossed_by_bias_pct": pred, "bias_pct": 100.0 * b}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", nargs="*", action="extend", default=[], metavar="LABEL=FILE", help="records of tools/shape_eval.py --records (the option may be repeated)")
    ap.add_argument("--real", nargs="*", action="extend", default=[], metavar="LABEL=FILE", help="records of tools/track_eval.py --records (the option may be repeated)")
    ap.add_argument("--human", action="store_true", help="synthetic: the hand-drawn outline is the truth (needs shape_eval --truth)")
    ap.add_argument("--stops", type=int, nargs="*", default=None, help="real: only these stops (default: all in the file)")
    ap.add_argument("--max-dist", type=float, default=None, metavar="SIZES",
                    help="real: only readings within this many object sizes of the egg's rest place (the standing reference fits best there)")
    ap.add_argument("--min-blur", type=float, default=None, metavar="PX", help="real: only readings whose told blur is at least this (full speed)")
    ap.add_argument("--perspective", action="store_true",
                    help="real: scale the at-rest area by the along-belt magnification of the place the egg moved to, (1 + b d)^2 with the per-stop "
                         "gradient b that track_eval fitted (its report beside the records file): for an oblique view, where an egg's apparent size "
                         "depends on where it is in the frame")
    ap.add_argument("--measure", choices=MEASURES, default="area")
    ap.add_argument("--quantiles", type=int, nargs="+", default=[3], metavar="K",
                    help="number of equal-count classes on the truth values; several counts (2 3 4 5 6) score each in turn")
    ap.add_argument("--bounds", type=float, nargs="*", default=None, help="instead: class boundaries as multiples of the median truth value")
    ap.add_argument("--sweep", type=int, default=91, help="boundary positions swept between the 5th and 95th percentile")
    ap.add_argument("--out", default=None, help="JSON report")
    ap.add_argument("--plot", default=None, help="PNG of the boundary sweep, one panel per dataset (needs matplotlib)")
    args = ap.parse_args()
    if not args.synthetic and not args.real:
        ap.error("give at least one --synthetic or --real records file")
    if not args.bounds and (min(args.quantiles) < 2 or len(set(args.quantiles)) != len(args.quantiles)):
        ap.error("--quantiles must be distinct counts of at least 2")

    merged: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}       # dataset name -> method -> values
    for spec in args.synthetic:
        if (p := parse_spec(spec)) is None:
            continue
        label, path, ren = p
        for ell, per in load_synthetic(path, args.measure, args.human).items():
            merge(merged, f"{label}, synthetic {ell} px" + (", hand-drawn truth" if args.human else ""), per, ren)
    for spec in args.real:
        if (p := parse_spec(spec)) is None:
            continue
        label, path, ren = p
        merge(merged, f"{label}, real blur", load_real(path, args.measure, args.stops, args.max_dist, args.min_blur, args.perspective), ren)
    if not merged:
        sys.exit("no records file could be read")
    datasets = list(merged.items())

    counts = [len(args.bounds) + 1] if args.bounds else list(args.quantiles)
    report = {"measure": args.measure, "classes": args.bounds or f"{counts[0]} quantile classes", "datasets": {}}
    if len(counts) > 1:
        report["by_classes"] = {str(k): {} for k in counts}
        report["effect_by_classes"] = {}
    for name, per in datasets:
        if not per:
            print(f"\n{name}: no eggs")
            continue
        ref_m = "blurred" if "blurred" in per else ("raw frame" if "raw frame" in per else next(iter(per)))
        floor_m = "sharp frame" if "sharp frame" in per else ("standing frames (floor)" if "standing frames (floor)" in per else None)
        truth0, _, ids0 = per[ref_m]
        n_eggs = len(set(int(i) for i in ids0))
        sweeps = {m: sweep(t, v, ids, args.sweep) for m, (t, v, ids) in per.items()}
        effect: dict[str, dict] = {}
        for k in counts:
            bnd = boundaries(truth0, ids0, None if args.bounds else k, args.bounds)
            rows = {m: score(t, v, bnd) for m, (t, v, ids) in per.items()}
            if k == counts[0]:
                report["datasets"][name] = {"boundaries": bnd.tolist(), "distinct_eggs": n_eggs,
                                            "methods": {m: {**r, "sweep": sweeps[m]} for m, r in rows.items()}}
            if len(counts) > 1:
                report["by_classes"][str(k)][name] = {"boundaries": bnd.tolist(), "distinct_eggs": n_eggs, "methods": rows}
                ref, floor = rows[ref_m]["misgraded_pct"], (rows[floor_m]["misgraded_pct"] if floor_m else 0.0)
                effect[str(k)] = {"boundaries_pct_of_median": [100.0 * b / float(np.median(truth0)) for b in bnd],
                                  ref_m: ref, "floor": floor, "methods": {}}
                for m, r in rows.items():
                    if m in (ref_m, floor_m):
                        continue
                    excess = ref - floor
                    effect[str(k)]["methods"][m] = {"misgraded_pct": r["misgraded_pct"], "points_removed": ref - r["misgraded_pct"],
                                                    "share_of_excess_removed_pct": 100.0 * (ref - r["misgraded_pct"]) / excess if excess > 0 else float("nan"),
                                                    "above_floor_points": r["misgraded_pct"] - floor, "kappa": r["kappa"]}
            print(f"\n{name}: {len(truth0)} egg readings of {n_eggs} eggs; {k} classes of the {args.measure} with boundaries at "
                  + ", ".join(f"{b:.0f}" for b in bnd) + f" ({'px^2' if args.measure == 'area' else 'px'}; " + ", ".join(f"{100 * b / np.median(truth0):.0f} %" for b in bnd) + " of the median)")
            print(f"  {'':24s} {'n':>6s} {'misgraded %':>12s} {'up %':>7s} {'down %':>7s} {'kappa':>6s} {'bias %':>7s} {'noise %':>8s}   per class %")
            for m, r in rows.items():
                print(f"  {m[:24]:24s} {r['n']:6d} {r['misgraded_pct']:7.1f} +-{r['se_misgraded_pct']:3.1f} {r['upgraded_pct']:7.1f} {r['downgraded_pct']:7.1f} "
                      f"{r['kappa']:6.3f} {r['bias_pct']:+7.2f} {r['noise_pct']:8.2f}   " + " ".join(f"{p:5.1f}" for p in r["per_class_misgraded_pct"]))
        if len(counts) > 1:
            report["effect_by_classes"][name] = effect
            print(f"\n  {name}: misgraded % against the number of classes ({ref_m} / floor {floor_m or 'none'}; each method: misgraded, "
                  f"change against the {ref_m} in points, share of the excess over the floor removed)")
            for k in counts:
                e = effect[str(k)]
                print(f"  {k} classes: {ref_m} {e[ref_m]:5.1f}  floor {e['floor']:5.1f}  " + "  ".join(
                    f"{m[:14]} {v['misgraded_pct']:4.1f} ({-v['points_removed']:+5.1f}, {v['share_of_excess_removed_pct']:4.0f} %)" for m, v in e["methods"].items()))
    print("\nmisgraded: the share of egg readings whose class from the test silhouette differs from the class of the truth (the sharp frame, or "
          "the egg at rest); up / down: read as a larger / smaller class; bias and noise: mean and SD of the relative error of the measure.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"written to {args.out}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shown = [(n, d) for n, d in report["datasets"].items()]
        nrows = 2 if len(counts) > 1 else 1
        fig, axes = plt.subplots(nrows, len(shown), figsize=(5.2 * len(shown), 3.8 * nrows), squeeze=False)
        for ax, (name, d) in zip(axes[0], shown):
            for m, r in d["methods"].items():
                s = r["sweep"]
                ax.plot(100 * np.array(s["quantile"]), s["crossed_pct"], label=f"{m} (bias {s['bias_pct']:+.1f} %)")
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("class boundary, percentile of the eggs' " + args.measure)
            ax.set_ylabel("eggs that change class (%)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        if nrows == 2:
            for ax, (name, d) in zip(axes[1], shown):
                for m in d["methods"]:
                    ys = [report["by_classes"][str(k)][name]["methods"][m]["misgraded_pct"] for k in counts]
                    ax.plot(counts, ys, marker="o", ms=3, label=m)
                ax.set_title(name + "\nagainst the number of classes", fontsize=10)
                ax.set_xlabel("equal-count classes")
                ax.set_ylabel("eggs misgraded (%)")
                ax.set_xticks(counts)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=7)
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)
        print(f"plot written to {args.plot}")


if __name__ == "__main__":
    main()
