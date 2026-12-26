"""Real blur, video 2: the blur length told to BeltFold multiplied by 0.7 to 1.2 (phase C of run_rev1), on the same full-speed readings as Table 4."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import R, cluster_se, load, tcrit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
G = R / "rev1"
FACT = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
s = load(R / "cv2_summary_all.json")
fold_of_stop = {st: f["fold"] for f in s["folds"] for st in f["test_stops"]}
base = load(R / "cv2" / "pooled_track_own_records.json")["silhouettes"]
key = lambda r: (r["stop"], r["frame"], r["egg"])  # noqa: E731
inp = {key(r): r for r in base["input"] if r.get("ell") is not None and 8.0 <= r["ell"] < 11.0}
net = {1.0: {key(r): r for r in base["network"]}}
for f in FACT:
    if f == 1.0:
        continue
    net[f] = {}
    for k in range(1, 6):
        d = json.load(open(G / f"track_lam{f}_v2_f{k}_records.json"))
        for r in d["silhouettes"]["network"]:
            net[f][key(r)] = r
        if f == 0.9:                                             # the raw frames of the new runs must be the raw frames of the old ones
            for r in d["silhouettes"]["input"]:
                q = key(r)
                if q in inp:
                    assert abs(r["extent_along"] - inp[q]["extent_along"]) < 1e-9, q
keys = [q for q in inp if all(q in net[f] for f in FACT)]
stops = np.array([q[0] for q in keys])
folds = np.array([fold_of_stop[int(x)] for x in stops])
S = len(set(stops.tolist()))
tc = tcrit(S - 1)
raw = np.array([inp[q]["extent_along"] for q in keys], float)
rawa = np.array([inp[q]["area_pct"] for q in keys], float)
told = np.array([inp[q]["ell"] for q in keys], float)
print(f"readings at full speed present at every factor: {len(keys)} of {len(inp)}; stops {S}; raw extent {raw.mean():+.2f} +- {cluster_se(raw, stops):.2f} px, area {rawa.mean():+.2f} %; told length {told.mean():.2f} px")
out = {"n": len(keys), "stops": S, "raw_along": [float(raw.mean()), cluster_se(raw, stops)], "raw_area": [float(rawa.mean()), cluster_se(rawa, stops)], "rows": {}}
E = {}
for f in FACT:
    e = np.array([net[f][q]["extent_along"] for q in keys], float)
    a = np.array([net[f][q]["area_pct"] for q in keys], float)
    E[f] = (e, a)
    dch = e - raw
    row = {"along": [float(e.mean()), cluster_se(e, stops)], "area": [float(a.mean()), cluster_se(a, stops)], "change": [float(dch.mean()), cluster_se(dch, stops)],
           "abs_along": float(np.abs(e).mean()), "per_stop": {int(st): float(e[stops == st].mean()) for st in sorted(set(stops.tolist()))}}
    out["rows"][str(f)] = row
    print(f"  told x{f}: extent {row['along'][0]:+.2f} +- {row['along'][1]:.2f} px | area {row['area'][0]:+.2f} +- {row['area'][1]:.2f} % | change against raw {row['change'][0]:+.2f} +- {row['change'][1]:.2f} px | mean |extent| {row['abs_along']:.2f} px")
# slope of the residual against the factor, and the factor at which the mean residual is zero
x = np.array(FACT)
m = np.array([out["rows"][str(f)]["along"][0] for f in FACT])
ma = np.array([out["rows"][str(f)]["area"][0] for f in FACT])
print("  mean residual along the belt by factor:", dict(zip(FACT, np.round(m, 2))), "| area:", dict(zip(FACT, np.round(ma, 2))))


def zero_factor(sel):
    """Factor at which the mean extent error of the readings `sel` is zero, by linear interpolation between the factors (None if it never is)."""
    v = np.array([E[f][0][sel].mean() for f in FACT])
    for i in range(len(FACT) - 1):
        if v[i] == 0 or (v[i] > 0) != (v[i + 1] > 0):
            return float(FACT[i] + (FACT[i + 1] - FACT[i]) * (0 - v[i]) / (v[i + 1] - v[i]))
    return None


def at_factor(f, which):
    """Per-reading value at factor f, linear between the two neighbouring factors (held at the ends)."""
    f = float(np.clip(f, FACT[0], FACT[-1]))
    i = max(j for j in range(len(FACT)) if FACT[j] <= f)
    if i == len(FACT) - 1:
        return E[FACT[i]][which]
    w = (f - FACT[i]) / (FACT[i + 1] - FACT[i])
    return (1 - w) * E[FACT[i]][which] + w * E[FACT[i + 1]][which]


z = zero_factor(np.ones(len(keys), bool))
print("  factor at which the mean residual along the belt is zero (all readings):", None if z is None else round(z, 3))
out["zero_factor"] = z
if z is not None:
    e_cv = np.zeros(len(keys))
    a_cv = np.zeros(len(keys))
    zs = {}
    for k in sorted(set(folds.tolist())):
        zk = zero_factor(folds != k)
        zs[int(k)] = zk
        e_cv[folds == k] = at_factor(zk if zk is not None else FACT[0], 0)[folds == k]
        a_cv[folds == k] = at_factor(zk if zk is not None else FACT[0], 1)[folds == k]
    se = cluster_se(e_cv, stops)
    print("  factor fitted on the other folds:", {k: (None if v is None else round(v, 3)) for k, v in zs.items()},
          f"-> residual on the held-out stops {e_cv.mean():+.2f} +- {se:.2f} px (95 % interval {e_cv.mean() - tc * se:+.2f} to {e_cv.mean() + tc * se:+.2f}), area {a_cv.mean():+.2f} +- {cluster_se(a_cv, stops):.2f} %, mean |extent| {np.abs(e_cv).mean():.2f} px")
    out["cv"] = {"factors": zs, "along": [float(e_cv.mean()), se], "area": [float(a_cv.mean()), cluster_se(a_cv, stops)], "abs_along": float(np.abs(e_cv).mean())}
# change of the residual per 10 % of told length, paired
for lo, hi in ((0.9, 1.0), (1.0, 1.1), (0.8, 1.0), (1.0, 1.2), (0.7, 1.0)):
    dd = E[hi][0] - E[lo][0]
    print(f"  x{hi} minus x{lo}: {dd.mean():+.2f} +- {cluster_se(dd, stops):.2f} px")
    out.setdefault("steps", {})[f"{lo}-{hi}"] = [float(dd.mean()), cluster_se(dd, stops)]
(R / "statistics" / "sweep_real_v2.json").write_text(json.dumps(out, indent=1))
