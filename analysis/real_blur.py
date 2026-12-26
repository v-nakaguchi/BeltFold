"""Real blur at the stops, full-speed frames: every method on the same readings. Writes experiments/results/statistics/real_<video>.json (python analysis/real_blur.py cv2, then cv3)."""
import sys, json, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import *
video = sys.argv[1]
lo, hi = (8.0, 11.0) if video == 'cv2' else (2.0, 4.0)
keys = list(TRACK)
res = {'video': video, 'told_range': [lo, hi], 'methods': {}}
for k in keys:
    t = track(video, k)
    if t is None:
        continue
    d, meth, label = t
    sil = d['silhouettes']
    if meth not in sil:
        continue
    inp = {(r['stop'], r['frame'], r['egg']): r for r in sil['input'] if r.get('ell') is not None and lo <= r['ell'] < hi}
    rows = [(r['stop'], q['extent_along'], r['extent_along'], q['area_pct'], r['area_pct'], r['egg'])
            for r in sil[meth] for q in [inp.get((r['stop'], r['frame'], r['egg']))] if q is not None]
    a = np.array([x[1:5] for x in rows], float)
    stops = np.array([x[0] for x in rows])
    S = len(set(stops.tolist())); tc = tcrit(S - 1)
    def ms(v):
        return [float(np.mean(v)), cluster_se(v, stops)]
    dal = a[:, 1] - a[:, 0]; dab = np.abs(a[:, 1]) - np.abs(a[:, 0]); dar = a[:, 3] - a[:, 2]; daa = np.abs(a[:, 3]) - np.abs(a[:, 2])
    sl = sorted(set(stops.tolist()))
    res['methods'][k] = {
        'label': label, 'n': int(len(a)), 'stops': S, 'eggs': len({(x[0], x[5]) for x in rows}), 'tcrit': tc,
        'raw_along': ms(a[:, 0]), 'rest_along': ms(a[:, 1]), 'raw_area': ms(a[:, 2]), 'rest_area': ms(a[:, 3]),
        'raw_abs_along': float(np.abs(a[:, 0]).mean()), 'rest_abs_along': float(np.abs(a[:, 1]).mean()),
        'raw_abs_area': float(np.abs(a[:, 2]).mean()), 'rest_abs_area': float(np.abs(a[:, 3]).mean()),
        'd_along': ms(dal), 'd_abs_along': ms(dab), 'd_area': ms(dar), 'd_abs_area': ms(daa),
        'd_along_ci': [float(dal.mean() - tc * cluster_se(dal, stops)), float(dal.mean() + tc * cluster_se(dal, stops))],
        'per_stop': {str(s): {'n': int((stops == s).sum()), 'raw_along': float(a[stops == s, 0].mean()), 'rest_along': float(a[stops == s, 1].mean()),
                              'd_along': float(dal[stops == s].mean()), 'raw_area': float(a[stops == s, 2].mean()), 'rest_area': float(a[stops == s, 3].mean())} for s in sl},
        'loo_d_along': [float(min(dal[stops != s].mean() for s in sl)), float(max(dal[stops != s].mean() for s in sl))],
    }
    m = res['methods'][k]
    print(f"{label:22s} n {m['n']:5d} stops {S:2d} | raw {m['raw_along'][0]:+.2f} -> {m['rest_along'][0]:+.2f} +- {m['rest_along'][1]:.2f} px | area {m['raw_area'][0]:+.2f} -> {m['rest_area'][0]:+.2f} +- {m['rest_area'][1]:.2f} % | "
          f"change {m['d_along'][0]:+.2f} +- {m['d_along'][1]:.2f} [{m['d_along_ci'][0]:+.2f}, {m['d_along_ci'][1]:+.2f}] | d|along| {m['d_abs_along'][0]:+.2f} +- {m['d_abs_along'][1]:.2f} | d|area| {m['d_abs_area'][0]:+.2f} +- {m['d_abs_area'][1]:.2f}", flush=True)
    if video == 'cv3':
        common._cache.clear(); del d, sil, inp; gc.collect()
common.STAT.mkdir(exist_ok=True)
json.dump(res, open(common.STAT / f'real_{video}.json', 'w'), indent=1)
