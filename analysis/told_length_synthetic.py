"""Told blur length wrong by a factor: outline error and misgrading on synthetic blur (per-egg records of run_rev1, phase C).

Usage: python3 told_length_synthetic.py v2 [v3]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import R, cluster_se, tcrit  # noqa: E402

G = R / 'rev1'
FACTORS = ['0.8', '0.9', '1.0', '1.1', '1.2']
OUT = {}


def qb(v, k):
    return np.quantile(np.asarray(v, float), np.arange(1, k) / k)


def load(video, factor):
    """{blur: {(frame, egg): record}} pooled over the folds that exist, and the fold summaries."""
    recs, summ, folds = {}, [], []
    for k in range(1, 6):
        p = G / f'records_told{factor}_{video}_f{k}.json'
        s = G / f'shape_told{factor}_{video}_f{k}.json'
        if not p.is_file():
            continue
        folds.append(k)
        d = json.load(open(p))
        for ell, rows in d['blur'].items():
            for r in rows:
                recs.setdefault(ell, {})[(r['frame'], r['egg'])] = r
        if s.is_file():
            summ.append(json.load(open(s)))
    return recs, summ, folds


def main(video):
    data = {f: load(video, f) for f in FACTORS}
    folds = data['1.0'][2]
    if not folds:
        print(f'{video}: no records yet')
        return
    complete = all(data[f][2] == folds for f in FACTORS)
    print(f"\n================ {video}: folds {folds}{'' if complete else '  (NOT the same folds for every factor)'}")
    OUT[video] = {'folds': folds, 'blur': {}}
    for ell in data['1.0'][0]:
        base = data['1.0'][0][ell]
        keys = [q for q in base if all(q in data[f][0].get(ell, {}) for f in FACTORS)]
        frames = np.array([q[0] for q in keys])
        human = np.array([base[q]['human']['area'] if base[q].get('human') else np.nan for q in keys])
        hl = np.array([base[q]['human']['extent_along'] if base[q].get('human') else np.nan for q in keys])
        truth = np.array([base[q]['truth']['area'] for q in keys])
        tl = np.array([base[q]['truth']['extent_along'] for q in keys])
        S = len(set(frames.tolist()))
        tc = tcrit(S - 1)
        print(f"\n-- blur {ell} px: {len(keys)} reference eggs at {S} stops, {int(np.sum(~np.isnan(human)))} with a hand-drawn outline")
        res = {}

        def series(f, name):
            A, L = [], []
            for q in keys:
                m = data[f][0][ell][q]['methods'].get(name)
                A.append(m['area'] if m else np.nan)
                L.append(m['extent_along'] if m else np.nan)
            return np.array(A, float), np.array(L, float)

        def misgrade(A, T, okT):
            ok = okT & ~np.isnan(A)
            b = qb(T[okT], 3)
            c = lambda v: np.searchsorted(b, v, side='right')  # noqa: E731
            m = (c(A[ok]) != c(T[ok])).astype(float)
            return 100 * m.mean(), 100 * cluster_se(m, frames[ok]), m, ok

        rows = [('blurred', '1.0', 'blurred')] + [(f'told x{f}', f, 'beltfold_told') for f in FACTORS]
        sharpA, sharpL = truth, tl
        okH = ~np.isnan(human)
        # the sharp frame as a method, against the hand-drawn outlines
        mg, mgse, _, _ = misgrade(sharpA, human, okH)
        print(f"   {'sharp frame':12s} extent vs hand {np.nanmean(sharpL - hl):+.2f} px | area vs hand {100 * np.nanmean((sharpA - human) / human):+.2f} % | misgraded (hand truth, 3 classes) {mg:.1f} +- {mgse:.1f} %")
        ref_m = {}
        for label, f, name in rows:
            A, L = series(f, name)
            found = int(np.sum(~np.isnan(A)))
            ok = okH & ~np.isnan(A)
            dl = (L - hl)[ok]
            da = (100 * (A - human) / human)[ok]
            mg, mgse, mvec, okm = misgrade(A, human, okH)
            # against the segmenter's reading of the sharp frame (all reference eggs)
            ok2 = ~np.isnan(A)
            dl2 = (L - tl)[ok2]
            da2 = (100 * (A - truth) / truth)[ok2]
            mg2, mg2se, mvec2, okm2 = misgrade(A, truth, np.ones(len(keys), bool))
            # contour error from the fold summaries, weighted by the matched eggs
            cs = [(s['rows'][ell]['against_truth'][name]['boundary_px']['mean'], s['rows'][ell]['against_truth'][name]['matched'])
                  for s in data[f][1] if ell in s['rows'] and 'against_truth' in s['rows'][ell]]
            contour = sum(a * b for a, b in cs) / max(sum(b for _, b in cs), 1) if cs else float('nan')
            cs2 = [(s['rows'][ell][name]['boundary_px']['mean'], s['rows'][ell][name]['matched']) for s in data[f][1] if ell in s['rows']]
            contour2 = sum(a * b for a, b in cs2) / max(sum(b for _, b in cs2), 1) if cs2 else float('nan')
            res[label] = dict(found=found, n_hand=int(ok.sum()), extent_hand=float(dl.mean()), extent_hand_se=cluster_se(dl, frames[ok]),
                              abs_extent_hand=float(np.abs(dl).mean()), area_hand=float(da.mean()), area_hand_se=cluster_se(da, frames[ok]),
                              misgraded_hand=mg, misgraded_hand_se=mgse, contour_hand=contour,
                              extent_seg=float(dl2.mean()), extent_seg_se=cluster_se(dl2, frames[ok2]), area_seg=float(da2.mean()),
                              area_seg_se=cluster_se(da2, frames[ok2]), misgraded_seg=mg2, misgraded_seg_se=mg2se, contour_seg=contour2)
            ref_m[label] = (A, L, mvec, okm, mvec2, okm2)
            r = res[label]
            print(f"   {label:12s} found {found}/{len(keys)} | vs hand: contour {contour:.2f} px, extent {r['extent_hand']:+.2f} +- {r['extent_hand_se']:.2f} px, "
                  f"area {r['area_hand']:+.2f} +- {r['area_hand_se']:.2f} %, misgraded {mg:.1f} +- {mgse:.1f} % | vs sharp frame: contour {contour2:.2f} px, "
                  f"extent {r['extent_seg']:+.2f} +- {r['extent_seg_se']:.2f} px, area {r['area_seg']:+.2f} +- {r['area_seg_se']:.2f} %, misgraded {mg2:.1f} +- {mg2se:.1f} %")
        # paired change against the exact length
        A0, L0, m0, ok0, m20, ok20 = ref_m['told x1.0']
        for f in FACTORS:
            if f == '1.0':
                continue
            A, L, m, okm, m2, okm2 = ref_m[f'told x{f}']
            ok = ~np.isnan(A) & ~np.isnan(A0)
            dL = (L - L0)[ok]
            dA = (100 * (A - A0) / truth)[ok]
            se_l, se_a = cluster_se(dL, frames[ok]), cluster_se(dA, frames[ok])
            okb = okm & ok0
            # misgrading difference on the eggs both have
            both = okH & ~np.isnan(A) & ~np.isnan(A0)
            b = qb(human[okH], 3)
            c = lambda v: np.searchsorted(b, v, side='right')  # noqa: E731
            dm = (c(A[both]) != c(human[both])).astype(float) - (c(A0[both]) != c(human[both])).astype(float)
            se_m = cluster_se(dm, frames[both])
            res[f'told x{f}'].update(d_extent=float(dL.mean()), d_extent_se=se_l, d_area=float(dA.mean()), d_area_se=se_a,
                                     d_misgraded=100 * float(dm.mean()), d_misgraded_se=100 * se_m,
                                     d_misgraded_ci=[100 * (dm.mean() - tc * se_m), 100 * (dm.mean() + tc * se_m)])
            print(f"      x{f} minus exact: extent {dL.mean():+.2f} +- {se_l:.2f} px, area {dA.mean():+.2f} +- {se_a:.2f} %, misgraded {100 * dm.mean():+.1f} +- {100 * se_m:.1f} points "
                  f"(95 % interval {100 * (dm.mean() - tc * se_m):+.1f} to {100 * (dm.mean() + tc * se_m):+.1f})")
        OUT[video]['blur'][ell] = {'eggs': len(keys), 'stops': S, 'rows': res}
    # PSNR by length error
    rows = []
    for k in folds:
        p = G / f'eval_lenerr_{video}_f{k}.json'
        if p.is_file():
            rows += [dict(r, fold=k) for r in json.load(open(p))['rows']]
    if rows:
        print('\n   PSNR (dB) of the restored frame by error of the told length, mean over frames of the folds '
              f"{sorted(set(r['fold'] for r in rows))}")
        psnr = {}
        for region in sorted(set(r['region'] for r in rows)):
            for ell in sorted(set(r['blur_px'] for r in rows)):
                line = []
                for e in sorted(set(r['length_error_pct'] for r in rows)):
                    sel = [r for r in rows if r['region'] == region and r['blur_px'] == ell and r['length_error_pct'] == e]
                    n = sum(r['frames'] for r in sel)
                    v = sum(r['network_psnr'] * r['frames'] for r in sel) / n
                    inp = sum(r['input_psnr'] * r['frames'] for r in sel) / n
                    line.append(f"{e:+.0f} %: {v:.2f}")
                    psnr.setdefault(region, {}).setdefault(str(ell), {})[str(e)] = v
                    psnr[region][str(ell)]['input'] = inp
                print(f"      {region:6s} {ell:4.1f} px (input {inp:.2f}): " + ', '.join(line))
        OUT[video]['psnr'] = psnr


for v in sys.argv[1:] or ['v2']:
    main(v)
(R / 'statistics' / 'sens_synthetic.json').write_text(json.dumps(OUT, indent=1))
