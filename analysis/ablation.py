"""The network of BeltFold without the canonical resampling (phase I of run_rev1): the same scores as every other method,
and paired differences against BeltFold and the told network on the same eggs and readings. Writes experiments/results/statistics/native.json.

Usage: python3 ablation.py v2 [v3]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import R, cluster_se, load, tcrit  # noqa: E402

G = R / 'rev1'
FINAL = common.STAT
CV = {'v2': 'cv2', 'v3': 'cv3'}
MAIN = {'v2': ['4.4', '9.5'], 'v3': ['2.5', '4.4', '6']}
REAL = {'v2': (8.0, 11.0, 150.0), 'v3': (2.0, 4.0, 51.0)}
NEAR_MIN = {'v2': 8.0, 'v3': 2.3}                      # told blur of the readings near the rest place in Table 5 (step 27 of the study)
OUT = {}


def qb(v, k):
    return np.quantile(np.asarray(v, float), np.arange(1, k) / k)


def fnum(x):
    """Blur keys are written '6' or '6.0' depending on the tool: compare as numbers."""
    return float(x)


def pooled(video, tag):
    """Records of one set pooled over the folds present: {blur: {(frame, egg): record}}, fold summaries, eval rows, folds."""
    recs, summ, ev, folds = {}, [], [], []
    for k in range(1, 6):
        p = G / f'records_{tag}_{video}_f{k}.json'
        if not p.is_file():
            continue
        folds.append(k)
        d = json.load(open(p))
        for ell, rows in d['blur'].items():
            for r in rows:
                recs.setdefault(f'{fnum(ell):g}', {})[(r['frame'], r['egg'])] = r
        s = G / f'shape_{tag}_{video}_f{k}.json'
        if s.is_file():
            summ.append(json.load(open(s)))
        e = G / f'eval_{tag}_{video}_f{k}.json'
        if e.is_file():
            ev += [dict(r, fold=k) for r in json.load(open(e))['rows']]
    return recs, summ, ev, folds


def psnr(ev, region, ell, key='network_psnr'):
    sel = [r for r in ev if r['region'] == region and abs(r['blur_px'] - float(ell)) < 1e-6]
    if not sel:
        return None
    n = sum(r['frames'] for r in sel)
    return sum(r[key] * r['frames'] for r in sel) / n


def contour(summ, ell, name, hand):
    cs = []
    for s in summ:
        rows = {f'{fnum(k):g}': v for k, v in s['rows'].items()}
        if ell not in rows:
            continue
        node = rows[ell].get('against_truth', {}) if hand else rows[ell]
        if name in node:
            cs.append((node[name]['boundary_px']['mean'], node[name]['matched']))
    return sum(a * b for a, b in cs) / max(sum(b for _, b in cs), 1) if cs else float('nan')


def series(recs, keys, name):
    A, L = [], []
    for q in keys:
        m = recs[q]['methods'].get(name) if q in recs else None
        A.append(m['area'] if m else np.nan)
        L.append(m['extent_along'] if m else np.nan)
    return np.array(A, float), np.array(L, float)


def model_stats(video, key, ell):
    """PSNR on the eggs and contour errors of an earlier method, pooled over the folds as in the tables of the manuscript."""
    m = load(R / f'{CV[video]}_summary_all.json')['models'].get(key)
    if not m:
        return {}
    out = {}
    ps = {f'{fnum(k):g}': v for k, v in m['psnr']['objects'].items()}
    if ell in ps:
        out['psnr_objects'] = ps[ell]['network_psnr']
    sil = {f'{fnum(k):g}': v for k, v in m['silhouettes'].items()}
    if ell in sil:
        meth = m['method']
        if meth in sil[ell].get('own', {}):
            out['contour_seg'] = sil[ell]['own'][meth]['boundary_px']['mean']
        if meth in sil[ell].get('hand', {}):
            out['contour_hand'] = sil[ell]['hand'][meth]['boundary_px']['mean']
            out['area_hand_summary'] = sil[ell]['hand'][meth].get('area_pct', {}).get('mean')
    return out


def synthetic(video, tag, name, label, ref_sets, ref_models=None):
    """ref_sets: {label: (pooled records {blur: {key: rec}}, method name)} of the methods to pair against;
    ref_models: {label: key in the summary of the cross-validation} for their PSNR and contour errors."""
    recs, summ, ev, folds = pooled(video, tag)
    if not folds:
        print(f'{video} {tag}: no records')
        return None
    res = {'folds': folds, 'blur': {}}
    print(f"\n================ {video} {label} ({tag}): folds {folds}")
    for ell in sorted(recs, key=float):
        base = recs[ell]
        keys = list(base)
        frames = np.array([q[0] for q in keys])
        S = len(set(frames.tolist()))
        tc = tcrit(S - 1)
        human = np.array([base[q]['human']['area'] if base[q].get('human') else np.nan for q in keys])
        hl = np.array([base[q]['human']['extent_along'] if base[q].get('human') else np.nan for q in keys])
        truth = np.array([base[q]['truth']['area'] for q in keys])
        tl = np.array([base[q]['truth']['extent_along'] for q in keys])
        okH = ~np.isnan(human)

        def misgrade(A, T, okT):
            ok = okT & ~np.isnan(A)
            b = qb(T[okT], 3)
            c = lambda v: np.searchsorted(b, v, side='right')  # noqa: E731
            m = (c(A[ok]) != c(T[ok])).astype(float)
            return 100 * m.mean(), 100 * cluster_se(m, frames[ok])

        row = {'eggs': len(keys), 'stops': S, 'hand': int(okH.sum())}
        sets = {'blurred': (base, 'blurred'), label: (base, name)}
        sets.update({k: (v[0].get(ell, {}), v[1]) for k, v in ref_sets.items()})
        vals = {}
        for lab, (rc, nm) in sets.items():
            if not rc:
                continue
            A, L = series(rc, keys, nm)
            vals[lab] = (A, L)
            ok = okH & ~np.isnan(A)
            ok2 = ~np.isnan(A)
            mgh, mghse = misgrade(A, human, okH) if okH.sum() > 3 else (float('nan'), float('nan'))
            mgs, mgsse = misgrade(A, truth, np.ones(len(keys), bool))
            Ab, Lb = series(base, keys, 'blurred')
            okc = ~np.isnan(L) & ~np.isnan(Lb)
            row[lab] = {'found': int(ok2.sum()), 'correction': float((Lb - L)[okc].mean()),
                        'extent_seg': [float((L - tl)[ok2].mean()), cluster_se((L - tl)[ok2], frames[ok2])],
                        'area_seg': [float((100 * (A - truth) / truth)[ok2].mean()), cluster_se((100 * (A - truth) / truth)[ok2], frames[ok2])],
                        'area_hand': [float((100 * (A - human) / human)[ok].mean()), cluster_se((100 * (A - human) / human)[ok], frames[ok])] if ok.sum() > 3 else None,
                        'extent_hand': [float((L - hl)[ok].mean()), cluster_se((L - hl)[ok], frames[ok])] if ok.sum() > 3 else None,
                        'misgraded_hand': [mgh, mghse], 'misgraded_seg': [mgs, mgsse]}
        for lab, mk in (ref_models or {}).items():
            if lab in row:
                row[lab].update(model_stats(video, mk, ell))
        row[label]['contour_seg'] = contour(summ, ell, name, False)
        row[label]['contour_hand'] = contour(summ, ell, name, True)
        row['blurred']['contour_seg'] = contour(summ, ell, 'blurred', False)
        row['blurred']['contour_hand'] = contour(summ, ell, 'blurred', True)
        row['sharp_contour_hand'] = contour(summ, ell, 'sharp frame', True)
        for region in ('objects', 'frame'):
            row[label][f'psnr_{region}'] = psnr(ev, region, ell)
            row['blurred'][f'psnr_{region}'] = psnr(ev, region, ell, 'input_psnr')
        x = row[label]
        print(f"-- {ell} px, {len(keys)} eggs at {S} stops ({int(okH.sum())} by hand): {label} found {x['found']} | PSNR eggs {x['psnr_objects'] or float('nan'):.2f} dB (input {row['blurred']['psnr_objects'] or float('nan'):.2f}), frame {x['psnr_frame'] or float('nan'):.2f} | "
              f"contour vs sharp {x['contour_seg']:.2f} px, vs hand {x['contour_hand']:.2f} px (sharp {row['sharp_contour_hand']:.2f}) | extent vs sharp {x['extent_seg'][0]:+.2f} +- {x['extent_seg'][1]:.2f} px | "
              f"correction {x['correction']:.3f} px | area vs hand {(x['area_hand'] or [float('nan')])[0]:+.2f} % | misgraded vs seg {x['misgraded_seg'][0]:.1f} +- {x['misgraded_seg'][1]:.1f}, vs hand {x['misgraded_hand'][0]:.1f} +- {x['misgraded_hand'][1]:.1f} %")
        b = row['blurred']
        print(f"      blurred: contour vs sharp {b['contour_seg']:.2f}, vs hand {b['contour_hand']:.2f} | extent {b['extent_seg'][0]:+.2f} | misgraded vs seg {b['misgraded_seg'][0]:.1f}, vs hand {b['misgraded_hand'][0]:.1f}")
        # paired against the reference methods
        A1, L1 = vals[label]
        for lab in ref_sets:
            if lab not in vals:
                continue
            A0, L0 = vals[lab]
            ok = ~np.isnan(A1) & ~np.isnan(A0)
            dL = (L1 - L0)[ok]
            dA = (100 * (A1 - A0) / truth)[ok]
            d = {'n': int(ok.sum()), 'd_extent': [float(dL.mean()), cluster_se(dL, frames[ok])], 'd_area': [float(dA.mean()), cluster_se(dA, frames[ok])],
                 'd_abs_extent': [float((np.abs(L1 - tl) - np.abs(L0 - tl))[ok].mean()), cluster_se((np.abs(L1 - tl) - np.abs(L0 - tl))[ok], frames[ok])]}
            both = okH & ok
            if both.sum() > 3:
                bq = qb(human[okH], 3)
                c = lambda v: np.searchsorted(bq, v, side='right')  # noqa: E731
                dm = (c(A1[both]) != c(human[both])).astype(float) - (c(A0[both]) != c(human[both])).astype(float)
                se = cluster_se(dm, frames[both])
                d['d_misgraded_hand'] = [100 * float(dm.mean()), 100 * se, 100 * (dm.mean() - tc * se), 100 * (dm.mean() + tc * se)]
            bs = qb(truth, 3)
            c = lambda v: np.searchsorted(bs, v, side='right')  # noqa: E731
            dm = (c(A1[ok]) != c(truth[ok])).astype(float) - (c(A0[ok]) != c(truth[ok])).astype(float)
            se = cluster_se(dm, frames[ok])
            d['d_misgraded_seg'] = [100 * float(dm.mean()), 100 * se, 100 * (dm.mean() - tc * se), 100 * (dm.mean() + tc * se)]
            row[f'{label} minus {lab}'] = d
            r0 = row[lab]
            print(f"      {lab}: found {r0['found']} | PSNR {r0.get('psnr_objects', float('nan')):.2f} contour {r0.get('contour_seg', float('nan')):.2f}/{r0.get('contour_hand', float('nan')):.2f} | extent {r0['extent_seg'][0]:+.2f} +- {r0['extent_seg'][1]:.2f} | area vs hand {(r0['area_hand'] or [float('nan')])[0]:+.2f} | misgraded vs seg {r0['misgraded_seg'][0]:.1f}, vs hand {r0['misgraded_hand'][0]:.1f} || "
                  f"{label} minus {lab}: extent {d['d_extent'][0]:+.2f} +- {d['d_extent'][1]:.2f} px, |extent| {d['d_abs_extent'][0]:+.2f} +- {d['d_abs_extent'][1]:.2f}, area {d['d_area'][0]:+.2f} +- {d['d_area'][1]:.2f} %, "
                  f"misgraded vs seg {d['d_misgraded_seg'][0]:+.1f} +- {d['d_misgraded_seg'][1]:.1f}" + (f", vs hand {d['d_misgraded_hand'][0]:+.1f} +- {d['d_misgraded_hand'][1]:.1f} [{d['d_misgraded_hand'][2]:+.1f}, {d['d_misgraded_hand'][3]:+.1f}]" if 'd_misgraded_hand' in d else ''))
        res['blur'][ell] = row
    return res


def real(video, tag, name, label, refs):
    """refs: {label: (pooled track file key, method name)}."""
    lo, hi, size = REAL[video]
    cv = CV[video]
    s = load(R / f'{cv}_summary_all.json')
    fold_of_stop = {st: f['fold'] for f in s['folds'] for st in f['test_stops']}
    sil = {'input': [], name: []}
    folds = []
    for k in range(1, 6):
        p = G / f'track_{tag}_{video}_f{k}_records.json'
        if not p.is_file():
            continue
        folds.append(k)
        d = json.load(open(p))['silhouettes']
        sil['input'] += d['input']
        sil[name] += d.get(name, [])
    if not folds:
        print(f'{video} {tag}: no real-blur records')
        return None
    key = lambda r: (r['stop'], r['frame'], r['egg'])  # noqa: E731
    inp = {key(r): r for r in sil['input'] if r.get('ell') is not None and lo <= r['ell'] < hi}
    own = {key(r): r for r in sil[name]}
    base = load(R / cv / 'pooled_track_own_records.json')['silhouettes']
    inp0 = {key(r): r for r in base['input'] if r.get('ell') is not None and lo <= r['ell'] < hi}
    same = [q for q in inp if q in inp0]
    dev = max((abs(inp[q]['extent_along'] - inp0[q]['extent_along']) for q in same), default=float('nan'))
    devl = max((abs(inp[q]['ell'] - inp0[q]['ell']) for q in same), default=float('nan'))
    print(f"\n================ {video} {label} ({tag}), real blur: folds {folds}; raw readings at full speed {len(inp)} (step 26: {len(inp0)}; common {len(same)}; largest difference of the raw extent {dev:.3g} px, of the told length {devl:.3g} px)")

    def stats(rec, keys):
        st = np.array([q[0] for q in keys])
        S = len(set(st.tolist()))
        tc = tcrit(S - 1)
        raw = np.array([inp[q]['extent_along'] for q in keys], float)
        rawa = np.array([inp[q]['area_pct'] for q in keys], float)
        e = np.array([rec[q]['extent_along'] for q in keys], float)
        a = np.array([rec[q]['area_pct'] for q in keys], float)
        dal = e - raw
        dab = np.abs(e) - np.abs(raw)
        ms = lambda v: [float(np.mean(v)), cluster_se(v, st)]  # noqa: E731
        sl = sorted(set(st.tolist()))
        # misgrading near the rest place, as Table 5
        Ar = np.array([inp[q]['ref_area'] for q in keys])
        A = np.array([rec[q]['test_area'] for q in keys])
        A0 = np.array([inp[q]['test_area'] for q in keys])
        near = (np.array([abs(inp[q]['dist']) / size for q in keys]) <= 0.7) & (np.array([inp[q]['ell'] for q in keys]) >= NEAR_MIN[video])
        eggs = {}
        for q, ar, nn in zip(keys, Ar, near):
            if nn:
                eggs.setdefault((q[0], q[2]), ar)
        bnd = qb(list(eggs.values()), 3)
        cl = lambda v: np.searchsorted(bnd, v, side='right')  # noqa: E731
        m1 = (cl(A[near]) != cl(Ar[near])).astype(float)
        m0 = (cl(A0[near]) != cl(Ar[near])).astype(float)
        return {'n': len(keys), 'stops': S, 'eggs': len({(q[0], q[2]) for q in keys}), 'tcrit': tc, 'raw_along': ms(raw), 'raw_area': ms(rawa), 'rest_along': ms(e), 'rest_area': ms(a),
                'd_along': ms(dal), 'd_abs_along': ms(dab), 'd_along_ci': [float(dal.mean() - tc * cluster_se(dal, st)), float(dal.mean() + tc * cluster_se(dal, st))],
                'per_stop': {str(x): {'n': int((st == x).sum()), 'd_along': float(dal[st == x].mean()), 'rest_along': float(e[st == x].mean())} for x in sl},
                'near_n': int(near.sum()), 'near_eggs': len(eggs), 'misgraded_near': [100 * float(m1.mean()), 100 * cluster_se(m1, st[near])],
                'misgraded_near_raw': [100 * float(m0.mean()), 100 * cluster_se(m0, st[near])]}

    keys = [q for q in inp if q in own]
    res = {'folds': folds, label: stats(own, keys)}
    m = res[label]
    print(f"   {label:28s} n {m['n']:5d} eggs {m['eggs']} stops {m['stops']:2d} | raw {m['raw_along'][0]:+.2f} +- {m['raw_along'][1]:.2f} -> {m['rest_along'][0]:+.2f} +- {m['rest_along'][1]:.2f} px | area {m['raw_area'][0]:+.2f} -> {m['rest_area'][0]:+.2f} +- {m['rest_area'][1]:.2f} % | "
          f"change {m['d_along'][0]:+.2f} +- {m['d_along'][1]:.2f} [{m['d_along_ci'][0]:+.2f}, {m['d_along_ci'][1]:+.2f}] | d|along| {m['d_abs_along'][0]:+.2f} +- {m['d_abs_along'][1]:.2f} | near rest ({m['near_n']} readings, {m['near_eggs']} eggs) misgraded {m['misgraded_near'][0]:.1f} +- {m['misgraded_near'][1]:.1f} % (raw {m['misgraded_near_raw'][0]:.1f})")
    print('      per stop change:', {k: round(v['d_along'], 2) for k, v in m['per_stop'].items()})
    for lab, (fk, meth) in refs.items():
        p = R / cv / f'pooled_track_{fk}_records.json'
        if not p.is_file():
            continue
        rec = {key(r): r for r in load(p)['silhouettes'][meth]}
        kk = [q for q in keys if q in rec and q in inp0]
        st = np.array([q[0] for q in kk])
        S = len(set(st.tolist()))
        tc = tcrit(S - 1)
        e1 = np.array([own[q]['extent_along'] for q in kk], float)
        e0 = np.array([rec[q]['extent_along'] for q in kk], float)
        a1 = np.array([own[q]['area_pct'] for q in kk], float)
        a0 = np.array([rec[q]['area_pct'] for q in kk], float)
        dd, da, dab = e1 - e0, a1 - a0, np.abs(e1) - np.abs(e0)
        se = cluster_se(dd, st)
        res[f'{label} minus {lab}'] = {'n': len(kk), 'stops': S, 'ref_along': [float(e0.mean()), cluster_se(e0, st)], 'own_along': [float(e1.mean()), cluster_se(e1, st)],
                                       'd_along': [float(dd.mean()), se], 'd_along_ci': [float(dd.mean() - tc * se), float(dd.mean() + tc * se)],
                                       'd_area': [float(da.mean()), cluster_se(da, st)], 'd_abs_along': [float(dab.mean()), cluster_se(dab, st)],
                                       'per_stop': {str(x): float(dd[st == x].mean()) for x in sorted(set(st.tolist()))}}
        x = res[f'{label} minus {lab}']
        print(f"      against {lab} on {len(kk)} common readings: {lab} {x['ref_along'][0]:+.2f}, {label} {x['own_along'][0]:+.2f} | difference {x['d_along'][0]:+.2f} +- {se:.2f} px [{x['d_along_ci'][0]:+.2f}, {x['d_along_ci'][1]:+.2f}] | "
              f"area {x['d_area'][0]:+.2f} +- {x['d_area'][1]:.2f} % | |along| {x['d_abs_along'][0]:+.2f} +- {x['d_abs_along'][1]:.2f} | per stop {dict((k, round(v, 2)) for k, v in x['per_stop'].items())}")
    common._cache.clear()
    return res


def main(video):
    cv = CV[video]
    out = {}
    belt = {ell: {(r['frame'], r['egg']): r for r in rows} for ell, rows in load(R / cv / 'pooled_beltfold_records.json')['blur'].items()}
    told = {ell: {(r['frame'], r['egg']): r for r in rows} for ell, rows in load(R / cv / 'pooled_told_records.json')['blur'].items()}
    belt = {f'{fnum(k):g}': v for k, v in belt.items()}
    told = {f'{fnum(k):g}': v for k, v in told.items()}
    refs = {'BeltFold': (belt, 'network'), 'told net': (told, 'blind_net')}
    out['synthetic'] = synthetic(video, 'native', 'fold_native', 'matched', refs, {'BeltFold': 'beltfold', 'told net': 'told'})
    out['real'] = real(video, 'native', 'fold_native', 'matched', {'BeltFold': ('own', 'network'), 'told net': ('told', 'blind_net')})
    # the network trained on the other video
    bo = {f'{fnum(ell):g}': {(r['frame'], r['egg']): r for r in rows} for ell, rows in load(R / cv / 'pooled_beltfold_other_records.json')['blur'].items()}
    to = {f'{fnum(ell):g}': {(r['frame'], r['egg']): r for r in rows} for ell, rows in load(R / cv / 'pooled_told_other_records.json')['blur'].items()}
    out['synthetic_other'] = synthetic(video, 'native_other', 'fold_native', 'matched, other video', {'BeltFold other': (bo, 'network'), 'told net other': (to, 'blind_net')},
                                       {'BeltFold other': 'beltfold_other', 'told net other': 'told_other'})
    out['real_other'] = real(video, 'native_other', 'fold_native', 'matched, other video', {'BeltFold other': ('other', 'network'), 'told net other': ('told_other', 'blind_net')})
    # blur beyond the trained range
    rb, _, _, fb = pooled(video, 'out_beltfold')
    rt, _, _, ft = pooled(video, 'out_told')
    o = {}
    o['matched'] = synthetic(video, 'out_native', 'fold_native', 'matched', {'BeltFold': (rb, 'network'), 'told net': (rt, 'blind_net')})
    o['beltfold'] = synthetic(video, 'out_beltfold', 'network', 'BeltFold', {})
    o['told'] = synthetic(video, 'out_told', 'blind_net', 'told net', {})
    out['out_of_range'] = o
    common._cache.clear()
    OUT[video] = out


if __name__ == '__main__':
    p = FINAL / 'native.json'
    if p.is_file():
        OUT.update(json.load(open(p)))
    for v in sys.argv[1:] or ['v2']:
        main(v)
    p.write_text(json.dumps(OUT, indent=1))
