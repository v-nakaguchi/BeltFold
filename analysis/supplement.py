"""Numbers of the Supplementary Materials that come from the per-egg records: writes experiments/results/statistics/supp.json.

S1 stops and folds; S3 eggs found after each method; S4 kernel fits and duty cycle per stop; S5 residual by region of
the frame (video 3); S7 paired change at each stop; S13 checks of the grading result.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import R, SYN, TRACK, cluster_se, load, tcrit, track  # noqa: E402

FINAL = common.STAT
OUT = {}
ORDER = ['beltfold', 'told', 'blind', 'nafnet_ft', 'dgan_ft', 'wiener_fit', 'rl_fit', 'nafnet_pub', 'nafnet64_pub', 'dgan_pub', 'fftformer_pub', 'estrnn_pub']
OTHER = ['beltfold_other', 'told_other', 'blind_other', 'nafnet_ft_other', 'dgan_ft_other']
DEV = {15: 'training', 5115: 'training', 11565: 'training', 12930: 'training', 16560: 'training', 22635: 'training', 26190: 'training',
       34110: 'validation', 41490: 'validation'}


def qb(v, k):
    return np.quantile(np.asarray(v, float), np.arange(1, k) / k)


def stop_of(frame: str) -> int:
    return int(frame.rsplit('_', 1)[-1].split('.')[0])


def free():
    common._cache.clear()
    gc.collect()


# ------------------------------------------------------------------------------------------------------------- S1
def s1():
    res = {}
    for video, ell in (('cv2', '9.5'), ('cv3', '6')):
        s = load(R / f'{video}_summary_all.json')
        fold_of = {stop_of(name): f['fold'] for f in s['folds'] for name in f['test']}
        base = load(R / video / 'pooled_beltfold_records.json')['blur'][ell]
        real = json.load(open(FINAL / f'real_{video}.json'))['methods']['beltfold']['per_stop']
        eggs, hand = {}, {}
        for r in base:
            st = stop_of(r['frame'])
            eggs[st] = eggs.get(st, 0) + 1
            hand[st] = hand.get(st, 0) + (1 if r.get('human') else 0)
        stops = sorted(set(eggs) | set(fold_of) | ({16560} if video == 'cv2' else set()))
        res[video] = [{'stop': st, 'fold': fold_of.get(st), 'eggs': eggs.get(st, 0), 'hand': hand.get(st, 0),
                       'real_readings': real.get(str(st), {}).get('n', 0), 'dev': DEV.get(st) if video == 'cv2' else None} for st in stops]
        print(video, 'stops', len(stops), 'eggs', sum(eggs.values()), 'hand', sum(hand.values()), 'real stops', sum(1 for x in res[video] if x['real_readings']))
    OUT['S1'] = res


# ------------------------------------------------------------------------------------------------------------- S3
def s3():
    res = {}
    for video, ells in (('cv2', ['4.4', '9.5']), ('cv3', ['2.5', '4.4', '6'])):
        base = load(R / video / 'pooled_beltfold_records.json')['blur']
        n = len(base[ells[-1]])
        rows = {'blurred': {ell: sum(1 for r in base[ell] if r['methods'].get('blurred')) for ell in ells}}
        series = {}
        for k in ORDER + OTHER:
            d = load(R / video / f'pooled_{k}_records.json')['blur']
            m = SYN[k]
            rows[k] = {ell: sum(1 for r in d[ell] if r['methods'].get(m)) for ell in ells}
            series[k] = {(r['frame'], r['egg']): (r['methods'][m]['area'] if r['methods'].get(m) else None) for r in d[ells[-1]]}
        # misgrading among the eggs found and over all reference eggs (a missed egg counts as misgraded), hand-drawn truth, main blur length
        ell = ells[-1]
        idx = {(r['frame'], r['egg']): r for r in base[ell]}
        truth = {q: r['human']['area'] for q, r in idx.items() if r.get('human')}
        ref = list(truth)
        bnd = qb([truth[q] for q in ref], 3)
        cls = lambda v: int(np.searchsorted(bnd, v, side='right'))  # noqa: E731
        series['blurred'] = {q: (r['methods']['blurred']['area'] if r['methods'].get('blurred') else None) for q, r in idx.items()}
        series['sharp'] = {q: r['truth']['area'] for q, r in idx.items()}
        grade = {}
        for name, vals in series.items():
            matched = [q for q in ref if vals.get(q) is not None]
            x = np.array([1.0 if vals.get(q) is None else float(cls(vals[q]) != cls(truth[q])) for q in ref])
            xm = np.array([float(cls(vals[q]) != cls(truth[q])) for q in matched])
            grade[name] = {'matched': len(matched), 'missed': len(ref) - len(matched), 'among_matched': 100 * float(xm.mean()) if len(xm) else None,
                           'all_reference': 100 * float(x.mean()), 'all_reference_se': 100 * cluster_se(x, [q[0] for q in ref])}
        res[video] = {'reference': n, 'hand': len(ref), 'found': rows, 'grading': grade, 'blur': ells}
        print(video, 'reference', n, {k: v for k, v in rows.items() if min(v.values()) < n - 4})
        free()
    OUT['S3'] = res


# ------------------------------------------------------------------------------------------------------------- S4
def s4():
    res = {}
    for video, size, minb in (('cv2', 150.0, 8.0), ('cv3', 51.0, 2.0)):
        d = load(R / video / 'pooled_track_own_records.json')
        kf, duty = d['kernels'], d['duty_per_stop']
        near = [f for f in kf if abs(f['dist']) <= 0.5 * size]
        floor_v = [f['input']['box_eq'] for f in near if f['kind'] == 'standing']
        floor = float(np.median(floor_v)) if floor_v else 0.0
        mov = [f for f in near if f['kind'] in ('before', 'after') and f['ell'] is not None and f['ell'] >= minb]
        rows = []
        for s in sorted({f['stop'] for f in mov}):
            sel = [f for f in mov if f['stop'] == s]
            meas = np.sqrt(np.maximum(np.array([f['input']['box_eq'] for f in sel]) ** 2 - floor ** 2, 0.0))
            told = np.array([f['ell'] for f in sel])
            dd = duty.get(str(s), duty.get(s, {}))
            rows.append({'stop': int(s), 'fits': len(sel), 'told': float(told.mean()), 'measured': float(np.median(meas)), 'ratio': float(np.median(meas / told)),
                         'duty': dd.get('duty'), 'duty_readings': len(dd.get('readings', []))})
        rat = np.array([r['ratio'] for r in rows])
        syn = [f for f in kf if f['kind'] == 'synthetic']
        res[video] = {'rows': rows, 'floor': floor, 'mean': float(rat.mean()), 'se': float(rat.std(ddof=1) / np.sqrt(len(rat))), 'min': float(rat.min()), 'max': float(rat.max()),
                      'synthetic_ratio': float(np.median([f['input']['box_eq'] / f['ell'] for f in syn])) if syn else None,
                      'duty_all': {str(k): {'duty': v['duty'], 'readings': len(v['readings'])} for k, v in duty.items()}}
        print(video, 'kernel stops', len(rows), 'mean ratio %.2f +- %.2f (%.2f to %.2f), synthetic %s' % (rat.mean(), res[video]['se'], rat.min(), rat.max(), res[video]['synthetic_ratio']))
        free()
    OUT['S4'] = res


# ------------------------------------------------------------------------------------------------------------- S5
def s5():
    video, lo, hi = 'cv3', 2.0, 4.0
    d = load(R / video / 'pooled_track_own_records.json')
    sil = d['silhouettes']
    syn = load(R / video / 'pooled_beltfold_records.json')['blur']['6']
    pos = {(stop_of(r['frame']), r['egg']): r['truth']['cy'] for r in syn}
    inp = {(r['stop'], r['frame'], r['egg']): r for r in sil['input'] if r.get('ell') is not None and lo <= r['ell'] < hi and (r['stop'], r['egg']) in pos}
    told = load(R / video / 'pooled_track_told_records.json')['silhouettes']['blind_net']
    recs = {'beltfold': {(r['stop'], r['frame'], r['egg']): r for r in sil['network']}, 'blind': {(r['stop'], r['frame'], r['egg']): r for r in sil['blind_net']},
            'told': {(r['stop'], r['frame'], r['egg']): r for r in told}}
    y = {k: pos[(k[0], k[2])] + r['dist'] for k, r in inp.items()}
    rows = []
    for a, b in ((0, 180), (180, 360), (360, 540), (540, 720)):
        ks = [k for k in inp if a <= y[k] < b]
        st = np.array([k[0] for k in ks])
        raw = np.array([inp[k]['extent_along'] for k in ks])
        rawa = np.array([inp[k]['area_pct'] for k in ks])
        row = {'rows': [a, b], 'n': len(ks), 'stops': len(set(st.tolist())), 'told': float(np.mean([inp[k]['ell'] for k in ks])),
               'raw_along': [float(raw.mean()), cluster_se(raw, st)], 'raw_area': [float(rawa.mean()), cluster_se(rawa, st)]}
        for n, rc in recs.items():
            kk = [k for k in ks if k in rc]
            s2 = np.array([k[0] for k in kk])
            v = np.array([rc[k]['extent_along'] for k in kk])
            va = np.array([rc[k]['area_pct'] for k in kk])
            row[n + '_along'] = [float(v.mean()), cluster_se(v, s2)]
            row[n + '_area'] = [float(va.mean()), cluster_se(va, s2)]
        rows.append(row)
        print('band', a, b, 'n', len(ks), 'raw area %+.2f, BeltFold %+.2f' % (row['raw_area'][0], row['beltfold_area'][0]))
    OUT['S5'] = rows
    free()


# ------------------------------------------------------------------------------------------------------------- S13
def s13():
    res = {}
    video = 'cv3'
    s = load(R / f'{video}_summary_all.json')
    fold_of = {name: f['fold'] for f in s['folds'] for name in f['test']}
    base_all = load(R / video / 'pooled_beltfold_records.json')['blur']
    series_keys = ['beltfold', 'told', 'blind', 'nafnet_ft', 'dgan_ft', 'wiener_fit', 'rl_fit']
    recs_all = {k: load(R / video / f'pooled_{k}_records.json')['blur'] for k in series_keys}
    out = {}
    for ell in ('2.5', '4.4', '6'):
        idx = {(r['frame'], r['egg']): r for r in base_all[ell]}
        for measure, f in (('area', lambda x: x['area']), ('volume', lambda x: x['length'] * x['width'] ** 2)):
            truth = {q: f(r['human']) for q, r in idx.items() if r.get('human')}
            ref = list(truth)
            T = np.array([truth[q] for q in ref])
            frames = np.array([q[0] for q in ref])
            fo = np.array([fold_of[q[0]] for q in ref])
            bnd_pool = qb(T, 3)
            bnd_fold = {k: qb(T[fo != k], 3) for k in sorted(set(fo.tolist()))}
            c = lambda v, b: np.searchsorted(b, v, side='right')  # noqa: E731
            ser = {'sharp': {q: f(r['truth']) for q, r in idx.items()}, 'blurred': {q: (f(r['methods']['blurred']) if r['methods'].get('blurred') else None) for q, r in idx.items()}}
            for k in series_keys:
                m = SYN[k]
                ser[k] = {(r['frame'], r['egg']): (f(r['methods'][m]) if r['methods'].get(m) else None) for r in recs_all[k][ell]}
            rows = {}
            for name, vals in ser.items():
                V = np.array([vals.get(q) if vals.get(q) is not None else np.nan for q in ref])
                ok = ~np.isnan(V)
                mp = (c(V[ok], bnd_pool) != c(T[ok], bnd_pool)).astype(float)
                mf = np.array([float(c(v, bnd_fold[k]) != c(t, bnd_fold[k])) for v, t, k in zip(V[ok], T[ok], fo[ok])])
                st = sorted(set(frames[ok].tolist()))
                loo = [100 * mp[frames[ok] != x].mean() for x in st]
                rows[name] = {'pooled': 100 * float(mp.mean()), 'pooled_se': 100 * cluster_se(mp, frames[ok]), 'fixed': 100 * float(mf.mean()),
                              'fixed_se': 100 * cluster_se(mf, frames[ok]), 'loo': [float(min(loo)), float(max(loo))]}
            out.setdefault(ell, {})[measure] = rows
        # arithmetic correction of the area by a fixed share of the blur length, share fitted on the other folds (hand truth for the grading)
        L = float(ell)
        rows_b = [r for r in base_all[ell] if r['methods'].get('blurred')]
        fo = np.array([fold_of[r['frame']] for r in rows_b])
        frames = np.array([r['frame'] for r in rows_b])
        At = np.array([r['truth']['area'] for r in rows_b])
        Ab = np.array([r['methods']['blurred']['area'] for r in rows_b])
        Ec = np.array([r['methods']['blurred']['extent_across'] for r in rows_b])
        An = np.array([r['methods']['network']['area'] if r['methods'].get('network') else np.nan for r in rows_b])
        Ah = np.array([r['human']['area'] if r.get('human') else np.nan for r in rows_b])
        cc = np.zeros(len(rows_b))
        for k in sorted(set(fo.tolist())):
            tr = fo != k
            cc[fo == k] = np.mean((Ab[tr] - At[tr]) / (L * Ec[tr]))
        Ac = Ab - cc * L * Ec
        ok = ~np.isnan(Ah) & ~np.isnan(An)
        bnd = qb(Ah[ok], 3)
        c1 = lambda v: np.searchsorted(bnd, v, side='right')  # noqa: E731
        ar = {}
        for lab, V in (('sharp', At), ('blurred', Ab), ('arithmetic', Ac), ('beltfold', An)):
            m = (c1(V[ok]) != c1(Ah[ok])).astype(float)
            ar[lab] = {'misgraded': 100 * float(m.mean()), 'se': 100 * cluster_se(m, frames[ok]), 'area_bias': 100 * float(np.mean(V[ok] / Ah[ok] - 1))}
        out[ell]['arithmetic'] = {'n': int(ok.sum()), 'share': [float(cc.min()), float(cc.max())], 'rows': ar}
        print('S13', ell, 'area pooled/fixed BeltFold %.1f/%.1f blurred %.1f/%.1f sharp %.1f/%.1f | volume BeltFold %.1f blurred %.1f sharp %.1f | arithmetic %.1f' % (
            out[ell]['area']['beltfold']['pooled'], out[ell]['area']['beltfold']['fixed'], out[ell]['area']['blurred']['pooled'], out[ell]['area']['blurred']['fixed'],
            out[ell]['area']['sharp']['pooled'], out[ell]['area']['sharp']['fixed'], out[ell]['volume']['beltfold']['pooled'], out[ell]['volume']['blurred']['pooled'],
            out[ell]['volume']['sharp']['pooled'], ar['arithmetic']['misgraded']))
    res['synthetic_v3'] = out
    free()
    # correction factor on real blur, cross-validated over the folds
    cal = {}
    for video, lo, hi, size, near_min in (('cv2', 8.0, 11.0, 150.0, 8.0), ('cv3', 2.0, 4.0, 51.0, 2.3)):       # near_min: the told blur of Table 5 (step 27)
        s = load(R / f'{video}_summary_all.json')
        fold_of_stop = {st: f['fold'] for f in s['folds'] for st in f['test_stops']}
        d0 = load(R / video / 'pooled_track_own_records.json')['silhouettes']
        inp = {(r['stop'], r['frame'], r['egg']): r for r in d0['input'] if r.get('ell') is not None and lo <= r['ell'] < hi}
        cal[video] = {}
        for name in ['raw', 'beltfold', 'told', 'blind', 'nafnet_ft']:
            if name == 'raw':
                rec = inp
            else:
                d, meth, _ = track(video, name)
                rec = {(r['stop'], r['frame'], r['egg']): r for r in d['silhouettes'][meth]}
            ks = [k for k in inp if k in rec]
            st = np.array([k[0] for k in ks])
            fo = np.array([fold_of_stop[int(x)] for x in st])
            Ar = np.array([inp[k]['ref_area'] for k in ks])
            A = np.array([rec[k]['test_area'] for k in ks])
            L = np.array([inp[k]['ell'] for k in ks])
            Ec = np.array([rec[k]['ref_across'] + rec[k]['extent_across'] for k in ks])
            dist = np.array([abs(inp[k]['dist']) / size for k in ks])
            Ea = np.array([rec[k]['extent_along'] for k in ks])
            c = np.zeros(len(ks))
            ca = np.zeros(len(ks))
            for f in sorted(set(fo.tolist())):
                tr = fo != f
                c[fo == f] = np.mean((A[tr] - Ar[tr]) / (L[tr] * Ec[tr]))
                ca[fo == f] = np.mean(Ea[tr] / L[tr])
            Ac = A - c * L * Ec
            Eac = Ea - ca * L
            e, ec = 100 * (A / Ar - 1), 100 * (Ac / Ar - 1)
            near = (dist <= 0.7) & (L >= near_min)
            eggs = {}
            for k, a, nn in zip(ks, Ar, near):
                if nn:
                    eggs.setdefault((k[0], k[2]), a)
            bnd = qb(list(eggs.values()), 3)
            cl = lambda v: np.searchsorted(bnd, v, side='right')  # noqa: E731
            m0 = (cl(A[near]) != cl(Ar[near])).astype(float)
            m1 = (cl(Ac[near]) != cl(Ar[near])).astype(float)
            cal[video][name] = {'n': len(ks), 'share_along': [float(ca.min()), float(ca.max())], 'along': [float(Ea.mean()), cluster_se(Ea, st)],
                                'along_corrected': [float(Eac.mean()), cluster_se(Eac, st)], 'area': [float(e.mean()), cluster_se(e, st)],
                                'area_corrected': [float(ec.mean()), cluster_se(ec, st)], 'near_n': int(near.sum()),
                                'misgraded': [100 * float(m0.mean()), 100 * cluster_se(m0, st[near])], 'misgraded_corrected': [100 * float(m1.mean()), 100 * cluster_se(m1, st[near])]}
            x = cal[video][name]
            print('calib', video, name, 'along %+.2f -> %+.2f +- %.2f | area %+.2f -> %+.2f +- %.2f | misgraded %.1f -> %.1f +- %.1f' % (
                x['along'][0], x['along_corrected'][0], x['along_corrected'][1], x['area'][0], x['area_corrected'][0], x['area_corrected'][1],
                x['misgraded'][0], x['misgraded_corrected'][0], x['misgraded_corrected'][1]))
        free()
    res['calibration'] = cal
    OUT['S13'] = res


if __name__ == '__main__':
    todo = sys.argv[1:] or ['s1', 's3', 's4', 's5', 's13']
    p = FINAL / 'supp.json'
    if p.is_file():
        OUT.update(json.load(open(p)))
    for name in todo:
        globals()[name]()
        p.write_text(json.dumps(OUT, indent=1))
