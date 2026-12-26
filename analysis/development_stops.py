"""Video 2, synthetic blur: the stops of folds 1 to 3 against the two development (validation) stops."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import R, SYN, load, cluster_se
DEVSTOPS = {34110, 41490}
stop_of = lambda f: int(f.rsplit('_', 1)[-1].split('.')[0])
out = {}
for ell in ('9.5', '4.4'):
    base = {(r['frame'], r['egg']): r for r in load(R / 'cv2' / 'pooled_beltfold_records.json')['blur'][ell]}
    out[ell] = {}
    for grp, sel in (('folds 1 to 3', lambda s: s not in DEVSTOPS), ('development stops', lambda s: s in DEVSTOPS)):
        keys = [q for q in base if sel(stop_of(q[0]))]
        row = {'eggs': len(keys), 'stops': len({q[0] for q in keys})}
        for k in ['blurred', 'beltfold', 'told', 'blind', 'nafnet_ft', 'dgan_ft']:
            if k == 'blurred':
                vals = {q: base[q]['methods'].get('blurred') for q in keys}
            else:
                recs = {(r['frame'], r['egg']): r for r in load(R / 'cv2' / f'pooled_{k}_records.json')['blur'][ell]}
                vals = {q: recs[q]['methods'].get(SYN[k]) for q in keys}
            ok = [q for q in keys if vals[q]]
            fr = [q[0] for q in ok]
            dl = np.array([vals[q]['extent_along'] - base[q]['truth']['extent_along'] for q in ok], float)
            da = np.array([100 * (vals[q]['area'] / base[q]['truth']['area'] - 1) for q in ok], float)
            row[k] = {'n': len(ok), 'extent': [float(dl.mean()), cluster_se(dl, fr)], 'area': [float(da.mean()), cluster_se(da, fr)]}
        out[ell][grp] = row
        print(ell, grp, row['eggs'], 'eggs,', row['stops'], 'stops |', ' | '.join(f"{k} {row[k]['extent'][0]:+.2f}+-{row[k]['extent'][1]:.2f} px, {row[k]['area'][0]:+.2f} %" for k in ['blurred', 'beltfold', 'told', 'blind', 'nafnet_ft']))
p = R / 'statistics' / 'dev_synthetic.json'
p.write_text(json.dumps(out, indent=1))
