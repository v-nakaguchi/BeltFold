"""Helpers for the re-analysis of the per-egg records (read-only)."""
import json, math
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent / 'experiments' / 'results'   # the per-egg records
G = R / 'rev1'                                                           # the records of the revision tests
STAT = R / 'statistics'                                                  # what the scripts of this folder write

TRACK = {  # key -> (file key, method name in the records, label)
    'beltfold': ('own', 'network', 'BeltFold'),
    'blind': ('own', 'blind_net', 'Blind net'),
    'told': ('told', 'blind_net', 'Told net'),
    'nafnet_ft': ('nafnet_ft', 'nafnet', 'NAFNet-32 ft'),
    'dgan_ft': ('dgan_ft', 'deblurganv2', 'DeblurGAN-v2 ft'),
    'wiener_fit': ('wiener_fit', 'wiener', 'Wiener fit'),
    'rl_fit': ('rl_fit', 'rl', 'RL fit'),
    'nafnet_pub': ('nafnet_pub', 'nafnet', 'NAFNet-32 pub'),
    'nafnet64_pub': ('nafnet64_pub', 'nafnet', 'NAFNet-64 pub'),
    'dgan_pub': ('dgan_pub', 'deblurganv2', 'DeblurGAN-v2 pub'),
    'fftformer_pub': ('fftformer_pub', 'fftformer', 'FFTformer pub'),
    'estrnn_pub': ('estrnn_pub', 'estrnn', 'ESTRNN pub'),
    'beltfold_other': ('other', 'network', 'BeltFold other cam'),
    'blind_other': ('other', 'blind_net', 'Blind other cam'),
    'told_other': ('told_other', 'blind_net', 'Told other cam'),
    'nafnet_ft_other': ('nafnet_ft_other', 'nafnet', 'NAFNet-32 ft other'),
    'dgan_ft_other': ('dgan_ft_other', 'deblurganv2', 'DeblurGAN-v2 ft other'),
}
SYN = {  # key -> method name in the synthetic records
    'beltfold': 'network', 'blind': 'blind_net', 'told': 'blind_net', 'nafnet_ft': 'nafnet', 'dgan_ft': 'deblurganv2',
    'wiener_fit': 'wiener', 'rl_fit': 'rl', 'nafnet_pub': 'nafnet', 'nafnet64_pub': 'nafnet', 'dgan_pub': 'deblurganv2',
    'fftformer_pub': 'fftformer', 'estrnn_pub': 'estrnn', 'beltfold_other': 'network', 'blind_other': 'blind_net',
    'told_other': 'blind_net', 'nafnet_ft_other': 'nafnet', 'dgan_ft_other': 'deblurganv2',
}
_cache = {}

def load(p):
    p = str(p)
    if p not in _cache:
        _cache[p] = json.load(open(p))
    return _cache[p]

def track(video, key):
    fk, meth, label = TRACK[key]
    p = R / video / f'pooled_track_{fk}_records.json'
    if not p.is_file():
        return None
    d = load(p)
    return d, meth, label

def cluster_se(x, groups):
    x = np.asarray(x, float); g = np.asarray(groups)
    labels = sorted(set(g.tolist())); S = len(labels)
    if S < 2 or len(x) < 2: return float('nan')
    m = x.mean()
    tot = sum(float((x[g == s] - m).sum()) ** 2 for s in labels)
    return float(np.sqrt(tot * S / (S - 1)) / len(x))

def tcrit(df, alpha=0.05):
    from scipy.stats import t
    return float(t.ppf(1 - alpha / 2, df))
