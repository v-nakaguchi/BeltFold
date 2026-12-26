"""Choose the settings of the classical references on the training stops of a fold, never on its test stops.

    python tools/fit_classical.py --sharp-dir tools/data/cv_v3/fold1/train --belt-axis y --blur 2.5 4.4 6 --object-size 51 --out tools/data/cv_v3/fold1/classical.json

(One line.) The Wiener filter and Richardson-Lucy are told the blur length and learn nothing, but each has settings: the
Wiener filter its domain (linear light or encoded values), the strength of its regulariser and the exponent of its prior
(beltfold.baselines.wiener_candidates, the bank tools/evaluate.py searches), Richardson-Lucy its number of iterations and
the weight of its total-variation term (tools/restorers/rl.py). tools/evaluate.py reports the best filter of the bank on
the test frames themselves, an upper bound that flatters the filter; for a comparison in which no method sees its test
stops, the settings are chosen here, for every blur length of the test, on the training frames of the fold: each frame is
blurred and degraded exactly as tools/evaluate.py does it (same camera model, same random seed per blur length), every
candidate restores it, and the candidate with the highest mean PSNR on the eggs (evaluate.py's object region) wins.

The JSON written (--out) is read by tools/restorers/wiener.py and tools/restorers/rl.py (--restorer-set TABLE=<file> on
the scorers): {"wiener": {"<blur>": [domain, eps, prior]}, "rl": {"<blur>": {"ITERS": n, "TV": t}}, with the PSNR of
every candidate for the record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "restorers")):
    if p not in sys.path:
        sys.path.insert(0, p)
from beltfold.baselines import wiener_candidates  # noqa: E402
from beltfold.imfile import check_roi, imread  # noqa: E402
from beltfold.metrics import psnr, textured_object_mask  # noqa: E402
from beltfold.restorers import load_restorer  # noqa: E402
from evaluate import IMG_EXT, degrade, score_margin  # noqa: E402


def load_frame(path: Path, roi, object_size: float, belt_axis: str) -> tuple[np.ndarray, np.ndarray | None]:
    """As tools/evaluate.py: sharp frame [H, W, 3] RGB in [0, 1] with the belt along x, and its object mask."""
    bgr = imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read {path}")
    r = check_roi(roi, bgr.shape[1], bgr.shape[0])
    if r is not None:
        bgr = np.ascontiguousarray(bgr[r[1] : r[3], r[0] : r[2]])
    sharp = bgr[..., ::-1].astype(np.float32) / 255.0
    obj = textured_object_mask(bgr, object_size, belt_axis) if object_size else None
    if belt_axis == "y":
        sharp = np.ascontiguousarray(np.rot90(sharp, 1))
        obj = np.ascontiguousarray(np.rot90(obj, 1)) if obj is not None else None
    return sharp, obj


def rl_snapshots(rl, img: np.ndarray, blur_px: float, iters: list[int], tv: float) -> dict[int, np.ndarray]:
    """tools/restorers/rl.py's iteration with weight `tv`, the result after each count in `iters` (identical to
    rl.restore with ITERS = that count and TV = tv, computed in one pass)."""
    from _common import device, to_image, to_tensor
    from beltfold.boxmath import box_kernel_1d
    dev = device()
    y = to_tensor(img, dev).clamp(0.0, 1.0)
    if rl.DOMAIN == "linear":
        y = y ** rl.GAMMA
    k = torch.from_numpy(box_kernel_1d(float(blur_px)).astype(np.float32)).to(dev)
    x = y.clone()
    out: dict[int, np.ndarray] = {}
    want = sorted(set(int(i) for i in iters))
    with torch.inference_mode():
        for i in range(1, want[-1] + 1):
            ratio = y / (rl._blur(x, k) + rl.EPS)
            x = x * rl._blur(ratio, k)
            if tv > 0:
                x = x / (1.0 - tv * rl._tv_divergence(x)).clamp_min(0.1)
            x = x.clamp(0.0, 1.5)
            if i in want:
                z = x.clamp(0.0, 1.0) ** (1.0 / rl.GAMMA) if rl.DOMAIN == "linear" else x
                out[i] = np.clip(to_image(z), 0.0, 1.0).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sharp-dir", required=True, help="the training frames of the fold")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--blur", type=float, nargs="+", required=True, help="the blur lengths of the test (px)")
    ap.add_argument("--object-size", type=float, required=True, help="as tools/evaluate.py: the eggs are its object region")
    ap.add_argument("--roi", type=int, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--plain", action="store_true", help="as tools/evaluate.py --plain (box blur only)")
    ap.add_argument("--seed", type=int, default=0, help="as tools/evaluate.py")
    ap.add_argument("--rl-iters", type=int, nargs="+", default=[10, 20, 30, 50, 80])
    ap.add_argument("--rl-tv", type=float, nargs="+", default=[0.0, 0.001, 0.002, 0.004, 0.008])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(p for p in Path(args.sharp_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no frames in {args.sharp_dir}")
    rl = load_restorer(ROOT / "tools" / "restorers" / "rl.py").module
    frames = [(p, *load_frame(p, args.roi, args.object_size, args.belt_axis)) for p in files]
    report: dict = {"sharp_dir": str(args.sharp_dir), "frames": [p.name for p in files], "blur": args.blur, "seed": args.seed,
                    "plain": bool(args.plain), "object_size": args.object_size,
                    "criterion": "mean PSNR on the eggs (tools/evaluate.py's object region) over the training frames",
                    "wiener": {}, "wiener_psnr": {}, "rl": {}, "rl_psnr": {}, "rl_grid": {}, "wiener_bank": {}}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ell in args.blur:
        key = f"{ell:g}"
        crop = score_margin(ell)
        rng = np.random.default_rng(args.seed)                                        # as evaluate.py: one stream per blur length
        wien: dict[tuple, list[float]] = {}
        grid: dict[tuple[int, float], list[float]] = {}
        used = 0
        for path, sharp, obj in frames:
            blur = degrade(sharp, ell, rng, args.plain)                                # drawn for every frame, as evaluate.py
            objc = obj[crop] if obj is not None and bool(obj[crop].any()) else None
            if objc is None:
                continue                                                               # no egg in view: nothing to score
            used += 1
            ref = sharp[crop]
            x = torch.from_numpy(np.ascontiguousarray(blur)).permute(2, 0, 1)[None].to(dev)
            with torch.inference_mode():
                for wkey, y in wiener_candidates(x.float(), ell):
                    w = y[0].permute(1, 2, 0).cpu().numpy()[crop]
                    wien.setdefault(tuple(wkey), []).append(psnr(w, ref, objc))
            for tv in args.rl_tv:
                for n, out in rl_snapshots(rl, blur, ell, args.rl_iters, tv).items():
                    grid.setdefault((n, float(tv)), []).append(psnr(out[crop], ref, objc))
        if not used:
            raise SystemExit(f"no training frame of {args.sharp_dir} has eggs in view at a blur of {ell:g} px")
        best_w = max(wien, key=lambda k: float(np.mean(wien[k])))
        best_r = max(grid, key=lambda k: float(np.mean(grid[k])))
        report["wiener"][key] = [best_w[0], float(best_w[1]), float(best_w[2])]
        report["wiener_psnr"][key] = float(np.mean(wien[best_w]))
        report["wiener_bank"][key] = [[k[0], float(k[1]), float(k[2]), float(np.mean(v))] for k, v in sorted(wien.items(), key=lambda kv: -np.mean(kv[1]))]
        report["rl"][key] = {"ITERS": int(best_r[0]), "TV": float(best_r[1])}
        report["rl_psnr"][key] = float(np.mean(grid[best_r]))
        report["rl_grid"][key] = [[int(k[0]), float(k[1]), float(np.mean(v))] for k, v in sorted(grid.items())]
        report.setdefault("frames_with_eggs", {})[key] = used
        print(f"blur {ell:g} px, {used} training frames with eggs: Wiener {best_w[0]} eps {best_w[1]:g} prior {best_w[2]:g} "
              f"({report['wiener_psnr'][key]:.2f} dB on the eggs); Richardson-Lucy {best_r[0]} iterations, TV {best_r[1]:g} "
              f"({report['rl_psnr'][key]:.2f} dB)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
