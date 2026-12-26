"""Train the network of BeltFold without the canonical resampling: the matched comparison for the resampling.

    python tools/train_fold_native.py --out runs/cv2_native_1 --sharp-dir tools/data/cv_v2/fold1/train --occ-dir tools/data/cv_v2/fold1/train_masks --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --workers 4 --iters 40000

(One line.) BeltFold resamples every frame along the belt to one blur length and restores it with a small network.
tools/train_blind.py trains the comparison networks that skip the resampling, but they are a different architecture
(a small NAFNet), so the difference between them and BeltFold mixes two things. This script trains BeltFold's own
network on native frames (tools/restorers/fold_native.py: FoldNative, the same layers with the told blur length as an
input plane) with everything else held as in a BeltFold run:

    the samples    train.py's own generator (PairDataset._from_sharp_frame: the frame's blur along the belt in linear
                   light, the camera model, the silhouettes for --w-egg), as tools/train_blind.py draws them: a native
                   crop of --crop-h x --crop-w px, flipped at random, and the told length with the --ell-jitter error
                   that BeltFold trains against
    the loss       beltfold.losses.supervised_loss with the egg pixels weighted 1 + --w-egg
    the schedule   AdamW, 500 warm-up iterations, cosine decay from --lr, gradient norm clipped at 1, batch 16

so the two networks differ in one thing: BeltFold sees the frame resampled to the canonical blur length, this one sees
the native frame and a number. Score it like any other method (tools/restorers/fold_native.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "restorers"))
from beltfold.losses import supervised_loss  # noqa: E402
from beltfold.model import BeltFoldConfig  # noqa: E402
from fold_native import BLUR_SCALE, FoldNative  # noqa: E402
from train import PRESETS  # noqa: E402
from train_blind import NativeDataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="M", help="width and depth of the network, as train.py (the study: M)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop-h", type=int, default=192)
    ap.add_argument("--crop-w", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-mb", type=float, default=2048.0)
    ap.add_argument("--ell-min", type=float, default=2.5)
    ap.add_argument("--ell-max", type=float, default=11.0)
    ap.add_argument("--lam-max", type=float, default=1.25)
    ap.add_argument("--lam-dom", type=float, default=1.125)
    ap.add_argument("--ell-jitter", type=float, default=0.08)
    ap.add_argument("--sharp-dir", required=True)
    ap.add_argument("--reduce", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--occ-dir", default=None, help="silhouettes of the sharp frames, for --w-egg")
    ap.add_argument("--w-egg", type=float, default=0.0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=5000)
    args = ap.parse_args()
    args.procedural_share = 0.0                                                       # fields PairDataset reads
    args.frames = 1
    args.recurrent = False
    args.w_restore, args.w_occ, args.occ_detach = 1.0, 0.0, False
    if args.w_egg > 0 and not args.occ_dir:
        raise SystemExit("--w-egg needs --occ-dir")
    cfg = BeltFoldConfig(L_star=6, **PRESETS[args.preset])                            # L_star is not used by the network: it only names the study
    if args.crop_h % cfg.fold_y or args.crop_w % cfg.fold_x:
        raise SystemExit(f"--crop-h and --crop-w must be multiples of the pixel fold ({cfg.fold_y} and {cfg.fold_x})")
    out = Path(args.out)
    if (out / "ckpt.pt").exists() and not args.overwrite:
        raise SystemExit(f"{out / 'ckpt.pt'} exists already: another --out, or --overwrite")
    dev = torch.device(args.device)
    net = FoldNative(cfg).to(dev).to(memory_format=torch.channels_last)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    loader = iter(DataLoader(NativeDataset(args), batch_size=args.batch, num_workers=args.workers))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and dev.type == "cuda")
    warm = min(500, args.iters // 10)
    print(f"BeltFold network on native frames, told the blur length (preset {args.preset}): {sum(p.numel() for p in net.parameters()) / 1e6:.3f} M parameters, "
          f"fold {cfg.fold_y}x{cfg.fold_x}, blur {args.ell_min} to {args.ell_max} px, device {dev}", flush=True)
    t0 = time.time()
    for it in range(args.iters):
        lr = args.lr * (it + 1) / warm if it < warm else 1e-6 + 0.5 * (args.lr - 1e-6) * (1 + math.cos(math.pi * (it - warm) / max(args.iters - warm, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        batch = {k: v.to(dev, non_blocking=True) for k, v in next(loader).items()}
        with torch.autocast(dev.type, dtype=torch.float16, enabled=args.amp and dev.type == "cuda"):
            pred = net(batch["blur"].contiguous(memory_format=torch.channels_last), batch["told"])["out"].float()   # [B, 3, H, W]
            weight = 1.0 + args.w_egg * batch["occ"] if args.w_egg > 0 and "occ" in batch else None                  # [B, 1, H, W]
            loss = supervised_loss(pred, batch["sharp"], weight=weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if it % args.log_every == 0 or it == args.iters - 1:
            with torch.no_grad():
                p = float(10 * torch.log10(1.0 / F.mse_loss(pred.clamp(0, 1), batch["sharp"])))
            print(f"it {it:7d}  loss {loss.item():.4f}  batch PSNR {p:.2f} dB  lr {lr:.2e}  {time.time() - t0:7.0f} s", flush=True)
        if (it + 1) % args.save_every == 0 or it == args.iters - 1:
            torch.save({"kind": "fold_native", "cfg": dataclasses.asdict(cfg), "blur_scale": BLUR_SCALE, "state": net.state_dict(), "iter": it + 1},
                       out / "ckpt.pt")
    print(f"saved {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
