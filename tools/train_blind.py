"""Train the learned baselines on the same frames and degradations as the BeltFold network, without the canonicalisation:
a small NAFNet that is blind to the blur length, and the same network told the length as a constant input plane.

    python tools/train_blind.py --arch small --out runs/blind_small --sharp-dir tools/data/sharp --occ-dir tools/data/sharp_masks --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --crop-w 192 --workers 4 --iters 40000
    python tools/train_blind.py --arch small --blur-channel --out runs/told_small ... (the same)
    python tools/train_blind.py --arch nafnet32 --out runs/blind_nafnet32 ...          (the published width-32 layout, 17 M parameters)

Then score them like any other method:

    python tools/evaluate.py --restorer tools/restorers/blind_net.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150
    (BLIND_WEIGHTS=runs/told_small/ckpt.pt, or edit WEIGHTS in tools/restorers/blind_net.py)

The samples come from train.py's own data pipeline (PairDataset._from_sharp_frame: the frame's blur along the
belt in linear light, parallax from --mask-dir, the camera model, the silhouettes for --w-egg), so the only
differences to a BeltFold run are the network and the missing canonicalisation. The blind network sees the
native blurred crop and must cope with every blur length of the range by itself; with --blur-channel it is
also given the told length (the true one with the same --ell-jitter error that BeltFold trains against) as
a fourth input plane, constant over the crop, scaled by 1/16. That pair of runs separates what knowing the
motion is worth from what the canonical resampling adds (README, Research programme).

Loss, optimiser, schedule, batch and crop sizes are those of train.py. The checkpoint (ckpt.pt: arch,
layout, blur_channel, state) is read by tools/restorers/blind_net.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.baselines import NAFNetTiny  # noqa: E402
from beltfold.losses import supervised_loss  # noqa: E402
from beltfold.model import BeltFoldConfig  # noqa: E402
from train import PairDataset, _rng, _to_t  # noqa: E402

ARCHS = {"small": dict(width=16, enc=(1, 1, 2), middle=4, dec=(1, 1, 1)),           # about the MACs of preset S
         "nafnet32": dict(width=32, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1))}   # the published NAFNet width 32
BLUR_SCALE = 16.0                                                                     # the told length enters as ell / 16


class NativeDataset(IterableDataset):
    """Native (not canonicalised) blurred / sharp crops from train.py's sample generator."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.a = args
        cfg = BeltFoldConfig(L_star=6)                                                # only sets how wide the native crop is rendered
        self.pairs = PairDataset(args, cfg)

    def __iter__(self):
        a, rng = self.a, _rng()
        while True:
            s = self.pairs._from_sharp_frame(rng)
            jitter = float(rng.uniform(1 - a.ell_jitter, 1 + a.ell_jitter))
            told = float(s["ell"]) * s.get("lam_dom", 1.0) * jitter                   # the length a production estimate would give
            blur, sharp = _to_t(s["blur"]), _to_t(s["sharp"])
            occ = _to_t(np.repeat(np.asarray(s["occ"], np.float32)[..., None], 3, axis=2))[:1] if "occ" in s else None
            W = blur.shape[-1]
            x0 = int(rng.integers(0, W - a.crop_w + 1))
            sl = slice(x0, x0 + a.crop_w)
            blur, sharp = blur[..., sl], sharp[..., sl]
            occ = occ[..., sl] if occ is not None else None
            for dim in (-1, -2):
                if rng.random() < 0.5:
                    blur, sharp = blur.flip(dim), sharp.flip(dim)
                    occ = occ.flip(dim) if occ is not None else None
            sample = {"blur": blur, "sharp": sharp, "told": torch.tensor(told, dtype=torch.float32)}
            if occ is not None:
                sample["occ"] = occ
            yield sample


def with_blur_plane(blur: torch.Tensor, told: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] and [B] -> [B, 4, H, W]: the told blur length as a constant plane, scaled by 1 / BLUR_SCALE."""
    plane = (told.to(blur.dtype) / BLUR_SCALE).view(-1, 1, 1, 1).expand(-1, 1, blur.shape[-2], blur.shape[-1])
    return torch.cat([blur, plane], dim=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=list(ARCHS), default="small")
    ap.add_argument("--blur-channel", action="store_true", help="give the network the told blur length as a fourth input plane")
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
    if args.crop_h % 8 or args.crop_w % 8:
        raise SystemExit("--crop-h and --crop-w must be multiples of 8")
    out = Path(args.out)
    if (out / "ckpt.pt").exists() and not args.overwrite:
        raise SystemExit(f"{out / 'ckpt.pt'} exists already: another --out, or --overwrite")
    dev = torch.device(args.device)
    layout = ARCHS[args.arch]
    net = NAFNetTiny(in_ch=4 if args.blur_channel else 3, **layout).to(dev).to(memory_format=torch.channels_last)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    loader = iter(DataLoader(NativeDataset(args), batch_size=args.batch, num_workers=args.workers))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and dev.type == "cuda")
    warm = min(500, args.iters // 10)
    print(f"{args.arch}{' + blur plane' if args.blur_channel else ' (blind)'}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, "
          f"blur {args.ell_min} to {args.ell_max} px, device {dev}", flush=True)
    t0 = time.time()
    for it in range(args.iters):
        lr = args.lr * (it + 1) / warm if it < warm else 1e-6 + 0.5 * (args.lr - 1e-6) * (1 + math.cos(math.pi * (it - warm) / max(args.iters - warm, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        batch = {k: v.to(dev, non_blocking=True) for k, v in next(loader).items()}
        x = with_blur_plane(batch["blur"], batch["told"]) if args.blur_channel else batch["blur"]
        with torch.autocast(dev.type, dtype=torch.float16, enabled=args.amp and dev.type == "cuda"):
            pred = net(x.contiguous(memory_format=torch.channels_last))["out"].float()
            weight = 1.0 + args.w_egg * batch["occ"] if args.w_egg > 0 and "occ" in batch else None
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
            torch.save({"arch": args.arch, "layout": {k: list(v) if isinstance(v, tuple) else v for k, v in layout.items()},
                        "blur_channel": bool(args.blur_channel), "blur_scale": BLUR_SCALE, "state": net.state_dict(), "iter": it + 1}, out / "ckpt.pt")
    print(f"saved {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
