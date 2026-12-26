"""Fine-tune a published deblurring network on the line's own stops, with exactly the samples, loss and schedule of the
BeltFold network and of the small baselines (tools/train_blind.py), starting from its published weights.

    python tools/finetune.py --model nafnet32 --lr 1e-4 --out runs/ft_nafnet32_1 --sharp-dir tools/data/cv_v3/fold1/train --occ-dir tools/data/cv_v3/fold1/train_masks --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --workers 4 --iters 40000
    python tools/finetune.py --model deblurganv2 --lr 1e-4 --out runs/ft_dgan_1 ... (the same)

(One line each.) The comparison of step 27 asks whether a published network, given the same training stops as BeltFold,
does as well; scoring it with weights learnt on other footage (GoPro, BSD) would not answer that.

Models:
  nafnet32     NAFNet width 32 (Chen et al., ECCV 2022), from NAFNet-GoPro-width32.pth. Trained in its training form
               (NAFNet: global pooling in the channel attention); tools/restorers/nafnet.py scores it in its test form
               (NAFNetLocal), whose pooling window follows the crop size recorded in the checkpoint.
  deblurganv2  The DeblurGAN-v2 generator with the MobileNet-v2 FPN (Kupyn et al., ICCV 2019), from fpn_mobilenet.h5.
               Scaled to [-1, 1] and run in train mode, as its predict.py runs it. Only the generator is trained, with
               the reconstruction loss of every other network here: the adversarial and perceptual terms of its paper
               favour plausible texture over the measured outline, which is what the grader reads.

Everything else is shared with tools/train_blind.py: the samples (its NativeDataset, i.e. train.py's pipeline: a sharp
stop frame blurred along the belt in linear light, parallax, the camera model, the egg silhouettes for --w-egg), crops of
192 x 192 with flips, batch 16, --iters iterations, AdamW, 500 iterations of warm-up then cosine decay to 1e-6, gradient
clipping at 1, the egg-weighted Charbonnier loss plus the spectral L1 (beltfold.losses.supervised_loss). The learning rate
is the one hyper-parameter that differs between a network trained from scratch and one fine-tuned, so it is chosen on a
validation split (step 27: the split on which BeltFold's own recipe was chosen; tools/cv_stops.py pick-lr). If a batch of
16 does not fit in the GPU, it is split into micro-batches whose gradients are accumulated (same samples per step).

The checkpoint ckpt.pt holds {"params": the state dict in the published layout, "iter", "model", "lr", "crop", ...}:
NAFNET_WEIGHTS=<run>\\ckpt.pt (tools/restorers/nafnet.py) or DEBLURGANV2_WEIGHTS=<run>\\ckpt.pt
(tools/restorers/deblurganv2.py) scores it; tools/cv_stops.py done reads its iteration count.
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "restorers")):
    if p not in sys.path:
        sys.path.insert(0, p)
from beltfold.losses import supervised_loss  # noqa: E402

MODELS = ("nafnet32", "deblurganv2")


def build(model: str) -> tuple[nn.Module, callable, Path]:
    """(network with the published weights loaded, forward taking and giving [B, 3, H, W] RGB in [0, 1], weights file)."""
    from _common import BASELINES, load_state, shim_package
    if model == "nafnet32":
        repo = Path(os.environ.get("NAFNET_REPO", BASELINES / "NAFNet"))
        weights = Path(os.environ.get("NAFNET_INIT", repo / "NAFNet-GoPro-width32.pth"))
        arch_dir = repo / "basicsr" / "models" / "archs"
        if not (arch_dir / "NAFNet_arch.py").is_file():
            raise SystemExit(f"NAFNet repository not found at {repo} (set NAFNET_REPO)")
        shim_package("basicsr", repo / "basicsr")
        shim_package("basicsr.utils", get_root_logger=lambda *a, **k: logging.getLogger("basicsr"))
        shim_package("basicsr.models", repo / "basicsr" / "models")
        shim_package("basicsr.models.archs", arch_dir)
        from basicsr.models.archs.NAFNet_arch import NAFNet                         # noqa: E402 - the training form
        net = NAFNet(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
        net.load_state_dict(load_state(weights), strict=True)
        return net, (lambda n, x: n(x)), weights
    if model == "deblurganv2":
        repo = Path(os.environ.get("DEBLURGANV2_REPO", BASELINES / "DeblurGANv2"))
        weights = Path(os.environ.get("DEBLURGANV2_INIT", repo / "fpn_mobilenet.h5"))
        if not (repo / "models" / "fpn_mobilenet.py").is_file():
            raise SystemExit(f"DeblurGANv2 repository not found at {repo} (set DEBLURGANV2_REPO)")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import warnings
        warnings.filterwarnings("ignore", message=".*upsample.*")
        from models.fpn_mobilenet import FPNMobileNet                              # noqa: E402
        norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=True)
        net = FPNMobileNet(norm_layer=norm, pretrained=False)
        net.load_state_dict(load_state(weights), strict=True)
        return net, (lambda n, x: (n(x * 2.0 - 1.0) + 1.0) * 0.5), weights
    raise SystemExit(f"unknown model {model}; one of {', '.join(MODELS)}")


def lr_at(it: int, iters: int, lr: float, warm: int) -> float:
    """Warm-up then cosine decay to 1e-6, as tools/train_blind.py."""
    if it < warm:
        return lr * (it + 1) / warm
    return 1e-6 + 0.5 * (lr - 1e-6) * (1 + math.cos(math.pi * (it - warm) / max(iters - warm, 1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=0, help="split each batch into micro-batches of this size (0: the whole batch, halved on running out of memory)")
    ap.add_argument("--lr", type=float, required=True)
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
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=5000)
    args = ap.parse_args()
    args.procedural_share = 0.0                                                       # fields PairDataset reads (as train_blind.py)
    args.frames = 1
    args.recurrent = False
    args.w_restore, args.w_occ, args.occ_detach = 1.0, 0.0, False
    if args.w_egg > 0 and not args.occ_dir:
        raise SystemExit("--w-egg needs --occ-dir")
    mult = 32 if args.model == "deblurganv2" else 16
    if args.crop_h % mult or args.crop_w % mult:
        raise SystemExit(f"--crop-h and --crop-w must be multiples of {mult} for {args.model}")
    out = Path(args.out)
    if (out / "ckpt.pt").exists() and not args.overwrite:
        raise SystemExit(f"{out / 'ckpt.pt'} exists already: another --out, or --overwrite")
    from train_blind import NativeDataset                                             # train.py's samples, as the small baselines
    dev = torch.device(args.device)
    torch.backends.cudnn.benchmark = True                                             # fixed crop size: let cuDNN pick its fastest kernels
    net, forward, init = build(args.model)
    net = net.to(dev).train()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "init": str(init)}, indent=1))
    loader = iter(DataLoader(NativeDataset(args), batch_size=args.batch, num_workers=args.workers))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    warm = min(500, args.iters // 10)
    micro = args.micro_batch or args.batch
    print(f"{args.model} fine-tuned from {init}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, lr {args.lr:g}, "
          f"blur {args.ell_min} to {args.ell_max} px, device {dev}", flush=True)

    def step(batch: dict[str, torch.Tensor]) -> tuple[float, torch.Tensor]:
        """One optimiser step over the batch, in micro-batches of `micro`; (mean loss, last prediction and target)."""
        n = batch["blur"].shape[0]
        opt.zero_grad(set_to_none=True)
        total, last = 0.0, None
        for s in range(0, n, micro):
            part = {k: v[s : s + micro] for k, v in batch.items()}
            pred = forward(net, part["blur"])
            weight = 1.0 + args.w_egg * part["occ"] if args.w_egg > 0 and "occ" in part else None
            loss = supervised_loss(pred, part["sharp"], weight=weight)
            (loss * (part["blur"].shape[0] / n)).backward()
            total += float(loss.detach()) * part["blur"].shape[0] / n
            last = (pred.detach(), part["sharp"])
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return total, last

    t0 = time.time()
    it = 0
    while it < args.iters:
        lr = lr_at(it, args.iters, args.lr, warm)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = {k: v.to(dev, non_blocking=True) for k, v in next(loader).items()}
        try:
            loss, (pred, sharp) = step(batch)
        except torch.OutOfMemoryError:
            if micro <= 2:
                raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            micro //= 2
            print(f"out of GPU memory at a micro-batch of {micro * 2}: accumulating micro-batches of {micro}", flush=True)
            continue                                                                  # the same iteration again with smaller parts
        if it % args.log_every == 0 or it == args.iters - 1:
            with torch.no_grad():
                p = float(10 * torch.log10(1.0 / F.mse_loss(pred.clamp(0, 1), sharp).clamp_min(1e-12)))
            print(f"it {it:7d}  loss {loss:.4f}  batch PSNR {p:.2f} dB  lr {lr:.2e}  {time.time() - t0:7.0f} s", flush=True)
        if (it + 1) % args.save_every == 0 or it == args.iters - 1:
            torch.save({"params": net.state_dict(), "iter": it + 1, "model": args.model, "lr": args.lr, "init": str(init),
                        "crop": [args.crop_h, args.crop_w], "batch": args.batch, "micro_batch": micro}, out / "ckpt.pt")
        it += 1
    print(f"saved {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
