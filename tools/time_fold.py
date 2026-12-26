"""What the pixel fold is worth in time: the BeltFold network with a fold of 4 x 4, of 2 x 2 and without one, on one frame.

    python tools/time_fold.py --height 1080 --width 1640 --belt-axis y --blur 9.5 6 --out experiments/results/rev1/time_fold_v2.json

(One line.) The network of BeltFold folds 4 x 4 pixels into the channels before its trunk, so the trunk works on a
sixteenth of the positions. Here the same network (64 channels, eight residual blocks) is built with a fold of 4, of 2
and of 1 (no fold), with untrained weights, since the time of a convolutional network does not depend on the values of
its weights. Each is run on the canonical frame that a frame of --height x --width px has at every --blur length (at
the canonical length of 6 px that is the frame itself), already on the device, and timed as tools/time_methods.py times
the 'gpu' column: wall clock to the end of torch.cuda.synchronize(), median of --repeats back-to-back calls after
--warmup calls, in FP32 and in FP16. Parameters and multiply-accumulates of each network are listed beside the times.
Only the fold of 4 x 4 was trained in the study: the other two rows say what its trunk would cost, not how well a
network with that fold would restore.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.kinematics import FastCanonicalizer  # noqa: E402
from beltfold.model import BeltFoldConfig, BeltFoldNet, count_macs  # noqa: E402
from time_methods import timed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--belt-axis", choices=["x", "y"], default="y")
    ap.add_argument("--blur", type=float, nargs="+", default=[9.5, 6.0])
    ap.add_argument("--l-star", type=int, default=6)
    ap.add_argument("--folds", type=int, nargs="+", default=[4, 2, 1])
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else None
    if cuda:
        torch.backends.cudnn.benchmark = True                                           # as the production path
    where = torch.cuda.get_device_name(0) if cuda else "CPU"
    print(f"frame {args.width}x{args.height} px, {where}; torch {torch.__version__}; median of {args.repeats} back-to-back calls after {args.warmup} warm-up calls")
    if not cuda:
        print("WARNING: no CUDA device; these CPU times say nothing about the GPU pipeline (FP16 is not used on a CPU).")
    can = FastCanonicalizer(args.l_star, 4, 4, belt_axis=args.belt_axis, bucket=32)     # the canonical frames of the study
    rows = []
    for ell in args.blur:
        c, _ = can.to_canonical(torch.zeros(1, 3, args.height, args.width, device=dev), float(ell))
        ch, cw = int(c.shape[-2]), int(c.shape[-1])                                     # belt along the last axis
        for fd in args.folds:
            if ch % fd or cw % fd:
                print(f"  blur {ell:g} px: the canonical frame {cw}x{ch} px is not a multiple of a fold of {fd}, skipped")
                continue
            cfg = BeltFoldConfig(L_star=args.l_star, fold_x=fd, fold_y=fd, width=args.channels, n_blocks=args.blocks)
            torch.manual_seed(0)
            net = BeltFoldNet(cfg).eval()
            with torch.no_grad():
                torch.nn.init.normal_(net.head_res.weight, std=1e-3)                    # the zero-initialised head would be no different in time
            row = {"blur_px": float(ell), "fold": fd, "canonical_width": cw, "canonical_height": ch,
                   "parameters": int(sum(p.numel() for p in net.parameters())),
                   "gmacs": count_macs(net, torch.zeros(1, 3, 64, 64)) * (ch * cw) / (64 * 64) / 1e9}
            for half in ((False, True) if cuda else (False,)):
                prec = "FP16" if half else "FP32"
                try:
                    m = net.to(dev)
                    m = m.half() if half else m.float()
                    if cuda:
                        m = m.to(memory_format=torch.channels_last)
                    x = torch.rand(1, 3, ch, cw, device=dev, dtype=torch.float16 if half else torch.float32)
                    if cuda:
                        x = x.contiguous(memory_format=torch.channels_last)

                    @torch.inference_mode()
                    def once(m=m, x=x):
                        return m(x)["out"]

                    row[prec] = timed(once, args.warmup, args.repeats, sync)
                    del x
                except Exception as e:                                                  # noqa: BLE001 - e.g. out of memory without a fold
                    row[prec] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
                if cuda:
                    torch.cuda.empty_cache()
            cell = lambda p: ("-" if p not in row else row[p]["error"][:40] if "error" in row[p] else f"{row[p]['median_ms']:8.2f} ms")   # noqa: E731
            print(f"  blur {ell:4g} px, canonical frame {cw}x{ch} px, fold {fd}x{fd}: {row['parameters'] / 1e6:.3f} M parameters, {row['gmacs']:8.1f} GMACs, "
                  f"FP32 {cell('FP32')}, FP16 {cell('FP16')}", flush=True)
            rows.append(row)
            del net
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"width": args.width, "height": args.height, "belt_axis": args.belt_axis, "device": where,
                                              "torch": torch.__version__, "warmup": args.warmup, "repeats": args.repeats, "rows": rows}, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
