"""Score a trained model on sharp frames of your own line: blur them with a known box, restore, compare.

    python tools/evaluate.py --ckpt runs/m/ckpt.pt --sharp-dir data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150
    python tools/evaluate.py --ckpt runs/m/ckpt.pt --sharp-dir data/sharp_test --belt-axis y --blur 9.5 --length-error -10 -5 0 5 10
    python tools/evaluate.py --ckpt runs/m/ckpt.pt --sharp-dir data/sharp_test --belt-axis y --blur 4.4 --plain --save examples

Sharp frames come from tools/extract_frames.py --stopped. Keep the ones used here out of training.
For every frame and blur length the frame is blurred along the belt in linear light, passed through the
camera model used in training (noise, sharpening, JPEG; --plain leaves that out and only rounds to
8 bits), restored by the network through the canonical resampling, and compared with the sharp frame.

The reference to beat is a Wiener filter that is told the blur length. It costs little at run time, so a
network earns its place only by what it adds to that filter. To be fair to it, the filter is tried on
the encoded values and in linear light, with a flat regulariser and with three that rise with frequency
as the spectrum of natural images falls, over a wide range of strengths (beltfold/baselines.py,
wiener_candidates), and the best result on these very frames is the one reported, per blur length and
per region.

--length-error tells network and filter a blur length that is off by the given percentages. In
production the length is an estimate (duty cycle x shift), good to a few per cent with a locked
exposure and to about 10 % when it is measured from the video. A filter with weak regularisation is
close to exact inversion when the length is exact and draws stripes when it is not; the network was
trained with 8 % of jitter. Compare the two at the error you expect, not only at zero.

--object-size (roughly the size of one object, px) adds a second table for the textured objects alone:
on a rod conveyor most of the frame is structure and background, and a gain there is not a gain on the
product. The mask marks areas with strong texture across the belt; pale, weakly textured objects fall
outside it. Look at a frame or two with --save before trusting it on a new line.

--read also takes, on the objects, the two readings that tools/infer_video.py --check takes on real
moving frames, where there is no reference: the blur left, and the excess of power along the belt over
power across it. Here the PSNR gain is known, so they say what the readings on real frames are worth.

This is ground truth at full size on real content, which production frames cannot give. It is still a
synthetic blur: on a real moving frame the blur happens before the camera's own processing, and moving
content is compressed harder than standing content. tools/infer_video.py --check measures the blur left
on real moving frames, without a reference.

--restorer FILE scores another method instead of the network, by the same protocol: a Python file that
defines restore(img, blur_px) (or restore_sequence(frames, blur_px) with FRAMES for a video method; see
tools/restorers/template.py and the wrappers beside it for Richardson-Lucy, NAFNet, DeblurGAN-v2,
FFTformer and ESTRNN). A video method gets the sharp frame moving along the belt by --restorer-shift px
per frame (default twice the blur: a duty cycle of one half), each frame degraded on its own, the frame
under test in the middle. --ckpt is not needed then. The time per frame is printed for every method
(mean over the frames after the first, CUDA synchronised): the same harness for every runtime in a
comparison table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.baselines import wiener_candidates, wiener_fft  # noqa: E402
from beltfold.estimators import along_belt_excess, estimate_blur_length_xref  # noqa: E402
from beltfold.imfile import check_roi, imread, imwrite  # noqa: E402
from beltfold.kinematics import Canonicalizer  # noqa: E402
from beltfold.metrics import psnr, ssim, textured_object_mask  # noqa: E402
from beltfold.model import load_checkpoint  # noqa: E402
from beltfold.physics import box_blur_x  # noqa: E402
from beltfold.restorers import load_restorer, parse_settings, run_restorer, translated_sequence  # noqa: E402
from beltfold.synth import SynthConfig, camera  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LUMA_RGB = np.array([0.299, 0.587, 0.114], np.float32)
PRIOR_NAME = {0.0: "flat regulariser", 1.0: "regulariser rising with |f|", 2.0: "regulariser rising with |f|^2", 3.0: "regulariser rising with |f|^3"}


def degrade(sharp: np.ndarray, ell: float, rng: np.random.Generator, plain: bool) -> np.ndarray:
    """[H, W, 3] sharp RGB in [0, 1], belt along x -> the same frame with a box blur of `ell` px along x.

    The blur is applied in linear light, where exposure adds up. With plain=False the result then goes
    through the training camera model (noise, sharpening, JPEG); otherwise it is only rounded to 8 bits.
    """
    lin = torch.from_numpy(sharp.astype(np.float32) ** 2.2).permute(2, 0, 1)[None]          # [1, 3, H, W]
    blur_lin = box_blur_x(lin, float(ell))[0].permute(1, 2, 0).numpy()                      # [H, W, 3]
    if plain:
        return np.round(np.clip(blur_lin, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(np.float32) / 255.0
    return camera(blur_lin, rng, SynthConfig(height=sharp.shape[0], width=sharp.shape[1]))


def score_margin(ell: float) -> tuple[slice, slice]:
    """Rows and columns that are scored: the frame ends were blurred with replicated pixels and are left out."""
    m = int(np.ceil(ell)) + 8
    return slice(8, -8), slice(m, -m)


def wiener_one(x: torch.Tensor, length: float, key: tuple[str, float, float]) -> torch.Tensor:
    """The Wiener restoration `key` = (domain, eps, prior) of x [1, 3, H, W] in [0, 1], as wiener_candidates yields it."""
    dom, eps, prior = key
    x = x.clamp(0.0, 1.0)
    if dom == "linear":
        return wiener_fft(x ** 2.2, length, eps, prior).clamp(0.0, 1.0) ** (1.0 / 2.2)
    return wiener_fft(x, length, eps, prior).clamp(0.0, 1.0)


def gray_linear(rgb: np.ndarray) -> np.ndarray:
    """[H, W, 3] RGB in [0, 1] -> [H, W] luminance in linear light, as the blur estimator expects."""
    return np.ascontiguousarray((np.clip(rgb, 0.0, 1.0) @ LUMA_RGB).astype(np.float64) ** 2.2)


def read_windows(blurred: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, int]:
    """Window centres [K, 2] and size (px) that the blur estimator keeps on a blurred frame (belt along x).

    tools/infer_video.py --check reads the excess on these windows before and after restoration, so
    that both readings are taken on the same objects and never on rods or slats."""
    _, _, d = estimate_blur_length_xref(gray_linear(blurred), mask=mask)
    return np.asarray(d.get("centres", np.zeros((0, 2))), np.int64).reshape(-1, 2), int(d.get("window", 64))


def read_one(img: np.ndarray, mask: np.ndarray | None, windows: tuple[np.ndarray, int]) -> tuple[float, float]:
    """(blur left in px, excess along the belt in dB) of one [H, W, 3] image with the belt along x, as
    tools/infer_video.py --check reads them. NaN where a reading cannot be formed (fewer than 6 windows)."""
    g = gray_linear(img)
    e, _, d = estimate_blur_length_xref(g, mask=mask)
    blur_left = float(e) if d.get("n_patches", 0) >= 6 else float("nan")
    centres, window = windows
    excess = along_belt_excess(g, patch=window, centres=centres) if len(centres) >= 3 else float("nan")
    return blur_left, float(excess)


def describe(key: tuple[str, float, float]) -> str:
    dom, eps, prior = key
    return f"{'linear light' if dom == 'linear' else 'encoded values'}, {PRIOR_NAME.get(prior, f'prior {prior:g}')}, strength {eps:g}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="checkpoint written by train.py (not needed with --restorer)")
    ap.add_argument("--restorer", default=None, metavar="FILE",
                    help="score this method instead of the network: a file defining restore(img, blur_px) (tools/restorers/template.py)")
    ap.add_argument("--restorer-set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting of the --restorer file (one of its upper-case constants), e.g. TABLE=classical.json; may be repeated")
    ap.add_argument("--restorer-shift", type=float, default=0.0, metavar="PX",
                    help="video methods: belt shift per frame of the synthetic sequence (default twice the blur length)")
    ap.add_argument("--sharp-dir", required=True, help="sharp frames that were not used for training")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x")
    ap.add_argument("--blur", type=float, nargs="+", required=True, help="blur lengths to test (px), e.g. the ones tools/profile_blur.py measured")
    ap.add_argument("--length-error", type=float, nargs="+", default=[0.0], metavar="PCT",
                    help="tell network and filter a blur length that is off by these percentages (default 0; try -10 -5 0 5 10)")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None, help="score this area only")
    ap.add_argument("--object-size", type=float, default=0.0, metavar="PX", help="rough size of one object; adds scores on the textured objects alone")
    ap.add_argument("--plain", action="store_true", help="box blur only, without the camera model")
    ap.add_argument("--max-frames", type=int, default=0, help="use at most this many frames (0 = all)")
    ap.add_argument("--save", default=None, metavar="DIR", help="write input | restored | sharp crops of the first frames here")
    ap.add_argument("--read", action="store_true",
                    help="also take the two readings of tools/infer_video.py --check (blur left, excess along the belt) on the objects")
    ap.add_argument("--out", default=None, help="write the table as JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.ckpt and not args.restorer:
        ap.error("give --ckpt (the network) or --restorer (another method)")
    if any(b <= 0 for b in args.blur):
        ap.error("--blur lengths must be positive")
    if args.restorer_shift < 0:
        ap.error("--restorer-shift must not be negative")
    if any(e <= -90 for e in args.length_error):
        ap.error("--length-error is a percentage above -90")
    if args.object_size < 0:
        ap.error("--object-size must not be negative")
    blurs = list(dict.fromkeys(args.blur))                                                  # each length once, in the order given
    errors = list(dict.fromkeys(args.length_error))
    read_err = 0.0 if 0.0 in errors else errors[0]                                          # --read uses one told length

    try:
        import skimage.metrics  # noqa: F401
    except ImportError:
        sys.exit("tools/evaluate.py needs scikit-image for SSIM: pip install scikit-image")
    if not Path(args.sharp_dir).is_dir():
        sys.exit(f"{args.sharp_dir} is not a folder")
    files = sorted(p for p in Path(args.sharp_dir).iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))
    if not files:
        sys.exit(f"no images found in {args.sharp_dir}")
    if args.max_frames:
        files = files[: args.max_frames]
    for p in files:                                                                         # fail now, not after the work
        if imread(p, cv2.IMREAD_COLOR) is None:
            sys.exit(f"cannot read image {p}")
    for folder in (Path(args.save) if args.save else None, Path(args.out).resolve().parent if args.out else None):
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    hook = load_restorer(args.restorer, parse_settings(args.restorer_set)) if args.restorer else None
    if hook is None:
        cfg, net = load_checkpoint(args.ckpt)
        net = net.eval().to(dev)
        half = dev.type == "cuda"
        if half:
            net = net.half()
        can = Canonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y)                             # frames are turned to belt-along-x first
    else:
        cfg = net = can = None
        half = False
    method = hook.name if hook else "network"
    sync = torch.cuda.synchronize if torch.cuda.is_available() else None                    # honest timing on a GPU
    times: dict[tuple[float, float], list[float]] = {}                                      # (blur, told) -> seconds per frame
    tiled_any = False

    def load(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
        """Sharp frame [H, W, 3] RGB in [0, 1] with the belt along x, and its object mask (or None)."""
        bgr = imread(path, cv2.IMREAD_COLOR)
        roi = check_roi(args.roi, bgr.shape[1], bgr.shape[0])
        if roi is not None:
            bgr = np.ascontiguousarray(bgr[roi[1] : roi[3], roi[0] : roi[2]])
        sharp = bgr[..., ::-1].astype(np.float32) / 255.0
        obj = textured_object_mask(bgr, args.object_size, args.belt_axis) if args.object_size else None
        if args.belt_axis == "y":
            sharp = np.ascontiguousarray(np.rot90(sharp, 1))                                 # belt along x, as in training
            obj = np.ascontiguousarray(np.rot90(obj, 1)) if obj is not None else None
        return sharp, obj

    def as_img(t: torch.Tensor, crop: tuple[slice, slice]) -> np.ndarray:
        return t[0].permute(1, 2, 0).cpu().numpy()[crop]

    def se(g: np.ndarray) -> float | None:
        return float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else None

    def pm(v: float | None) -> str:
        return f" +- {v:.2f}" if v is not None else ""

    def restore(sharp: np.ndarray, blur: np.ndarray, ell: float, told_px: float, n_file: int) -> np.ndarray:
        """The frame restored by the method under test ([H, W, 3] RGB in [0, 1], belt along x), timing recorded."""
        nonlocal tiled_any
        if hook is not None:
            frames = [blur]
            if hook.frames > 1:                                                             # a video method: the belt moves, the neighbours are degraded on their own
                seq = translated_sequence(sharp, hook.frames, args.restorer_shift or 2.0 * ell)
                rng_n = np.random.default_rng([args.seed, n_file, int(round(ell * 100))])
                frames = [blur if i == hook.frames // 2 else degrade(f, ell, rng_n, args.plain) for i, f in enumerate(seq)]
            out, secs = run_restorer(hook, frames, told_px, sync)
            common = sys.modules.get("_common")                                             # the wrappers' helper reports tiling
            tiled_any = tiled_any or bool(getattr(common, "tiled_last_call", {}).get("tiled", False))
        else:
            x = torch.from_numpy(np.ascontiguousarray(blur)).permute(2, 0, 1)[None].to(dev)  # [1, 3, H, W]
            if sync:
                sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                c, meta = can.to_canonical(x.float(), told_px)
                y = can.from_canonical(net(c.half() if half else c)["out"].float().clamp(0, 1), meta)
            if sync:
                sync()
            secs = time.perf_counter() - t0
            out = y[0].permute(1, 2, 0).cpu().numpy()
        times.setdefault((ell, told_px), []).append(secs)
        return out

    how = "box blur only" if args.plain else "box blur and camera model"
    table: list[dict] = []
    lines: dict[str, list[str]] = {"frame": [], "objects": []}
    notes: dict[str, list[str]] = {"frame": [], "objects": []}
    n_with_objects = 0
    capped: list[str] = []
    read_rows: dict[float, dict[str, list[tuple[float, float]]]] = {}                      # blur -> method -> readings
    for ell in blurs:
        crop = score_margin(ell)
        told = {e: ell * (1.0 + e / 100.0) for e in errors}
        for e, t in told.items():
            if can is not None and not 1.0 / can.max_upscale <= cfg.L_star / t <= can.max_upscale:
                capped.append(f"{t:g} px")
        r_in: dict[str, list[float]] = {"psnr": [], "ssim": [], "obj": []}
        r_net = {e: {"psnr": [], "ssim": [], "obj": []} for e in errors}
        wien: dict[float, dict[tuple[str, float, float], dict[str, list[float]]]] = {e: {} for e in errors}
        has_obj: list[bool] = []
        reads: dict[str, list[tuple[float, float]]] = {k: [] for k in ("sharp frame", "input", "best Wiener filter", method)}
        windows: list[tuple[np.ndarray, int]] = []
        rng = np.random.default_rng(args.seed)                                              # a row must not depend on the other rows
        for n, path in enumerate(files):
            sharp, obj = load(path)
            ref = sharp[crop]
            if min(ref.shape[:2]) < 32:
                sys.exit(f"{path.name}: the scored area is only {ref.shape[1]}x{ref.shape[0]} px after leaving out the frame ends "
                         f"for a blur of {ell:g} px; use a larger --roi or a shorter --blur")
            blur = degrade(sharp, ell, rng, args.plain)                                      # one degraded frame for every told length
            x = torch.from_numpy(np.ascontiguousarray(blur)).permute(2, 0, 1)[None].to(dev)  # [1, 3, H, W]
            objc = obj[crop] if obj is not None and bool(obj[crop].any()) else None
            has_obj.append(objc is not None)
            r_in["psnr"].append(psnr(blur[crop], ref)); r_in["ssim"].append(ssim(blur[crop], ref))
            if objc is not None:
                r_in["obj"].append(psnr(blur[crop], ref, objc))
            first_out = None
            if args.read:
                read_mask = obj[crop] if obj is not None else None
                windows.append(read_windows(blur[crop], read_mask))
                for k, im in (("sharp frame", ref), ("input", blur[crop])):
                    reads[k].append(read_one(im, read_mask, windows[-1]))
            for e in errors:
                out = restore(sharp, blur, ell, told[e], n)[crop]
                first_out = out if first_out is None else first_out
                if args.read and e == read_err:
                    reads[method].append(read_one(out, obj[crop] if obj is not None else None, windows[-1]))
                r_net[e]["psnr"].append(psnr(out, ref)); r_net[e]["ssim"].append(ssim(out, ref))
                if objc is not None:
                    r_net[e]["obj"].append(psnr(out, ref, objc))
                with torch.inference_mode():
                    for key, y in wiener_candidates(x.float(), told[e]):
                        w = as_img(y, crop)
                        d = wien[e].setdefault(key, {"psnr": [], "obj": []})
                        d["psnr"].append(psnr(w, ref))
                        if objc is not None:
                            d["obj"].append(psnr(w, ref, objc))
            if args.save and n < 4:                                                          # input | restored | sharp (| sharp with the object mask outlined)
                H, W = ref.shape[:2]
                y0, x0 = max((H - 384) // 2, 0), max((W - 512) // 2, 0)
                panels = [blur[crop], first_out, ref]
                if obj is not None:
                    edge = cv2.morphologyEx(obj[crop].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                    marked = ref.copy()
                    marked[edge] = (0.0, 1.0, 0.0)
                    panels.append(marked)
                tiles = [a[y0 : y0 + 384, x0 : x0 + 512] for a in panels]
                if args.belt_axis == "y":
                    tiles = [np.rot90(t, -1) for t in tiles]                                 # back to the camera's orientation
                strip = np.concatenate(tiles, axis=1)
                imwrite(Path(args.save) / f"{path.stem}_blur{ell:g}.png", (np.clip(strip[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8))
        n_with_objects = max(n_with_objects, sum(has_obj))

        best: dict[float, dict[str, tuple[str, float, float]]] = {}
        for e in errors:
            best[e] = {"frame": max(wien[e], key=lambda k: float(np.mean(wien[e][k]["psnr"])))}
            if any(has_obj):
                best[e]["objects"] = max(wien[e], key=lambda k: float(np.mean(wien[e][k]["obj"])))
        # SSIM of the best whole-frame Wiener results: the frames are degraded again with the same random numbers
        rng = np.random.default_rng(args.seed)
        w_ssim: dict[float, list[float]] = {e: [] for e in errors}
        for n, path in enumerate(files):
            sharp, obj = load(path)
            x = torch.from_numpy(np.ascontiguousarray(degrade(sharp, ell, rng, args.plain))).permute(2, 0, 1)[None].to(dev)
            for e in errors:
                with torch.inference_mode():
                    w_ssim[e].append(ssim(as_img(wiener_one(x.float(), told[e], best[e]["frame"]), crop), sharp[crop]))
                    if args.read and e == read_err:                                          # the filter that is best on the objects
                        w = as_img(wiener_one(x.float(), told[e], best[e].get("objects", best[e]["frame"])), crop)
                        reads["best Wiener filter"].append(read_one(w, obj[crop] if obj is not None else None, windows[n]))
        if args.read:
            read_rows[ell] = reads

        for e in errors:
            for region, key in (("frame", "psnr"), ("objects", "obj")):
                if region not in best[e]:
                    continue
                a_in, a_n, a_w = (np.array(v) for v in (r_in[key], r_net[e][key], wien[e][best[e][region]][key]))
                g_in, g_w = a_n - a_in, a_n - a_w
                dom, eps, prior = best[e][region]
                secs = times.get((ell, told[e]), [])
                row = {"region": region, "blur_px": ell, "length_error_pct": e, "told_px": told[e], "frames": int(len(a_in)), "method": method,
                       "input_psnr": float(a_in.mean()), "wiener_psnr": float(a_w.mean()), "network_psnr": float(a_n.mean()),
                       "gain_over_input_db": float(g_in.mean()), "gain_over_input_se_db": se(g_in),
                       "gain_over_wiener_db": float(g_w.mean()), "gain_over_wiener_se_db": se(g_w),
                       "wiener_domain": dom, "wiener_eps": eps, "wiener_prior": prior,
                       "ms_per_frame": float(np.mean(secs[1:] if len(secs) > 1 else secs) * 1000.0) if secs else None}
                ss = ("", "", "")
                if region == "frame":
                    row.update({"input_ssim": float(np.mean(r_in["ssim"])), "wiener_ssim": float(np.mean(w_ssim[e])),
                                "network_ssim": float(np.mean(r_net[e]["ssim"]))})
                    ss = tuple(f" ({row[k]:.3f})" for k in ("input_ssim", "wiener_ssim", "network_ssim"))
                table.append(row)
                lines[region].append(f"{ell:9g} {told[e]:9.2f} {row['input_psnr']:8.2f}{ss[0]:>8s} {row['wiener_psnr']:11.2f}{ss[1]:>8s} "
                                     f"{row['network_psnr']:8.2f}{ss[2]:>8s} {row['gain_over_input_db']:+9.2f}{pm(row['gain_over_input_se_db']):>8s} "
                                     f"{row['gain_over_wiener_db']:+9.2f}{pm(row['gain_over_wiener_se_db']):>8s}")
                notes[region].append(f"{ell:g} px told as {told[e]:.2f}: {describe(best[e][region])}"
                                     + (f", {len(a_in)} frames" if region == "objects" and len(a_in) < len(files) else ""))

    head = (f"{'blur (px)':>9s} {'told (px)':>9s} {'input':>15s} {'best Wiener':>19s} {method[:15]:>15s} "
            f"{'over input':>16s} {'over Wiener':>16s}")
    what = f"L* = {cfg.L_star}" if cfg is not None else f"restorer {args.restorer}"
    for region, title in (("frame", "whole frame"), ("objects", "textured objects alone")):
        if not lines[region]:
            if region == "objects" and args.object_size:
                print(f"\nno textured object of about {args.object_size:g} px found in these frames: no object scores")
            continue
        print(("" if region == "frame" else "\n") + f"{title}: {len(files)} sharp frame{'s' if len(files) != 1 else ''}, {how}, {what}; "
              "PSNR in dB" + (" (SSIM)" if region == "frame" else ""))
        print(head)
        print("\n".join(lines[region]))
        print("best Wiener filter on these frames:\n  " + "\n  ".join(notes[region]))
    if args.read:
        where = "the textured objects" if args.object_size else "the whole frame (rods and slats raise the excess: give --object-size)"
        print(f"\nreadings without a reference, on {where}, told length {'exact' if read_err == 0 else f'{read_err:+g} %'}: "
              "blur left (px) | excess along the belt (dB), mean over the frames with a reading")
        for ell, reads in read_rows.items():
            cells = []
            for k, v in reads.items():
                a = np.array(v, np.float64).reshape(-1, 2)
                with np.errstate(all="ignore"):
                    b, x_ = (float(np.nanmean(a[:, i])) if np.isfinite(a[:, i]).any() else float("nan") for i in (0, 1))
                cells.append(f"{k} {b:.2f} | {x_:+.1f}")
                for r in table:
                    if r["blur_px"] == ell and r["region"] == ("objects" if args.object_size else "frame") and r["length_error_pct"] == read_err:
                        r.setdefault("readings", {})[k] = {"blur_left_px": None if np.isnan(b) else b, "excess_db": None if np.isnan(x_) else x_}
            print(f"  {ell:g} px: " + ";  ".join(cells))
        print("  (tools/infer_video.py --check reads the same two quantities on real moving frames. A sharp frame of video 2 reads "
              "0 to 1.25 px; the excess of sharp frames lies around 0 to +2 dB, stripes raise it.)")
    print("\n+- is the standard error over frames. 'told' is the blur length that network and filter were given.")
    all_secs = [s for v in times.values() for s in v]
    if all_secs:
        H, W = (sharp.shape[1], sharp.shape[0]) if args.belt_axis == "y" else (sharp.shape[0], sharp.shape[1])
        ms = np.mean(all_secs[1:] if len(all_secs) > 1 else all_secs) * 1000.0
        where = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        over = f"mean over {len(all_secs) - 1} calls after the first" if len(all_secs) > 1 else "one call, warm-up included"
        print(f"time per frame, {method}: {ms:.1f} ms at {W}x{H} px on {where} ({over}; restoration only, without the shift measurement)"
              + (" - the frame was processed in tiles" if tiled_any else ""))
    if args.object_size and n_with_objects:
        print(f"objects were found in {n_with_objects} of {len(files)} frames; the mask marks strong texture across the belt, so check it "
              "with --save on a new line.")
    if capped:
        print(f"note: for told lengths of {', '.join(dict.fromkeys(capped))} the canonical resampling is capped (L* = {cfg.L_star}, factor at most "
              f"{can.max_upscale:g} either way): the network saw a blur it was not trained for.")
    if args.out:
        Path(args.out).write_text(json.dumps({"ckpt": str(args.ckpt) if args.ckpt else None, "restorer": args.restorer, "restorer_settings": args.restorer_set, "method": method,
                                              "frames": len(files), "plain": bool(args.plain), "L_star": cfg.L_star if cfg else None,
                                              "belt_axis": args.belt_axis, "object_size": args.object_size, "tiled": tiled_any,
                                              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                                              "rows": table}, indent=1))


if __name__ == "__main__":
    main()
