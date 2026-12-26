"""Train BeltFold.

Stage 1, supervised pre-training on physically synthesised blur (pixel-aligned pairs):
    python train.py --preset M --iters 150000 --out runs/beltfold_M                         # procedural scenes
    python train.py --preset M --sharp-dir data/sharp --mask-dir data/masks --out runs/m    # your own sharp frames
  With no sharp footage (see --reduce; type it as one line):
    python train.py --preset M --L-star 6 --sharp-dir data/frames --reduce 2.5 4 --belt-axis y --ell-min 3 --ell-max 8 --crop-w 192 --out runs/m

Stage 2, adaptation to the real line without sharp ground truth (re-blur consistency on real frames,
interleaved with stage-1 batches so the prior on the unobservable components is not forgotten; one line):
    python train.py --preset M --resume runs/m/ckpt.pt --real-dir data/blurred --real-ell 18.5 --w-reblur 0.5 --iters 20000 --lr 2e-4 --out runs/m_adapted

`--sharp-dir`: sharp frames of the real line (belt stopped or slow), any image format.
`--reduce LO HI`: for a line with no sharp footage. Frames in --sharp-dir are ordinary blurred production
              frames; each is reduced by a random factor in [LO, HI] before use, which shrinks its blur by the
              same factor (a 4.5 px blur is 1.5 px at factor 3), and serves as the sharp target. --ell-min and
              --ell-max are then blur lengths in pixels of the reduced frame. The targets keep that residual
              blur, so the network learns to remove most of the blur, not all of it.
`--belt-axis`: "y" if the belt moves vertically in the frames of --sharp-dir, --mask-dir and --real-dir.
`--procedural-share`: with --sharp-dir, draw this share of the samples from procedural scenes instead. In
              the toy test on the first real video, half and half was about as good as real frames alone.
`--mask-dir`: optional object masks with the same file names; objects then get a longer blur than the
              belt, as parallax dictates, and --lam-dom names the blur the frame is canonicalised by.
              Without masks every pixel gets the same blur and --lam-dom, --lam-max are not used.
`--occ-dir`:  silhouettes of the objects in the sharp frames (tools/make_masks.py), same file names. The
              network then gets a second head that predicts the sharp silhouette map from the blurred
              frame (one network restores and segments); --w-occ weights it, --w-restore 0 trains the
              head alone, on a trunk that never learns to restore (the comparison that says whether
              restoration helps the segmentation). --w-egg W puts an extra weight W on the egg pixels of
              the restoration loss (a pixel inside a silhouette counts 1 + W times a background pixel),
              for a line where the eggs matter and the rods do not. --occ-detach trains the head through a
              stop-gradient, so that it cannot cost restoration quality (the joint head at --w-occ 0.5
              cost 2.4 to 3.5 dB on the eggs of the line; see the README, H3).
`--real-ell`: blur length (px) of the frames in --real-dir, from tools/profile_blur.py.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.imfile import imread  # noqa: E402
from beltfold.kinematics import Canonicalizer  # noqa: E402
from beltfold.losses import TaskFeatureLoss, occupancy_loss, reblur_consistency, supervised_loss  # noqa: E402
from beltfold.model import BeltFoldConfig, BeltFoldNet, shift_x  # noqa: E402
from beltfold.physics import box_blur_x  # noqa: E402
from beltfold.synth import SynthConfig, camera, make_sample, make_sequence  # noqa: E402

PRESETS = {"T": dict(width=32, n_blocks=4), "S": dict(width=48, n_blocks=6), "M": dict(width=64, n_blocks=8), "L": dict(width=96, n_blocks=12)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _rng() -> np.random.Generator:
    info = get_worker_info()
    return np.random.default_rng((int(time.time() * 1e6) + (info.id if info else 0) * 7919) % (2**32))


def _to_t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)


def _list_images(folder: str) -> list[Path]:
    """Image files in `folder`, without the hidden "._name" companions macOS leaves on shared disks."""
    if not Path(folder).is_dir():
        raise SystemExit(f"{folder} is not a folder")
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))
    if not files:
        raise SystemExit(f"no images found in {folder}")
    return files


_FRAMES: dict[tuple[str, str], np.ndarray] = {}                  # decoded frames, per data-loading process


def _load_u8(path: Path, belt_axis: str, cache_mb: float = 0.0) -> np.ndarray:
    """[H, W, 3] uint8 RGB with the belt along x. Fails with the file name if it cannot be read.

    A line's own footage is a few dozen frames that are drawn from again and again, and decoding a
    full-HD PNG costs far more than cropping it. Up to `cache_mb` megabytes of decoded frames are
    therefore kept in memory by each process that loads data. Callers convert to float after cropping:
    converting a whole full-HD frame for every sample would cost more than everything else done to it.
    """
    key = (str(path), belt_axis)
    u8 = _FRAMES.get(key)
    if u8 is None:
        bgr = imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read image {path}")
        u8 = _belt_along_x(np.ascontiguousarray(bgr[..., ::-1]), belt_axis)             # [H, W, 3] uint8 RGB
        if sum(a.nbytes for a in _FRAMES.values()) + u8.nbytes <= cache_mb * 2 ** 20:
            _FRAMES[key] = u8
    return u8


def _to_float(u8: np.ndarray) -> np.ndarray:
    """uint8 image -> float32 in [0, 1]."""
    return u8.astype(np.float32) / 255.0


def _belt_along_x(img: np.ndarray, belt_axis: str) -> np.ndarray:
    """Rotate a frame whose belt runs along y by 90 degrees, the same way Canonicalizer(belt_axis="y") does."""
    return np.ascontiguousarray(np.rot90(img, 1)) if belt_axis == "y" else img


class PairDataset(IterableDataset):
    """Yields canonical (blur, sharp) crops [3, crop_h, crop_w]; with `frames=2`, also the next frame and the shift."""

    def __init__(self, args: argparse.Namespace, cfg: BeltFoldConfig) -> None:
        self.a, self.cfg = args, cfg
        self.can = Canonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y)
        self.files = _list_images(args.sharp_dir) if args.sharp_dir else []
        self.too_small: set[str] = set()                       # frames found to be smaller than one crop (this process)
        self.cache_mb = args.cache_mb / max(args.workers, 1)   # --cache-mb is the total over all data-loading processes
        # Native frames are rendered wide enough that the canonical frame always covers the crop. Frames without
        # masks are canonicalised by their own blur length; --lam-dom only enters with masks or procedural scenes.
        uses_lam = (not self.files) or bool(args.mask_dir) or args.procedural_share > 0
        scale_min = cfg.L_star / (args.ell_max * (args.lam_dom if uses_lam else 1.0) * (1.0 + args.ell_jitter))
        self.native_w = int(math.ceil(args.crop_w / scale_min)) + 8
        self.margin = int(math.ceil(0.5 * args.ell_max * args.lam_max)) + 2     # real neighbours for the blur at the crop ends
        if self.files:                                         # fail here, in the main process, not inside a worker
            sizes = [_load_u8(p, args.belt_axis).shape[:2] for p in self.files[:64]]         # decoding every frame of a long list would take minutes
            f = args.reduce[0] if args.reduce else 1.0
            fits = [h / f >= args.crop_h and w / f >= self.native_w for h, w in sizes]
            if not any(fits):
                h, w = sizes[0]
                what = f"reduced {f:g} times, " if args.reduce else ""
                raise SystemExit(f"{self.files[0].name} is {w}x{h} with the belt along x; {what}it is smaller than one training crop "
                                 f"({self.native_w}x{args.crop_h}), and so are the other frames checked. Lower --crop-w, --crop-h or --ell-max"
                                 + (", or --reduce." if args.reduce else "."))
            if not all(fits):
                print(f"note: {fits.count(False)} of the first {len(fits)} frames in {args.sharp_dir} are smaller than one training crop "
                      f"({self.native_w}x{args.crop_h} with the belt along x) and will be skipped.", flush=True)
            if args.mask_dir:                                  # a mask that is missing or misplaced must not pass unnoticed
                if not Path(args.mask_dir).is_dir():
                    raise SystemExit(f"{args.mask_dir} is not a folder")
                missing = 0
                for path, size in zip(self.files[:64], sizes):
                    m = self._mask(path)
                    if m is None:
                        missing += 1
                    elif m.shape[:2] != size:
                        raise SystemExit(f"the mask of {path.name} is {m.shape[1]}x{m.shape[0]} with the belt along x, the frame "
                                         f"{size[1]}x{size[0]}: masks must have the size of their frames.")
                if missing == min(len(self.files), 64):
                    raise SystemExit(f"no mask in {args.mask_dir} matches a frame in {args.sharp_dir}: a mask carries its frame's file "
                                     "name (or the same name ending in .png).")
                if missing:
                    print(f"note: {missing} of the first {min(len(self.files), 64)} frames have no mask in {args.mask_dir}; "
                          "they are used without parallax, like frames of a run without --mask-dir.", flush=True)
        self.syn = SynthConfig(height=args.crop_h, width=self.native_w, ell_range=(args.ell_min, args.ell_max),
                               lam_range=(1.0, args.lam_max), obj_size=(max(20, args.crop_h // 3), int(args.crop_h * 1.1)),
                               n_objects=(1, 5))

    def _mask(self, path: Path, folder: str | None = None) -> np.ndarray | None:
        """The object mask of a frame, [H, W] uint8 with the belt along x, or None if there is none."""
        folder = folder or self.a.mask_dir
        for cand in (Path(folder) / path.name, Path(folder) / (path.stem + ".png")):
            m = imread(cand, cv2.IMREAD_GRAYSCALE) if cand.is_file() else None
            if m is not None:
                return _belt_along_x(m, self.a.belt_axis)
        return None

    def _usable(self, path: Path, shape: tuple[int, ...]) -> bool:
        """Is the frame large enough for one training crop (after the least reduction)? Reports each misfit once."""
        f = self.a.reduce[0] if self.a.reduce else 1.0
        if shape[0] / f >= self.a.crop_h and shape[1] / f >= self.native_w:
            return True
        if str(path) not in self.too_small:
            self.too_small.add(str(path))
            what = f"reduced {f:g} times, " if self.a.reduce else ""
            print(f"skipping {path.name}: {shape[1]}x{shape[0]} with the belt along x; {what}it is smaller than one training crop "
                  f"({self.native_w}x{self.a.crop_h})", flush=True)
        return False

    def _from_sharp_frame(self, rng: np.random.Generator) -> dict:
        a = self.a
        for _ in range(4 * len(self.files) + 8):
            path = self.files[rng.integers(len(self.files))]
            if str(path) in self.too_small:
                continue
            img = _load_u8(path, a.belt_axis, self.cache_mb)             # uint8; converted after cropping unless it is reduced
            if self._usable(path, img.shape):
                break
        else:
            raise RuntimeError(f"no frame in {a.sharp_dir} is large enough for a {self.native_w}x{a.crop_h} crop with the belt along x; "
                               "lower --crop-w, --crop-h or --ell-max" + (", or --reduce" if a.reduce else ""))
        m_full = self._mask(path) if a.mask_dir else None
        if m_full is not None and m_full.shape[:2] != img.shape[:2]:
            raise RuntimeError(f"the mask of {path.name} is {m_full.shape[1]}x{m_full.shape[0]} with the belt along x, the frame "
                               f"{img.shape[1]}x{img.shape[0]}: masks must have the size of their frames")
        occ_full = self._mask(path, a.occ_dir) if a.occ_dir else None
        if occ_full is None and a.occ_dir:
            occ_full = np.zeros(img.shape[:2], np.uint8)           # a frame without a silhouette file holds no objects
        if occ_full is not None and occ_full.shape[:2] != img.shape[:2]:
            raise RuntimeError(f"the silhouettes of {path.name} are {occ_full.shape[1]}x{occ_full.shape[0]} with the belt along x, the "
                               f"frame {img.shape[1]}x{img.shape[0]}: masks must have the size of their frames")
        if a.reduce:                                               # cross-scale targets: a reduced blurred frame is nearly sharp
            fit = min(img.shape[1] / self.native_w, img.shape[0] / a.crop_h)          # largest reduction that still holds a crop
            f = float(rng.uniform(a.reduce[0], max(min(a.reduce[1], fit), a.reduce[0])))
            size = (max(int(round(img.shape[1] / f)), 1), max(int(round(img.shape[0] / f)), 1))
            img = cv2.resize(_to_float(img) ** 2.2, size, interpolation=cv2.INTER_AREA) ** (1 / 2.2)   # average in linear light
            if m_full is not None:
                m_full = cv2.resize(m_full, size, interpolation=cv2.INTER_NEAREST)
            if occ_full is not None:
                occ_full = cv2.resize(occ_full, size, interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        y0, x0 = int(rng.integers(0, max(H - a.crop_h, 0) + 1)), int(rng.integers(0, max(W - self.native_w, 0) + 1))
        xa, xb = max(x0 - self.margin, 0), min(x0 + self.native_w + self.margin, W)     # blur with the frame's own neighbours
        wide = img[y0 : y0 + a.crop_h, xa:xb]
        if wide.dtype == np.uint8:
            wide = _to_float(wide)
        lam = np.ones(wide.shape[:2], np.float32)
        if m_full is not None:
            m = (m_full[y0 : y0 + a.crop_h, xa:xb] > 127).astype(np.uint8)
            n, labels = cv2.connectedComponents(m)
            for i in range(1, n):                                  # one height (blur multiplier) per object
                lam[labels == i] = rng.uniform(1.0, a.lam_max)
        ell = float(rng.uniform(a.ell_min, a.ell_max))
        lin = torch.from_numpy(wide ** 2.2).permute(2, 0, 1)[None]
        blur_lin = box_blur_x(lin, torch.from_numpy(lam * ell)[None, None])[0].permute(1, 2, 0).numpy()
        sl = slice(x0 - xa, x0 - xa + self.native_w)
        exposure = rng.uniform(0.9, 1.15)
        # Without masks every pixel has the blur length `ell`, so that is the length to canonicalise by;
        # with masks the objects blur longer than the belt and --lam-dom names the content that counts.
        s = {"blur": camera(blur_lin[:, sl] * exposure, rng, self.syn), "sharp": camera(wide[:, sl] ** 2.2 * exposure, rng, self.syn, clean=True),
             "ell": ell, "lam": lam[:, sl], "lam_dom": a.lam_dom if m_full is not None else 1.0}
        if occ_full is not None:
            s["occ"] = occ_full[y0 : y0 + a.crop_h, xa:xb][:, sl].astype(np.float32) / 255.0
        return s

    def __iter__(self):
        a, rng = self.a, _rng()
        while True:
            jitter = float(rng.uniform(1 - a.ell_jitter, 1 + a.ell_jitter))             # kinematic error the network must tolerate
            if a.frames == 2:
                q = make_sequence(self.syn, rng)
                ell_dom = float(q["ell"]) * a.lam_dom * jitter
                x = torch.stack([_to_t(q["blur"][0]), _to_t(q["blur"][1]), _to_t(q["sharp"][0]), _to_t(q["sharp"][1])])
                c, meta = self.can.to_canonical(x, ell_dom)                               # [4, 3, H, Wc]
                x0 = int(rng.integers(0, c.shape[-1] - a.crop_w + 1))
                c = c[..., x0 : x0 + a.crop_w]
                cells = float(q["shift"]) * a.lam_dom * meta.scale_x / self.cfg.fold_x
                yield {"blur": c[0], "blur_next": c[1], "sharp": c[2], "sharp_next": c[3], "cells": torch.tensor(cells)}
                continue
            s = self._from_sharp_frame(rng) if self.files and rng.random() >= a.procedural_share else make_sample(self.syn, rng)
            lam3 = np.repeat(s["lam"][..., None] / 2.0, 3, axis=2)                    # rides along as a third "image"; /2 fits [0, 1]
            imgs = [_to_t(s["blur"]), _to_t(s["sharp"]), _to_t(lam3.astype(np.float32))]
            if a.occ_dir:                                                             # the silhouettes ride along as a fourth
                occ = s.get("occ", s.get("mask", np.zeros(s["lam"].shape, np.float32)))
                imgs.append(_to_t(np.repeat(np.asarray(occ, np.float32)[..., None], 3, axis=2)))
            x = torch.stack(imgs)
            c, meta = self.can.to_canonical(x, float(s["ell"]) * s.get("lam_dom", a.lam_dom) * jitter)
            x0 = int(rng.integers(0, c.shape[-1] - a.crop_w + 1))
            c = c[..., x0 : x0 + a.crop_w]
            if rng.random() < 0.5:
                c = c.flip(-1)
            if rng.random() < 0.5:
                c = c.flip(-2)
            # true blur length of every pixel in canonical px: parallax factor x native length x resampling factor
            ell_map = c[2, :1] * 2.0 * float(s["ell"]) * meta.scale_x
            sample = {"blur": c[0], "sharp": c[1], "ell_map": ell_map}
            if a.occ_dir:
                sample["occ"] = c[3, :1]
            yield sample


class RealBlurDataset(IterableDataset):
    """Yields canonical crops of real blurred frames (no ground truth)."""

    def __init__(self, args: argparse.Namespace, cfg: BeltFoldConfig) -> None:
        self.a, self.can = args, Canonicalizer(cfg.L_star, cfg.fold_x, cfg.fold_y)
        self.cache_mb = args.cache_mb / max(args.workers, 1)
        self.files = _list_images(args.real_dir)
        h, w = _load_u8(self.files[0], args.belt_axis).shape[:2]
        scale = float(np.clip(cfg.L_star / args.real_ell, 1.0 / self.can.max_upscale, self.can.max_upscale))
        if h < args.crop_h or w * scale < args.crop_w:
            raise SystemExit(f"{self.files[0].name} is {w}x{h} with the belt along x, {int(w * scale)} px wide once its blur of "
                             f"{args.real_ell:g} px is resampled to {cfg.L_star}; smaller than the {args.crop_w}x{args.crop_h} crop. "
                             "Lower --crop-w or --crop-h.")

    def __iter__(self):
        a, rng = self.a, _rng()
        misses = 0
        while True:
            img = _load_u8(self.files[rng.integers(len(self.files))], a.belt_axis, self.cache_mb)
            H = img.shape[0]
            c = None
            if H >= a.crop_h:
                y0 = int(rng.integers(0, H - a.crop_h + 1))
                c, _ = self.can.to_canonical(_to_t(_to_float(img[y0 : y0 + a.crop_h]))[None], a.real_ell)
            if c is None or c.shape[-1] < a.crop_w:
                misses += 1
                if misses > 100:
                    raise RuntimeError(f"the frames in {a.real_dir} are too small for a {a.crop_w}x{a.crop_h} crop")
                continue
            misses = 0
            x0 = int(rng.integers(0, c.shape[-1] - a.crop_w + 1))
            yield {"blur": c[0, :, :, x0 : x0 + a.crop_w]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="M")
    ap.add_argument("--L-star", type=int, default=12)
    ap.add_argument("--recurrent", action="store_true", help="experimental: belt-synchronous two-frame model (procedural data only)")
    ap.add_argument("--bank", action="store_true", help="experimental: analytic inverse sweep with per-pixel mixture")
    ap.add_argument("--strip", type=int, default=0, help="experimental: depth-wise strip length in taps, one blur length apart")
    ap.add_argument("--ell-head", action="store_true", help="experimental: per-pixel blur-length head on detached features")
    ap.add_argument("--w-ell", type=float, default=0.02, help="weight of the blur-length supervision (per canonical px of error)")
    ap.add_argument("--out", required=True, help="folder for ckpt.pt and args.json; a folder that already holds a checkpoint is refused")
    ap.add_argument("--overwrite", action="store_true", help="write into --out even if it already holds a checkpoint")
    ap.add_argument("--resume", default=None, help="checkpoint to start from; its network settings replace --preset and --L-star")
    ap.add_argument("--iters", type=int, default=150000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop-h", type=int, default=192)
    ap.add_argument("--crop-w", type=int, default=384)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-mb", type=float, default=2048.0,
                    help="memory for decoded frames, shared out among the data-loading processes (MB); 0 reads every frame from disk each time")
    ap.add_argument("--ell-min", type=float, default=7.0, help="native belt-plane blur length range (px)")
    ap.add_argument("--ell-max", type=float, default=10.5)
    ap.add_argument("--lam-max", type=float, default=1.25, help="largest parallax factor, H / (H - tallest object)")
    ap.add_argument("--lam-dom", type=float, default=1.125, help="parallax factor of the content the estimators lock onto")
    ap.add_argument("--ell-jitter", type=float, default=0.08, help="relative error of the blur-length estimate to train against")
    ap.add_argument("--sharp-dir", default=None)
    ap.add_argument("--reduce", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="reduce the frames of --sharp-dir by a random factor in this range (blurred footage as its own target)")
    ap.add_argument("--belt-axis", choices=["x", "y"], default="x", help="direction of travel in the frames on disk")
    ap.add_argument("--procedural-share", type=float, default=0.0,
                    help="with --sharp-dir, the share of samples still drawn from procedural scenes (0 to 1)")
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--occ-dir", default=None, help="silhouette masks of the sharp frames (tools/make_masks.py): trains the occupancy head")
    ap.add_argument("--w-occ", type=float, default=0.5, help="weight of the occupancy loss (with --occ-dir)")
    ap.add_argument("--w-restore", type=float, default=1.0, help="weight of the restoration loss (0 with --occ-dir trains the segmenter alone)")
    ap.add_argument("--w-egg", type=float, default=0.0, help="extra weight of the egg pixels in the restoration loss, from the --occ-dir silhouettes (0: none)")
    ap.add_argument("--occ-detach", action="store_true", help="train the occupancy head on detached trunk features: its loss cannot change the restoration")
    ap.add_argument("--real-dir", default=None)
    ap.add_argument("--real-ell", type=float, default=None)
    ap.add_argument("--w-reblur", type=float, default=0.5)
    ap.add_argument("--task-extractor", default=None, help="TorchScript module mapping an image batch to a list of feature maps")
    ap.add_argument("--w-task", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=5000)
    args = ap.parse_args()
    args.frames = 2 if args.recurrent else 1
    if args.recurrent and args.sharp_dir:
        raise SystemExit("--recurrent currently supports procedural data only")
    if not 0.0 <= args.procedural_share <= 1.0:
        raise SystemExit("--procedural-share is a fraction between 0 and 1")
    if args.reduce and not args.sharp_dir:
        raise SystemExit("--reduce needs --sharp-dir (the folder of production frames to reduce)")
    if args.reduce and min(args.reduce) < 1.5:
        raise SystemExit("--reduce factors below 1.5 leave too much of the original blur in the targets")
    if args.real_dir and args.real_ell is None:
        raise SystemExit("--real-dir needs --real-ell (run tools/profile_blur.py on the video first)")
    if args.crop_h % 4 or args.crop_w % 4:
        raise SystemExit("--crop-h and --crop-w must be multiples of 4 (the pixel-unshuffle factor)")
    if args.occ_dir and not Path(args.occ_dir).is_dir():
        raise SystemExit(f"--occ-dir {args.occ_dir} is not a folder")
    if args.occ_dir and not args.sharp_dir:
        raise SystemExit("--occ-dir needs --sharp-dir (the silhouettes belong to those frames)")
    if args.w_restore <= 0 and not args.occ_dir:
        raise SystemExit("--w-restore 0 needs --occ-dir: something has to be trained")
    if args.w_egg > 0 and not args.occ_dir:
        raise SystemExit("--w-egg needs --occ-dir: the egg pixels come from its silhouettes")
    if args.w_egg < 0:
        raise SystemExit("--w-egg must not be negative")

    out = Path(args.out)
    old = out / "ckpt.pt"
    if old.exists() and not args.overwrite and not (args.resume and Path(args.resume).resolve() == old.resolve()):
        raise SystemExit(f"{old} exists already: give this run another --out, or add --overwrite to replace it.")
    if args.resume and not Path(args.resume).is_file():
        raise SystemExit(f"--resume: {args.resume} is not a file")

    dev = torch.device(args.device)
    span = (1.0 / args.lam_dom, args.lam_max / args.lam_dom)                           # canonical multipliers of belt .. tallest object
    lambdas = tuple(round(float(v), 3) for v in np.linspace(span[0], span[1], 4))
    cfg = BeltFoldConfig(L_star=args.L_star, lambdas=lambdas, bank_taps=6 * args.L_star + 1, use_bank=args.bank,
                         strip_k=args.strip, strip_dilation=max(1, args.L_star // 4), recurrent=args.recurrent,
                         ell_head=args.ell_head, occ_head=bool(args.occ_dir), occ_detach=bool(args.occ_dir) and args.occ_detach,
                         **PRESETS[args.preset])
    net = BeltFoldNet(cfg)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        if not isinstance(ck, dict) or "cfg" not in ck or "state" not in ck:
            raise SystemExit(f"--resume: {args.resume} is not a checkpoint written by train.py")
        cfg = BeltFoldConfig(**ck["cfg"])
        if args.occ_dir and not cfg.occ_head:
            cfg = dataclasses.replace(cfg, occ_head=True)                                # a head added to a trained restorer
        if args.occ_dir and args.occ_detach:
            cfg = dataclasses.replace(cfg, occ_detach=True)
        net = BeltFoldNet(cfg)
        net.load_state_dict(ck["state"], strict=not (args.occ_dir and not ck["cfg"].get("occ_head", False)))
        args.L_star = cfg.L_star                                                         # what is recorded is what is trained
        args.preset = next((k for k, v in PRESETS.items() if (cfg.width, cfg.n_blocks) == (v["width"], v["n_blocks"])), "custom")
    net = net.to(dev).to(memory_format=torch.channels_last)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))

    loader = iter(DataLoader(PairDataset(args, cfg), batch_size=args.batch, num_workers=args.workers))
    real_workers = max(1, args.workers // 4) if args.workers else 0
    real_loader = iter(DataLoader(RealBlurDataset(args, cfg), batch_size=args.batch, num_workers=real_workers)) if args.real_dir else None
    task_loss = TaskFeatureLoss(torch.jit.load(args.task_extractor, map_location=dev).eval()) if args.task_extractor else None
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and dev.type == "cuda")
    warm = min(500, args.iters // 10)
    print(f"model {args.preset}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, L* = {cfg.L_star}, fold {cfg.fold_y}x{cfg.fold_x}, "
          f"bank {cfg.use_bank}, strip {cfg.strip_k}, recurrent {cfg.recurrent}, length head {cfg.ell_head}, occupancy head {cfg.occ_head}, "
          f"device {dev}")

    t0 = time.time()
    for it in range(args.iters):
        lr = args.lr * (it + 1) / warm if it < warm else 1e-6 + 0.5 * (args.lr - 1e-6) * (1 + math.cos(math.pi * (it - warm) / max(args.iters - warm, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        batch = {k: v.to(dev, non_blocking=True) for k, v in next(loader).items()}
        with torch.autocast(dev.type, dtype=torch.float16, enabled=args.amp and dev.type == "cuda"):
            o = net(batch["blur"])
            pred = o["out"].float()
            weight = 1.0 + args.w_egg * batch["occ"] if args.w_egg > 0 and "occ" in batch else None  # [B, 1, H, W]: eggs count 1 + W times
            loss = args.w_restore * supervised_loss(pred, batch["sharp"], weight=weight) if args.w_restore > 0 else pred.new_zeros(())
            if "occ_logits" in o and "occ" in batch:                                     # the silhouette head, from blurred input to sharp silhouette
                loss = loss + args.w_occ * occupancy_loss(o["occ_logits"].float(), batch["occ"])
            if "ell" in o and "ell_map" in batch:                                      # teach the head the true local blur length
                loss = loss + args.w_ell * (o["ell"].float() - batch["ell_map"]).abs().mean()
            if args.recurrent:
                state = torch.cat([shift_x(o["state"][j : j + 1], float(batch["cells"][j])) for j in range(pred.shape[0])])
                loss = loss + supervised_loss(net(batch["blur_next"], state)["out"].float(), batch["sharp_next"])
            if task_loss is not None:
                loss = loss + args.w_task * task_loss(pred.clamp(0, 1), batch["sharp"])
            if real_loader is not None:
                rb = next(real_loader)["blur"].to(dev, non_blocking=True)
                ro = net(rb)
                # The canonical length is used everywhere by default: exact for the dominant content, about
                # 10% off for the belt and for the tallest objects, and wrong for static parts, so crop the
                # frames in --real-dir to the belt. With --ell-head the (detached) predicted map is used.
                ell = ro["ell"].detach().float() if "ell" in ro else float(cfg.L_star)
                loss = loss + args.w_reblur * reblur_consistency(ro["out"].float().clamp(1e-4, 1), rb, ell)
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
            torch.save({"cfg": dataclasses.asdict(cfg), "state": net.state_dict(), "iter": it + 1}, out / "ckpt.pt")
    print(f"saved {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
