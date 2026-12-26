"""A copy of a COCO instance-segmentation dataset with every frame also blurred along the belt: the "train on blur"
alternative to restoration, for fine-tuning the line's segmenter on the degradation BeltFold is trained against.

    python tools/make_blur_dataset.py --src ../RT_DETR/dataset --out ../RT_DETR/dataset_blur --min-width 1000 --train-n 3000 --valid-n 400 --preview ../RT_DETR/dataset_blur_preview

Reads <src>/<split>/_annotations.coco.json for the splits train and valid, keeps the images at least --min-width
px wide (the grader frames; the small hand-held frames are left out), draws --train-n / --valid-n of them at
random, and writes each to <out>/<split>/ twice: as it is (<name>.jpg) and blurred (<name>_blur.jpg), with the
same polygons for both (the sharp outline is the target, as in the train-on-blur studies). The annotation file is
rewritten with both copies.

The blur is a box along the belt in linear light (gamma 2.2) followed by JPEG, as train.py makes BeltFold's
training pairs: length drawn from --blur-min to --blur-max px for an egg of --ref-egg px (the eggs of video 2)
and scaled by the eggs' size in the frame (the median long side of its boxes), so that the blur is the same
share of an egg whatever the frame's scale. The belt's direction is read off the frame: the rods are the
strongest edges, their gradients point across them, and the belt moves across the rods, so the blur runs along
the dominant gradient orientation of the structure tensor (vertical when the rods are horizontal). With no clear
direction (coherence under --min-coherence) the blur runs along --default-axis.

--check-only reports the counts, the blur lengths and the directions without writing; --preview DIR writes
side-by-side crops of the first frames (sharp | blurred) to look at.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

GAMMA = 2.2


def belt_direction(bgr: np.ndarray, width: int = 480) -> tuple[float, float]:
    """(angle in degrees of the dominant gradient direction, coherence in [0, 1]); the belt runs along that angle
    (0 = along x, 90 = along y). The rods, the longest edges of a grader frame, have gradients across them."""
    s = min(1.0, width / bgr.shape[1])
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if s < 1.0:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    theta = 0.5 * math.degrees(math.atan2(2.0 * jxy, jxx - jyy))                       # dominant gradient direction
    coherence = math.hypot(jxx - jyy, 2.0 * jxy) / max(jxx + jyy, 1e-9)
    return theta, coherence


def line_kernel(length: float, angle_deg: float, supersample: int = 8) -> np.ndarray:
    """A box of `length` px along `angle_deg` (0 = x, 90 = y), anti-aliased by supersampling, normalised. [k, k]"""
    half = int(math.ceil(length / 2.0)) + 1
    k = 2 * half + 1
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    n = supersample
    off = (np.arange(n) + 0.5) / n - 0.5                                                 # sub-pixel sample offsets
    ker = np.zeros((k, k), np.float64)
    for j in range(k):
        for i in range(k):
            u = (i - half) + off[None, :]                                                # x offsets of the samples
            v = (j - half) + off[:, None]                                                # y offsets
            t = u * c + v * s                                                            # along the blur
            d = -u * s + v * c                                                           # across it
            ker[j, i] = np.mean((np.abs(t) <= length / 2.0) & (np.abs(d) <= 0.5))
    return (ker / ker.sum()).astype(np.float32)


def blur_along(bgr: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    """The frame blurred by a box of `length` px along `angle_deg`, in linear light; uint8 BGR."""
    if length < 0.5:
        return bgr.copy()
    lin = np.power(bgr.astype(np.float32) / 255.0, GAMMA)
    out = cv2.filter2D(lin, -1, line_kernel(length, angle_deg), borderType=cv2.BORDER_REPLICATE)
    return np.clip(np.power(np.clip(out, 0.0, 1.0), 1.0 / GAMMA) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="dataset folder with train/ and valid/, each holding _annotations.coco.json")
    ap.add_argument("--out", default=None, help="folder to write (required unless --check-only)")
    ap.add_argument("--splits", nargs="*", default=["train", "valid"])
    ap.add_argument("--min-width", type=int, default=1000, help="keep images at least this wide (px)")
    ap.add_argument("--train-n", type=int, default=3000, help="images drawn from train (0 = all)")
    ap.add_argument("--valid-n", type=int, default=400, help="images drawn from valid (0 = all)")
    ap.add_argument("--blur-min", type=float, default=2.5, help="blur length range (px) for an egg of --ref-egg px")
    ap.add_argument("--blur-max", type=float, default=11.0)
    ap.add_argument("--ref-egg", type=float, default=160.0, help="egg long side the blur range refers to (px)")
    ap.add_argument("--min-coherence", type=float, default=0.15, help="below this the belt direction is --default-axis")
    ap.add_argument("--default-axis", choices=["x", "y"], default="y")
    ap.add_argument("--jpeg", type=int, default=92)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--preview", default=None, metavar="DIR", help="write side-by-side crops of the first frames of each split")
    ap.add_argument("--preview-n", type=int, default=6)
    args = ap.parse_args()
    if not args.check_only and not args.out:
        ap.error("give --out, or --check-only")
    rng = np.random.default_rng(args.seed)
    src = Path(args.src)
    out = Path(args.out) if args.out else None
    if out is not None and out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; give another --out or empty it first")
    summary = {}
    for split in args.splits:
        ann_path = src / split / "_annotations.coco.json"
        if not ann_path.is_file():
            sys.exit(f"missing {ann_path}")
        d = json.loads(ann_path.read_text(encoding="utf-8"))
        by_image: dict[int, list[dict]] = {}
        for a in d["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)
        wide = [im for im in d["images"] if im["width"] >= args.min_width and (src / split / im["file_name"]).is_file()]
        n = {"train": args.train_n, "valid": args.valid_n}.get(split, 0)
        if n and n < len(wide):
            idx = rng.choice(len(wide), n, replace=False)
            chosen = [wide[i] for i in sorted(idx)]
        else:
            chosen = wide
        print(f"{split}: {len(d['images'])} images in the file, {len(wide)} at least {args.min_width} px wide, {len(chosen)} drawn", flush=True)
        if args.check_only and not args.preview:
            dirs = []
            for im in chosen[: min(len(chosen), 60)]:
                bgr = cv2.imread(str(src / split / im["file_name"]), cv2.IMREAD_COLOR)
                th, coh = belt_direction(bgr)
                dirs.append((th, coh))
            print(f"  belt direction of the first {len(dirs)}: angles {np.round([t for t, _ in dirs], 1).tolist()[:20]} ...; "
                  f"coherence {np.round([c for _, c in dirs], 2).tolist()[:20]} ...")
            continue
        images_out, anns_out = [], []
        next_img = 1
        next_ann = 1
        stats = {"blur_px": [], "angle": [], "coherence": [], "fallback": 0}
        if out is not None:
            (out / split).mkdir(parents=True, exist_ok=True)
        if args.preview:
            Path(args.preview).mkdir(parents=True, exist_ok=True)
        for k, im in enumerate(chosen):
            path = src / split / im["file_name"]
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"  cannot read {path}, skipped")
                continue
            anns = by_image.get(im["id"], [])
            sizes = [max(a["bbox"][2], a["bbox"][3]) for a in anns if a.get("bbox")]
            egg = float(np.median(sizes)) if sizes else 0.75 * args.ref_egg
            length = float(rng.uniform(args.blur_min, args.blur_max)) * egg / args.ref_egg
            theta, coh = belt_direction(bgr)
            if coh < args.min_coherence:
                theta = 90.0 if args.default_axis == "y" else 0.0
                stats["fallback"] += 1
            blurred = blur_along(bgr, length, theta)
            stats["blur_px"].append(length)
            stats["angle"].append(theta)
            stats["coherence"].append(coh)
            stem = Path(im["file_name"]).stem
            if args.preview and k < args.preview_n:
                h, w = bgr.shape[:2]
                if anns:
                    a0 = anns[0]["bbox"]
                    cx, cy = int(a0[0] + a0[2] / 2), int(a0[1] + a0[3] / 2)
                else:
                    cx, cy = w // 2, h // 2
                r = int(max(3.0 * egg, 120))
                y0, y1, x0, x1 = max(cy - r, 0), min(cy + r, h), max(cx - r, 0), min(cx + r, w)
                pair = np.concatenate([bgr[y0:y1, x0:x1], np.full((y1 - y0, 8, 3), 255, np.uint8), blurred[y0:y1, x0:x1]], axis=1)
                cv2.putText(pair, f"{stem}: blur {length:.1f} px along {theta:.0f} deg (coherence {coh:.2f}), egg {egg:.0f} px", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imwrite(str(Path(args.preview) / f"{split}_{k:02d}_{stem}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if args.check_only:
                continue
            sharp_name, blur_name = f"{stem}.jpg", f"{stem}_blur.jpg"
            if path.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copy2(path, out / split / sharp_name)
            else:
                cv2.imwrite(str(out / split / sharp_name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 97])
            cv2.imwrite(str(out / split / blur_name), blurred, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg])
            for name, extra in ((sharp_name, {}), (blur_name, {"blur_px": round(length, 2), "blur_angle_deg": round(theta, 1)})):
                images_out.append({**{k2: v for k2, v in im.items() if k2 not in ("id", "file_name")}, "id": next_img, "file_name": name, **extra})
                for a in anns:
                    anns_out.append({**{k2: v for k2, v in a.items() if k2 not in ("id", "image_id")}, "id": next_ann, "image_id": next_img})
                    next_ann += 1
                next_img += 1
            if (k + 1) % 200 == 0:
                print(f"  {k + 1} of {len(chosen)} written", flush=True)
        bp = np.array(stats["blur_px"])
        print(f"  blur {bp.min():.1f} to {bp.max():.1f} px (median {np.median(bp):.1f}); direction fallback for {stats['fallback']} frames; "
              f"angles: median {np.median(stats['angle']):.0f} deg, coherence median {np.median(stats['coherence']):.2f}")
        summary[split] = {"drawn": len(chosen), "written_images": len(images_out), "annotations": len(anns_out),
                          "blur_px": {"min": float(bp.min()), "median": float(np.median(bp)), "max": float(bp.max())}, "fallback": stats["fallback"]}
        if not args.check_only:
            dd = {k2: v for k2, v in d.items() if k2 not in ("images", "annotations")}
            dd["images"], dd["annotations"] = images_out, anns_out
            (out / split / "_annotations.coco.json").write_text(json.dumps(dd), encoding="utf-8")
            print(f"  {out / split}: {len(images_out)} images, {len(anns_out)} annotations", flush=True)
    if not args.check_only and out is not None:
        (out / "make_blur_dataset.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
