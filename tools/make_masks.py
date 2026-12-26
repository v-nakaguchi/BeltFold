"""Silhouette masks of the eggs in sharp frames, for training the occupancy head (train.py --occ-dir).

    python tools/make_masks.py --sharp-dir tools/data/sharp --belt-axis y --object-size 150 --out tools/data/sharp_masks --overlay tools/data/sharp_masks_check

(One line.) The silhouettes come from the fixed classical segmenter of beltfold/shape.py (background by a
median along the rods, difference threshold, morphology, convex hull), or from your own instance segmenter
with --segmenter my_segmenter.py (a filled-in copy of tools/segmenter_template.py), which is the better
source: the head then learns the outlines your grading line uses. Eggs that touch the frame edge are left
out (and, with the classical segmenter, eggs that touch each other), so the masks are incomplete on
purpose: an egg that is missing from a mask is background to the trained head. Look at the overlays
(green outlines) before training; a frame whose silhouettes are wrong is better removed from --out than
kept.

Masks are PNG files named like their frames, 255 inside a silhouette and 0 elsewhere, the size of the
frame. With --roi the frames are cropped first, as tools/evaluate.py and train.py would see them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.imfile import check_roi, imread, imwrite  # noqa: E402
from beltfold.shape import egg_silhouettes, eggs_from_instances, load_segmenter  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sharp-dir", required=True)
    ap.add_argument("--belt-axis", choices=["x", "y"], required=True)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--object-size", type=float, default=150.0, help="rough length of an egg (px)")
    ap.add_argument("--threshold", type=float, default=30.0, help="classical segmenter: colour distance from the rod background that marks a pixel")
    ap.add_argument("--segmenter", default=None, help="Python file defining segment(bgr) -> list of masks: your own instance segmenter (tools/segmenter_template.py)")
    ap.add_argument("--out", required=True, help="folder for the masks")
    ap.add_argument("--overlay", default=None, help="folder for check images with the silhouettes drawn")
    args = ap.parse_args()
    seg = load_segmenter(args.segmenter) if args.segmenter else None
    files = sorted(p for p in Path(args.sharp_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {args.sharp_dir}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.overlay:
        Path(args.overlay).mkdir(parents=True, exist_ok=True)
    total = 0
    for p in files:
        bgr = imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit(f"cannot read {p}")
        roi = check_roi(args.roi, bgr.shape[1], bgr.shape[0])
        if roi is not None:
            bgr = np.ascontiguousarray(bgr[roi[1] : roi[3], roi[0] : roi[2]])
        if seg is not None:
            eggs = eggs_from_instances(seg(bgr), args.belt_axis, args.object_size)
        else:
            eggs = egg_silhouettes(bgr, args.belt_axis, args.object_size, args.threshold)
        mask = np.zeros(bgr.shape[:2], np.uint8)
        for e in eggs:
            mask[e.mask] = 255
        imwrite(out / (p.stem + ".png"), mask)
        total += len(eggs)
        if args.overlay:
            vis = bgr.copy()
            for e in eggs:
                cv2.polylines(vis, [e.contour.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
            imwrite(Path(args.overlay) / (p.stem + ".jpg"), vis)
        print(f"{p.name}: {len(eggs)} silhouettes", flush=True)
    print(f"{total} silhouettes in {len(files)} frames, written to {out}" + (f"; overlays in {args.overlay}" if args.overlay else ""))


if __name__ == "__main__":
    main()
