"""Does any test frame show an object that is also in a training frame? A check of a hold-out split.

    python tools/check_overlap.py --train data/sharp --test data/sharp_test --belt-axis y --object-size 150

(One line.) Needs NumPy and OpenCV 4.4 or newer (SIFT). In every pair of a training and a test frame,
SIFT features on the textured objects are matched (ratio test 0.75) and the matches vote for one
displacement. A conveyor moves its objects together, so frames that show the same objects give many
matches with one displacement, mostly along the belt; frames that do not give a few chance matches that
point anywhere. A pair is flagged when at least --min-consistent matches agree within 3 px.

On video 2 of the test line, two frames 116 s apart that show the same eggs (the conveyor stood in
between) gave 1054 matches with one displacement. Between the 8 training and 2 test frames of the first
full-scale run no pair gave more than 2.

The features are taken on the mask of textured objects (beltfold/metrics.py), so that rods and other
conveyor structure, which repeat from frame to frame, do not count. A frame in which nothing is marked
(no objects in view) is reported and cannot share objects.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.imfile import imread  # noqa: E402
from beltfold.metrics import textured_object_mask  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def frames_in(folder: str) -> list[Path]:
    p = Path(folder)
    if not p.is_dir():
        sys.exit(f"no folder {folder}")
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {folder}")
    return files


def consistent_matches(fa: tuple[np.ndarray, np.ndarray], fb: tuple[np.ndarray, np.ndarray], matcher: cv2.BFMatcher,
                       tol: float = 3.0) -> tuple[int, int, tuple[float, float]]:
    """(matches after the ratio test, the largest group with one displacement, that displacement (dx, dy) in px)."""
    (pa, da), (pb, db) = fa, fb
    m = [x for x, y in (p for p in matcher.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(m) < 2:
        return len(m), len(m), (0.0, 0.0)
    d = np.array([pb[x.trainIdx] - pa[x.queryIdx] for x in m])                 # [n, 2] displacement of every match
    votes = (np.hypot(d[:, None, 0] - d[None, :, 0], d[:, None, 1] - d[None, :, 1]) < tol).sum(1)
    k = int(np.argmax(votes))
    return len(m), int(votes[k]), (float(d[k, 0]), float(d[k, 1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="folder of training frames")
    ap.add_argument("--test", required=True, help="folder of test frames")
    ap.add_argument("--belt-axis", choices=["x", "y"], required=True)
    ap.add_argument("--object-size", type=float, default=150.0, help="rough size of one object (px), for the object mask")
    ap.add_argument("--min-consistent", type=int, default=25, help="matches with one displacement that mark shared objects")
    ap.add_argument("--all", action="store_true", help="also compare the training frames among themselves, and the test frames")
    ap.add_argument("--show", type=int, default=10, help="pairs to list, most consistent first")
    args = ap.parse_args()
    train, test = frames_in(args.train), frames_in(args.test)
    if not hasattr(cv2, "SIFT_create"):
        sys.exit("this OpenCV has no SIFT (it is included from version 4.4)")
    sift = cv2.SIFT_create(nfeatures=6000)
    feats: dict[Path, tuple[np.ndarray, np.ndarray] | None] = {}
    for p in train + test:
        bgr = imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit(f"cannot read {p}")
        mask = (textured_object_mask(bgr, args.object_size, args.belt_axis) > 0).astype(np.uint8) * 255
        kp, des = sift.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), mask)
        feats[p] = (np.array([k.pt for k in kp], np.float32), des) if des is not None and len(kp) >= 10 else None
    empty = [p.name for p, f in feats.items() if f is None]
    pairs = list(product(train, test))
    if args.all:
        pairs += list(combinations(train, 2)) + list(combinations(test, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for a, b in pairs:
        if feats[a] is None or feats[b] is None:
            continue
        n, k, (dx, dy) = consistent_matches(feats[a], feats[b], matcher)
        rows.append((k, n, a, b, dx, dy))
    rows.sort(key=lambda r: -r[0])
    print(f"{len(train)} training and {len(test)} test frames, {len(rows)} pairs compared"
          + (f"; nothing marked as an object in {len(empty)} frame(s): {', '.join(empty)}" if empty else ""))
    w = max([len(a.name) + len(b.name) + 3 for _, _, a, b, _, _ in rows[: args.show]] + [4])
    print(f"{'pair':{w}s} {'matches':>8s} {'one displacement':>17s}  displacement (dx, dy) px")
    for k, n, a, b, dx, dy in rows[: args.show]:
        flag = "   <-- shared objects" if k >= args.min_consistent else ""
        print(f"{a.name + ' / ' + b.name:{w}s} {n:8d} {k:17d}  ({dx:+.1f}, {dy:+.1f}){flag}")
    shared = [r for r in rows if r[0] >= args.min_consistent]
    if shared:
        print(f"\n{len(shared)} pair(s) share objects. A test frame that shares objects with a training frame does not test "
              "generalisation: move it, or the training frame, out (tools/extract_frames.py --holdout leaves such frames in "
              "<out>_between).")
    elif rows:
        print(f"\nno pair shares objects: at most {rows[0][0]} matches agree on one displacement (flagged from {args.min_consistent}).")


if __name__ == "__main__":
    main()
