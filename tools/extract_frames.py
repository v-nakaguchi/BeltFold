"""Save frames of a video as images, for training on a line's own footage.

    python tools/extract_frames.py path/to/video.mp4 --every 15 --out data/frames
    python tools/extract_frames.py path/to/video.mp4 --stopped --holdout 5 --out data/sharp
    python tools/extract_frames.py path/to/video.mp4 --moving --steady 1.5 --roi 250 0 1700 1080 --out data/blurred_frames

Needs only NumPy and OpenCV. Frames are written as lossless PNG, named <video>_<frame number>.png.

    --stopped   keep frames taken while the conveyor stands still and the camera holds still (it moved
                less than 1 px since the frame before, which is under half a pixel of blur within one
                exposure): these are sharp, and serve train.py --sharp-dir as training targets. The
                belt must not move between the frame and the next one either: a phone now and then
                repeats a frame, and a repeated frame of a running belt looks like a standing one
                against the frame before (it is blurred all the same; video 2 has one at frame 4605).
                One frame is kept per stop, because frames of the same stop show the same objects; a
                frame that looks like one saved earlier is taken for the same stop, even if a hand or a
                shadow passed in between.
    --holdout N move the last 1/N of the saved frames (the latest in the video) to <out>_test: frames to
                score a trained model on (tools/evaluate.py) that training never saw. The split is by
                time. Stops between which the conveyor travelled less than about a frame length still
                show some of the same objects; the travel is estimated from the frames looked at, and
                training frames that close to the first test frame are moved to <out>_between and
                used for neither. With a conveyor that is jogged in short steps this can use up many
                frames: let it run for a few seconds between stops, or record training and test
                material separately and extract each into its own folder.
    --moving    keep only frames taken while the belt moves (for train.py --reduce and --real-dir).
                Frames from the moments of starting and stopping are included; their blur is shorter.
    --steady PX keep a moving-belt frame only if the static background is seen to have moved less than
                PX pixels since the frame before (skips the jolts of a hand-held camera; implies
                --moving). A frame whose background cannot be followed is left out: with little static
                background in view, or a fixed camera, do without this option.

The tests compare each candidate frame with the frame before it. The belt must move more than about
3 px per frame at full HD to be told from a standing one. The output folder must not already hold frames
of the same video: an earlier run with other options would otherwise be mixed in.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beltfold.estimators import QUALITY_MIN, phase_correlation  # noqa: E402
from beltfold.imfile import check_roi, imwrite  # noqa: E402

LUMA = np.array([0.114, 0.587, 0.299], np.float32)
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
STOP_QUALITY = 4.0 * QUALITY_MIN          # a standing scene matches the frame before, in place, at least this well
SHARP_PX = 1.0                            # and the camera must have moved less than this (px) for the frame to count as sharp
SAME_SCENE = 0.8                          # two standing frames whose thumbnails correlate this well show the same stop
CLEAR_TRAVEL = 1.5                        # frame lengths the conveyor must have travelled between a training and a test frame
PROGRESS_S = 10.0                         # seconds between progress lines


def small_luma(luma: np.ndarray) -> tuple[np.ndarray, float]:
    """[H, W] float32 luma -> (the same with the long side reduced to 960 px, scale)."""
    s = min(1.0, 960.0 / max(luma.shape))
    return (cv2.resize(luma, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else luma), s


def thumbnail(luma: np.ndarray, roi: tuple[int, int, int, int] | None, width: int = 192) -> np.ndarray:
    """A small copy of the conveyor area, for telling one arrangement of objects from another."""
    g = luma if roi is None else luma[roi[1] : roi[3], roi[0] : roi[2]]
    return cv2.resize(g, (width, max(int(round(width * g.shape[0] / g.shape[1])), 8)), interpolation=cv2.INTER_AREA)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised correlation of two equally sized arrays, in [-1, 1]."""
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / (float(a.std()) * float(b.std()) + 1e-9))


_HANN: dict[tuple[int, int], np.ndarray] = {}


def camera_shift(prev: np.ndarray, curr: np.ndarray) -> float:
    """Displacement (px, to about 0.1 px) between two full-size luma frames of a standing scene."""
    key = (prev.shape[1], prev.shape[0])
    if key not in _HANN:
        _HANN[key] = cv2.createHanningWindow(key, cv2.CV_32F)
    # copies: OpenCV applies the window to its inputs in place when the frame size needs no padding (1920x1080 and 1280x720 do not)
    (dx, dy), _ = cv2.phaseCorrelate(np.array(prev, np.float32), np.array(curr, np.float32), _HANN[key])
    return float(np.hypot(dx, dy))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=15, help="look at one frame in this many")
    ap.add_argument("--max", type=int, default=2000, help="stop after this many saved frames")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None, help="crop to the belt area")
    ap.add_argument("--stopped", action="store_true", help="keep sharp frames only: conveyor standing, camera still, one per stop")
    ap.add_argument("--holdout", type=int, default=0, metavar="N", help="move the last 1/N of the saved frames to <out>_test")
    ap.add_argument("--moving", action="store_true", help="keep only frames taken while the belt moves")
    ap.add_argument("--steady", type=float, default=None, metavar="PX",
                    help="keep a moving-belt frame only if the static background moved less than PX since the frame before")
    args = ap.parse_args()
    if args.every < 1 or args.max < 1:
        ap.error("--every and --max must be at least 1")
    if args.holdout < 0 or args.holdout == 1:
        ap.error("--holdout must be 2 or more (0 switches it off)")
    if args.stopped and (args.moving or args.steady is not None):
        ap.error("--stopped cannot be combined with --moving or --steady")
    if args.steady is not None:
        args.moving = True                                                           # steadiness is judged against a moving belt

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = check_roi(args.roi, width, height)
    stem = Path(args.video).stem
    out = Path(args.out).resolve()
    held = out.with_name(out.name + "_test")
    between = out.with_name(out.name + "_between")
    for folder in (out, held, between):
        old = [p.name for p in folder.iterdir() if p.name.startswith(stem + "_") and p.suffix.lower() in IMG_EXT] if folder.is_dir() else []
        if old:
            sys.exit(f"{folder} already holds {len(old)} frame{'s' if len(old) != 1 else ''} of this video (for example {old[0]}) "
                     "from an earlier run. Give another --out, or empty that folder first: frames of two runs must not be mixed.")
    out.mkdir(parents=True, exist_ok=True)

    test = args.stopped or args.moving
    saved: list[Path] = []
    thumbs: list[np.ndarray] = []
    travel_at: list[float] = []                                                      # estimated belt travel (px) up to each saved frame
    skipped = {"camera moved": 0, "camera motion unknown": 0, "belt moving": 0, "belt stopped": 0, "same stop": 0, "unclear": 0,
               "repeated frame": 0}
    cam_seen: list[float] = []
    i, finished, examined = 0, False, 0
    travel, speed_prev, moved = 0.0, 0.0, np.zeros(2)                                # px, px per frame, summed |dx|, |dy|
    prev_luma: np.ndarray | None = None
    pending: tuple[int, np.ndarray, np.ndarray, float, float] | None = None         # (index, frame, luma, travel, camera shift): a
                                                                                     # standing frame waiting for the frame after it
    t_note = time.perf_counter()

    def keep(idx: int, frame: np.ndarray, luma: np.ndarray | None, at: float) -> None:
        view = frame if roi is None else frame[roi[1] : roi[3], roi[0] : roi[2]]
        path = out / f"{stem}_{idx:07d}.png"
        imwrite(path, view)
        saved.append(path)
        travel_at.append(at)
        if args.stopped and luma is not None:
            thumbs.append(thumbnail(luma, roi))

    while len(saved) < args.max:
        want = i % args.every == 0
        before = test and (i + 1) % args.every == 0                                  # the tests need the frame before, too
        after = pending is not None and i == pending[0] + 1                          # ... and --stopped the frame after
        if not (want or before or after):
            if not cap.grab():                                                       # skip without decoding to an image
                finished = True
                break
            i += 1
            continue
        ok, frame = cap.read()
        if not ok:
            finished = True
            break
        why = ""
        if test:
            luma = (frame.astype(np.float32) / 255.0) @ LUMA
            if after:                                                                # confirm the standing frame before this one
                (p_small, _), (small_n, _) = small_luma(pending[2]), small_luma(luma)
                _, _, bq_n = phase_correlation(p_small, small_n, min_shift=1.5)
                if bq_n >= QUALITY_MIN:                                              # the belt runs on: a repeated frame, not a stop
                    skipped["repeated frame"] += 1
                else:
                    keep(pending[0], pending[1], pending[2], pending[3])
                    cam_seen.append(pending[4])
                pending = None
            if want and prev_luma is not None:
                examined += 1
                (prev_small, s), (small, _) = small_luma(prev_luma), small_luma(luma)
                bx, by, bq = phase_correlation(prev_small, small, min_shift=1.5)       # the belt, or anything else that moves
                sx, sy, q = phase_correlation(prev_small, small, min_shift=0.0, max_shift=1.45)   # what stands still
                belt_moves = bq >= QUALITY_MIN
                standing = not belt_moves and q >= STOP_QUALITY
                speed = float(np.hypot(bx, by) / s) if belt_moves else 0.0
                travel += 0.5 * (speed + speed_prev) * args.every                    # between two looks the speed is taken to change evenly
                speed_prev = speed
                if belt_moves:
                    moved += (abs(bx), abs(by))
                if args.stopped:
                    if belt_moves:
                        why = "belt moving"
                    elif not standing:
                        why = "unclear"
                    else:
                        cam = camera_shift(prev_luma, luma)
                        if cam > SHARP_PX:
                            why = "camera moved"
                        else:
                            thumb = thumbnail(luma, roi)
                            if any(correlation(t, thumb) >= SAME_SCENE for t in thumbs):
                                why = "same stop"
                else:
                    if args.moving and not belt_moves:
                        why = "belt stopped" if standing else "unclear"
                    elif args.steady is not None:
                        if q < max(QUALITY_MIN, 0.2 * bq):                             # the static background was not found near its old place
                            why = "camera motion unknown"
                        elif float(np.hypot(sx, sy) / s) > args.steady:
                            why = "camera moved"
            elif want:                                                               # the very first frame has nothing before it
                why = "first"
            prev_luma = luma
        if want and not why:
            if args.stopped:
                pending = (i, frame.copy(), luma, travel, cam)                       # kept once the next frame shows the belt still too
            else:
                keep(i, frame, luma if test else None, travel)
        elif want and why in skipped:
            skipped[why] += 1
        i += 1
        if time.perf_counter() - t_note >= PROGRESS_S:
            t_note = time.perf_counter()
            print(f"frame {i}" + (f" of {total}" if total > 0 else "") + f": {len(saved)} saved", file=sys.stderr, flush=True)
    cap.release()

    def frames(k: int) -> str:
        return f"{k} frame{'s' if k != 1 else ''}"

    n_test, n_between = 0, 0
    if args.holdout and len(saved) >= 2:
        n_test = max(1, len(saved) // args.holdout)
        first = len(saved) - n_test                                                  # index of the first test frame
        if test:
            # two frames share objects unless the conveyor travelled more than a frame length in between
            along_y = moved[1] >= moved[0]                                            # the belt runs along the rows' direction
            x0, y0, x1, y1 = roi if roi is not None else (0, 0, width, height)
            length = (y1 - y0) if along_y else (x1 - x0)
            while n_between < first and travel_at[first] - travel_at[first - 1 - n_between] < CLEAR_TRAVEL * length:
                n_between += 1
        if n_between >= first:                                                       # nothing would be left to train on
            n_test = n_between = 0
            print(f"no hold-out split was made: between the saved frames the conveyor travelled less than {CLEAR_TRAVEL:g} frame lengths "
                  "(as estimated from the frames looked at), so frames on either side of any split would show the same objects. "
                  "Let the conveyor run longer between stops, look at more frames (--every 5), or extract test material from "
                  "another recording into its own folder.")
        else:
            held.mkdir(parents=True, exist_ok=True)
            for p in saved[first:]:
                p.replace(held / p.name)
            if n_between:
                between.mkdir(parents=True, exist_ok=True)
                for p in saved[first - n_between : first]:
                    p.replace(between / p.name)
    left = ", ".join(f"{n} {k}" for k, n in skipped.items() if n)
    n_train = len(saved) - n_test - n_between
    where = f"{frames(n_train)} to {out}" + (f" and the last {n_test} to {held}" if n_test else "")
    print(f"saved {where}" + (f" (left out: {left})" if left else ""))
    if n_between:
        print(f"{frames(n_between)} before the test frames moved to {between}: the conveyor had travelled less than {CLEAR_TRAVEL:g} frame "
              "lengths between them and the first test frame, so they may show the same objects. Use them for neither training nor testing.")
    if n_test and not test:
        print("the split is by time only: without --stopped or --moving the belt's travel is not measured, and frames next to the split "
              "may show the same objects.")
    if args.holdout and len(saved) < 2:
        print("too few frames to hold any out for testing.")
    elif n_test == 1:
        print("only one frame is held out: tools/evaluate.py will give its score without a standard error. More stops, or a smaller --holdout, give more.")
    if cam_seen:
        print(f"camera displacement at the saved standing frames: {min(cam_seen):.2f} to {max(cam_seen):.2f} px since the frame before "
              f"(under {SHARP_PX:g} px counts as still).")
    if not finished and len(saved) >= args.max:
        print(f"stopped after {frames(args.max)} (--max) at frame {i}; the video was not read to its end.")
    if test and examined == 0:
        print(f"no frame could be compared with the frame before it: the video has only {i} frame{'s' if i != 1 else ''}, fewer than --every "
              f"({args.every}) needs. Use a smaller --every.")
    elif args.stopped and not saved:
        print("no sharp frame found: at the frames looked at, the conveyor never stood still with the camera at rest.")
    if args.steady is not None and skipped["camera motion unknown"] and not saved:
        print("--steady left nothing: the static background could not be followed. With a fixed camera, run without --steady.")


if __name__ == "__main__":
    main()
