"""What the live path measures over a whole video: the belt shift of every frame and every reading of the duty cycle.

    python tools/audit_stream.py --video tools/video_grade_cima_20min.mp4 --roi 0 0 1640 1080 --belt-axis y --out experiments/results/rev1/audit_v2.json

(One line.) Nothing is restored. The script walks through the video as tools/infer_video.py does without --duty and
writes down what that loop knows at every frame:

    the belt shift since the frame before (phase correlation on the frame reduced to 640 px, on the device when there
    is one), its quality, the shift across the belt axis, and the time stamp of the frame as the decoder reports it;
    every reading of the blur length on the conveyed objects, on the schedule of tools/infer_video.py (frames of
    steady motion, five frames apart until the duty cycle is known, then every --remeasure frames): the blur read,
    its confidence, the number of windows, the shift of that frame, and the duty cycle the loop holds after it;
    a cold start every --cold-start frames: a second copy of the same rule that knows nothing begins there and runs
    until it has a duty cycle, so that the start-up rule (three readings within 20 % of their median, or five
    readings) is tried many times along the recording and not once;
    every --sample-th frame with belt motion: the shift measured separately in --bands bands of the frame along the
    belt (an oblique view moves faster in the image at one end than at the other) and the displacement of what
    stands still (the camera's own movement);
    from the container, without decoding: the duration of every frame of the video track (its 'stts' table) and the
    names and plain values of its tags, the location left out.

From these the questions about the live path can be answered afterwards without the video: how often a reading was
unusable, how often the start-up rule needed more than three readings and what it then settled on, how steady the
duty cycle is over the recording, which frames have no measured shift while the belt runs (a repeated frame), which
have a shift far from their neighbours (an irregular frame interval) and whether the container's time stamps show
it, what blur length the rule of tools/infer_video.py (blur_shift) tells for each of them, and how many frames are
restored, passed through, or outside the range the canonical resampling reaches. The summary printed at the end
gives the main counts; everything is in the JSON file.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beltfold.estimators import QUALITY_MIN, belt_layer_mask, estimate_blur_length_xref, object_mask, phase_correlation  # noqa: E402
from beltfold.gpu_shift import GpuShift  # noqa: E402
from beltfold.imfile import check_roi  # noqa: E402
from infer_video import (DUTY_AGREE, DUTY_FIRST, DUTY_GAP, DUTY_GAP_MAX, DUTY_KEEP, DUTY_SPREAD, LUMA_BGR, STEADY, blur_shift,  # noqa: E402
                         reduced_linear)

PRIVATE = ("location", "xyz", "gps")                         # tags whose values are not copied


# ---------------------------------------------------------------------------------------------------- the container
def _atoms(f, start: int, end: int):
    """(type, payload offset, payload size) of the atoms of an MP4 or MOV file between two offsets."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        hdr = 8
        if size == 1:
            ext = f.read(8)
            if len(ext) < 8:
                return
            size, hdr = struct.unpack(">Q", ext)[0], 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            return
        yield kind, pos + hdr, size - hdr
        pos += size


def _child(f, span: tuple[int, int] | None, kind: bytes) -> tuple[int, int] | None:
    if span is None:
        return None
    for k, o, n in _atoms(f, span[0], span[0] + span[1]):
        if k == kind:
            return o, n
    return None


def _read(f, span: tuple[int, int], limit: int = 1 << 26) -> bytes:
    f.seek(span[0])
    return f.read(min(span[1], limit))


def _tags(f, span: tuple[int, int]) -> dict:
    """Keys and plain values of a 'meta' atom in the key / item-list form phones write; private ones by name only."""
    first = _read(f, (span[0], min(span[1], 16)))
    if first[4:8] not in (b"hdlr", b"keys", b"ilst") and first[8:12] in (b"hdlr", b"keys", b"ilst"):
        span = (span[0] + 4, span[1] - 4)                     # a full box: version and flags come first
    keys_at, ilst_at = _child(f, span, b"keys"), _child(f, span, b"ilst")
    if keys_at is None or ilst_at is None:
        return {}
    kb = _read(f, keys_at)
    names, pos = [], 8
    for _ in range(struct.unpack(">I", kb[4:8])[0]):
        if pos + 8 > len(kb):
            break
        size = struct.unpack(">I", kb[pos : pos + 4])[0]
        if size < 8:
            break
        names.append(kb[pos + 8 : pos + size].decode("utf-8", "replace"))
        pos += size
    out: dict = {}
    for k, o, n in _atoms(f, ilst_at[0], ilst_at[0] + ilst_at[1]):
        i = struct.unpack(">I", k)[0]
        name = names[i - 1] if 1 <= i <= len(names) else f"item {i}"
        data = _child(f, (o, n), b"data")
        if data is None:
            continue
        if any(p in name.lower() for p in PRIVATE):
            out[name] = "(not copied)"
            continue
        d = _read(f, data, 4096)
        code, val = struct.unpack(">I", d[:4])[0] & 0xFFFFFF, d[8:]
        if code == 1:
            out[name] = val.decode("utf-8", "replace")[:200]
        elif code == 23 and len(val) >= 4:
            out[name] = float(struct.unpack(">f", val[:4])[0])
        elif code == 24 and len(val) >= 8:
            out[name] = float(struct.unpack(">d", val[:8])[0])
        elif code in (21, 22) and 1 <= len(val) <= 8:
            out[name] = int.from_bytes(val, "big", signed=code == 21)
        else:
            out[name] = f"({len(val)} bytes, type {code})"
    return out


def container_info(path: str) -> dict:
    """The timing of the video track as the container's index holds it, and its tags. Works on MP4 and MOV files;
    anything else, or a file it cannot follow, gives {"error": ...} and the audit goes on without it."""
    out: dict = {"file_bytes": os.path.getsize(path)}
    try:
        with open(path, "rb") as f:
            moov = next(((o, n) for k, o, n in _atoms(f, 0, out["file_bytes"]) if k == b"moov"), None)
            if moov is None:
                return {**out, "error": "no moov atom (not an MP4 or MOV file)"}
            tags: dict = {}
            other: list[str] = []
            for k, o, n in _atoms(f, moov[0], moov[0] + moov[1]):
                if k == b"meta":
                    tags.update(_tags(f, (o, n)))
                elif k == b"udta":
                    for k2, o2, n2 in _atoms(f, o, o + n):
                        if k2 == b"meta":
                            tags.update(_tags(f, (o2, n2)))
                        else:
                            other.append(k2.decode("latin-1"))
                elif k == b"trak" and "timescale" not in out:
                    mdia = _child(f, (o, n), b"mdia")
                    hdlr = _child(f, mdia, b"hdlr")
                    if hdlr is None or _read(f, hdlr, 12)[8:12] != b"vide":
                        continue
                    mdhd = _read(f, _child(f, mdia, b"mdhd"), 64)
                    out["timescale"] = int(struct.unpack(">I", mdhd[20:24] if mdhd[0] == 1 else mdhd[12:16])[0])
                    stbl = _child(f, _child(f, mdia, b"minf"), b"stbl")
                    stts = _read(f, _child(f, stbl, b"stts"))
                    cnt = struct.unpack(">I", stts[4:8])[0]
                    ent = np.frombuffer(stts, dtype=">u4", count=2 * cnt, offset=8).reshape(-1, 2).astype(np.int64)
                    delta = np.repeat(ent[:, 1], ent[:, 0])                          # [frames] duration of every sample, in ticks
                    pts = np.concatenate([[0], np.cumsum(delta)[:-1]])
                    ctts_at = _child(f, stbl, b"ctts")
                    if ctts_at is not None:                                           # frames stored out of presentation order
                        ctts = _read(f, ctts_at)
                        c = np.frombuffer(ctts, dtype=">i4" if ctts[0] == 1 else ">u4", count=2 * struct.unpack(">I", ctts[4:8])[0], offset=8)
                        c = c.reshape(-1, 2).astype(np.int64)
                        off = np.repeat(c[:, 1], c[:, 0])
                        if len(off) == len(pts):
                            pts = np.sort(pts + off)
                            out["reordered_frames"] = True
                    out["samples"] = int(len(delta))
                    out["interval_ticks"] = [int(v) for v in np.diff(pts)]            # [frames - 1] between consecutive frames as shown
            out["tags"], out["other_user_data_atoms"] = tags, sorted(set(other))
            if "interval_ticks" in out and len(out["interval_ticks"]):
                iv = np.asarray(out["interval_ticks"], np.float64)
                med = float(np.median(iv))
                out["interval_ms_median"] = 1000.0 * med / out["timescale"]
                ratio = np.round(iv / med, 1)
                vals, counts = np.unique(ratio, return_counts=True)
                out["interval_over_median_counts"] = {f"{v:g}": int(c) for v, c in zip(vals, counts)}
    except Exception as e:                                                             # noqa: BLE001 - the audit does not depend on it
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


# ---------------------------------------------------------------------------------------------------- the duty rule
class DutyRule:
    """The rule of tools/infer_video.py that establishes the duty cycle from blur readings and then keeps it up."""

    def __init__(self, remeasure: int, start: int = 0) -> None:
        self.remeasure, self.start = remeasure, start
        self.duty: float | None = None
        self.samples: list[float] = []
        self.next_try, self.gap, self.tries = start, DUTY_GAP, 0
        self.how: str | None = None
        self.known_at: int | None = None
        self.first_steady: int | None = None

    def wants(self, n: int, steady: bool) -> bool:
        if steady and self.first_steady is None:
            self.first_steady = n
        return steady and n >= self.next_try

    def take(self, n: int, blur: float, conf: float, shift: float) -> dict:
        """One reading (blur px, confidence) on frame n, whose shift is `shift` px; returns what the rule made of it."""
        self.tries += 1
        usable = bool(conf >= 0.4 and blur > 0)
        rec: dict = {"usable": usable, "known_before": self.duty is not None}
        if usable:
            sample = float(np.clip(blur / abs(shift), 0.02, 1.0))
            self.samples = (self.samples + [sample])[-DUTY_KEEP:]
            med = float(np.median(self.samples))
            agreed = len(self.samples) >= DUTY_AGREE and max(abs(v - med) for v in self.samples) <= DUTY_SPREAD * med
            rec.update({"duty_sample": round(sample, 4), "kept": len(self.samples), "agreed": bool(agreed)})
            if len(self.samples) >= DUTY_FIRST or agreed:
                if self.duty is None:
                    self.how, self.known_at = ("agreement" if agreed else "five readings"), n
                    rec["established"] = self.how
                self.duty = med
            self.gap = DUTY_GAP
        else:
            self.gap = min(2 * self.gap, DUTY_GAP_MAX)                 # no objects in view, or no clear reading: try less often
        self.next_try = n + (self.remeasure if self.duty is not None else self.gap)
        rec["duty_after"] = None if self.duty is None else round(self.duty, 4)
        return rec

    def trial(self, offset: int) -> dict:
        """The outcome of a cold start, for the list of trials."""
        return {"start": offset + self.start, "first_steady_frame": None if self.first_steady is None else offset + self.first_steady,
                "known_at": None if self.known_at is None else offset + self.known_at, "how": self.how, "attempts": self.tries,
                "usable": len(self.samples), "value": None if self.duty is None else round(self.duty, 4),
                "samples": [round(v, 4) for v in self.samples]}


def pct(v: np.ndarray, q: list[float]) -> list[float]:
    return [float(x) for x in np.percentile(v, q)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None)
    ap.add_argument("--belt-axis", choices=["x", "y"], default="y")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0: the whole video)")
    ap.add_argument("--remeasure", type=int, default=150, help="frames between duty readings once the duty cycle is known (as tools/infer_video.py)")
    ap.add_argument("--cold-start", type=int, default=1000, metavar="N", help="begin a cold start of the duty rule every N frames (0: none)")
    ap.add_argument("--min-blur", type=float, default=2.0, help="as tools/infer_video.py: frames with less blur are passed through")
    ap.add_argument("--l-star", type=float, default=6.0, help="canonical blur length of the network (px)")
    ap.add_argument("--max-upscale", type=float, default=3.0, help="limit of the canonical resampling factor (beltfold.kinematics)")
    ap.add_argument("--warm", type=float, nargs=2, default=[2.0, 12.0], metavar=("LO", "HI"), help="blur lengths whose shapes are prepared before the first frame (px)")
    ap.add_argument("--sample", type=int, default=15, help="every N-th moving frame: shift per band and displacement of the static layer (0: none)")
    ap.add_argument("--bands", type=int, default=4, help="bands of the frame along the belt for the per-band shift")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device(args.device)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    roi = check_roi(args.roi, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    gshift = GpuShift(dev) if dev.type == "cuda" else None
    ax = 1 if args.belt_axis == "x" else 0                                          # array axis of the belt
    info = container_info(args.video)
    if "error" in info:
        print(f"container: {info['error']}", flush=True)
    else:
        print(f"container: {info.get('samples')} frames in the video track, median interval {info.get('interval_ms_median', float('nan')):.3f} ms; "
              f"intervals over the median: {info.get('interval_over_median_counts')}; tags: {info.get('tags')}", flush=True)

    shift: list[float | None] = []                                                  # signed shift along the belt (px of the frame), None if none measured
    quality: list[float] = []
    cross: list[float] = []
    stamp: list[float] = []                                                         # time stamp of every frame (ms), as the decoder reports it
    readings: list[dict] = []
    trials: list[dict] = []
    samples: list[dict] = []
    main_rule = DutyRule(args.remeasure)
    cold: DutyRule | None = None
    recent: list[float] = []
    prev_small, prev_view = None, None
    n, n_moving, n_measured, red = 0, 0, 0, 1.0
    t0 = time.perf_counter()
    t_note = t0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and n >= args.max_frames):
            break
        stamp.append(round(float(cap.get(cv2.CAP_PROP_POS_MSEC)), 2))
        view = frame if roi is None else frame[roi[1] : roi[3], roi[0] : roi[2]]
        small, s = reduced_linear(view)
        red = s
        if gshift is not None:
            pc = gshift(small, min_shift=1.0)
        else:
            pc = phase_correlation(prev_small, small, min_shift=1.0) if prev_small is not None else None
        d_now, q_now, c_now = None, 0.0, 0.0
        if pc is not None:
            dx, dy, q = pc
            d, d_other = ((dx, dy) if args.belt_axis == "x" else (dy, dx))
            d, d_other = d / s, d_other / s
            q_now, c_now = float(q), float(d_other)
            if q >= QUALITY_MIN and abs(d) > 1.0:
                d_now = float(d)
        shift.append(None if d_now is None else round(d_now, 3))
        quality.append(round(q_now, 2))
        cross.append(round(c_now, 3))
        recent = (recent + [abs(d_now)])[-3:] if d_now is not None else []
        steady = len(recent) == 3 and max(recent) - min(recent) <= STEADY * float(np.median(recent))

        # ---- cold starts: a rule that knows nothing begins every --cold-start frames
        if args.cold_start > 0 and n > 0 and n % args.cold_start == 0:
            if cold is not None:
                trials.append(cold.trial(args.start))
            cold = DutyRule(args.remeasure, start=n)

        # ---- the duty readings, on the schedule of tools/infer_video.py (one measurement serves both rules)
        want_main = main_rule.wants(n, steady) and prev_view is not None
        want_cold = cold is not None and cold.duty is None and cold.wants(n, steady) and prev_view is not None
        if want_main or want_cold:
            luma_prev = (prev_view.astype(np.float32) / 255.0) @ LUMA_BGR
            luma = (view.astype(np.float32) / 255.0) @ LUMA_BGR
            vec = (d_now, 0.0) if ax == 1 else (0.0, d_now)
            belt, _ = belt_layer_mask(luma_prev, luma, vec)
            objects = object_mask(belt, belt_axis=ax, bar=0)
            objects = np.ascontiguousarray(objects if ax == 1 else objects.T)
            gray = luma ** 2.2
            ell_m, conf, diag = estimate_blur_length_xref(np.ascontiguousarray(gray if ax == 1 else gray.T), mask=objects)
            n_patches = int(diag.get("n_patches", 0))
            conf = float(conf) if n_patches >= 6 else 0.0
            n_measured += 1
            base = {"frame": args.start + n, "blur_px": round(float(ell_m), 3), "conf": round(conf, 3), "windows": n_patches,
                    "shift_px": round(abs(d_now), 3)}
            for key in ("ell_spectral", "ell_edge"):
                v = diag.get(key, float("nan"))
                base[key.replace("ell_", "") + "_px"] = round(float(v), 3) if v is not None and np.isfinite(v) else None
            if want_main:
                was_known = main_rule.duty is not None
                rec = {**base, **main_rule.take(n, float(ell_m), conf, abs(d_now))}
                readings.append(rec)
                if not was_known and main_rule.duty is not None:
                    print(f"frame {args.start + n}: duty cycle {main_rule.duty:.3f} known from {len(main_rule.samples)} readings ({main_rule.how})", flush=True)
            if want_cold:
                cold.take(n, float(ell_m), conf, abs(d_now))

        # ---- every --sample-th moving frame: the shift per band along the belt and the static layer
        if d_now is not None:
            n_moving += 1
            if args.sample > 0 and n_moving % args.sample == 0 and prev_small is not None:
                L = small.shape[0] if ax == 0 else small.shape[1]
                edges = np.linspace(0, L, args.bands + 1).astype(int)
                per_band = []
                for a, b in zip(edges[:-1], edges[1:]):
                    pa = prev_small[a:b] if ax == 0 else prev_small[:, a:b]
                    pb = small[a:b] if ax == 0 else small[:, a:b]
                    bx, by, bq = phase_correlation(np.ascontiguousarray(pa), np.ascontiguousarray(pb), min_shift=1.0)
                    bd = (by if ax == 0 else bx) / s
                    per_band.append(round(float(bd), 3) if bq >= QUALITY_MIN and abs(bd) > 1.0 else None)
                sx, sy, sq = phase_correlation(prev_small, small, min_shift=0.0, max_shift=1.45)
                samples.append({"frame": args.start + n, "shift_px": round(d_now, 3), "bands_px": per_band,
                                "static_along_px": round(float((sy if ax == 0 else sx) / s), 3), "static_across_px": round(float((sx if ax == 0 else sy) / s), 3),
                                "static_quality": round(float(sq), 2)})
        prev_small, prev_view = small, view
        n += 1
        if time.perf_counter() - t_note >= 20.0:
            t_note = time.perf_counter()
            print(f"frame {args.start + n} of {n_total}: {n_moving} with belt motion, {len(readings)} readings, {len(trials)} cold starts finished", flush=True)
    cap.release()
    if cold is not None:
        trials.append(cold.trial(args.start))
    if n == 0:
        sys.exit("no frame could be read")

    # ---- summary: what the rule of tools/infer_video.py tells for every frame, with the duty cycle of the whole recording
    usable = [r for r in readings if r["usable"]]
    d_all = np.array([r["duty_sample"] for r in usable]) if usable else np.zeros(0)
    d_final = float(np.median(d_all)) if len(d_all) else None
    S = np.array([np.nan if v is None else abs(v) for v in shift])
    moving = ~np.isnan(S)
    told = np.full(len(S), np.nan)
    rec3: list[float] = []
    for i in range(len(S)):
        rec3 = (rec3 + [float(S[i])])[-3:] if moving[i] else []
        if moving[i] and d_final is not None:
            told[i] = d_final * blur_shift(rec3)
    run_med = float(np.nanmedian(S)) if moving.any() else float("nan")
    full = moving & (S >= 0.85 * run_med)                                            # the belt at its running speed
    # a frame without a measured shift between two frames with one: a repeated frame of a running belt
    lone_still = [i for i in range(1, len(S) - 1) if not moving[i] and moving[i - 1] and moving[i + 1]]
    # shifts far from the median of their neighbours while the belt runs at full speed on both sides
    odd = []
    for i in range(2, len(S) - 2):
        nb = [S[i - 2], S[i - 1], S[i + 1], S[i + 2]]
        if moving[i] and not np.isnan(nb).any() and min(nb) >= 0.85 * run_med:
            m = float(np.median(nb))
            if abs(S[i] - m) > 0.25 * m:
                odd.append(i)
    lo_cap, hi_cap = args.l_star / args.max_upscale, args.l_star * args.max_upscale
    summary: dict = {"frames": n, "fps": fps, "with_belt_motion": int(moving.sum()), "running_shift_px_median": run_med,
                     "running_shift_px_p05_p95": pct(S[full], [5, 95]) if full.any() else None,
                     "blur_measurements_made": n_measured, "readings": len(readings), "readings_usable": len(usable),
                     "duty_median": d_final, "duty_p05_p95": pct(d_all, [5, 95]) if len(d_all) else None,
                     "duty_min_max": [float(d_all.min()), float(d_all.max())] if len(d_all) else None,
                     "first_known": next((r["frame"] for r in readings if r.get("established")), None),
                     "first_known_how": next((r["established"] for r in readings if r.get("established")), None),
                     "repeated_frames_in_a_running_belt": len(lone_still), "odd_shifts_at_full_speed": len(odd)}
    held = np.array([r["duty_after"] for r in readings if r["duty_after"] is not None])
    if len(held) and d_final:
        summary["duty_held_min_max"] = [float(held.min()), float(held.max())]       # the running median the loop works with
        summary["duty_held_more_than_10_pct_from_the_median"] = int((np.abs(held - d_final) > 0.10 * d_final).sum())
    if len(d_all) >= 3 and d_final:
        summary["readings_more_than_10_pct_from_the_median"] = int((np.abs(d_all - d_final) > 0.10 * d_final).sum())
        summary["readings_more_than_20_pct_from_the_median"] = int((np.abs(d_all - d_final) > DUTY_SPREAD * d_final).sum())
    ended = [t for t in trials if t["known_at"] is not None]
    if trials:
        summary["cold_starts"] = len(trials)
        summary["cold_starts_established"] = len(ended)
        summary["cold_starts_by_agreement_of_three"] = sum(t["how"] == "agreement" and t["usable"] == DUTY_AGREE for t in ended)
        summary["cold_starts_by_agreement_of_four"] = sum(t["how"] == "agreement" and t["usable"] > DUTY_AGREE for t in ended)
        summary["cold_starts_by_five_readings"] = sum(t["how"] == "five readings" for t in ended)
        if ended and d_final:
            v = np.array([t["value"] for t in ended])
            summary["cold_start_value_min_max"] = [float(v.min()), float(v.max())]
            summary["cold_start_value_more_than_10_pct_from_the_median"] = int((np.abs(v - d_final) > 0.10 * d_final).sum())
            summary["cold_start_value_more_than_20_pct_from_the_median"] = int((np.abs(v - d_final) > 0.20 * d_final).sum())
            wait = np.array([t["known_at"] - t["first_steady_frame"] for t in ended if t["first_steady_frame"] is not None])
            if len(wait):
                summary["cold_start_frames_from_steady_motion_median_max"] = [float(np.median(wait)), float(wait.max())]
    if d_final is not None:
        t = told[moving]
        summary.update({"told_blur_px_at_full_speed_median": float(np.nanmedian(told[full])) if full.any() else None,
                        "moving_frames_passed_through_under_min_blur": int((t < args.min_blur).sum()),
                        "moving_frames_restored": int((t >= args.min_blur).sum()),
                        "restored_outside_the_prepared_shapes": int(((t >= args.min_blur) & ((t < args.warm[0]) | (t > args.warm[1]))).sum()),
                        "restored_beyond_the_resampling_limit": int(((t >= args.min_blur) & ((t < lo_cap) | (t > hi_cap))).sum()),
                        "told_more_than_25_pct_above_the_full_speed_blur": int((t > 1.25 * d_final * run_med).sum()),
                        "told_px_at_odd_shifts": [round(float(told[i]), 2) for i in odd[:200]],
                        "told_px_after_repeated_frames": [round(float(told[i + 1]), 2) for i in lone_still[:200] if i + 1 < len(told) and not np.isnan(told[i + 1])]})
    if odd and len(stamp) == len(S):                                                 # do the time stamps show the odd intervals?
        dt = np.diff(np.asarray(stamp, np.float64), prepend=np.nan)
        dt_med = float(np.nanmedian(dt))
        if dt_med > 0:
            summary["frame_interval_ms_median"] = dt_med
            summary["odd_shifts_with_an_odd_time_stamp_interval"] = int(sum(abs(dt[i] - dt_med) > 0.25 * dt_med for i in odd))
            summary["odd_time_stamp_intervals_in_all"] = int((np.abs(dt[1:] - dt_med) > 0.25 * dt_med).sum())
    if samples:
        B = np.array([[np.nan if v is None else abs(v) for v in smp["bands_px"]] for smp in samples], np.float64)
        okb = ~np.isnan(B).any(axis=1) & np.array([abs(smp["shift_px"]) >= 0.85 * run_med for smp in samples])
        if okb.sum() >= 5:
            summary["band_shift_px_median"] = [float(v) for v in np.median(B[okb], axis=0)]
            summary["band_shift_last_over_first"] = float(np.median(B[okb][:, -1] / B[okb][:, 0]))
            summary["band_samples"] = int(okb.sum())
        # the static layer is searched within 1.45 px of zero on the reduced frame: only frames whose belt moved clearly more count
        st = np.array([[smp["static_along_px"], smp["static_across_px"]] for smp in samples
                       if smp["static_quality"] >= QUALITY_MIN and abs(smp["shift_px"]) * red >= 3.0])
        if len(st):
            summary["static_layer_px_abs_median_along_across"] = [float(v) for v in np.median(np.abs(st), axis=0)]
            summary["static_layer_px_abs_p95_along_across"] = [float(v) for v in np.percentile(np.abs(st), 95, axis=0)]
            summary["static_samples"] = int(len(st))
    out = {"video": args.video, "roi": list(roi) if roi is not None else None, "belt_axis": args.belt_axis, "start": args.start,
           "reduction": red, "remeasure": args.remeasure, "cold_start_every": args.cold_start,
           "rule": {"agree": DUTY_AGREE, "spread": DUTY_SPREAD, "first": DUTY_FIRST, "keep": DUTY_KEEP, "gap": DUTY_GAP, "gap_max": DUTY_GAP_MAX,
                    "steady": STEADY, "quality_min": QUALITY_MIN, "min_shift_reduced_px": 1.0},
           "summary": summary, "container": info, "readings": readings, "cold_starts": trials, "samples": samples,
           "odd_shift_frames": [args.start + i for i in odd], "repeated_frames": [args.start + i for i in lone_still],
           "shift": shift, "quality": quality, "cross": cross, "stamp_ms": stamp}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"\n{n} frames in {time.perf_counter() - t0:.0f} s; {int(moving.sum())} with belt motion (running shift {run_med:.2f} px per frame)")
    print(f"duty readings: {len(readings)} taken, {len(usable)} usable" + (f"; duty cycle median {d_final:.3f}, {d_all.min():.3f} to {d_all.max():.3f}" if len(d_all) else ""))
    for k, v in summary.items():
        if k not in ("frames", "fps", "with_belt_motion", "running_shift_px_median", "readings", "readings_usable", "duty_median", "duty_min_max",
                     "told_px_at_odd_shifts", "told_px_after_repeated_frames"):
            print(f"  {k.replace('_', ' ')}: {v}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
