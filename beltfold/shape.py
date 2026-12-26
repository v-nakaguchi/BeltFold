"""Egg silhouettes and shape descriptors: what the grading task reads off a frame.

A deblurring stage has to earn its place on the task, and for egg grading the task is the shape of the
silhouette: its length and width, the shape index (width over length) and the asymmetry between the
blunt and the pointed end. This module provides

    egg_silhouettes   a fixed classical segmenter for bright ovoid objects on a rod conveyor (no training,
                      no learned parameters), so that frames restored by different methods are judged by
                      the same instrument;
    load_segmenter,   your own instance segmenter instead (a file defining `segment(bgr)`, see
    eggs_from_instances   tools/segmenter_template.py), judged on the outline it draws;
    describe          the descriptors of one silhouette, including the elliptic Fourier coefficients;
    compare           the errors of the silhouettes found in a test frame against those of the sharp frame.

The segmenter: the rods are uniform along their length, so a long median filter along the rods gives the
background; what differs from it by more than a threshold is a candidate; streaks along the rods are
removed by an opening across them, holes (the dark speckles of the shell) are filled, and each remaining
blob is kept if it is large, convex (eggs are) and not too elongated; its convex hull is the silhouette.
Eggs that touch each other or the frame edge are left out. It is a proxy for an instance segmenter, chosen
for being transparent; its parameters were set on 1080p frames with eggs of about 170 px.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

__all__ = ["Egg", "Segmenter", "egg_silhouettes", "eggs_from_mask", "eggs_from_instances", "load_segmenter", "describe",
           "elliptic_fourier", "match", "match_indices", "compare", "boundary_scores", "masks_from_labelme", "ramp_extent_bias"]

Segmenter = Callable[[np.ndarray], list[np.ndarray]]        # BGR uint8 frame -> one [H, W] bool mask per egg


def load_segmenter(path: str | Path, settings: dict[str, object] | None = None) -> Segmenter:
    """Import your own instance segmenter: a Python file that defines `segment(bgr) -> list of [H, W] bool masks`
    (a filled-in copy of tools/segmenter_template.py). The module is executed once, so a model loaded at its top
    level is loaded once per run. `settings` overrides module-level constants of the file (its upper-case
    settings, such as HALF or MODE) before the first call."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"segmenter file not found: {p}")
    spec = importlib.util.spec_from_file_location(f"beltfold_segmenter_{p.stem}", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "segment", None)
    if not callable(fn):
        raise AttributeError(f"{p} defines no function segment(bgr)")
    for k, v in (settings or {}).items():
        if not hasattr(mod, k):
            raise AttributeError(f"{p} has no setting {k}")
        setattr(mod, k, v)
    return fn


def _median_along(img: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Running median of odd length k along one axis of a [H, W] image, edges extended (no SciPy needed)."""
    pad = [(0, 0), (0, 0)]
    pad[axis] = (k // 2, k // 2)
    padded = np.pad(img, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=axis)              # [H, W, k] view, no copy
    return np.median(win, axis=-1).astype(img.dtype, copy=False)


@dataclass
class Egg:
    contour: np.ndarray                         # [N, 2] int32 (x, y) points of the silhouette (convex hull)
    mask: np.ndarray                            # [H, W] bool, the filled silhouette
    centroid: tuple[float, float]               # (x, y)
    area: float
    descriptors: dict[str, float] = field(default_factory=dict)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    flood = m.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return m | cv2.bitwise_not(flood)


def egg_silhouettes(bgr: np.ndarray, belt_axis: str, size: float = 150.0, threshold: float = 30.0,
                    area_range: tuple[float, float] = (0.5, 1.8), min_solidity: float = 0.93, min_aspect: float = 0.6,
                    colour_weight: float = 3.0) -> list[Egg]:
    """Silhouettes of the eggs in a frame (BGR uint8), as `Egg` records with their descriptors.

    Args:
        belt_axis: "x" or "y", the image axis the belt moves along; the rods run across it.
        size: rough length of an egg in px (sets every kernel and the area range).
        threshold: distance from the rod background in CIELAB (L, and a, b weighted by `colour_weight`) that
            marks a candidate pixel; shells of any colour differ from rusty rods mostly in a and b.
        area_range: accepted silhouette area as a share of a size x 0.78 size ellipse.
        min_solidity, min_aspect: convexity and width/length limits that reject touching eggs and rods.
    """
    s = size / 150.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    red = max(1.0, 4.0 * s)
    small = cv2.resize(lab, None, fx=1 / red, fy=1 / red, interpolation=cv2.INTER_AREA) if red > 1 else lab
    k = int(round(3.2 * size / red)) | 1                                              # a median much longer than an egg
    axis = 1 if belt_axis == "y" else 0                                              # the rods run across the belt
    bg_small = np.stack([_median_along(small[..., i], k, axis) for i in range(3)], axis=-1)
    bg = cv2.resize(bg_small, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR) if red > 1 else bg_small
    d = lab - bg
    dist = np.sqrt(d[..., 0] ** 2 + (colour_weight * d[..., 1]) ** 2 + (colour_weight * d[..., 2]) ** 2)
    m = (dist > threshold).astype(np.uint8) * 255
    streak = max(int(round(15 * s)), 3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((streak, 1) if belt_axis == "y" else (1, streak), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(31 * s) | 1,) * 2))
    m = _fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(41 * s) | 1,) * 2))
    return eggs_from_mask(m > 0, belt_axis, size, area_range, min_solidity, min_aspect)


def eggs_from_mask(mask: np.ndarray, belt_axis: str, size: float = 150.0, area_range: tuple[float, float] = (0.5, 1.8),
                   min_solidity: float = 0.93, min_aspect: float = 0.6) -> list[Egg]:
    """The eggs in a binary map [H, W]: each connected component that is large, convex and not too elongated,
    and does not touch the frame edge, as its convex hull. The rules of `egg_silhouettes`, applied to a map
    from any source (the occupancy head of a network, say), so that silhouettes are judged alike."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ref_area = np.pi / 4 * size * 0.78 * size
    H, W = mask.shape
    eggs: list[Egg] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not area_range[0] * ref_area <= area <= area_range[1] * ref_area:
            continue
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:                                  # touches the frame edge
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 5:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        (_, _), (a, b), _ = cv2.fitEllipse(c)
        if hull_area <= 0 or area / hull_area < min_solidity or min(a, b) / max(a, b) < min_aspect:
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [hull], 1)
        mom = cv2.moments(m, binaryImage=True)
        egg = Egg(hull.reshape(-1, 2).astype(np.int32), m.astype(bool), (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]),
                  float(mom["m00"]))
        egg.descriptors = describe(egg.mask, belt_axis)
        eggs.append(egg)
    return eggs


def eggs_from_instances(masks: list[np.ndarray], belt_axis: str, size: float = 150.0,
                        area_range: tuple[float, float] = (0.3, 2.5), keep_edge: bool = False) -> list[Egg]:
    """`Egg` records from the instance masks of any segmenter (one [H, W] bool or 0/1 array per egg), the contour
    as the segmenter drew it: no convex hull, no shape test, so that a learned segmenter is judged on its own
    outline. Each mask is reduced to its largest connected component with holes filled (a stray speck would
    otherwise widen the extents); masks whose area is far from an egg's, and masks that touch the frame edge
    (a cut egg) unless `keep_edge`, are dropped."""
    ref_area = np.pi / 4 * size * 0.78 * size
    eggs: list[Egg] = []
    for raw in masks:
        m = np.asarray(raw)
        if m.ndim != 2:
            raise ValueError(f"an instance mask must be [H, W], got shape {m.shape}")
        m8 = (m > 0).astype(np.uint8) if m.dtype != np.bool_ else m.astype(np.uint8)
        H, W = m8.shape
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m8)
        if n < 2:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m8 = _fill_holes((lab == i).astype(np.uint8) * 255)
        x, y, w, h = (int(v) for v in stats[i][:4])
        area = int(np.count_nonzero(m8))
        if not area_range[0] * ref_area <= area <= area_range[1] * ref_area:
            continue
        if not keep_edge and (x <= 0 or y <= 0 or x + w >= W or y + h >= H):
            continue
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 5:
            continue
        mask = m8 > 0
        mom = cv2.moments(m8, binaryImage=True)
        egg = Egg(c.reshape(-1, 2).astype(np.int32), mask, (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]), float(area))
        egg.descriptors = describe(mask, belt_axis)
        eggs.append(egg)
    return eggs


def elliptic_fourier(contour: np.ndarray, harmonics: int = 8) -> np.ndarray:
    """Normalised elliptic Fourier coefficients of a closed contour [N, 2] (Kuhl and Giardina 1982): [harmonics, 4].

    Normalised for size, rotation and starting point by the first harmonic, so the first row is close to
    (1, 0, 0, b) with b the first-harmonic minor axis over the major axis."""
    pts = contour.astype(np.float64)
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)                      # [N, 2] steps, closing the contour
    dt = np.hypot(d[:, 0], d[:, 1])
    keep = dt > 0
    d, dt = d[keep], dt[keep]
    t = np.concatenate([[0.0], np.cumsum(dt)])
    T = t[-1]
    coef = np.zeros((harmonics, 4))
    for n in range(1, harmonics + 1):
        w = 2 * np.pi * n / T
        c1, c2 = np.cos(w * t[1:]) - np.cos(w * t[:-1]), np.sin(w * t[1:]) - np.sin(w * t[:-1])
        f = T / (2 * np.pi ** 2 * n ** 2)
        coef[n - 1] = [f * np.sum(d[:, 0] / dt * c1), f * np.sum(d[:, 0] / dt * c2),
                       f * np.sum(d[:, 1] / dt * c1), f * np.sum(d[:, 1] / dt * c2)]
    a1, b1, c1_, d1 = coef[0]
    theta = 0.5 * np.arctan2(2 * (a1 * b1 + c1_ * d1), a1 ** 2 + c1_ ** 2 - b1 ** 2 - d1 ** 2)   # starting point
    for n in range(harmonics):
        m = np.array([[np.cos((n + 1) * theta), -np.sin((n + 1) * theta)], [np.sin((n + 1) * theta), np.cos((n + 1) * theta)]])
        coef[n] = (coef[n].reshape(2, 2) @ m).reshape(4)
    a1, b1, c1_, d1 = coef[0]
    psi = np.arctan2(c1_, a1)                                           # rotation
    rot = np.array([[np.cos(psi), np.sin(psi)], [-np.sin(psi), np.cos(psi)]])
    for n in range(harmonics):
        coef[n] = (rot @ coef[n].reshape(2, 2)).reshape(4)
    scale = np.hypot(coef[0, 0], coef[0, 2])
    return coef / scale


def describe(mask: np.ndarray, belt_axis: str) -> dict[str, float]:
    """Shape descriptors of a silhouette [H, W] bool.

    length, width: extents along the principal axes (px); shape_index: width / length; asymmetry: how far
    the widest cross-section sits from the middle of the length, as a share of the length (0 for an ellipse,
    about 0.1 to 0.2 for an egg); extent_along, extent_across: extents along and across the belt (px), the
    pair that motion blur biases; efd: the normalised elliptic Fourier coefficients (flattened)."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    val, vec = np.linalg.eigh(cov)
    major, minor = vec[:, 1], vec[:, 0]
    u = (pts - c) @ major
    v = (pts - c) @ minor
    length = float(u.max() - u.min() + 1)
    width = float(v.max() - v.min() + 1)
    # width profile along the major axis: where is the egg widest?
    bins = np.clip(((u - u.min()) / length * 20).astype(int), 0, 19)
    prof = np.array([v[bins == i].max() - v[bins == i].min() + 1 if np.any(bins == i) else 0.0 for i in range(20)])
    u_max = (np.argmax(prof) + 0.5) / 20 - 0.5
    asym = abs(u_max)
    ext_x, ext_y = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
    along, across = (ext_y, ext_x) if belt_axis == "y" else (ext_x, ext_y)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    efd = elliptic_fourier(max(cnts, key=cv2.contourArea).reshape(-1, 2))
    return {"length": length, "width": width, "shape_index": width / length, "asymmetry": float(asym),
            "extent_along": along, "extent_across": across, "area": float(len(xs)), "efd": efd.reshape(-1).tolist()}


def match_indices(truth: list[Egg], test: list[Egg], max_dist: float = 40.0) -> list[tuple[int, int]]:
    """(truth index, test index) of the pairs whose centroids lie within max_dist px, one test egg per truth egg."""
    pairs, used = [], set()
    for i, a in enumerate(truth):
        best, bd = None, max_dist
        for j, b in enumerate(test):
            d = float(np.hypot(a.centroid[0] - b.centroid[0], a.centroid[1] - b.centroid[1]))
            if d < bd and j not in used:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return pairs


def match(truth: list[Egg], test: list[Egg], max_dist: float = 40.0) -> list[tuple[Egg, Egg]]:
    """Pairs of (truth egg, test egg) whose centroids lie within max_dist px, one test egg per truth egg."""
    return [(truth[i], test[j]) for i, j in match_indices(truth, test, max_dist)]


def _boundary_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance (px) between the contours of two masks, symmetric."""
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    ea = a & ~cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    eb = b & ~cv2.erode(b.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return float(0.5 * (db[ea].mean() + da[eb].mean()))


def _contour_pixels(m: np.ndarray) -> np.ndarray:
    """The pixels of a mask that touch its outside (4-connected inner contour)."""
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def boundary_scores(a: np.ndarray, b: np.ndarray, tol: float) -> tuple[float, float]:
    """(Boundary IoU, boundary F-score) of mask `b` against mask `a` [H, W] bool within a tolerance of `tol` px.

    Boundary IoU (Cheng et al., CVPR 2021): the IoU of the two bands of width `tol` inside the outlines, so
    that interior pixels, which any segmenter gets right, do not hide errors at the edge. Boundary F-score
    (Perazzi et al., CVPR 2016): the precision and recall of the contour pixels of `b` and `a` matched within
    `tol` px of each other, combined as 2PR / (P + R). Both are 1 for identical masks."""
    d = max(int(round(tol)), 1)
    k = np.ones((2 * d + 1, 2 * d + 1), np.uint8)                                   # erosion by d px, as the reference implementation
    band_a = a & ~cv2.erode(np.pad(a, d).astype(np.uint8), k).astype(bool)[d:-d, d:-d]
    band_b = b & ~cv2.erode(np.pad(b, d).astype(np.uint8), k).astype(bool)[d:-d, d:-d]
    union = (band_a | band_b).sum()
    biou = float((band_a & band_b).sum() / union) if union else 1.0
    ca, cb = _contour_pixels(a), _contour_pixels(b)
    if not ca.any() or not cb.any():
        return biou, 0.0
    da = cv2.distanceTransform((~ca).astype(np.uint8), cv2.DIST_L2, 5)             # distance to the contour of a
    db = cv2.distanceTransform((~cb).astype(np.uint8), cv2.DIST_L2, 5)
    precision = float((da[cb] <= tol).mean())
    recall = float((db[ca] <= tol).mean())
    f = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return biou, f


def compare(truth: list[Egg], test: list[Egg], max_dist: float = 40.0, boundary_tol: tuple[float, ...] = (),
            pairs: list[tuple[Egg, Egg]] | None = None) -> dict[str, list[float]]:
    """Per-egg errors of the silhouettes of a test frame against the sharp frame's.

    Returns lists (one value per matched egg): iou, boundary_px (mean contour distance), the signed errors
    of extent_along, extent_across, length, width (px), shape_index and asymmetry, efd_rms (root mean
    square difference of the normalised elliptic Fourier coefficients), area_pct (signed area error in per
    cent), and the counts found / matched. For every tolerance in `boundary_tol` (px) also biou_<t>px and
    bf_<t>px, the Boundary IoU and boundary F-score of `boundary_scores`. `pairs` (from `match`) skips the
    matching."""
    pairs = match(truth, test, max_dist) if pairs is None else pairs
    keys = ["iou", "boundary_px", "extent_along", "extent_across", "length", "width", "shape_index", "asymmetry", "efd_rms", "area_pct"]
    keys += [f"{k}_{t:g}px" for t in boundary_tol for k in ("biou", "bf")]
    out: dict[str, list[float]] = {k: [] for k in keys}
    for a, b in pairs:
        inter, union = (a.mask & b.mask).sum(), (a.mask | b.mask).sum()
        out["iou"].append(float(inter / max(union, 1)))
        out["boundary_px"].append(_boundary_distance(a.mask, b.mask))
        for k in ("extent_along", "extent_across", "length", "width", "shape_index", "asymmetry"):
            out[k].append(float(b.descriptors[k] - a.descriptors[k]))
        ea, eb = np.array(a.descriptors["efd"]), np.array(b.descriptors["efd"])
        out["efd_rms"].append(float(np.sqrt(np.mean((ea - eb) ** 2))))
        out["area_pct"].append(float(100.0 * (b.area - a.area) / max(a.area, 1.0)))
        for t in boundary_tol:
            biou, bf = boundary_scores(a.mask, b.mask, t)
            out[f"biou_{t:g}px"].append(biou)
            out[f"bf_{t:g}px"].append(bf)
    out["found"] = [float(len(test))]
    out["matched"] = [float(len(pairs))]
    out["truth"] = [float(len(truth))]
    return out


def masks_from_labelme(path: str | Path, frame_hw: tuple[int, int], roi: tuple[int, int, int, int] | None = None,
                       labels: set[str] | None = None) -> list[np.ndarray]:
    """One [H, W] bool mask per outline in a labelme JSON file (polygons, rectangles, circles and AI masks; shapes
    that share a group_id are one instance). `frame_hw` is the size of the frame the file describes; `roi`
    (x0, y0, x1, y1) crops the masks as the scorers crop the frame; `labels` keeps only those labels.

    Polygons are rasterised as labelme itself does it (the filled polygon plus its outline pixels). A
    polygon and a pixel mask of the same egg differ by about half a pixel at the edge whatever the
    convention, so compare the rows of a table against these outlines with each other, not with zero."""
    import base64
    import json
    js = json.loads(Path(path).read_text(encoding="utf-8"))
    H0 = int(js.get("imageHeight") or frame_hw[0])
    W0 = int(js.get("imageWidth") or frame_hw[1])
    if (H0, W0) != tuple(frame_hw):
        raise ValueError(f"{path}: outlines are for a {W0}x{H0} image, the frame is {frame_hw[1]}x{frame_hw[0]}")
    groups: dict[object, np.ndarray] = {}
    for i, s in enumerate(js.get("shapes", [])):
        if labels and str(s.get("label", "")).strip() not in labels:
            continue
        kind = s.get("shape_type", "polygon")
        pts = np.asarray(s.get("points", []), np.float64).reshape(-1, 2)
        m = np.zeros((H0, W0), np.uint8)
        if kind == "polygon" and len(pts) >= 3:
            poly = [np.round(pts * 16).astype(np.int32)]                                              # 1/16 px vertices
            cv2.fillPoly(m, poly, 255, lineType=cv2.LINE_8, shift=4)
            cv2.polylines(m, poly, True, 255, 1, lineType=cv2.LINE_8, shift=4)                        # labelme's own rasterisation: fill plus outline
        elif kind == "rectangle" and len(pts) == 2:
            (x0, y0), (x1, y1) = np.round(pts).astype(int)
            m[min(y0, y1):max(y0, y1), min(x0, x1):max(x0, x1)] = 255
        elif kind == "circle" and len(pts) == 2:
            r = float(np.hypot(*(pts[1] - pts[0])))
            cv2.circle(m, tuple(np.round(pts[0] * 16).astype(int)), int(round(r * 16)), 255, -1, lineType=cv2.LINE_8, shift=4)
        elif kind == "mask" and s.get("mask") and len(pts) == 2:
            png = cv2.imdecode(np.frombuffer(base64.b64decode(s["mask"]), np.uint8), cv2.IMREAD_UNCHANGED)
            if png is None:
                continue
            x0, y0 = (int(round(v)) for v in pts.min(0))
            h, w = png.shape[:2]
            y1, x1 = min(y0 + h, H0), min(x0 + w, W0)
            m[y0:y1, x0:x1] = np.where(png[: y1 - y0, : x1 - x0] > 0, 255, 0)
        else:
            continue
        key = (str(s.get("label", "")), s.get("group_id")) if s.get("group_id") is not None else ("", f"shape{i}")
        groups[key] = groups[key] | (m > 0) if key in groups else (m > 0)
    out = []
    for m in groups.values():
        if roi is not None:
            m = m[roi[1]:roi[3], roi[0]:roi[2]]
        if m.any():
            out.append(np.ascontiguousarray(m))
    return out


def ramp_extent_bias(ell: float, coverage_at_threshold: float) -> float:
    """Predicted bias of a silhouette's extent along the belt (px) under a box blur of length `ell`.

    A silhouette blurred by a box becomes an occupancy ramp of width ell at each end along the belt. A
    segmenter that marks a pixel from occupancy c0 onwards places each end (c0 - 0.5) ell inside the true
    edge for c0 > 0.5 and outside for c0 < 0.5, so the extent changes by (1 - 2 c0) ell. The ends of a
    convex object are narrower than its middle, which adds a loss of the tips that this formula omits."""
    return (1.0 - 2.0 * coverage_at_threshold) * ell
