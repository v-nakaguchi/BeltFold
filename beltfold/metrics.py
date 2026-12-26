"""Evaluation: image fidelity plus the geometry that grading actually consumes."""
from __future__ import annotations

import numpy as np

__all__ = ["psnr", "ssim", "edge_error_along_belt", "textured_object_mask", "TEXTURE_FLOOR"]


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """PSNR in dB for images in [0, 1]. `mask` [H, W] restricts the average to selected pixels."""
    err = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() == 0:
            return float("nan")
        err = err[m]
    mse = float(err.mean())
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM on RGB in [0, 1] with the standard 11x11 Gaussian window."""
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, channel_axis=-1, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


TEXTURE_FLOOR = 0.2      # least gradient energy across the belt (Sobel on gamma luma, RMS over 17 px) that counts as object texture


def textured_object_mask(bgr: np.ndarray, size: float, belt_axis: str, floor: float = TEXTURE_FLOOR) -> np.ndarray:
    """[H, W] bool: areas with strong texture across the belt, such as speckled shells, without rods, gaps and background.

    Scores restricted to this mask say what a restoration does to the conveyed objects themselves; on a
    rod or slat conveyor most of a frame is structure and background. The gradient energy across the
    belt (which motion blur along the belt leaves alone) is thresholded at half its 99th percentile,
    but never below `floor`, then closed, opened and stripped of small components. Frames are first
    reduced so that an object is about 70 px long (they are never enlarged).

    The floor keeps a frame without objects from being marked: rough rods reached 0.22 to 0.25 at the
    99th percentile on the test line, speckled eggs 0.44 to 0.55, so that the threshold on frames with
    eggs was 0.22 to 0.28. It is a property of that footage. On other objects, look at the mask before
    relying on scores computed with it (tools/evaluate.py --save draws its outline).

    Args:
        bgr: [H, W, 3] uint8 frame as OpenCV reads it; size: rough size of one object (px);
        belt_axis: "x" or "y", the image axis the belt runs along; floor: see above (0 switches it off).
    """
    import cv2

    y = (bgr.astype(np.float32) / 255.0) @ np.array([0.114, 0.587, 0.299], np.float32)
    s = max(1.0, float(size) / 70.0)
    ys = cv2.resize(y, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) if s > 1 else y
    dx, dy = (1, 0) if belt_axis == "y" else (0, 1)                       # derivative across the belt
    g = cv2.Sobel(cv2.GaussianBlur(ys, (0, 0), 1.0), cv2.CV_32F, dx, dy, ksize=3)
    e = np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (17, 17)), 0.0))        # float rounding can leave tiny negatives
    m = (e > max(0.5 * float(np.percentile(e, 99)), float(floor))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if area > 900 and h > 30 and w > 30:
            out[lab == i] = 1
    if s > 1:
        out = cv2.resize(out, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_NEAREST)
    return out.astype(bool)


def _object_score(img: np.ndarray, belt_rgb: np.ndarray, scale: float) -> np.ndarray:
    """Soft object-ness in [0, 1]: colour distance from the belt, normalised by the object's own distance."""
    d = np.linalg.norm(img - belt_rgb[None, None, :], axis=-1)
    return np.clip(d / max(scale, 1e-3), 0.0, 1.0)


def edge_error_along_belt(
    img: np.ndarray, sharp: np.ndarray, mask: np.ndarray, lam: np.ndarray, margin: int = 20, min_rows: int = 6
) -> list[float]:
    """Silhouette error along the belt axis, the quantity that biases size and shape descriptors.

    For every isolated object, the object is segmented in `img` by its colour distance from the belt
    (half-maximum threshold, so the test does not depend on a trained segmenter), and the positions of
    its leading and trailing edges are compared row by row with the true silhouette.

    Args:
        img: image under test [H, W, 3]; sharp: ground truth [H, W, 3]; mask: true alpha [H, W];
        lam: per-pixel blur multiplier [H, W] (0 marks static rails, which are excluded).
    Returns:
        list of mean absolute edge errors in pixels, one per usable object.
    """
    import cv2

    H, W = mask.shape
    obj = (mask > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(obj, connectivity=8)
    belt_sel = (cv2.dilate(obj, np.ones((1, 2 * margin + 1), np.uint8)) == 0) & (lam > 0.5)
    if belt_sel.sum() < 50:
        return []
    belt_rgb = np.median(sharp[belt_sel], axis=0)
    errors: list[float] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 150 or x - margin < 0 or x + w + margin > W:
            continue                                                  # touches the frame edge along the belt
        comp = labels == i
        window = np.zeros_like(comp)
        window[y : y + h, x - margin : x + w + margin] = True
        if (obj.astype(bool) & window & ~comp).any():
            continue                                                  # another object is too close
        scale = float(np.median(np.linalg.norm(sharp[comp] - belt_rgb[None, :], axis=-1)))
        if scale < 0.15:
            continue                                                  # object too similar to the belt
        score = _object_score(img, belt_rgb, scale)
        row_err = []
        for r in range(y, y + h):
            cols = np.flatnonzero(comp[r])
            if cols.size < 8:
                continue
            x0, x1 = cols[0], cols[-1]
            seg = score[r, x - margin : x + w + margin] > 0.5
            est = np.flatnonzero(seg)
            if est.size == 0:
                row_err.append(float(x1 - x0))
                continue
            e0, e1 = est[0] + x - margin, est[-1] + x - margin
            row_err.append(0.5 * (abs(int(e0) - int(x0)) + abs(int(e1) - int(x1))))
        if len(row_err) >= min_rows:
            errors.append(float(np.mean(row_err)))
    return errors
