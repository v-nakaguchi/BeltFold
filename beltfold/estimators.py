"""Kinematic measurements from the video itself, in NumPy (no PyTorch import; OpenCV, when installed,
computes the Fourier transforms of the phase correlation several times faster).

Three quantities describe the degradation of a conveyor video completely (up to object height):

    S    displacement of the belt between consecutive frames (px / frame), from phase correlation;
    ell  blur length (px), the distance travelled during one exposure;
    d    exposure duty cycle, d = ell / S = exposure_time * fps, a camera constant in (0, 1].

S follows the belt speed frame by frame; d changes only when the camera changes its exposure. Tracking
d and multiplying by the current S therefore gives a blur length that is both responsive and stable.

Two blur-length estimators are provided, because they fail in opposite situations:

    estimate_blur_length_xref   "cross-axis referencing": motion blurs the image along the belt only, so
                                the across-belt direction of the same objects is a reference for what the
                                scene and the camera look like without motion. Works for short blur
                                (2 px and up), on compressed phone video and on rod, slat and roller
                                conveyors (structure that is uniform across the belt is screened out),
                                but needs objects with texture in both directions.
    estimate_blur_length        "spectral-null fitting": finds the nulls of the box blur in the spectrum
                                along the belt. Needs at least two nulls inside the usable band (blur of
                                about 5 px or more) and is fooled by periodic structure along the belt
                                (roller or rod conveyors, mesh belts).

`belt_layer_mask` separates what moves with the belt from what is static, from two consecutive frames,
so that the blur is measured on what moves with the belt only.
"""
from __future__ import annotations

import functools

import numpy as np

from .boxmath import box_mtf

try:
    import cv2 as _cv2
except ImportError:                                 # NumPy alone is enough, only slower
    _cv2 = None

QUALITY_MIN = 15.0          # phase-correlation quality below this is indistinguishable from noise
ROD_MAX = 0.18              # a window more uniform across the belt than this is conveyor structure, not an object

__all__ = [
    "QUALITY_MIN", "ROD_MAX",
    "phase_correlation", "motion_layers", "layer_masks", "belt_layer_mask", "open_along", "close_along", "object_mask",
    "estimate_blur_length", "estimate_blur_length_xref", "along_belt_excess", "KinematicsTracker",
]


def _hann2d(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h), np.hanning(w))


@functools.lru_cache(maxsize=8)
def _hann2d_f32(h: int, w: int) -> np.ndarray:
    win = _hann2d(h, w).astype(np.float32)
    win.setflags(write=False)
    return win


def _smooth_size(n: int) -> int:
    """The largest length <= n whose prime factors are all 7 or less (the FFT is several times faster there)."""
    for m in range(n, max(n - 64, 1), -1):
        k = m
        for f in (2, 3, 5, 7):
            while k % f == 0:
                k //= f
        if k == 1:
            return m
    return n


def _fft_crop(a: np.ndarray) -> np.ndarray:
    """Central crop of a 2-D array to FFT-friendly lengths (a 1080-row frame stays whole; 421 rows become 420)."""
    H, W = a.shape
    h, w = _smooth_size(H), _smooth_size(W)
    y0, x0 = (H - h) // 2, (W - w) // 2
    return a[y0 : y0 + h, x0 : x0 + w]


def _fft2(z: np.ndarray, inverse: bool = False) -> np.ndarray:
    """2-D discrete Fourier transform of a complex64 array [H, W] (the inverse scaled by 1 / (H W), as
    np.fft.ifft2). OpenCV's when it is installed: on a 420 x 640 frame about ten times faster than NumPy's."""
    if _cv2 is None:
        return (np.fft.ifft2(z) if inverse else np.fft.fft2(z)).astype(np.complex64, copy=False)
    z = np.ascontiguousarray(z, np.complex64)
    pairs = z.view(np.float32).reshape(z.shape + (2,))           # [H, W, 2]: real and imaginary parts, no copy
    flags = _cv2.DFT_COMPLEX_OUTPUT | (_cv2.DFT_INVERSE | _cv2.DFT_SCALE if inverse else 0)
    return _cv2.dft(pairs, flags=flags).view(np.complex64)[..., 0]


def _correlation_surface(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """Phase-correlation surface of two grey frames, zero shift at the centre. [H, W] float32.

    Computed in single precision; the frames should have FFT-friendly sizes (see `_fft_crop`)."""
    H, W = prev.shape
    win = _hann2d_f32(H, W)

    def prep(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float32)
        z = np.empty(a.shape, np.complex64)
        z.real = np.gradient(a, axis=1)                # edges, not illumination, carry the motion
        z.imag = np.gradient(a, axis=0)
        z *= win
        return _fft2(z)

    F1, F2 = prep(prev), prep(curr)
    R = np.conj(F1) * F2
    R /= np.abs(R) + 1e-9
    return np.fft.fftshift(np.abs(_fft2(R, inverse=True))).astype(np.float32)


@functools.lru_cache(maxsize=8)
def _centre_distance(h: int, w: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(yy - h // 2, xx - w // 2).astype(np.float32)
    d.setflags(write=False)
    return d


def _local_maxima(r: np.ndarray) -> np.ndarray:
    """True where r is at least as large as its 8 neighbours (the surface wraps around)."""
    p = np.pad(r, 1, mode="wrap")
    H, W = r.shape
    out = np.ones(r.shape, bool)
    for sy in (0, 1, 2):
        for sx in (0, 1, 2):
            if sy != 1 or sx != 1:
                out &= r >= p[sy : sy + H, sx : sx + W]
    return out


def _refine_peak(r: np.ndarray, py: int, px: int) -> tuple[float, float]:
    """Sub-pixel peak position by a parabola through the three samples around (py, px), per axis."""
    H, W = r.shape

    def parabola(m1: float, c: float, p1: float) -> float:
        den = m1 - 2.0 * c + p1
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))

    sx = parabola(r[py, (px - 1) % W], r[py, px], r[py, (px + 1) % W])
    sy = parabola(r[(py - 1) % H, px], r[py, px], r[(py + 1) % H, px])
    return px + sx, py + sy


def phase_correlation(
    prev: np.ndarray, curr: np.ndarray, min_shift: float = 1.5, max_shift: float | None = None
) -> tuple[float, float, float]:
    """Dominant translation between two grey frames, ignoring static content.

    Args:
        prev, curr: [H, W] float arrays (any scale).
        min_shift: shifts shorter than this are suppressed, so rails and the machine frame (which do
            not move) cannot win over the belt. Pass 0 together with a small `max_shift` to measure
            the static layer instead (camera shake).
        max_shift: optional upper bound on the shift magnitude in px.
    Returns:
        (dx, dy, quality): content of `prev` appears displaced by (dx, dy) in `curr`; quality is the
        correlation peak divided by the surface standard deviation. Two unrelated noise frames score
        10 to 13, so treat `QUALITY_MIN` (15) as the least that means anything; real conveyor frames
        score 50 to 300. (0, 0, 0) is returned when the search region holds no peak at all.

    A structure that repeats along the belt (rods, rollers, mesh) is ambiguous by whole periods. The
    objects on the belt normally break the tie; `motion_layers` lists the competing peaks.
    """
    layers = motion_layers(prev, curr, n=1, min_shift=min_shift, max_shift=max_shift)
    return layers[0]


def motion_layers(
    prev: np.ndarray, curr: np.ndarray, n: int = 3, min_shift: float = 0.0, max_shift: float | None = None,
    exclusion: float = 3.0,
) -> list[tuple[float, float, float]]:
    """The `n` strongest translations between two grey frames, strongest first.

    A conveyor scene is often several rigid layers: the belt with its objects, the static machine
    frame, and sometimes a second moving layer (the return run of a rod conveyor seen through the top
    run moves the opposite way). Each layer gives its own peak on the correlation surface.

    Args:
        exclusion: radius (px) cleared around every accepted peak before the next one is searched.
    Returns:
        list of (dx, dy, quality), as in `phase_correlation`.
    """
    prev, curr = _fft_crop(np.asarray(prev)), _fft_crop(np.asarray(curr))
    H, W = prev.shape
    r = _correlation_surface(prev, curr)
    cy, cx = H // 2, W // 2
    dist = _centre_distance(H, W)
    valid = dist >= min_shift
    if max_shift is not None:
        valid &= dist <= max_shift
    # Only local maxima of the whole surface are candidates. Without this, the flank of a strong peak
    # just outside the search region (the static peak when searching for the belt, or the reverse)
    # would be taken for a peak of its own.
    rm = np.where(valid & _local_maxima(r), r, 0.0)
    sd = float(r.std(dtype=np.float64)) + 1e-12
    out: list[tuple[float, float, float]] = []
    for _ in range(max(n, 1)):
        py, px = np.unravel_index(int(np.argmax(rm)), rm.shape)
        peak = float(rm[py, px])
        if peak <= 0.0:
            break
        fx, fy = _refine_peak(r, int(py), int(px))
        out.append((fx - cx, fy - cy, peak / sd))
        if n > 1:
            yy, xx = np.ogrid[:H, :W]
            rm[np.hypot(yy - py, xx - px) <= exclusion] = 0.0
    if not out:
        out.append((0.0, 0.0, 0.0))
    return out


# ------------------------------------------------------------------------------------- layer separation
def _shift2d(a: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate `a` by (dx, dy) px with bilinear interpolation and edge replication: out(p) = a(p - d)."""
    H, W = a.shape
    ix, iy = int(np.floor(dx)), int(np.floor(dy))
    fx, fy = dx - ix, dy - iy
    pad = max(abs(ix), abs(iy)) + 2
    ap = np.pad(a, pad, mode="edge")

    def take(sy: int, sx: int) -> np.ndarray:                     # a(p - (sx, sy))
        return ap[pad - sy : pad - sy + H, pad - sx : pad - sx + W]

    return ((1 - fy) * ((1 - fx) * take(iy, ix) + fx * take(iy, ix + 1))
            + fy * ((1 - fx) * take(iy + 1, ix) + fx * take(iy + 1, ix + 1)))


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over a k x k window centred on each pixel (edge replication), via an integral image."""
    r0, r1 = k // 2, k - k // 2 - 1
    ap = np.pad(a.astype(np.float64), ((r0 + 1, r1), (r0 + 1, r1)), mode="edge")
    ii = ap.cumsum(0).cumsum(1)
    H, W = a.shape
    return (ii[k : k + H, k : k + W] - ii[:H, k : k + W] - ii[k : k + H, :W] + ii[:H, :W]) / (k * k)


def layer_masks(
    prev: np.ndarray, curr: np.ndarray, shifts: list[tuple[float, float]], block: int = 16, ratio: float = 0.5,
    min_err: float | None = None,
) -> list[np.ndarray]:
    """Assign the pixels of `curr` to rigid motion layers, given each layer's shift from `prev` to `curr`.

    `prev` is warped by every candidate shift; a pixel belongs to the layer whose warp predicts `curr`
    best, provided it is at least `1 / ratio` times better than the runner-up (mean absolute error over
    a `block` x `block` window). Flat regions, where all predictions are equally good, belong to none.
    The share of the frame a layer wins is also the test of whether a correlation peak is a real
    layer: side lobes of a periodic structure win almost nothing.

    Args:
        prev, curr: [H, W] grey frames, same scale (gamma-encoded frames separate best).
        shifts: (dx, dy) per layer, e.g. from `motion_layers`.
        min_err: error (in grey units) the runner-up must exceed; default 2 % of the frame's
            99th-percentile brightness.
    Returns:
        one boolean [H, W] mask per shift, in the coordinates of `curr`.
    """
    if len(shifts) < 2:
        raise ValueError("layer_masks compares layers with each other and needs at least two shifts")
    prev = prev.astype(np.float64)
    curr = curr.astype(np.float64)
    if min_err is None:
        min_err = 0.02 * float(np.percentile(curr, 99))
    err = np.stack([_box_mean(np.abs(curr - _shift2d(prev, dx, dy)), block) for dx, dy in shifts])
    order = np.sort(err, axis=0)
    clear = (order[0] < ratio * order[1]) & (order[1] > min_err)
    best = np.argmin(err, axis=0)
    return [(best == i) & clear for i in range(len(shifts))]


def belt_layer_mask(
    prev: np.ndarray, curr: np.ndarray, shift: tuple[float, float], static_shift: tuple[float, float] = (0.0, 0.0),
    block: int = 16, ratio: float = 0.5, min_err: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Which pixels of `curr` move with the belt, and which are static, from two consecutive frames.

    Two-layer case of `layer_masks`.

    Args:
        shift: (dx, dy) of the belt layer from `prev` to `curr`, from `phase_correlation`.
        static_shift: (dx, dy) of the static layer, non-zero for a hand-held or vibrating camera.
    Returns:
        (belt, static): boolean [H, W] masks in the coordinates of `curr`.
    """
    belt, static = layer_masks(prev, curr, [shift, static_shift], block=block, ratio=ratio, min_err=min_err)
    return belt, static


def open_along(mask: np.ndarray, length: int, axis: int) -> np.ndarray:
    """Binary opening with a line of `length` px along `axis`: removes parts thinner than `length`.

    With `axis` set to the belt direction this deletes rods, rollers and slats (thin along the belt)
    from a belt-layer mask and keeps the conveyed objects.
    """
    mask = np.asarray(mask) != 0                               # accept 0/1 and 0/255 masks alike
    if length <= 1:
        return mask.copy()
    m = np.moveaxis(mask.astype(np.int32), axis, -1)
    n = m.shape[-1]
    r0, r1 = length // 2, length - length // 2 - 1
    c = np.concatenate([np.zeros(m.shape[:-1] + (1,), np.int32), np.pad(m, [(0, 0)] * (m.ndim - 1) + [(r0, r1)]).cumsum(-1)], -1)
    eroded = ((c[..., length:] - c[..., :-length]) == length).astype(np.int32)        # all ones in the window
    c = np.concatenate([np.zeros(m.shape[:-1] + (1,), np.int32), np.pad(eroded, [(0, 0)] * (m.ndim - 1) + [(r1, r0)]).cumsum(-1)], -1)
    opened = (c[..., length:] - c[..., :-length]) > 0                                   # dilate back (reflected window)
    return np.moveaxis(opened[..., :n], -1, axis)


def estimate_blur_length(
    gray_linear: np.ndarray,
    lmin: float = 4.5,
    lmax: float = 48.0,
    step: float = 0.1,
    floors: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
    floor_slopes: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
) -> tuple[float, float, dict]:
    """Blur length along x from the spectral nulls of a box blur ("spectral-null fitting").

    The row-averaged power spectrum of a box-blurred, noisy image is S(f) K_ell(f)^2 + N(f): the scene
    spectrum times the squared box response, which has nulls at multiples of 1 / ell, plus noise. In
    log form this is a smooth scene term plus log(K_ell(f)^2 + n(f)), where n = N / S rises with
    frequency because scene spectra fall. For every candidate length the smooth term
    (a + b log f + c f + e f^2, which also absorbs lens and codec roll-off) is fitted by least squares,
    n(f) = n0 (f / 0.1)^g is searched on a small grid, and the residual is scored. The answer is the
    deepest interior minimum of that score; a minimum at the edge of the search range is not accepted,
    because a very short box is indistinguishable from generic low-pass filtering.

    Args:
        gray_linear: [H, W] luminance in linear light (gamma-decode video frames first), belt along x.
        lmin, lmax: search range in px. Lengths below about 4.5 px put fewer than two nulls inside the
            usable band and cannot be measured this way. Pass lmax = S (the inter-frame shift): the
            exposure cannot be longer than the frame period.
    Returns:
        (ell, confidence, diagnostics). confidence in [0, 1] is the fraction of spectral variance the
        blur model explains beyond the smooth fit; it is 0 when no interior minimum exists.
    """
    H, W = gray_linear.shape
    x = gray_linear.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    P = (np.abs(np.fft.rfft(x * np.hanning(W)[None, :], axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(W)
    sel = (f >= max(0.6 / lmax, 2.0 / W)) & (f <= 0.45)
    f, y = f[sel], np.log(P[sel] + 1e-20)

    A0 = np.stack([np.ones_like(f), np.log(f), f, f * f], axis=1)      # smooth scene / lens / codec spectrum
    Q, _ = np.linalg.qr(A0)
    proj = np.eye(len(f)) - Q @ Q.T
    yp = proj @ y
    base = float(yp @ yp)

    lengths = np.arange(lmin, lmax + 1e-9, step)
    floor_shapes = np.stack([n0 * (f / 0.1) ** g for n0 in floors for g in floor_slopes])      # [F, n_freq]
    curve = np.empty(len(lengths))
    for i, L in enumerate(lengths):
        K2 = box_mtf(float(L), f) ** 2
        T = np.log(K2[None, :] + floor_shapes) @ proj                                           # [F, n_freq]
        curve[i] = ((yp[None, :] - T) ** 2).sum(axis=1).min()
    diag = {"freqs": f, "log_power": y, "lengths": lengths, "rss": curve, "rss_no_blur": base}

    interior = np.flatnonzero((curve[1:-1] < curve[:-2]) & (curve[1:-1] <= curve[2:])) + 1      # local minima
    if interior.size == 0:
        return float(lengths[int(np.argmin(curve))]), 0.0, diag
    i_best = int(interior[np.argmin(curve[interior])])
    ell = float(lengths[i_best])
    m1, c0, p1 = curve[i_best - 1], curve[i_best], curve[i_best + 1]
    den = m1 - 2.0 * c0 + p1
    if den > 1e-12:
        ell += float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5)) * step
    conf = float(np.clip(1.0 - curve[i_best] / max(base, 1e-12), 0.0, 1.0))
    return ell, conf, diag


def close_along(mask: np.ndarray, length: int, axis: int) -> np.ndarray:
    """Binary closing with a line of `length` px along `axis`: fills gaps narrower than `length`."""
    mask = np.asarray(mask) != 0
    if length <= 1:
        return mask.copy()
    pad = [(0, 0)] * mask.ndim
    pad[axis] = (length, length)                               # background beyond the frame: a gap at the border stays open
    m = np.pad(mask, pad, mode="constant", constant_values=False)
    out = ~open_along(~m, length, axis)
    sl = [slice(None)] * mask.ndim
    sl[axis] = slice(length, -length)
    return out[tuple(sl)]


def object_mask(belt: np.ndarray, belt_axis: int, bar: int = 41, gap: int = 25) -> np.ndarray:
    """Conveyed objects inside a belt-layer mask: drop what is thinner than `bar` px along the belt
    (rods, rollers, slats), then fill gaps narrower than `gap` px in both directions (the block test
    leaves holes on smooth parts of an object).

    Args:
        belt: [H, W] bool from `belt_layer_mask`.
        belt_axis: array axis along which the belt moves (0 for a belt along y, 1 for a belt along x).
    """
    belt = np.asarray(belt) != 0
    m = open_along(belt, bar, belt_axis) if bar > 1 else belt.copy()
    if gap > 1:
        m = close_along(close_along(m, gap, 1 - belt_axis), gap, belt_axis)
    return m


# --------------------------------------------------------------------- blur length, cross-axis referencing
_XREF_BANDS = tuple((round(0.04 + 0.02 * i, 2), round(0.06 + 0.02 * i, 2)) for i in range(8))     # cycles / px
_XREF_GRID = np.arange(-7.0, 7.001, 0.25)                 # positions (px) at which edge profiles are resampled
_XREF_HALF = 10                                           # half-length (px) of the raw edge profiles
_XREF_SECTOR = 30.0                                       # half-angle (deg) of the two frequency sectors
_XREF_MIN_WINDOW = 32                                     # smallest analysis window (px) on any pyramid level
_XREF_RMS_OK = 0.3                                        # spectral fit residual (log units) up to which a fit counts in full
_XREF_FLOOR = 0.05                                        # along / across power ratios below this are indistinguishable


def _sep_filter(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """Correlate `a` with the odd-length 1-D kernel `k` along `axis` (edge replication)."""
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode="edge")
    out = np.zeros_like(a, dtype=np.float64)
    n = a.shape[axis]
    for i, w in enumerate(k):
        out += w * (ap[i : i + n, :] if axis == 0 else ap[:, i : i + n])
    return out


def _window_spectra(img: np.ndarray, centres: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Power spectra and rodness of the n x n windows centred at `centres` ([K, 2] as (y, x)); belt along x.

    Each window is divided by its mean and a quadratic surface is removed (objects are curved and
    shaded). Its mean profile across the belt, r(x), is everything in it that is uniform across the
    belt: rods, slats, rollers, belt joints. `rodness` is the share of the window's variance held by
    r: a rod fills most of it, a speckled object a few per cent. The spectrum is taken after r and the
    mirrored profile c(y) (uniform along the belt: rails, seams) have been subtracted, so neither can
    leak into the frequency sectors that carry the measurement.

    Returns:
        spectra: [K, n, n] power spectra (Hann window).
        rodness: [K] in [0, 1].
    """
    win = _hann2d(n, n)
    yy, xx = np.mgrid[:n, :n] / n - 0.5
    A = np.stack([np.ones(n * n), xx.ravel(), yy.ravel(), (xx * xx).ravel(), (yy * yy).ravel(), (xx * yy).ravel()], 1)
    pinv = np.linalg.pinv(A)
    h = n // 2
    spectra = np.empty((len(centres), n, n))
    rodness = np.empty(len(centres))
    for j, (cy, cx) in enumerate(centres):
        p = img[cy - h : cy - h + n, cx - h : cx - h + n]
        p = p / max(float(p.mean()), 1e-9)
        p = p - (A @ (pinv @ p.ravel())).reshape(n, n)
        r = p.mean(0, keepdims=True)                              # [1, n] uniform across the belt
        c = p.mean(1, keepdims=True)                              # [n, 1] uniform along the belt
        rodness[j] = float(r.var()) / max(float(p.var()), 1e-30)
        spectra[j] = np.abs(np.fft.fft2((p - r - c + p.mean()) * win)) ** 2
    return spectra, rodness


@functools.lru_cache(maxsize=8)
def _sector_bins(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The DFT bins of an n x n window that enter the two sectors, per band.

    Returns (along [B, n, n] bool, across [B, n, n] bool, f_along [n, n]). `along` holds the bins within
    _XREF_SECTOR degrees of the belt axis (x), `across` the mirrored set around the other axis. The two
    axis lines themselves are left out: they hold what is uniform across or along the belt, which
    `_window_spectra` has removed. f_along is each bin's frequency component along the belt
    (cycles / px), the one a motion blur acts on.
    """
    ky = np.fft.fftfreq(n)[:, None] + np.zeros((1, n))
    kx = np.fft.fftfreq(n)[None, :] + np.zeros((n, 1))
    fr = np.hypot(kx, ky)
    phi = np.rad2deg(np.arctan2(np.abs(ky), np.abs(kx)))         # 0 = along the belt, 90 = across
    al = (phi <= _XREF_SECTOR) & (ky != 0)
    ac = (90.0 - phi <= _XREF_SECTOR) & (kx != 0)
    along = np.stack([al & (fr >= lo) & (fr < hi) for lo, hi in _XREF_BANDS])
    across = np.stack([ac & (fr >= lo) & (fr < hi) for lo, hi in _XREF_BANDS])
    f_along = np.abs(kx)
    for a in (along, across, f_along):
        a.setflags(write=False)                                   # cached: must not be edited by a caller
    return along, across, f_along


def _fit_box_to_ratio(P: np.ndarray, fmax: float = 0.18) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Box length whose response best explains the along / across power ratio of the mean spectrum `P`.

    A box of length l along the belt multiplies the power at a bin by sinc^2(l f_along). The bins of the
    'across' sector are not exactly across, so they are attenuated a little as well; the model ratio is
    therefore evaluated on the very bins that were averaged, not approximated by sinc^2(l f).

    Returns:
        (length, rms, ratio [B], model [B]). rms is the root-mean-square residual of the fit in log
        units: about 0.1 for a clean box, 0.5 and more when the anisotropy does not look like a box
        blur. The length is NaN if fewer than three bands are usable.
    """
    along, across, f_al = _sector_bins(P.shape[0])
    nb = len(_XREF_BANDS)
    fc = np.array([0.5 * (a + b) for a, b in _XREF_BANDS])
    ratio, model_at = np.full(nb, np.nan), np.full(nb, np.nan)
    for i in range(nb):
        if along[i].sum() >= 2 and across[i].sum() >= 2:
            ratio[i] = P[along[i]].mean() / max(float(P[across[i]].mean()), 1e-30)
    use = np.nonzero((fc <= fmax) & np.isfinite(ratio) & (ratio > 0))[0]
    if len(use) < 3:
        return float("nan"), float("nan"), ratio, model_at
    lengths = np.arange(0.0, 16.01, 0.05)
    model = np.empty((len(lengths), len(use)))                    # [L, bands]
    for j, i in enumerate(use):
        num = (np.sinc(lengths[:, None] * f_al[along[i]][None, :]) ** 2).mean(1)
        den = (np.sinc(lengths[:, None] * f_al[across[i]][None, :]) ** 2).mean(1)
        model[:, j] = num / np.maximum(den, 1e-12)
    # Near and beyond the first null of the box the measured ratio rests on a floor of noise, compression
    # and aliasing. Both sides are clipped there, so that those bands say "at the floor" and nothing more.
    err = ((np.log(np.maximum(model, _XREF_FLOOR)) - np.log(np.maximum(ratio[use], _XREF_FLOOR))[None, :]) ** 2).sum(1)
    k = int(np.argmin(err))
    model_at[use] = model[k]
    return float(lengths[k]), float(np.sqrt(err[k] / len(use))), ratio, model_at


def _edge_profiles(img: np.ndarray, region: np.ndarray, along_x: bool, max_edges: int, rng: np.random.Generator,
                   grad_thr: float = 0.03, min_contrast: float = 0.10) -> np.ndarray:
    """Normalised, aligned profiles across edges whose normal lies within 15 degrees of one image axis.

    Returns [N, len(_XREF_GRID)]: each profile runs from 0 to 1 and crosses 0.5 at position 0.
    `img` must be scaled so that bright object areas are near 1.
    """
    H, W = img.shape
    g = np.exp(-0.5 * np.arange(-3, 4) ** 2.0)
    sm = _sep_filter(_sep_filter(img, g / g.sum(), 0), g / g.sum(), 1)
    d, b = np.array([-0.5, 0.0, 0.5]), np.array([0.25, 0.5, 0.25])
    gx = _sep_filter(_sep_filter(sm, d, 1), b, 0)
    gy = _sep_filter(_sep_filter(sm, d, 0), b, 1)
    mag = np.hypot(gx, gy)
    g_main, g_other, ax = (gx, gy, 1) if along_x else (gy, gx, 0)
    h = _XREF_HALF
    inner = np.zeros_like(region)
    inner[h + 1 : H - h - 1, h + 1 : W - h - 1] = region[h + 1 : H - h - 1, h + 1 : W - h - 1]
    cand = inner & (mag > grad_thr) & (np.abs(g_main) > 3.7 * np.abs(g_other))
    cand &= (mag >= np.roll(mag, 1, ax)) & (mag > np.roll(mag, -1, ax))              # ridge of the gradient
    jj, ii = np.nonzero(cand)
    if len(jj) == 0:
        return np.zeros((0, len(_XREF_GRID)))
    if len(jj) > max_edges:
        sel = rng.choice(len(jj), max_edges, replace=False)
        jj, ii = jj[sel], ii[sel]
    off = np.arange(-h, h + 1)
    if along_x:                                                                       # profile along x, 3 rows thick
        prof = (img[jj[:, None] - 1, ii[:, None] + off] + img[jj[:, None], ii[:, None] + off] + img[jj[:, None] + 1, ii[:, None] + off]) / 3.0
    else:
        prof = (img[jj[:, None] + off, ii[:, None] - 1] + img[jj[:, None] + off, ii[:, None]] + img[jj[:, None] + off, ii[:, None] + 1]) / 3.0
    neg = g_main[jj, ii] < 0
    prof[neg] = prof[neg, ::-1]                                                       # all profiles rise
    lo = prof[:, h - 7 : h - 2].min(1)
    hi = prof[:, h + 3 : h + 8].max(1)
    ok = (hi - lo) >= min_contrast
    prof, lo, hi = prof[ok], lo[ok], hi[ok]
    if len(prof) == 0:
        return np.zeros((0, len(_XREF_GRID)))
    q = (prof - lo[:, None]) / (hi - lo)[:, None]
    # 50 % crossing nearest the centre
    k = np.full(len(q), np.nan)
    for dd in range(4):
        for c in (h - dd - 1, h + dd):
            a, b2 = q[:, c], q[:, c + 1]
            hit = np.isnan(k) & ((a - 0.5) * (b2 - 0.5) <= 0) & (a != b2)
            k[hit] = off[c] + (0.5 - a[hit]) / (b2[hit] - a[hit])
    ok = np.isfinite(k)
    q, k = q[ok], k[ok]
    if len(q) == 0:
        return np.zeros((0, len(_XREF_GRID)))
    pos = _XREF_GRID[None, :] + k[:, None] + h                                        # index into the raw profile
    i0 = np.clip(np.floor(pos).astype(int), 0, 2 * h - 1)
    w = np.clip(pos - i0, 0.0, 1.0)
    rows = np.arange(len(q))[:, None]
    return (1 - w) * q[rows, i0] + w * q[rows, i0 + 1]


def _box_smooth_profile(esf: np.ndarray, length: float, step: float = 0.25) -> np.ndarray:
    """Convolve a profile sampled every `step` px with a box of `length` px (ends held constant)."""
    n = length / step
    if n < 1.0:
        return esf.copy()
    full = int(np.floor(n))
    if full % 2 == 0:
        full -= 1
    k = np.ones(full + 2)
    k[0] = k[-1] = (n - full) / 2.0
    k /= k.sum()
    pad = len(k) // 2
    e = np.concatenate([np.full(pad, esf[0]), esf, np.full(pad, esf[-1])])
    return np.convolve(e, k, mode="valid")


def _fit_box_to_profiles(across: np.ndarray, along: np.ndarray) -> float:
    """Box length that turns the mean across-belt edge profile into the mean along-belt one."""
    lengths = np.arange(0.0, 9.01, 0.05)
    core = np.abs(_XREF_GRID) <= 5.0
    err = np.empty(len(lengths))
    for i, l in enumerate(lengths):
        m = _box_smooth_profile(across, float(l))
        A = np.stack([m[core], np.ones(int(core.sum()))], 1)          # gain and offset absorb the normalisation
        co, *_ = np.linalg.lstsq(A, along[core], rcond=None)
        err[i] = ((A @ co - along[core]) ** 2).sum()
    return float(lengths[int(np.argmin(err))])


def _xref_one_scale(img: np.ndarray, mask: np.ndarray | None, patch: int, stride: int, max_patches: int,
                    max_edges: int, rng: np.random.Generator, rod_max: float) -> dict | None:
    H, W = img.shape
    h = patch // 2
    ys = np.arange(h, H - h + 1, stride)
    xs = np.arange(h, W - h + 1, stride)
    if len(ys) == 0 or len(xs) == 0:
        return None
    cy, cx = [c.ravel() for c in np.meshgrid(ys, xs, indexing="ij")]
    # across-belt texture per window (the reference direction must carry detail)
    tex = _box_mean(np.abs(np.gradient(img, axis=0)), patch)[cy, cx] / np.maximum(_box_mean(img, patch)[cy, cx], 1e-6)
    if mask is not None:
        keep = _box_mean(mask.astype(np.float64), patch)[cy, cx] >= 0.9
    else:
        keep = tex >= np.percentile(tex, 75)
    cy, cx, tex = cy[keep], cx[keep], tex[keep]
    n_cand = int(len(cy))
    if n_cand < 3:
        return None
    if n_cand > 6 * max_patches:                                  # bounds the work; the screen below needs a surplus
        sel = rng.choice(n_cand, 6 * max_patches, replace=False)
        cy, cx, tex = cy[sel], cx[sel], tex[sel]
    spectra, rodness = _window_spectra(img, np.stack([cy, cx], 1), patch)
    ok = rodness <= rod_max                                       # conveyor structure (rods, slats) is not an object
    n_rod = int((~ok).sum())
    if ok.sum() >= 3:
        ok &= tex > 0.25 * np.median(tex[ok])
    cy, cx, spectra = cy[ok], cx[ok], spectra[ok]
    if len(cy) > max_patches:
        sel = rng.choice(len(cy), max_patches, replace=False)
        cy, cx, spectra = cy[sel], cx[sel], spectra[sel]
    centres = np.stack([cy, cx], 1)
    out = {
        "ell_spectral": float("nan"), "ell_edge": float("nan"), "fit_rms": float("nan"), "n_patches": int(len(cy)),
        "n_candidates": n_cand, "n_rodlike": n_rod, "n_checked": int(len(rodness)), "n_edges_along": 0, "n_edges_across": 0,
        "ratio": None, "ratio_model": None, "esf_along": None, "esf_across": None, "centres": centres, "patch": patch,
    }
    if len(cy) < 3:
        return out
    out["ell_spectral"], out["fit_rms"], out["ratio"], out["ratio_model"] = _fit_box_to_ratio(spectra.mean(0))

    region = np.zeros((H, W), bool)
    core = max(h - _XREF_HALF, 4)
    for y, x in centres:
        region[y - core : y + core, x - core : x + core] = True
    scale = float(np.percentile(img[region], 95)) if region.any() else 1.0
    norm = img / max(scale, 1e-9)
    e_along = _edge_profiles(norm, region, True, max_edges, rng)
    e_across = _edge_profiles(norm, region, False, max_edges, rng)
    out["n_edges_along"], out["n_edges_across"] = int(len(e_along)), int(len(e_across))
    if len(e_along):
        out["esf_along"] = e_along.mean(0)
    if len(e_across):
        out["esf_across"] = e_across.mean(0)
    if len(e_along) >= 100 and len(e_across) >= 100:
        out["ell_edge"] = _fit_box_to_profiles(e_across.mean(0), e_along.mean(0))
    return out


def estimate_blur_length_xref(
    gray_linear: np.ndarray,
    mask: np.ndarray | None = None,
    patch: int = 64,
    stride: int = 16,
    max_patches: int = 400,
    max_edges: int = 6000,
    scales: tuple[int, ...] = (1, 2, 4, 8),
    seed: int = 0,
    rod_max: float = ROD_MAX,
) -> tuple[float, float, dict]:
    """Blur length along x by cross-axis referencing: the across-belt direction is the unblurred reference.

    Motion blur acts along the belt only. If the objects' texture and the camera processing have no
    preferred direction, then, on the same windows,

        power spectrum along the belt / power spectrum across  =  response of a box of length ell
        mean edge profile along the belt  =  mean edge profile across  (*)  box(ell)

    Both comparisons cancel the unknown scene spectrum, lens, sharpening and compression, which the
    spectral-null method has to model. (Reading motion blur from the anisotropy it causes is classical:
    Mayntz, Aach and Kunz, ICIP 1999, find the blur direction that way; Levin, NIPS 2006, fits a box
    blur's direction and width to directional derivative statistics. Here the direction is known from
    the kinematics and the anisotropy gives the length.)

    A conveyor is itself anisotropic: rods, slats and rollers run across the belt. Three measures keep
    them out of the reading. Windows whose variance is mostly uniform across the belt are dropped
    (`rod_max`); the remaining windows have their axis-uniform parts subtracted before the spectrum is
    taken; and the spectral model is evaluated on the frequency bins actually used, which lie off both
    axes. The mask therefore only has to say what moves with the belt, not what is an object.

    Accuracy, on real frames of speckled eggs with a known box added (conveyor stopped, eggs 150 px
    long): within 9 % from 3 to 12 px, whether the mask covers the eggs alone or the whole rod
    conveyor; a sharp frame reads 0 to 1.3 px, and 2 px reads about 2.4. With 32 px windows on 56 px
    eggs: 3 px reads 2.7, 4 px 3.9, 5 px 4.7, a sharp frame 0 to 1.6. Two runs over the same frames
    with different window subsets differ by up to 0.3 px. What it cannot see is texture with a preferred direction
    of its own that is not uniform across the belt (a drive chain, brushed metal): `fit_rms` flags
    part of that, agreement between several positions of a video the rest.

    Args:
        gray_linear: [H, W] luminance in linear light, belt along x (pass the transpose for a belt along y).
        mask: optional [H, W] bool, True on what moves with the belt (see `belt_layer_mask`). Without it
            the most textured quarter of the frame is used, which is only safe when the whole frame
            moves with the belt.
        patch: analysis window (px). Objects must be larger than this; use 48 or 32 for small objects.
        scales: the measurement is repeated on 2x, 4x and 8x reduced frames while the result exceeds
            6.5 px at the current scale, so long blur is measured where it spans a few pixels. The
            window shrinks with the frame (never below 32 px), so it keeps fitting the objects up
            to the 4x level; the 8x level needs texture over 256 px and serves blur beyond 26 px.
        rod_max: windows whose variance is more than this share uniform across the belt are left out.
            Speckled eggs measure 0.02 to 0.25, rods 0.3 to 0.95. Pass 1 to keep everything.
    Returns:
        (ell, confidence, diagnostics). ell is in px of the input frame (0 means no measurable blur).
        confidence in [0, 1] combines the agreement of the two estimates, the amount of evidence and
        the quality of the spectral fit (at most 0.25 when only one estimate could be formed; trust
        0.4 and above).
        diagnostics: ell_spectral, ell_edge, fit_rms, n_patches (windows used), n_candidates (windows
        inside the mask), n_checked and n_rodlike (windows examined, and how many of them were dropped
        as conveyor structure), n_edges_along, n_edges_across, scale, window (px of the input frame),
        centres ([K, 2] window centres as (row, col) of `gray_linear`), ratio, ratio_model,
        band_centres, esf_along, esf_across, esf_grid.
    """
    rng = np.random.default_rng(seed)
    patch = max(16, int(patch) // 2 * 2)                       # the window arithmetic assumes an even size
    if mask is not None:
        mask = np.asarray(mask) != 0
    img0 = gray_linear.astype(np.float64)
    best: dict | None = None
    for k in scales:
        if k == 1:
            img, m = img0, mask
        else:
            Hk, Wk = img0.shape[0] // k * k, img0.shape[1] // k * k
            img = img0[:Hk, :Wk].reshape(Hk // k, k, Wk // k, k).mean((1, 3))
            m = None if mask is None else mask[:Hk, :Wk].reshape(Hk // k, k, Wk // k, k).mean((1, 3)) >= 0.99
        pk = max(min(patch, _XREF_MIN_WINDOW), (patch // k) // 2 * 2)      # same physical window, down to the minimum
        r = _xref_one_scale(img, m, pk, max(8, stride // k), max_patches, max_edges, rng, rod_max)
        if r is None:
            break
        r["scale"] = k
        est = [v for v in (r["ell_spectral"], r["ell_edge"]) if np.isfinite(v)]
        if not est:
            if best is None:
                best = r                                       # nothing measurable, but the counts are worth reporting
            break
        best = r
        if max(est) <= 6.5:
            break
    if best is None:
        return 0.0, 0.0, {"n_patches": 0, "n_candidates": 0, "n_rodlike": 0, "n_checked": 0}
    k = best["scale"]
    spec, edge = best["ell_spectral"] * k, best["ell_edge"] * k
    rms = best["fit_rms"]
    fit = 1.0 if not np.isfinite(rms) else float(np.clip(1.0 - (rms - _XREF_RMS_OK) / _XREF_RMS_OK, 0.0, 1.0))
    if np.isfinite(spec) and np.isfinite(edge):
        ell = 0.5 * (spec + edge)
        agree = float(np.clip(1.0 - abs(spec - edge) / max(ell, 1.0), 0.0, 1.0))
        support = min(1.0, best["n_patches"] / 6.0) * min(1.0, min(best["n_edges_along"], best["n_edges_across"]) / 300.0)
    elif np.isfinite(spec) or np.isfinite(edge):               # one estimate only: no cross-check, low confidence
        ell = spec if np.isfinite(spec) else edge
        agree, support = 0.25, min(1.0, best["n_patches"] / 6.0)
    else:
        ell, agree, support = 0.0, 0.0, 0.0
    diag = dict(best)
    diag.update({"ell_spectral": spec, "ell_edge": edge, "window": best["patch"] * k, "centres": best["centres"] * k,
                 "band_centres": np.array([0.5 * (a + b) for a, b in _XREF_BANDS]) / k, "esf_grid": _XREF_GRID * k})
    return float(ell), float(agree * support * fit), diag


def along_belt_excess(gray_linear: np.ndarray, mask: np.ndarray | None = None, patch: int = 64, max_patches: int = 400,
                      seed: int = 0, centres: np.ndarray | None = None) -> float:
    """Excess of power along the belt over power across it, in dB; the companion of the blur reading.

    A motion blur removes power along the belt. A restoration can also add power there that the scene
    never had: ringing, or the stripes an inverse filter draws when noise sits where the blur has its
    nulls, or when it is told a wrong blur length. A blur reading takes those for sharpness; this one
    reads them as excess.

    The power spectra of `patch` x `patch` windows are averaged (each window divided by its mean, a
    quadratic surface removed, Hann window; belt along x). In each band from 0.04 to 0.20 cycles per
    pixel the mean power within 30 degrees of the belt axis is divided by the mean power within 30
    degrees of the other axis, and the largest ratio is returned in dB. Unlike the blur estimator this
    keeps what is uniform across the belt, because stripes are. It must therefore be given the objects
    only, or the rods of a conveyor will read as stripes: either a mask that covers the objects alone,
    or the windows the blur estimator kept on the unrestored frame (`centres` and `patch` from the
    "centres" and "window" it reports), which leaves conveyor structure out and reads the same windows
    before and after a restoration.

    For scale, on sharp frames of speckled eggs (two videos, eggs 170 and 50 px long): the frames
    themselves read -0.3 to +1.8 dB (+0.6 and +1.2 dB on average) and a 9.5 px blur about -3 dB. An
    inverse filter with weak regularisation reads like the sharp frame when it is told the exact
    length of a clean blur, about 3 dB above it when the length is 5 % off and about 7 dB above it at
    10 %. It is not a measure of fidelity: with noise and camera processing after the blur the same
    filter is far worse than its input and reads only 2 dB above the sharp frame. The bands end at
    0.20 cycles per pixel, a period of 5 px: the stripes that a blur shorter than 5 px leaves lie
    above them and are not seen.

    Args:
        gray_linear: [H, W] luminance in linear light, belt along x.
        mask: optional [H, W] bool; only windows that lie at least 90 % inside it are used.
        centres: optional [K, 2] window centres as (row, col); when given, these windows are used and
            `mask` is ignored.
    Returns:
        the excess in dB, or NaN when fewer than three windows could be used.
    """
    n = max(16, int(patch) // 2 * 2)
    img = gray_linear.astype(np.float64)
    H, W = img.shape
    if centres is not None:
        c = np.asarray(centres, np.int64).reshape(-1, 2)
        cy, cx = c[:, 0] - n // 2, c[:, 1] - n // 2                 # top-left corners
        fits = (cy >= 0) & (cx >= 0) & (cy + n <= H) & (cx + n <= W)
        cy, cx = cy[fits], cx[fits]
    else:
        ys, xs = np.arange(0, H - n + 1, n // 2), np.arange(0, W - n + 1, n // 2)
        if len(ys) == 0 or len(xs) == 0:
            return float("nan")
        cy, cx = [c.ravel() for c in np.meshgrid(ys, xs, indexing="ij")]
        if mask is not None:
            cover = _box_mean((np.asarray(mask) != 0).astype(np.float64), n)[cy + n // 2, cx + n // 2]
            cy, cx = cy[cover >= 0.9], cx[cover >= 0.9]
    if len(cy) < 3:
        return float("nan")
    if len(cy) > max_patches:
        sel = np.random.default_rng(seed).choice(len(cy), max_patches, replace=False)
        cy, cx = cy[sel], cx[sel]
    win = _hann2d(n, n)
    yy, xx = np.mgrid[:n, :n] / n - 0.5
    A = np.stack([np.ones(n * n), xx.ravel(), yy.ravel(), (xx * xx).ravel(), (yy * yy).ravel(), (xx * yy).ravel()], 1)
    pinv = np.linalg.pinv(A)
    P = np.zeros((n, n))
    for y, x in zip(cy, cx):
        p = img[y : y + n, x : x + n]
        p = p / max(float(p.mean()), 1e-9)
        P += np.abs(np.fft.fft2((p - (A @ (pinv @ p.ravel())).reshape(n, n)) * win)) ** 2
    ky = np.fft.fftfreq(n)[:, None] + np.zeros((1, n))
    kx = np.fft.fftfreq(n)[None, :] + np.zeros((n, 1))
    fr = np.hypot(kx, ky)
    phi = np.rad2deg(np.arctan2(np.abs(ky), np.abs(kx)))         # 0 = along the belt, 90 = across
    best = 0.0
    for lo, hi in _XREF_BANDS:
        band = (fr >= lo) & (fr < hi)
        al, ac = band & (phi <= _XREF_SECTOR), band & (90.0 - phi <= _XREF_SECTOR)
        if al.sum() >= 2 and ac.sum() >= 2:
            best = max(best, float(P[al].mean() / max(float(P[ac].mean()), 1e-30)))
    return float(10.0 * np.log10(best)) if best > 0 else float("nan")


class KinematicsTracker:
    """Fuses per-frame measurements of S and ell into stable values of S, duty cycle and blur length."""

    def __init__(self, duty_init: float | None = None, s_window: int = 5, duty_momentum: float = 0.9) -> None:
        self.duty = duty_init
        self.s_hist: list[float] = []
        self.s_window = s_window
        self.duty_momentum = duty_momentum

    @property
    def shift(self) -> float | None:
        return float(np.median(self.s_hist)) if self.s_hist else None

    @property
    def blur_length(self) -> float | None:
        if self.duty is None or not self.s_hist:
            return None
        return self.duty * self.shift

    def stop(self) -> None:
        """The belt is not moving: forget the recent shifts, so that no blur length is reported."""
        self.s_hist = []

    def update(self, shift: float | None, ell: float | None = None, ell_conf: float = 0.0, min_conf: float = 0.15) -> None:
        """shift: measured |displacement| this frame (px) or None; ell: measured blur length (px) or None."""
        if shift is not None and shift > 0:
            self.s_hist.append(float(shift))
            self.s_hist = self.s_hist[-self.s_window :]
        if ell is not None and ell_conf >= min_conf and self.s_hist:
            duty = float(np.clip(ell / self.shift, 0.02, 1.0))
            if self.duty is None:
                self.duty = duty
            else:
                m = self.duty_momentum ** max(ell_conf, 1e-3)             # confident frames move the estimate faster
                self.duty = m * self.duty + (1.0 - m) * duty
