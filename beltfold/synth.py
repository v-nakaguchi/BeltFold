"""Procedural conveyor scenes and a physically ordered camera model, for pre-training and unit tests.

A scene is a moving belt plus opaque objects that ride on it. Every layer translates along +x, and a
layer at height h above the belt moves faster in the image by the parallax factor
    lam = H_cam / (H_cam - h)  >= 1,
so its blur length is lam * ell, where ell is the belt-plane blur length. An optional static band
(rails, machine frame) has zero motion. The blurred frame is the time average of the composited scene
over the exposure, computed by temporal super-sampling in linear light; the sharp target is the
composite at mid-exposure.

Camera model, in physical order: exposure integration -> sensor clipping -> shot and read noise ->
gamma -> optional sharpening -> optional JPEG (a stand-in for video compression).

Everything here is NumPy / OpenCV and runs on CPU. It is a stand-in for real data: once sharp footage
of the real line exists, replace `random_scene` with layers cut from that footage and keep `render`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = ["Layer", "Scene", "random_scene", "render", "camera", "make_sample", "make_sequence", "SynthConfig"]

_FRUIT_PALETTE = np.array(
    [
        [0.80, 0.10, 0.08], [0.85, 0.35, 0.05], [0.90, 0.75, 0.10], [0.45, 0.65, 0.12],
        [0.55, 0.30, 0.12], [0.75, 0.55, 0.30], [0.60, 0.08, 0.25], [0.88, 0.82, 0.62],
    ],
    dtype=np.float32,
)
_BELT_PALETTE = np.array(
    [[0.05, 0.25, 0.10], [0.05, 0.12, 0.35], [0.30, 0.30, 0.32], [0.75, 0.75, 0.72], [0.03, 0.03, 0.03]],
    dtype=np.float32,
)


@dataclass
class Layer:
    """One rigidly translating object. `rgb` is linear light, premultiplication is done at render time."""

    rgb: np.ndarray       # [h, w, 3] float32, linear, may exceed 1 at specular highlights
    alpha: np.ndarray     # [h, w] float32 in [0, 1]
    x0: float             # left edge on the canvas at mid-exposure (pixels)
    y0: int               # top edge on the canvas
    lam: float            # parallax factor (blur-length multiplier); 0 = static


@dataclass
class Scene:
    belt: np.ndarray                      # [H, Wc, 3] linear; Wc = W + 2 * margin
    layers: list[Layer] = field(default_factory=list)
    margin: int = 0
    static_rows: tuple[int, int] | None = None   # (top_rows, bottom_rows) of static rail, drawn sharp
    rail_rgb: np.ndarray | None = None           # [H, Wc, 3] linear rail texture


@dataclass
class SynthConfig:
    height: int = 72
    width: int = 240
    ell_range: tuple[float, float] = (8.0, 12.0)       # belt-plane blur length (native px)
    lam_range: tuple[float, float] = (1.0, 1.25)       # object parallax factors
    n_objects: tuple[int, int] = (1, 4)
    obj_size: tuple[int, int] = (28, 80)
    p_static_rail: float = 0.3
    read_noise: tuple[float, float] = (0.002, 0.008)   # std in linear units
    shot_gain: tuple[float, float] = (0.0005, 0.004)   # variance = gain * signal
    sharpen: tuple[float, float] = (0.0, 0.5)
    jpeg_quality: tuple[int, int] | None = (70, 96)
    gamma: float = 2.2


def _fractal(h: int, w: int, rng: np.random.Generator, octaves: int = 4, persistence: float = 0.55) -> np.ndarray:
    """Cheap multi-octave value noise in [0, 1], [h, w] float32."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, h >> (octaves - o)), max(2, w >> (octaves - o))
        g = rng.random((gh + 1, gw + 1), dtype=np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= persistence
    out /= total
    return np.clip((out - out.min()) / max(float(np.ptp(out)), 1e-6), 0.0, 1.0)


def _make_belt(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = _BELT_PALETTE[rng.integers(len(_BELT_PALETTE))] * rng.uniform(0.7, 1.3)
    belt = np.broadcast_to(base, (h, w, 3)).copy()
    belt *= (0.85 + 0.3 * _fractal(h, w, rng, octaves=3))[..., None]
    if rng.random() < 0.6:                                   # woven / ribbed surface texture
        period = rng.uniform(3.0, 9.0)
        phase = rng.uniform(0, 2 * np.pi)
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ang = rng.uniform(0, np.pi)
        wave = np.sin(2 * np.pi * (xx * np.cos(ang) + yy * np.sin(ang)) / period + phase)
        belt *= (1.0 + rng.uniform(0.03, 0.12) * wave)[..., None]
    for _ in range(rng.integers(0, 6)):                      # dirt and scuffs
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(1, 5))
        cv2.circle(belt, (int(cx), int(cy)), r, (base * rng.uniform(0.3, 1.8)).tolist(), -1, cv2.LINE_AA)
    return np.clip(belt, 0.0, None).astype(np.float32)


def _make_object(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A fruit-like object: superellipse silhouette, mottled skin, defects, a thin stem, a highlight."""
    h = int(size * rng.uniform(0.7, 1.0))
    w = int(size * rng.uniform(0.7, 1.0))
    pad = 6
    H, W = h + 2 * pad, w + 2 * pad
    ss = 3                                                     # super-sampling for a clean anti-aliased edge
    yy, xx = np.meshgrid(
        (np.arange(H * ss, dtype=np.float32) + 0.5) / ss - H / 2,
        (np.arange(W * ss, dtype=np.float32) + 0.5) / ss - W / 2,
        indexing="ij",
    )
    ang = rng.uniform(0, np.pi)
    xr = xx * np.cos(ang) + yy * np.sin(ang)
    yr = -xx * np.sin(ang) + yy * np.cos(ang)
    p = rng.uniform(2.0, 3.2)
    lobes = 1.0 + rng.uniform(0.0, 0.08) * np.cos(rng.integers(2, 6) * np.arctan2(yr, xr) + rng.uniform(0, 6.28))
    rad = (np.abs(xr / (w / 2)) ** p + np.abs(yr / (h / 2)) ** p) ** (1.0 / p) / lobes
    alpha = cv2.resize((rad < 1.0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    rad_lr = cv2.resize(rad, (W, H), interpolation=cv2.INTER_AREA)

    c0 = _FRUIT_PALETTE[rng.integers(len(_FRUIT_PALETTE))] * rng.uniform(0.8, 1.2)
    c1 = _FRUIT_PALETTE[rng.integers(len(_FRUIT_PALETTE))] * rng.uniform(0.8, 1.2)
    blush = _fractal(H, W, rng, octaves=3)[..., None]
    rgb = c0 * (1 - 0.5 * blush) + c1 * 0.5 * blush
    rgb *= (0.75 + 0.5 * _fractal(H, W, rng, octaves=5))[..., None]            # fine skin texture
    shade = np.clip(1.15 - 0.55 * rad_lr ** 2, 0.3, 1.2)                        # darker towards the rim
    rgb *= shade[..., None]
    if rng.random() < 0.5:                                                       # lenticels / speckle
        n = int(rng.integers(10, 60))
        ys, xs = rng.integers(0, H, n), rng.integers(0, W, n)
        rgb[ys, xs] *= rng.uniform(0.3, 1.7, (n, 1)).astype(np.float32)
    if rng.random() < 0.35:                                                      # stripes
        period = rng.uniform(3.0, 7.0)
        rgb *= (1.0 + 0.2 * np.sin(2 * np.pi * xr[::ss, ::ss][:H, :W] / period))[..., None]
    for _ in range(rng.integers(0, 3)):                                          # bruises / rot spots
        cx, cy = rng.integers(pad, W - pad), rng.integers(pad, H - pad)
        axes = (int(rng.integers(2, max(3, w // 6))), int(rng.integers(2, max(3, h // 6))))
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
        rgb = rgb * (1 - 0.7 * m[..., None]) + 0.7 * m[..., None] * np.array([0.10, 0.06, 0.03], np.float32)
    if rng.random() < 0.6:                                                       # thin stem: a 1-2 px line
        cx, cy = W // 2 + int(rng.integers(-w // 6, w // 6 + 1)), H // 2 + int(rng.integers(-h // 6, h // 6 + 1))
        a = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.2, 0.6) * size
        ex, ey = int(cx + length * np.cos(a)), int(cy + length * np.sin(a))
        m = np.zeros((H, W), np.float32)
        cv2.line(m, (cx, cy), (ex, ey), 1.0, int(rng.integers(1, 3)), cv2.LINE_AA)
        stem = np.array([0.12, 0.08, 0.03], np.float32) * rng.uniform(0.5, 1.5)
        rgb = rgb * (1 - m[..., None]) + m[..., None] * stem
        alpha = np.maximum(alpha, m)                                             # the stem may stick out
    if rng.random() < 0.7:                                                       # specular highlight (HDR)
        cx, cy = W // 2 + int(rng.integers(-w // 4, w // 4 + 1)), H // 2 + int(rng.integers(-h // 4, h // 4 + 1))
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(m, (cx, cy), (int(rng.integers(1, 4)), int(rng.integers(1, 4))), float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 0.7)
        rgb = rgb + m[..., None] * rng.uniform(1.0, 5.0)
    return np.clip(rgb, 0.0, None).astype(np.float32), np.clip(alpha, 0.0, 1.0).astype(np.float32)


def random_scene(cfg: SynthConfig, rng: np.random.Generator, margin: int = 24) -> Scene:
    H, W = cfg.height, cfg.width
    Wc = W + 2 * margin
    scene = Scene(belt=_make_belt(H, Wc, rng), margin=margin)
    n = int(rng.integers(cfg.n_objects[0], cfg.n_objects[1] + 1))
    for _ in range(n):
        size = int(rng.integers(cfg.obj_size[0], min(cfg.obj_size[1], H + 10) + 1))
        rgb, alpha = _make_object(size, rng)
        oh, ow = alpha.shape
        x0 = float(rng.uniform(margin - ow * 0.3, margin + W - ow * 0.7))
        y0 = int(rng.integers(-oh // 3, H - 2 * oh // 3))
        lam = float(rng.uniform(*cfg.lam_range))
        scene.layers.append(Layer(rgb, alpha, x0, y0, lam))
    scene.layers.sort(key=lambda l: l.lam)                    # taller objects occlude lower ones
    if rng.random() < cfg.p_static_rail:
        top, bot = int(rng.integers(0, H // 6)), int(rng.integers(0, H // 6))
        rail = np.broadcast_to(rng.uniform(0.05, 0.6, 3).astype(np.float32), (H, Wc, 3)).copy()
        rail *= (0.8 + 0.4 * _fractal(H, Wc, rng, octaves=5))[..., None]
        for _ in range(rng.integers(2, 8)):                   # bolts, labels, scratches: sharp static detail
            cv2.circle(rail, (int(rng.integers(0, Wc)), int(rng.integers(0, H))), int(rng.integers(1, 4)),
                       rng.uniform(0.0, 1.0, 3).tolist(), -1, cv2.LINE_AA)
        scene.static_rows, scene.rail_rgb = (top, bot), rail
    return scene


def _composite(scene: Scene, dx_belt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composite the scene with the belt displaced by `dx_belt` px. Returns (rgb, object_alpha, lam_map)."""
    H, Wc = scene.belt.shape[:2]
    M = np.float32([[1, 0, dx_belt], [0, 1, 0]])
    out = cv2.warpAffine(scene.belt, M, (Wc, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    alpha_all = np.zeros((H, Wc), np.float32)
    lam_map = np.ones((H, Wc), np.float32)
    for layer in scene.layers:
        M = np.float32([[1, 0, layer.x0 + dx_belt * layer.lam], [0, 1, layer.y0]])
        a = cv2.warpAffine(layer.alpha, M, (Wc, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        c = cv2.warpAffine(layer.rgb * layer.alpha[..., None], M, (Wc, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = out * (1 - a[..., None]) + c
        alpha_all = alpha_all * (1 - a) + a
        lam_map = lam_map * (1 - a) + layer.lam * a
    if scene.static_rows is not None:
        top, bot = scene.static_rows
        if top:
            out[:top] = scene.rail_rgb[:top]; alpha_all[:top] = 0; lam_map[:top] = 0
        if bot:
            out[H - bot:] = scene.rail_rgb[H - bot:]; alpha_all[H - bot:] = 0; lam_map[H - bot:] = 0
    return out, alpha_all, lam_map


def render(scene: Scene, ell: float, substeps_per_px: float = 2.0, offset: float = 0.0) -> dict[str, np.ndarray]:
    """Integrate the moving scene over the exposure.

    Args:
        scene: layered scene.
        ell: belt-plane blur length in pixels (distance travelled by the belt during the exposure).
        offset: belt displacement of this frame's mid-exposure relative to the scene's reference
            position (px). Consecutive video frames differ by the inter-frame shift S.
    Returns dict with linear-light arrays cropped to the central [H, W]:
        blur [H, W, 3], sharp [H, W, 3] (mid-exposure), mask [H, W] (object alpha at mid-exposure),
        lam [H, W] (per-pixel blur-length multiplier at mid-exposure: 1 belt, >1 objects, 0 static).
    """
    lam_max = max([l.lam for l in scene.layers] + [1.0])
    T = max(int(np.ceil(substeps_per_px * ell * lam_max)) | 1, 3)
    acc = None
    # Midpoint rule: T sub-exposures, each standing for 1/T of the exposure, so the integrated path is
    # exactly `ell` (sampling the two end points instead would lengthen the blur by one sub-step).
    for t in (np.arange(T) + 0.5) / T - 0.5:
        rgb, _, _ = _composite(scene, float(offset + t * ell))
        acc = rgb if acc is None else acc + rgb
    blur = acc / T
    sharp, mask, lam = _composite(scene, float(offset))
    m = scene.margin
    sl = (slice(None), slice(m, blur.shape[1] - m))
    return {"blur": blur[sl], "sharp": sharp[sl], "mask": mask[sl], "lam": lam[sl]}


def camera(lin: np.ndarray, rng: np.random.Generator, cfg: SynthConfig, clean: bool = False) -> np.ndarray:
    """Sensor and ISP model. `clean=True` gives the noise-free, unsharpened, uncompressed target."""
    x = np.clip(lin, 0.0, 1.0)
    if not clean:
        read = rng.uniform(*cfg.read_noise)
        gain = rng.uniform(*cfg.shot_gain)
        x = x + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(read ** 2 + gain * x)
        x = np.clip(x, 0.0, 1.0)
    x = x ** (1.0 / cfg.gamma)
    if not clean:
        amount = rng.uniform(*cfg.sharpen)
        if amount > 0.02:
            x = np.clip(x + amount * (x - cv2.GaussianBlur(x, (0, 0), rng.uniform(0.8, 1.6))), 0.0, 1.0)
        if cfg.jpeg_quality is not None:
            q = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
            ok, buf = cv2.imencode(".jpg", (x[..., ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(x, dtype=np.float32)


def make_sample(cfg: SynthConfig, rng: np.random.Generator, ell: float | None = None) -> dict[str, np.ndarray]:
    """One training / test sample at native resolution.

    Returns: blur [H, W, 3] and sharp [H, W, 3] (display-referred, float32 in [0, 1]), mask [H, W],
    lam [H, W], ell (float, belt-plane blur length in px).
    """
    if ell is None:
        ell = float(rng.uniform(*cfg.ell_range))
    scene = random_scene(cfg, rng, margin=int(np.ceil(ell * cfg.lam_range[1])) + 4)
    r = render(scene, ell)
    exposure = rng.uniform(0.85, 1.2)
    return {
        "blur": camera(r["blur"] * exposure, rng, cfg),
        "sharp": camera(r["sharp"] * exposure, rng, cfg, clean=True),
        "mask": r["mask"],
        "lam": r["lam"],
        "ell": np.float32(ell),
    }


def make_sequence(
    cfg: SynthConfig,
    rng: np.random.Generator,
    n_frames: int = 2,
    duty_range: tuple[float, float] = (0.35, 0.9),
    exposure_ratios: tuple[float, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Consecutive frames of one scene, as a fixed camera sees a belt moving along +x.

    The inter-frame shift is S = ell / duty. Each frame gets independent sensor noise and compression.
    `exposure_ratios` scales the exposure time (hence the blur length) of each frame, to simulate a
    camera that alternates exposure times; brightness and noise are kept equal across frames, as if
    gain compensated, so any benefit comes from the different blur lengths alone. `ell` in the result
    is the blur length at ratio 1.

    Returns: blur, sharp [T, H, W, 3]; mask, lam [T, H, W]; ell and shift (belt-plane px), duty.
    """
    ell = float(rng.uniform(*cfg.ell_range))
    duty = float(rng.uniform(*duty_range))
    S = ell / duty
    lam_max = cfg.lam_range[1]
    margin = int(np.ceil((S * (n_frames - 1) / 2 + ell * max(exposure_ratios or (1.0,))) * lam_max)) + 6
    scene = random_scene(cfg, rng, margin=margin)
    exposure = rng.uniform(0.85, 1.2)
    frames = []
    ratios = exposure_ratios or (1.0,) * n_frames
    for k in range(n_frames):
        r = render(scene, ell * ratios[k], offset=(k - (n_frames - 1) / 2) * S)
        frames.append({
            "blur": camera(r["blur"] * exposure, rng, cfg),
            "sharp": camera(r["sharp"] * exposure, rng, cfg, clean=True),
            "mask": r["mask"], "lam": r["lam"],
        })
    out = {k: np.stack([f[k] for f in frames]) for k in ("blur", "sharp", "mask", "lam")}
    out.update({"ell": np.float32(ell), "shift": np.float32(S), "duty": np.float32(duty)})
    return out
