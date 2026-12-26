"""Unit tests. Run with:  python -m pytest -q tests   (or simply  python tests/test_beltfold.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from beltfold.baselines import wiener_candidates  # noqa: E402
from beltfold.boxmath import box_kernel_1d, box_mtf, wiener_bank_1d  # noqa: E402
from beltfold.estimators import (  # noqa: E402
    QUALITY_MIN, KinematicsTracker, belt_layer_mask, close_along, estimate_blur_length, estimate_blur_length_xref,
    motion_layers, object_mask, open_along, phase_correlation,
)
from beltfold.kinematics import Canonicalizer, FastCanonicalizer  # noqa: E402
from beltfold.losses import reblur_consistency, supervised_loss  # noqa: E402
from beltfold.metrics import psnr, textured_object_mask  # noqa: E402
from beltfold.model import BeltFoldConfig, BeltFoldNet, fold, shift_x, unfold  # noqa: E402
from beltfold.physics import box_blur_x  # noqa: E402
from beltfold.stream import STAGES, Restorer, summarise  # noqa: E402


# ------------------------------------------------------------------ box-blur algebra (the theory section)
def test_comb_recursion_is_exact_inverse():
    rng = np.random.default_rng(0)
    L, N = 12, 240
    s = rng.random(N)
    s[:L] = 0.3                                                   # one blur length of known belt anchors the solution
    hist = np.concatenate([np.full(L, 0.3), s])
    b = np.convolve(hist, np.ones(L) / L, mode="full")[L : L + N]
    rec = np.empty(N)
    rec[:L] = 0.3
    prev = np.concatenate([[0.3], b[:-1]])
    for n in range(L, N):
        rec[n] = rec[n - L] + L * (b[n] - prev[n])
    assert np.abs(rec - s).max() < 1e-10


def test_null_space_is_zero_mean_periodic():
    rng = np.random.default_rng(1)
    L = 12
    q = rng.standard_normal(L)
    q -= q.mean()
    assert np.abs(np.convolve(np.tile(q, 10), np.ones(L) / L, mode="valid")).max() < 1e-12


def test_polyphase_form_is_two_tap_and_rank_one_at_dc():
    rng = np.random.default_rng(2)
    L, M = 12, 9
    S = rng.random((M + 1, L))                                    # blocks m = -1 .. M-1
    flat = S.reshape(-1)
    b = np.convolve(flat, np.ones(L) / L, mode="full")[L : L + M * L].reshape(M, L)
    A0, A1 = np.tril(np.ones((L, L))) / L, np.triu(np.ones((L, L)), 1) / L
    assert np.abs(S[1:] @ A0.T + S[:-1] @ A1.T - b).max() < 1e-12
    assert np.linalg.matrix_rank(A0 + A1) == 1


# ------------------------------------------------------------------ kernels and the blur operator
def test_box_kernel_fractional_length():
    for L in (0.4, 1.0, 7.5, 12.0, 12.4):
        k = box_kernel_1d(L)
        assert abs(k.sum() - 1) < 1e-12 and (k >= 0).all()
        n = np.arange(len(k)) - (len(k) - 1) / 2
        assert abs((k * n).sum()) < 1e-12                          # centred
        # brute force: share of a finely sampled box of width L that falls into each unit pixel cell
        u = (np.arange(200_000) + 0.5) / 200_000 * L - L / 2
        ref = np.array([np.mean(np.abs(u - c) < 0.5) for c in n])
        assert np.abs(k - ref).max() < 1e-4


def test_box_blur_x_matches_convolution_and_varies_per_pixel():
    torch.manual_seed(0)
    img = torch.rand(2, 3, 4, 120)
    for L in (3.0, 12.0, 12.4):
        k = torch.from_numpy(box_kernel_1d(L)).float()
        r = (len(k) - 1) // 2
        ref = F.conv2d(F.pad(img, (r, r, 0, 0), mode="replicate").reshape(6, 1, 4, -1), k.view(1, 1, 1, -1)).reshape(2, 3, 4, 120)
        assert (box_blur_x(img, L) - ref).abs().max() < 1e-5
    ell = torch.full((2, 1, 4, 120), 12.0)
    ell[..., 60:] = 0.0                                            # static half stays untouched
    out = box_blur_x(img, ell)
    assert torch.equal(out[..., 60:], img[..., 60:])
    assert (out[..., :60] - box_blur_x(img, 12.0)[..., :60]).abs().max() < 1e-6


def test_wiener_bank_has_unit_dc_gain_and_inverts_in_band():
    bank = wiener_bank_1d([12.0, 13.9], [0.05, 0.3], taps=73)
    assert bank.shape == (4, 73)
    assert np.abs(bank.sum(axis=1) - 1).max() < 1e-5
    f = np.array([0.02, 0.04])                                     # well inside the main lobe of a 12 px box
    w = bank[0].astype(np.float64)
    n = np.arange(73) - 36
    Wf = (w[None, :] * np.cos(2 * np.pi * f[:, None] * n[None, :])).sum(1)
    K = box_mtf(12.0, f)
    assert np.abs(Wf * K - K * K / (K * K + 0.05)).max() < 0.03   # matches the Wiener response K^2 / (K^2 + eps)


# ------------------------------------------------------------------ network
def test_fold_unfold_roundtrip_and_layout():
    x = torch.arange(2 * 3 * 4 * 24, dtype=torch.float32).reshape(2, 3, 4, 24)
    y = fold(x, 2, 12)
    assert y.shape == (2, 72, 2, 2)
    assert torch.equal(unfold(y, 2, 12), x)
    # channel index = c * (fy * fx) + py * fx + px
    assert y[0, 0 * 24 + 1 * 12 + 5, 1, 1] == x[0, 0, 2 + 1, 12 + 5]


def test_shift_x_carries_content_with_the_belt():
    f = torch.arange(10.0).view(1, 1, 1, 10)
    assert torch.allclose(shift_x(f, 2.0)[..., 2:], f[..., :8])
    assert torch.allclose(shift_x(f, 2.5)[0, 0, 0, 3:], torch.arange(0.5, 7.0))


def test_model_shapes_and_dc_preservation():
    torch.manual_seed(0)
    cfg = BeltFoldConfig(width=16, n_blocks=2, fold_x=12, fold_y=2, strip_k=9, use_bank=True)   # experimental variant
    net = BeltFoldNet(cfg).eval()
    b = torch.rand(2, 3, 24, 96)
    with torch.no_grad():
        o = net(b)
    assert o["out"].shape == b.shape
    assert o["alpha"].shape == (2, cfg.n_hyp, 24, 96)
    assert torch.allclose(o["alpha"].sum(1), torch.ones(2, 24, 96), atol=1e-5)
    assert o["ell"].shape == (2, 1, 24, 96) and o["state"].shape == (2, 16, 12, 8)
    # At initialisation the residual head is zero, so the output is a convex mixture of unit-gain filters:
    # a constant image must come back unchanged.
    flat = torch.full((1, 3, 24, 96), 0.37)
    with torch.no_grad():
        assert (net(flat)["out"] - flat).abs().max() < 1e-4


def test_model_variants_and_recurrence():
    b = torch.rand(1, 3, 24, 96)
    for cfg in (
        BeltFoldConfig(width=16, n_blocks=2),                                              # default: plain, fold 4x4
        BeltFoldConfig(width=16, n_blocks=2, use_bank=True),
        BeltFoldConfig(width=16, n_blocks=2, strip_k=9, strip_dilation=3),
        BeltFoldConfig(width=16, n_blocks=2, fold_x=8, fold_y=3),
        BeltFoldConfig(width=16, n_blocks=2, recurrent=True),
        BeltFoldConfig(width=16, n_blocks=2, ell_head=True),
    ):
        net = BeltFoldNet(cfg).eval()
        with torch.no_grad():
            o1 = net(b)
            o2 = net(b, shift_x(o1["state"], 1.5)) if cfg.recurrent else o1
        assert o2["out"].shape == b.shape
        if cfg.ell_head:
            assert o1["ell"].shape == (1, 1, 24, 96) and float(o1["ell"].min()) >= 0
    # the default network starts as the identity (zero-initialised residual head)
    net = BeltFoldNet(BeltFoldConfig(width=16, n_blocks=2)).eval()
    with torch.no_grad():
        assert torch.equal(net(b)["out"], b)


def test_training_step_reduces_loss():
    torch.manual_seed(0)
    net = BeltFoldNet(BeltFoldConfig(width=16, n_blocks=2))
    sharp = F.interpolate(torch.rand(4, 3, 6, 24), size=(24, 96), mode="bicubic").clamp(0, 1)
    blur = box_blur_x(sharp, 12.0)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    first = last = None
    for _ in range(25):
        loss = supervised_loss(net(blur)["out"], sharp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        last = loss.item()
    assert last < first


def test_reblur_consistency_is_zero_for_the_truth_and_has_gradients():
    torch.manual_seed(0)
    sharp = torch.rand(1, 3, 8, 96) * 0.8 + 0.1
    lin = sharp ** 2.2
    observed = box_blur_x(lin, 12.0) ** (1 / 2.2)
    assert float(reblur_consistency(sharp, observed, 12.0)) < 2e-3          # only the Charbonnier floor remains
    pred = (sharp + 0.05 * torch.randn_like(sharp)).clamp(0.01, 1).requires_grad_(True)
    ell = torch.full((1, 1, 8, 96), 11.0, requires_grad=True)
    reblur_consistency(pred, observed, ell).backward()
    assert pred.grad.abs().sum() > 0 and ell.grad.abs().sum() > 0


# ------------------------------------------------------------------ kinematics
def test_canonicalizer_roundtrip_and_scale():
    can = Canonicalizer(L_star=12, fold_x=12, fold_y=2)
    img = torch.rand(1, 3, 37, 250)
    c, meta = can.to_canonical(img, ell=9.3)
    assert c.shape[-1] % 12 == 0 and c.shape[-2] % 2 == 0
    assert abs(9.3 * meta.scale_x - 12) < 0.3                                # blur length becomes L_star
    assert can.from_canonical(c, meta).shape == img.shape
    smooth = F.interpolate(torch.rand(1, 3, 6, 30), size=(36, 252), mode="bicubic").clamp(0, 1)
    c, meta = can.to_canonical(smooth, ell=9.3)
    assert (can.from_canonical(c, meta) - smooth).abs().max() < 0.02
    vert = Canonicalizer(L_star=12, belt_axis="y")
    c, meta = vert.to_canonical(torch.rand(1, 3, 250, 36), ell=9.3)
    assert vert.from_canonical(c, meta).shape == (1, 3, 250, 36)


def test_fast_canonicalizer_matches_canonicalizer_and_pads_to_bucket():
    torch.manual_seed(0)
    fast = FastCanonicalizer(L_star=6, fold_x=4, fold_y=4, belt_axis="y", bucket=32)
    x = torch.rand(1, 3, 37, 250)                                                # [B, C, H, W], resampled along W
    for n_out in (96, 164, 400):                                                 # down and up
        ref = F.interpolate(x, size=(37, n_out), mode="bicubic", align_corners=False, antialias=True)
        assert (x @ fast.resample_matrix(250, n_out, x) - ref).abs().max() < 1e-5, n_out
    assert len(fast._mats) == 3
    img = torch.rand(2, 3, 203, 61)                                              # belt along y: 203 px along the belt
    exact = Canonicalizer(L_star=6, fold_x=4, fold_y=4, belt_axis="y")
    for ell in (3.1, 7.3, 11.0):
        c0, m0 = exact.to_canonical(img, ell)
        c1, m1 = FastCanonicalizer(L_star=6, fold_x=4, fold_y=4, belt_axis="y", bucket=0).to_canonical(img, ell)
        assert c1.shape == c0.shape and torch.equal(c1, c0) and m1 == m0         # bucket 0: the same frame
        c, m = fast.to_canonical(img, ell)
        assert c.shape[-1] % 32 == 0 and c.shape[-2] % 4 == 0 and m == m0
        assert torch.equal(c[..., : m.canon_w], c0)                               # the frame itself, then the padding:
        assert torch.equal(c[..., m.canon_w :], c0[..., -1:].expand(-1, -1, -1, c.shape[-1] - m.canon_w))   # last column repeated
        assert torch.equal(fast.from_canonical(c, m), exact.from_canonical(c0, m0))
        assert fast.from_canonical(c, m).shape == img.shape
    widths = {fast.to_canonical(img, ell)[0].shape[-1] for ell in np.linspace(7.0, 7.6, 13)}
    assert len(widths) <= 2, widths                                              # a speed that wobbles: few shapes


def test_restorer_cpu_paths_agree():
    """The current and the former per-frame path give the same frame, apart from where the network sees the padding."""
    torch.manual_seed(0)
    cfg = BeltFoldConfig(L_star=6, width=16, n_blocks=2)
    net = BeltFoldNet(cfg).eval()
    for p in net.parameters():                                                   # make the zero-initialised heads non-trivial
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    rng = np.random.default_rng(0)
    bgr = (rng.random((240, 90, 3)) * 255).astype(np.uint8)                      # [H, W, 3], belt along y
    cpu = torch.device("cpu")
    outs = {}
    for legacy in (True, False):
        r = Restorer(net, cfg, "y", cpu, bucket=32, legacy=legacy)
        out, t, new = r(bgr, 7.3)
        assert out.shape == bgr.shape and out.dtype == np.uint8 and new
        assert set(t) == set(STAGES) and all(v >= 0 for v in t.values())
        out2, _, new2 = r(bgr, 7.3)
        assert not new2 and np.array_equal(out, out2)
        outs[legacy] = out.astype(int)
    d = np.abs(outs[True] - outs[False])
    assert d[:120].max() <= 1, d[:120].max()                                     # far from the padded end of the belt
    assert d.mean() < 0.5, d.mean()
    s = summarise([{k: 1.0 for k in STAGES}, {k: 3.0 for k in STAGES}])
    assert s["total"] == 2.0 * len(STAGES) and s["network"] == 2.0
    r = Restorer(net, cfg, "y", cpu, bucket=32)                                  # warm-up: shapes built before the first frame
    n = r.warmup(240, 90, 6.0, 9.0)
    assert n >= 1 and r.warmup(240, 90, 6.0, 9.0) == 0
    assert not r(bgr, 7.3)[2]                                                    # its shape was built in the warm-up


def _textured(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(w)
    f[0] = 1
    spec = (rng.standard_normal((h, len(f))) + 1j * rng.standard_normal((h, len(f)))) / f
    x = np.fft.irfft(spec, n=w)
    return (x - x.min()) / (x.max() - x.min())


def test_blur_length_estimator_on_clean_texture():
    tex = torch.from_numpy(_textured(64, 512, 0)).float()[None, None]
    for L in (8.0, 13.5, 21.0):
        b = box_blur_x(tex, L)[0, 0].numpy()
        est, conf, _ = estimate_blur_length(b, lmax=40)
        assert abs(est - L) < 0.35 and conf > 0.3, (L, est, conf)


def test_phase_correlation_ignores_static_content():
    tex = _textured(96, 256, 3)
    static = _textured(96, 256, 4)
    a = tex.copy()
    b = np.roll(tex, 17, axis=1)
    a[:20], b[:20] = static[:20], static[:20]                                # a static rail occupies 20 rows
    dx, dy, q = phase_correlation(a, b, min_shift=1.5)
    assert abs(dx - 17) < 0.2 and abs(dy) < 0.2 and q > 8


def _speckle(h: int, w: int, seed: int) -> np.ndarray:
    """Isotropic dark blotches on a bright ground (egg-shell-like), [h, w] in (0, 1], linear light."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]

    def band(sigma: float) -> np.ndarray:
        z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))).real
        return z / z.std()

    tex = 0.62 + 0.05 * band(9.0) - 0.42 * (band(4.0) > 0.9) - 0.30 * (band(1.6) > 1.6)
    lens = np.exp(-2 * (np.pi * 0.8) ** 2 * (fx ** 2 + fy ** 2))                # the same small blur in both directions
    return np.clip(np.fft.ifft2(np.fft.fft2(tex) * lens).real, 0.05, 1.0)


def test_xref_blur_length_on_speckle():
    tex = torch.from_numpy(_speckle(384, 640, 0)).float()[None, None]
    for L in (0.0, 3.0, 5.0, 9.0):
        b = (box_blur_x(tex, L) if L > 0 else tex)[0, 0].numpy()
        est, conf, d = estimate_blur_length_xref(b)
        assert abs(est - L) < max(0.6, 0.12 * L) or (L == 0.0 and est < 1.2), (L, est, d["ell_spectral"], d["ell_edge"])
        assert (conf > 0.5 and d["fit_rms"] < 0.3) or L == 0.0, (L, conf, d["fit_rms"])
        assert conf < 0.4 or L > 0.0, (L, conf)                                 # a sharp frame is not a confident reading
    # the classical estimator cannot see 3 px; this one can, and neither is fooled by the other axis
    short = box_blur_x(tex, 3.0)[0, 0].numpy()
    assert estimate_blur_length(short, lmax=12.0)[1] < 0.15
    est_t, _, _ = estimate_blur_length_xref(np.ascontiguousarray(box_blur_x(tex, 5.0)[0, 0].numpy().T))
    assert est_t < 1.0, est_t                                                    # blur across the measured axis reads as none
    est_odd, _, _ = estimate_blur_length_xref(box_blur_x(tex, 5.0)[0, 0].numpy(), patch=49)      # odd windows are rounded down
    assert abs(est_odd - 5.0) < 0.8, est_odd
    assert estimate_blur_length_xref(np.zeros((40, 40)))[1] == 0.0               # too small for a window: no measurement


def test_xref_ignores_structure_uniform_across_the_belt():
    """A rod conveyor: bars that run across the belt cover most of the frame, speckled objects lie on them."""
    h, w = 384, 640
    tex = _speckle(h, w, 3)
    yy, xx = np.mgrid[:h, :w]
    rods = (xx % 60) < 26                                                         # belt along x: rods are uniform along y
    scene = np.where(rods, 0.30 + 0.02 * _speckle(h, w, 4), 0.08)                 # rough bright rods over dark gaps
    rng = np.random.default_rng(0)
    for _ in range(9):                                                            # objects on top: 100 px discs of speckle
        cy, cx = rng.integers(60, h - 60), rng.integers(60, w - 60)
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 < 50 ** 2
        scene = np.where(disc, tex, scene)
    scene = torch.from_numpy(scene).float()[None, None]
    for L in (0.0, 4.0, 7.0):
        b = (box_blur_x(scene, L) if L > 0 else scene)[0, 0].numpy()
        est, conf, d = estimate_blur_length_xref(b, mask=np.ones((h, w), bool))
        assert d["n_rodlike"] > d["n_patches"] > 20, (d["n_rodlike"], d["n_patches"])     # most windows are rods, and are dropped
        assert abs(est - L) < max(1.2, 0.12 * L), (L, est, d["ell_spectral"], d["ell_edge"])
        assert conf > 0.5 or L == 0.0, (L, conf)
        assert d["centres"].shape == (d["n_patches"], 2) and d["window"] == 64 and d["scale"] in (1, 2)   # same window on the frame at both levels
        if L == 0.0:                                                              # the stripe reading needs the same screen
            from beltfold.estimators import along_belt_excess
            e_all = along_belt_excess(b, mask=np.ones((h, w), bool))              # rods included: they read as stripes
            e_obj = along_belt_excess(b, patch=d["window"], centres=d["centres"])  # the windows the estimator kept
            assert e_all > 6.0 and abs(e_obj) < 3.0, (e_all, e_obj)
    # without the screen the rods are measured too: the two estimates are pulled apart
    b = box_blur_x(scene, 7.0)[0, 0].numpy()
    _, _, d_on = estimate_blur_length_xref(b, mask=np.ones((h, w), bool))
    _, _, d_off = estimate_blur_length_xref(b, mask=np.ones((h, w), bool), rod_max=1.0)
    assert abs(d_on["ell_spectral"] - d_on["ell_edge"]) < 1.5 < abs(d_off["ell_spectral"] - d_off["ell_edge"]), (d_on, d_off)
    assert d_off["n_rodlike"] == 0
    # a frame of rods alone gives no reading, and says why
    bare = np.where(rods, 0.30 + 0.02 * _speckle(h, w, 4), 0.08)
    e0, c0, d0 = estimate_blur_length_xref(box_blur_x(torch.from_numpy(bare).float()[None, None], 5.0)[0, 0].numpy(), mask=np.ones((h, w), bool))
    assert c0 < 0.4 and d0["n_rodlike"] >= 0.9 * d0["n_checked"], (e0, c0, d0["n_rodlike"], d0["n_checked"])


def test_textured_object_mask_marks_speckled_objects_not_rods():
    """The object mask behind the "objects alone" scores: speckled discs on a rod conveyor, belt along x."""
    h, w = 384, 640
    yy, xx = np.mgrid[:h, :w]
    scene = np.where((xx % 60) < 26, 0.30, 0.08)                                  # rods are uniform across the belt (along y)
    centres = [(100, 120), (250, 330), (130, 520)]
    discs = np.zeros((h, w), bool)
    for cy, cx in centres:
        discs |= (yy - cy) ** 2 + (xx - cx) ** 2 < 50 ** 2
    scene = np.where(discs, _speckle(h, w, 3), scene)
    bgr = np.repeat((np.clip(scene, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., None], 3, axis=2)
    m = textured_object_mask(bgr, 100, "x")
    inner = np.zeros((h, w), bool)
    far = np.ones((h, w), bool)
    for cy, cx in centres:
        inner |= (yy - cy) ** 2 + (xx - cx) ** 2 < 30 ** 2
        far &= (yy - cy) ** 2 + (xx - cx) ** 2 > 75 ** 2
    assert m[inner].mean() > 0.8 and m[far].mean() < 0.02, (m[inner].mean(), m[far].mean())
    m_y = textured_object_mask(np.ascontiguousarray(np.rot90(bgr)), 100, "y")     # the same scene with the belt along y
    assert (np.rot90(m) == m_y).mean() > 0.98
    for axis in ("x", "y"):                                                       # nothing to find in a flat frame, or in rods alone
        assert not textured_object_mask(np.full((h, w, 3), 90, np.uint8), 100, axis).any()
    rods_only = np.repeat((np.where((xx % 60) < 26, 0.30, 0.08) ** (1 / 2.2) * 255).astype(np.uint8)[..., None], 3, axis=2)
    assert not textured_object_mask(rods_only, 100, "x").any()
    # PSNR restricted to the mask sees an error on the objects that the whole-frame figure dilutes
    a = scene.astype(np.float32)
    b = a.copy()
    b[discs] += 0.05
    assert psnr(b, a, m) < psnr(b, a) - 5.0


def test_wiener_reference_tries_linear_light():
    """With a clean blur the fair reference is the filter in linear light: it must not be scored on encoded values only."""
    sharp = torch.from_numpy(_speckle(96, 384, 5)).float()[None, None].clamp(0, 1) ** (1 / 2.2)      # encoded sharp image
    blur = (box_blur_x(sharp ** 2.2, 6.0).clamp(0, 1) ** (1 / 2.2) * 255).round() / 255              # box in linear light, 8 bits
    crop = (slice(None), slice(None), slice(None), slice(40, -40))

    def score(y: torch.Tensor) -> float:
        return psnr(y[crop].numpy(), sharp[crop].numpy())

    best = {"gamma": -1.0, "linear": -1.0}
    keys = set()
    for (dom, eps, prior), y in wiener_candidates(blur, 6.0):
        assert y.shape == blur.shape and float(y.min()) >= 0.0 and float(y.max()) <= 1.0
        best[dom] = max(best[dom], score(y))
        keys.add((dom, eps, prior))
    assert {k[2] for k in keys} == {0.0, 1.0, 2.0, 3.0} and len(keys) == 2 * 4 * len({k[1] for k in keys})   # every combination, once
    assert best["linear"] > best["gamma"] + 1.0 and best["linear"] > score(blur) + 6.0, (best, score(blur))


def test_wiener_fft_keeps_the_mean_and_a_prior_helps_against_noise():
    """The Fourier-domain filter has unit gain at zero frequency; against noise a regulariser that rises with frequency beats a flat one."""
    from beltfold.baselines import wiener_fft

    rng = np.random.default_rng(1)
    sharp = torch.from_numpy(_speckle(128, 384, 9)).float()[None, None].clamp(0, 1)
    blur = box_blur_x(sharp, 7.0)
    y = wiener_fft(blur, 7.0, 1e-3)
    assert y.shape == blur.shape and abs(float(y.mean()) - float(blur.mean())) < 1e-4
    noisy = blur + torch.from_numpy(rng.normal(0, 0.02, blur.shape)).float()
    crop = (slice(None), slice(None), slice(8, -8), slice(40, -40))

    def best(prior: float) -> float:
        return max(psnr(wiener_fft(noisy, 7.0, eps, prior)[crop].numpy(), sharp[crop].numpy()) for eps in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3))

    assert best(2.0) > best(0.0) + 0.3 > psnr(noisy[crop].numpy(), sharp[crop].numpy()) + 1.0, (best(2.0), best(0.0))


def test_along_belt_excess_reads_stripes_that_the_blur_reading_takes_for_sharpness():
    """An inverse filter that is told a blur length 10 % too long draws stripes: the blur reading calls them sharp, the excess does not."""
    from beltfold.baselines import wiener_fft
    from beltfold.estimators import along_belt_excess

    sharp = _speckle(256, 384, 3)
    blur = box_blur_x(torch.from_numpy(sharp)[None, None], 6.0)
    exact = wiener_fft(blur, 6.0, 5e-4)[0, 0].numpy().clip(0.01, 1.0)
    striped = wiener_fft(blur, 6.6, 5e-4)[0, 0].numpy().clip(0.01, 1.0)
    e_sharp, e_blur, e_exact, e_striped = (along_belt_excess(a) for a in (sharp, blur[0, 0].numpy(), exact, striped))
    assert abs(e_sharp) < 3.0 and e_blur <= e_sharp + 0.5 and abs(e_exact - e_sharp) < 1.0 and e_striped > e_sharp + 3.0, (e_sharp, e_blur, e_exact, e_striped)
    assert estimate_blur_length_xref(striped)[0] < 1.0                           # the blur reading sees nothing wrong


def test_blur_shift_errs_towards_a_blur_that_is_too_short():
    """The shift the pipeline computes the blur from: steady speed as measured, never above the frame's own shift, lower while slowing."""
    from infer_video import blur_shift

    assert blur_shift([20.0, 20.0, 20.0]) == 20.0 and blur_shift([7.0]) == 7.0
    assert blur_shift([7.0, 14.0, 20.0]) == 14.0                                 # speeding up: capped by the median, nothing added
    assert blur_shift([20.0, 20.0, 13.0]) == 9.5 and blur_shift([20.0, 13.0, 7.0]) == 4.0   # slowing down: half the drop taken off
    assert blur_shift([20.0, 20.0, 40.0]) == 20.0                                # one outlier does not lengthen the blur


def test_camera_shift_reads_subpixel_displacement_and_leaves_its_inputs_alone():
    """OpenCV's phase correlation windows its inputs in place when the frame needs no padding (720p, 1080p)."""
    import cv2
    from extract_frames import camera_shift, correlation, thumbnail

    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.random((720, 1280)).astype(np.float32), (0, 0), 3.0)
    a = (a - a.min()) / (a.max() - a.min())
    for d in (0.0, 0.4, 0.8):
        b = cv2.warpAffine(a, np.float32([[1, 0, d], [0, 1, 0]]), (1280, 720), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        a0, b0 = a.copy(), b.copy()
        assert abs(camera_shift(a, b) - d) < 0.15, (d, camera_shift(a, b))
        assert np.array_equal(a, a0) and np.array_equal(b, b0)
    t = thumbnail(a, None)
    assert t.shape == (108, 192) and correlation(t, t) > 0.999
    assert correlation(t, thumbnail(cv2.GaussianBlur(rng.random((720, 1280)).astype(np.float32), (0, 0), 3.0), None)) < 0.5
    assert thumbnail(a, (320, 0, 960, 720)).shape == (216, 192)


def test_extract_frames_stopped_skips_a_repeated_frame_of_a_running_belt():
    """A phone repeats a frame now and then; against the frame before, the repeat of a running belt looks standing (video 2,
    frame 4605). extract_frames.py --stopped must keep the real stop and not the repeat."""
    import subprocess
    import tempfile

    import cv2

    rng = np.random.default_rng(11)
    W, H, C = 320, 240, 2600
    yy, xx = np.mgrid[:C, :W]
    canvas = np.full((C, W, 3), 60, np.float32)
    canvas[(yy // 30) % 2 == 0] = 150                                                 # rods across the belt (belt along y)
    canvas += rng.normal(0, 4, canvas.shape).astype(np.float32)
    for k, cy in enumerate(range(80, C - 80, 110)):
        cx = 70 + 90 * (k % 3)
        egg = ((xx - cx) / 28) ** 2 + ((yy - cy) / 38) ** 2 <= 1
        canvas[egg] = 220
        canvas[egg & (rng.random((C, W)) < 0.02)] = 110
    canvas = np.clip(canvas, 0, 255)
    speeds = [12.0] * 40 + [0.0] * 20 + [12.0] * 30                                  # run, stand (frames 41-60), run
    pos, frames = 50.0, []
    for v in speeds:
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(7):
            p = pos + 0.5 * v * ((k + 0.5) / 7 - 0.5)
            acc += cv2.warpAffine(canvas, np.float32([[1, 0, 0], [0, 1, -p]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frames.append(np.clip(acc / 7 + rng.normal(0, 1.0, (H, W, 3)), 0, 255).astype(np.uint8))
        pos += v
    frames[20] = frames[19].copy()                                                    # the repeat, looked at with --every 10 (19 -> 20)
    with tempfile.TemporaryDirectory() as d:
        video = str(Path(d) / "belt.avi")
        vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
        for f in frames:
            vw.write(f)
        vw.release()
        out = Path(d) / "sharp"
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "extract_frames.py"), video, "--stopped", "--every", "10", "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        names = sorted(p.name for p in out.glob("*.png"))
    assert names == ["belt_0000050.png"], (names, r.stdout[-1500:])                  # the stop, once; not the repeat at 20
    assert "1 repeated frame" in r.stdout, r.stdout[-1500:]


def test_blur_dataset_kernel_and_belt_direction():
    """make_blur_dataset.py: the line kernel is a box of the asked length along the asked direction, the belt direction is
    read off the rods (across them), and the blur of a frame along that direction leaves the across-belt profile alone."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import cv2
    from make_blur_dataset import belt_direction, blur_along, line_kernel

    for L in (3.0, 9.35):
        k = line_kernel(L, 90.0)                                                      # along y
        assert abs(k.sum() - 1.0) < 1e-6 and k.shape[0] == k.shape[1]
        col = k.sum(axis=0)
        assert col[k.shape[1] // 2] > 0.999 and (k.sum(axis=1) > 1e-6).sum() in (int(np.ceil(L)), int(np.ceil(L)) + 1)
        t = np.arange(k.shape[0]) - k.shape[0] // 2
        assert abs(np.sqrt(12 * (k.sum(axis=1) * t ** 2).sum()) - L) < 0.35               # box-equivalent length
        kx = line_kernel(L, 0.0)
        assert np.allclose(kx, k.T, atol=1e-6)
    rng = np.random.default_rng(2)
    H, W = 360, 480
    yy = np.mgrid[:H, :W][0]
    frame = np.full((H, W, 3), 70, np.uint8)
    frame[(yy // 24) % 2 == 0] = 160                                                  # horizontal rods: the belt runs along y
    frame = np.clip(frame.astype(np.float32) + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
    theta, coh = belt_direction(frame)
    assert abs(abs(theta) - 90.0) < 3.0 and coh > 0.5, (theta, coh)
    theta_t, _ = belt_direction(np.ascontiguousarray(frame.transpose(1, 0, 2)))
    assert abs(theta_t) < 3.0, theta_t
    b = blur_along(frame, 8.0, theta)
    lin = lambda im: (im.astype(np.float64) / 255.0) ** 2.2                            # the blur averages linear light
    assert np.abs(lin(b)[8:-8].mean(axis=0) - lin(frame)[8:-8].mean(axis=0)).max() < 0.01     # columns' means kept
    assert np.abs(np.diff(b[:, 100, 0].astype(float))).max() < np.abs(np.diff(frame[:, 100, 0].astype(float))).max() * 0.6


def test_motion_layers_and_belt_mask():
    bg, fg = _speckle(240, 320, 1), _speckle(240, 320, 2)
    obj = np.zeros((240, 320), bool)
    obj[60:170, 90:230] = True                                                   # an object riding the belt
    bar = np.zeros((240, 320), bool)
    bar[200:208, 40:300] = True                                                  # a thin rod moving with it
    S = 9

    def frame(shift: int) -> np.ndarray:
        m = np.roll(obj | bar, shift, axis=0)
        return np.where(m, np.roll(fg, shift, axis=0), bg)

    a, b = frame(0), frame(S)
    layers = motion_layers(a, b, n=2, min_shift=0.0)
    assert any(abs(dx) < 0.3 and abs(dy - S) < 0.3 for dx, dy, _ in layers), layers
    assert any(abs(dx) < 0.3 and abs(dy) < 0.3 for dx, dy, _ in layers), layers
    dx, dy, q = phase_correlation(a, b, min_shift=1.5)
    belt, static = belt_layer_mask(a, b, (dx, dy))
    truth = np.roll(obj, S, axis=0)
    inter, union = (belt & truth).sum(), (belt | truth).sum() - np.roll(bar, S, axis=0).sum()
    assert inter / truth.sum() > 0.85 and inter / union > 0.6, (inter / truth.sum(), inter / union)
    assert static[:40].mean() > 0.8 and (static & truth).sum() / truth.sum() < 0.03       # a few boundary blocks at most
    objects = open_along(belt, 25, axis=0)                                       # belt along y: drop what is thinner than 25 px
    assert not objects[S + 198 : S + 210].any() and (objects & truth).sum() / truth.sum() > 0.8


def test_open_along_removes_thin_parts_only():
    m = np.zeros((40, 40), bool)
    m[10:14, :] = True
    m[20:35, 5:30] = True
    o = open_along(m, 9, axis=0)
    assert not o[10:14].any() and o[20:35, 5:30].all() and o.sum() == 15 * 25
    assert open_along(m, 9, axis=1)[10:14].all()
    g = np.zeros((30, 60), bool)
    g[5:25, 10:25] = g[5:25, 30:50] = True                                       # one object, split by a 5 px gap
    assert close_along(g, 9, axis=1)[5:25, 10:50].all() and close_along(g, 9, axis=1).sum() == 20 * 40
    assert close_along(g, 3, axis=1).sum() == g.sum()                             # narrower line: gap stays
    both = g.copy()
    both[27:29, :] = True                                                        # plus a thin rod
    o = object_mask(both, belt_axis=0, bar=9, gap=9)
    assert o[5:25, 10:50].all() and not o[27:29].any()
    assert (object_mask(both.astype(np.uint8) * 255, belt_axis=0, bar=9, gap=9) == o).all()      # 0/255 masks are masks too


def test_phase_correlation_on_awkward_frame_sizes():
    """421 rows (a prime: the FFT would be slow) are cropped to 420; the shift is the same."""
    from beltfold.estimators import _fft_crop

    assert _fft_crop(np.zeros((421, 643))).shape == (420, 640)
    assert _fft_crop(np.zeros((1080, 1920))).shape == (1080, 1920)
    for h, w in ((421, 643), (360, 640)):
        tex = _speckle(h, w, 7)
        for dy in (13, -6):
            dx, dy_, q = phase_correlation(tex, np.roll(tex, dy, axis=0), min_shift=1.0)
            assert abs(dx) < 0.2 and abs(dy_ - dy) < 0.2 and q > QUALITY_MIN, (h, w, dy, dx, dy_, q)


def test_gpu_shift_equals_phase_correlation():
    """beltfold/gpu_shift.py in PyTorch (here on the CPU) gives the NumPy result, keeping the previous spectrum."""
    from beltfold.gpu_shift import GpuShift

    gs = GpuShift("cpu")
    seq = [_speckle(421, 643, 9)]
    for d in (13, 12, -7, 0):                                                    # the last pair: no motion
        seq.append(np.roll(seq[-1], d, axis=0))
    assert gs(seq[0], min_shift=1.0) is None                                     # the first frame has no partner
    for a, b in zip(seq, seq[1:]):
        r, c = gs(b, min_shift=1.0), phase_correlation(a, b, min_shift=1.0)
        if c[2] < QUALITY_MIN:                                                   # no motion: both find nothing (the noise peak may differ)
            assert r[2] < QUALITY_MIN, (r, c)
            continue
        assert abs(r[0] - c[0]) < 1e-3 and abs(r[1] - c[1]) < 1e-3 and abs(r[2] - c[2]) < 1e-3 * c[2], (r, c)
    g2 = GpuShift("cpu")
    g2(seq[0], min_shift=0.0, max_shift=1.45)
    r, c = g2(seq[0] + 1e-3, min_shift=0.0, max_shift=1.45), phase_correlation(seq[0], seq[0] + 1e-3, min_shift=0.0, max_shift=1.45)
    assert abs(r[0] - c[0]) < 1e-3 and abs(r[1] - c[1]) < 1e-3                  # the static layer, as for camera shake
    g2.reset()
    assert g2(seq[1]) is None


def test_sr_head_and_phase_recurrence_shapes():
    """A network with `sr` returns sr times the input size; the phase channel changes the output only when the state is used."""
    torch.manual_seed(0)
    net = BeltFoldNet(BeltFoldConfig(L_star=6, width=16, n_blocks=2, recurrent=True, phase=True, sr=3)).eval()
    for p in net.parameters():
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)
    b = torch.rand(2, 3, 24, 48)
    with torch.no_grad():
        o = net(b)
        assert o["out"].shape == (2, 3, 72, 144) and o["state"].shape == (2, 16, 6, 12)
        o1 = net(b, shift_x(o["state"], 2.0), phase=torch.tensor([0.3, -0.2]))
        o2 = net(b, shift_x(o["state"], 2.0), phase=torch.tensor([0.0, 0.0]))
        assert (o1["out"] - o2["out"]).abs().max() > 1e-6                      # the phase is seen
        assert (net(b)["out"] - o["out"]).abs().max() < 1e-6                     # stateless calls repeat
    plain = BeltFoldNet(BeltFoldConfig(L_star=6, width=16, n_blocks=2, sr=2))
    assert plain(b)["out"].shape == (2, 3, 48, 96)


def test_egg_silhouettes_and_descriptors():
    """The classical segmenter finds a bright ovoid on a rod background and its descriptors read the shape."""
    from beltfold.shape import compare, egg_silhouettes, ramp_extent_bias

    H, W = 420, 500
    yy, xx = np.mgrid[:H, :W]
    frame = np.full((H, W, 3), 60, np.uint8)
    frame[(yy // 60) % 2 == 0] = 150                                                  # rods across the belt (the belt runs along y)
    egg = ((xx - 250) / 62) ** 2 + ((yy - 210) / (85 * (1 + 0.15 * np.tanh((yy - 210) / 40)))) ** 2 <= 1
    frame[egg] = 235
    eggs = egg_silhouettes(frame, "y", size=170)
    assert len(eggs) == 1, len(eggs)
    d = eggs[0].descriptors
    assert 165 < d["length"] < 185 and 118 < d["width"] < 132 and 0.65 < d["shape_index"] < 0.78 and d["asymmetry"] > 0.04
    assert abs(d["extent_along"] - d["length"]) < 3 and abs(d["extent_across"] - d["width"]) < 3
    stretched = np.roll(frame, 0, axis=0).copy()
    stretched[(np.abs(yy - 210) <= 95) & (np.abs(xx - 250) <= 1)] = 235                 # a 1-px spine does not change the hull much
    res = compare(eggs, egg_silhouettes(stretched, "y", size=170))
    assert res["matched"] == [1.0] and res["iou"][0] > 0.95 and abs(res["extent_across"][0]) <= 2
    assert ramp_extent_bias(9.5, 0.5) == 0.0 and abs(ramp_extent_bias(10.0, 0.3) - 4.0) < 1e-9


def test_own_segmenter_hook_and_instance_masks():
    """A segmenter file is imported and judged on its own outline; specks, holes, cut eggs and non-eggs are handled;
    the crop helper of the template pastes masks back in place; the egg-weighted loss weights what it should."""
    import tempfile

    from beltfold.losses import charbonnier
    from beltfold.shape import compare, eggs_from_instances, load_segmenter

    H, W = 300, 400
    yy, xx = np.mgrid[:H, :W]
    egg = ((xx - 200) / 60) ** 2 + ((yy - 150) / 80) ** 2 <= 1
    noisy = egg.copy()
    noisy[140:160, 195:205] = False                                                   # a hole
    noisy[10:14, 10:14] = True                                                        # a speck far away
    cut = ((xx - 20) / 60) ** 2 + ((yy - 150) / 80) ** 2 <= 1                          # an egg cut by the frame edge
    tiny = ((xx - 350) / 6) ** 2 + ((yy - 40) / 8) ** 2 <= 1                            # not an egg
    eggs = eggs_from_instances([noisy, cut, tiny], "y", size=160)
    assert len(eggs) == 1 and abs(eggs[0].area - egg.sum()) < 0.01 * egg.sum() and not eggs[0].mask[12, 12]
    assert eggs[0].mask[150, 200] and 155 < eggs[0].descriptors["extent_along"] < 165
    assert len(eggs_from_instances([cut], "y", size=160, keep_edge=True)) == 1
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "my_segmenter.py"
        path.write_text("import numpy as np\n"
                        "LEVEL = 128\n"
                        "def segment(bgr):\n"
                        "    return [bgr[..., 0] > LEVEL]\n")
        seg = load_segmenter(path)
        assert len(load_segmenter(path, {"LEVEL": 300})(np.full((8, 8, 3), 255, np.uint8))[0].nonzero()[0]) == 0   # a setting overrides the file's constant
        try:
            load_segmenter(path, {"NOPE": 1})
            assert False, "an unknown setting must be refused"
        except AttributeError:
            pass
        frame = np.zeros((H, W, 3), np.uint8)
        frame[egg] = 255
        found = eggs_from_instances(seg(frame), "y", size=160)
        res = compare(eggs, found)
        assert res["matched"] == [1.0] and res["iou"][0] > 0.99 and res["boundary_px"][0] < 0.5
        (Path(d) / "bad.py").write_text("x = 1\n")
        try:
            load_segmenter(Path(d) / "bad.py")
            assert False, "a file without segment() must be refused"
        except AttributeError:
            pass
    from segmenter_template import pick_mask, segment_in_crops

    frame = np.zeros((H, W, 3), np.uint8)
    frame[egg] = 255
    calls = []

    def segment_crop(crop, box):
        calls.append((crop.shape, box))
        return pick_mask([crop[..., 0] > 128, np.zeros(crop.shape[:2], bool)], box)

    masks = segment_in_crops(frame, [(140.0, 70.0, 260.0, 230.0)], segment_crop, margin=0.35, crop_min=100)
    assert len(masks) == 1 and masks[0].shape == (H, W) and np.array_equal(masks[0], egg)
    (shape, box) = calls[0]
    assert shape[0] == shape[1] and 200 <= shape[0] <= 280 and abs((box[0] + box[2]) / 2 - shape[1] / 2) <= 1   # square crop, box centred
    p, t = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    occ = torch.zeros(2, 1, 8, 8)
    occ[:, :, :4] = 1
    d = torch.sqrt((p - t) ** 2 + 1e-6)
    ref = (3 * d[:, :, :4].sum() + d[:, :, 4:].sum()) / (3 * d[:, :, :4].numel() + d[:, :, 4:].numel())
    assert abs(float(charbonnier(p, t, weight=1 + 2 * occ) - ref)) < 1e-6
    assert abs(float(charbonnier(p, t, weight=torch.ones(2, 1, 8, 8)) - charbonnier(p, t))) < 1e-6


def test_restorer_hook_single_and_sequence():
    """A restorer file is imported with its settings, a video method gets a synthetic sequence with the frame under test
    in the middle, and the tiled fallback of the wrappers blends to the whole-frame result for a local method."""
    import tempfile

    from beltfold.restorers import load_restorer, run_restorer, translate_x, translated_sequence

    img = np.random.default_rng(0).random((24, 40, 3), np.float32)
    moved = translate_x(img, 3)
    assert np.array_equal(moved[:, 3:], img[:, :-3]) and np.array_equal(moved[:, 0], img[:, 0]) and np.array_equal(translate_x(img, -2)[:, :-2], img[:, 2:])
    seq = translated_sequence(img, 5, 2.6)                                             # shift rounded to 3 px
    assert len(seq) == 5 and np.array_equal(seq[2], img) and np.array_equal(seq[3], translate_x(img, 3)) and np.array_equal(seq[0], translate_x(img, -6))
    with tempfile.TemporaryDirectory() as d:
        single = Path(d) / "gain.py"
        single.write_text("GAIN = 0.5\n"
                          "def restore(img, blur_px):\n"
                          "    return img * GAIN\n")
        hook = load_restorer(single)
        assert hook.frames == 1 and hook.name == "gain"
        out, secs = run_restorer(hook, [img], 9.5)
        assert np.allclose(out, img * 0.5) and out.dtype == np.float32 and secs >= 0
        assert np.allclose(load_restorer(single, {"GAIN": 2.0})([img], 1.0), np.clip(img * 2.0, 0, 1))   # a setting overrides the file; output clipped
        video = Path(d) / "middle.py"
        video.write_text("import numpy as np\n"
                         "FRAMES = 3\n"
                         "def restore_sequence(frames, blur_px):\n"
                         "    assert len(frames) == 3\n"
                         "    return frames[1] - frames[0] + frames[2]\n")
        hook = load_restorer(video)
        assert hook.frames == 3
        assert np.allclose(hook(seq[1:4], 1.0), np.clip(seq[2] - seq[1] + seq[3], 0, 1))
        try:
            hook([img], 1.0)
            assert False, "a sequence method must refuse a single frame"
        except ValueError:
            pass
        (Path(d) / "bad.py").write_text("x = 1\n")
        try:
            load_restorer(Path(d) / "bad.py")
            assert False, "a file without restore() must be refused"
        except AttributeError:
            pass
    from restorers._common import forward_tiled

    x = torch.rand(1, 3, 90, 130)
    blur3 = lambda t: F.avg_pool2d(F.pad(t, (1, 1, 1, 1), mode="replicate"), 3, stride=1)   # a local operator: tiles must agree with the whole
    y = forward_tiled(blur3, x, tile=48, overlap=8)
    assert y.shape == x.shape and float((y - blur3(x)).abs()[..., 2:-2, 2:-2].max()) < 1e-4


def test_truth_outlines_and_boundary_scores():
    """labelme outlines of every kind come back as masks; Boundary IoU and boundary F-score behave as defined."""
    import base64
    import json
    import tempfile

    import cv2

    from beltfold.shape import boundary_scores, compare, eggs_from_instances, masks_from_labelme

    H, W = 200, 300
    yy, xx = np.mgrid[:H, :W]
    a = ((xx - 100) / 40) ** 2 + ((yy - 100) / 55) ** 2 <= 1
    b = ((xx - 220) / 40) ** 2 + ((yy - 100) / 55) ** 2 <= 1
    cnt = max(cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 2)
    ys, xs = np.nonzero(b)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    png = cv2.imencode(".png", b[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255)[1].tobytes()
    shapes = [{"label": "egg", "points": cnt[::2].astype(float).tolist(), "group_id": None, "shape_type": "polygon"},
              {"label": "egg", "points": [[x0, y0], [x1, y1]], "group_id": None, "shape_type": "mask", "mask": base64.b64encode(png).decode()},
              {"label": "egg", "points": [[10.0, 10.0], [30.0, 25.0]], "group_id": 7, "shape_type": "rectangle"},
              {"label": "egg", "points": [[40.0, 10.0], [60.0, 25.0]], "group_id": 7, "shape_type": "rectangle"},    # same instance as the one before
              {"label": "rod", "points": [[150.0, 20.0], [160.0, 20.0]], "group_id": None, "shape_type": "circle"},
              {"label": "egg", "points": [[1.0, 1.0]], "group_id": None, "shape_type": "point"}]                       # not a mask
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "frame.json"
        p.write_text(json.dumps({"shapes": shapes, "imageHeight": H, "imageWidth": W}))
        masks = masks_from_labelme(p, (H, W))
        assert len(masks) == 4 and all(m.shape == (H, W) and m.dtype == np.bool_ for m in masks)             # the point is not a mask
        iou_a = (masks[0] & a).sum() / (masks[0] | a).sum()
        assert iou_a > 0.97 and np.array_equal(masks[1], b)
        assert masks[2].sum() == 2 * 15 * 20 and masks[2][12, 15] and masks[2][12, 45]                       # the two rectangles merged
        assert masks[3][20, 155] and not masks[3][20, 175]
        assert len(masks_from_labelme(p, (H, W), labels={"egg"})) == 3
        roi = masks_from_labelme(p, (H, W), roi=(50, 30, 150, 170))
        assert roi[0].shape == (140, 100) and 0.97 < roi[0].sum() / a[30:170, 50:150].sum() < 1.03
        try:
            masks_from_labelme(p, (H + 1, W))
            assert False, "a size mismatch must be refused"
        except ValueError:
            pass
    assert boundary_scores(a, a, 1.0) == (1.0, 1.0)
    shifted = np.roll(a, 1, axis=1)
    biou1, f1 = boundary_scores(a, shifted, 1.0)
    biou2, f2 = boundary_scores(a, shifted, 2.0)
    assert 0.1 < biou1 < 0.8 and f1 > 0.95 and biou2 > biou1 and f2 >= f1                                  # a 1-px shift is within a 1-px tolerance
    assert boundary_scores(a, np.roll(a, 4, axis=1), 1.0)[1] < 0.3 and boundary_scores(a, np.roll(a, 4, axis=1), 2.0)[1] < 0.6
    truth = eggs_from_instances([a, b], "y", size=110)
    wider = ((xx - 220) / 44) ** 2 + ((yy - 100) / 55) ** 2 <= 1
    test = eggs_from_instances([np.roll(a, 2, axis=0), b | wider], "y", size=110)
    res = compare(truth, test, boundary_tol=(1.0, 2.0))
    assert res["matched"] == [2.0] and set(res) >= {"biou_1px", "bf_1px", "biou_2px", "bf_2px", "area_pct"}
    assert abs(res["area_pct"][0]) < 0.5 and res["area_pct"][1] > 5.0 and abs(res["width"][1] - 8.0) < 2.0


def _synthetic_conveyor_video(path: str) -> int:
    """A synthetic conveyor video at `path` (rods across the belt, speckled eggs, belt along y; 220 x 260 px, 34 frames):
    12 frames at 12 px/frame, a stop (frame 18 standing), a restart. The exposure is half a frame, so the blur at full
    speed is a 6 px box. Returns the number of frames."""
    import cv2

    rng = np.random.default_rng(5)
    W, H, C = 220, 260, 1200
    yy, xx = np.mgrid[:C, :W]
    canvas = np.full((C, W, 3), 60, np.float32)
    canvas[(yy // 30) % 2 == 0] = 150                                                 # rods across the belt (belt along y)
    canvas += rng.normal(0, 3, canvas.shape).astype(np.float32)
    for cy in range(90, C - 90, 130):
        egg = ((xx - 110) / 30) ** 2 + ((yy - cy) / (42 * (1 + 0.12 * np.tanh((yy - cy) / 18)))) ** 2 <= 1
        canvas[egg] = 230
        canvas[cv2.dilate(((rng.random((C, W)) < 0.004) & egg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 120
    canvas = np.clip(canvas, 0, 255)
    speeds = [12.0] * 12 + [8, 4, 1.5] + [0.0] * 6 + [1.5, 4, 8] + [12.0] * 10
    pos, frames = 100.0, []
    for v in speeds:
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(7):                                                            # exposure of half a frame: blur = 0.5 x speed
            p = pos + 0.5 * v * ((k + 0.5) / 7 - 0.5)
            acc += cv2.warpAffine(canvas, np.float32([[1, 0, 0], [0, 1, -p]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frames.append(np.clip(acc / 7 + rng.normal(0, 1.5, (H, W, 3)), 0, 255).astype(np.uint8))
        pos += v
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    return len(frames)


def test_track_eval_on_a_synthetic_stop():
    """track_eval.py on a synthetic conveyor video (rods, speckled eggs, run - stop - run): the stop is found, the standing
    frames give a clean floor, the blurred frames show the ramp bias, and an identity restorer scores exactly as the input."""
    import json
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        video = str(Path(d) / "belt.mp4")
        _synthetic_conveyor_video(video)
        (Path(d) / "same.py").write_text("def restore(img, blur_px):\n    return img\n")
        out = Path(d) / "track.json"
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "track_eval.py"), "--video", video, "--restorer", str(Path(d) / "same.py"),
               "--stops", "18", "--belt-axis", "y", "--duty", "0.5", "--object-size", "84", "--before", "6", "--after", "6", "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        rep = json.loads(out.read_text())
    assert rep["stops"] == [18] and rep["moving_frames"] >= 8
    floor = rep["rows"]["standing frames (floor)"]["standing"]
    assert floor["n"] >= 4 and floor["boundary_px"]["mean"] < 0.15 and abs(floor["extent_along"]["mean"]) < 0.3
    top = rep["rows"]["blur 6 px"]
    assert top["input"]["n"] >= 4 and 1.0 < top["input"]["extent_along"]["mean"] < 3.5 and abs(top["input"]["extent_across"]["mean"]) < 0.5  # ramp bias along the belt only
    same = rep["rows"]["all moving frames"]["same minus input"]
    assert same["boundary_px"]["n"] == rep["rows"]["all moving frames"]["input"]["n"] and all(abs(same[k]["mean"]) < 1e-9 for k in ("iou", "boundary_px", "extent_along", "length"))
    # the kernel measured on the eggs against the eggs at rest: the 6 px box of the full-speed frames, the floor near zero, the
    # identity restorer leaving all of it; and the same on the stop frame blurred synthetically
    ker = rep["kernel"]
    assert ker["floor"] < 1.0 and 0.85 < ker["classes"]["6"]["ratio"] < 1.25, ker["classes"]
    assert ker["classes"]["6"]["same"] == ker["classes"]["6"]["input"]
    assert 0.85 < ker["synthetic"]["input"] < 1.2 and ker["synthetic"]["same"] == ker["synthetic"]["input"]
    assert "0-0.35 x size" in rep["by_distance"]


def test_grading_eval_counts_misgraded_eggs_from_records():
    """grading_eval.py: on synthetic-blur records (shape_eval --records) and real-blur records (track_eval --records) built
    here with a known bias and noise, the misgraded share, its direction, the bias and noise estimates and the boundary sweep
    come out as constructed; and shape_eval.py --records writes the per-egg descriptors the tool reads."""
    import json
    import subprocess
    import tempfile

    import cv2

    rng = np.random.default_rng(11)
    n = 400
    truth = rng.normal(4000.0, 300.0, n)                                              # areas of 400 distinct eggs
    with tempfile.TemporaryDirectory() as d:
        # synthetic-blur records: a method with +4 % bias and 1 % noise, one with no bias and 1 % noise
        def desc(a):
            return {"area": float(a), "length": 90.0, "width": 60.0, "shape_index": 0.667, "extent_along": 90.0, "extent_across": 60.0, "cx": 0.0, "cy": 0.0}
        recs = [{"frame": "f.png", "egg": i, "truth": desc(t), "human": None,
                 "methods": {"blurred": desc(t * (1.04 + 0.01 * rng.normal())), "network": desc(t * (1.0 + 0.01 * rng.normal()))}}
                for i, t in enumerate(truth)]
        syn = Path(d) / "shape_records.json"
        syn.write_text(json.dumps({"sharp_dir": "x", "method": "network", "methods": ["blurred", "network"], "segmenter": "s", "truth": None,
                                   "belt_axis": "y", "object_size": 150, "blur": {"9.5": recs}}))
        recs2 = [{"frame": "f.png", "egg": i, "truth": desc(t), "human": None,
                  "methods": {"blurred": desc(t * 1.04), "rl": desc(t * (1.02 + 0.01 * rng.normal()))}} for i, t in enumerate(truth)]
        syn2 = Path(d) / "shape_records_rl.json"                                  # a second file of the same dataset, merged and renamed
        syn2.write_text(json.dumps({"sharp_dir": "x", "method": "rl", "methods": ["blurred", "rl"], "segmenter": "s", "truth": None,
                                    "belt_axis": "y", "object_size": 150, "blur": {"9.5": recs2}}))
        # real-blur records: every egg seen in 3 frames, raw +2 % and restored -1 %; the same eggs standing in 2 frames (the floor)
        sil = {"input": [], "network": [], "standing": []}
        for i, t in enumerate(truth[:100]):
            for f in range(3):
                for m, b in (("input", 1.02), ("network", 0.99)):
                    v = t * (b + 0.01 * rng.normal())
                    sil[m].append({"stop": 5, "frame": 100 + f, "kind": "before", "ell": 9.0, "egg": i, "dist": -50.0, "ref_along": 150.0, "ref_across": 160.0,
                                   "ref_area": float(t), "ref_length": 90.0, "ref_width": 60.0, "ref_shape_index": 0.667,
                                   "test_area": float(v), "test_length": 90.0, "test_width": 60.0, "test_shape_index": 0.667,
                                   "iou": 0.95, "boundary_px": 0.7, "extent_along": 2.0, "extent_across": 0.0, "length": 1.0, "width": 1.0,
                                   "shape_index": 0.0, "area_pct": 100.0 * (v / t - 1.0)})
            for f in range(2):
                v = t * (1.0 + 0.003 * rng.normal())
                sil["standing"].append({"stop": 5, "frame": 120 + f, "kind": "standing", "ell": None, "egg": i, "dist": 0.0, "ref_along": 150.0, "ref_across": 160.0,
                                        "ref_area": float(t), "ref_length": 90.0, "ref_width": 60.0, "ref_shape_index": 0.667,
                                        "test_area": float(v), "test_length": 90.0, "test_width": 60.0, "test_shape_index": 0.667,
                                        "iou": 0.99, "boundary_px": 0.1, "extent_along": 0.0, "extent_across": 0.0, "length": 0.0, "width": 0.0,
                                        "shape_index": 0.0, "area_pct": 100.0 * (v / t - 1.0)})
        real = Path(d) / "track_records.json"
        real.write_text(json.dumps({"video": "v", "object_size": 150, "belt_axis": "y", "duty_per_stop": {}, "silhouettes": sil, "kernels": []}))
        out, png = Path(d) / "grading.json", Path(d) / "grading.png"
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "grading_eval.py"), "--synthetic", f"syn={syn};network=BeltFold",
               "--synthetic", f"syn={syn2};rl=Richardson-Lucy", "--real", f"real={real};network=BeltFold", "--measure", "area", "--quantiles", "3",
               "--out", str(out), "--plot", str(png)]                                 # a repeated option adds to the list
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        rep = json.loads(out.read_text())
        s = rep["datasets"]["syn, synthetic 9.5 px"]
        assert s["distinct_eggs"] == n and len(s["boundaries"]) == 2
        assert set(s["methods"]) == {"blurred", "BeltFold", "Richardson-Lucy"}, set(s["methods"])    # two files merged, methods renamed
        assert 1.5 < s["methods"]["Richardson-Lucy"]["bias_pct"] < 2.5
        b, g = s["methods"]["blurred"], s["methods"]["BeltFold"]
        assert 3.5 < b["bias_pct"] < 4.5 and 0.7 < b["noise_pct"] < 1.3 and abs(g["bias_pct"]) < 0.3
        # +4 % (0.53 SD of a distribution with CV 7.5 %) across two tercile boundaries moves about 2 x 0.36 x 0.53 = 39 % of the eggs,
        # all upwards; 1 % of noise alone moves about 8 %
        assert 30 < b["misgraded_pct"] < 50 and b["downgraded_pct"] < 1.0 and b["upgraded_pct"] > 30
        assert g["misgraded_pct"] < 12 and g["kappa"] > b["kappa"]
        sw = b["sweep"]
        assert len(sw["quantile"]) == 91 and max(sw["crossed_pct"]) > 5 and abs(sw["bias_pct"] - b["bias_pct"]) < 1e-9
        mid = 45                                                                      # the median boundary: bias moves about f(t) x 4 % of the eggs
        assert abs(sw["crossed_pct"][mid] - sw["crossed_by_bias_pct"][mid]) < 6
        rr = rep["datasets"]["real, real blur"]
        assert rr["distinct_eggs"] == 100 and rr["methods"]["raw frame"]["n"] == 300
        assert rr["methods"]["raw frame"]["upgraded_pct"] > rr["methods"]["raw frame"]["downgraded_pct"]
        assert rr["methods"]["BeltFold"]["downgraded_pct"] > rr["methods"]["BeltFold"]["upgraded_pct"]
        floor = rr["methods"]["standing frames (floor)"]
        assert floor["n"] == 200 and floor["misgraded_pct"] < rr["methods"]["BeltFold"]["misgraded_pct"] and floor["noise_pct"] < 0.5
        # several class counts in one run: the first count's report is unchanged, every count is scored, and the blurred frame's
        # misgrading grows with the number of boundaries while the unbiased method stays near its floor
        multi = Path(d) / "grading_multi.json"
        cmd_k = cmd[:cmd.index("--quantiles")] + ["--quantiles", "3", "2", "4", "6", "--out", str(multi), "--plot", str(png)]
        r = subprocess.run(cmd_k, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        mrep = json.loads(multi.read_text())
        assert mrep["datasets"]["syn, synthetic 9.5 px"]["methods"]["blurred"]["misgraded_pct"] == b["misgraded_pct"]
        assert set(mrep["by_classes"]) == {"2", "3", "4", "6"} and "sweep" not in mrep["by_classes"]["4"]["syn, synthetic 9.5 px"]["methods"]["blurred"]
        eff = mrep["effect_by_classes"]["syn, synthetic 9.5 px"]
        rates = [eff[str(k)]["blurred"] for k in (2, 3, 4, 6)]
        assert rates == sorted(rates) and rates[0] < rates[-1] - 20 and len(eff["6"]["boundaries_pct_of_median"]) == 5
        assert all(eff[str(k)]["methods"]["BeltFold"]["share_of_excess_removed_pct"] > 60 for k in (2, 3, 4, 6))       # the floor is 0 on synthetic blur
        assert eff["6"]["methods"]["BeltFold"]["points_removed"] > eff["2"]["methods"]["BeltFold"]["points_removed"]
        assert "misgraded % against the number of classes" in r.stdout
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "grading_eval.py"), "--real", f"real={real}", "--max-dist", "0.5", "--min-blur", "8",
               "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)            # the moving readings sit 50 px = 0.33 sizes from the rest place, told 9 px
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert json.loads(out.read_text())["datasets"]["real, real blur"]["methods"]["raw frame"]["n"] == 300
        cmd[cmd.index("0.5")] = "0.2"                                                    # --max-dist 0.2 drops every moving reading, the floor stays
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        kept = json.loads(out.read_text())["datasets"]["real, real blur"]["methods"]
        assert "raw frame" not in kept and kept["standing frames (floor)"]["n"] == 200
        assert png.is_file() and png.stat().st_size > 1000
        # shape_eval --records on a synthetic sharp frame: the file holds every egg's descriptors for the truth and each method
        W, H = 220, 260
        yy, xx = np.mgrid[:H, :W]
        canvas = np.full((H, W, 3), 60, np.float32)
        canvas[(yy // 30) % 2 == 0] = 150
        for cy in (70, 190):
            egg = ((xx - 110) / 30) ** 2 + ((yy - cy) / 42) ** 2 <= 1
            canvas[egg] = 230
            canvas[cv2.dilate(((rng.random((H, W)) < 0.004) & egg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 120
        sharp = Path(d) / "sharp"
        sharp.mkdir()
        cv2.imwrite(str(sharp / "frame.png"), np.clip(canvas + rng.normal(0, 1.5, canvas.shape), 0, 255).astype(np.uint8))
        (Path(d) / "same.py").write_text("def restore(img, blur_px):\n    return img\n")
        recs_out = Path(d) / "shape_records_run.json"
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "shape_eval.py"), "--restorer", str(Path(d) / "same.py"), "--sharp-dir", str(sharp),
               "--belt-axis", "y", "--blur", "6", "--object-size", "84", "--device", "cpu", "--wiener", "none", "--records", str(recs_out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        rec = json.loads(recs_out.read_text())
        rows = rec["blur"]["6"]
        assert len(rows) == 2 and all(set(x["methods"]) == {"blurred", "same"} for x in rows)
        for x in rows:
            assert x["methods"]["same"]["area"] == x["methods"]["blurred"]["area"] and x["truth"]["area"] > 3000       # the identity restorer reads as the blurred frame
            assert x["methods"]["blurred"]["extent_along"] > x["truth"]["extent_along"]                               # blur lengthens the silhouette along the belt
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "grading_eval.py"), "--synthetic", f"run={recs_out}", "--quantiles", "2"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0 and "run, synthetic 6 px" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]


def test_kernel_fit_recovers_a_box_against_the_egg_at_rest():
    """fit_kernel: a speckled egg blurred along the belt by a box of L px (linear light) and moved a few px is fitted with an
    equivalent box length of L; the egg against itself gives about zero; a restored copy (the sharp egg) gives about zero too."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import cv2
    from track_eval import box_along0, fit_kernel

    rng = np.random.default_rng(3)
    H, W = 240, 200
    yy, xx = np.mgrid[:H, :W]
    mask = ((xx - 100) / 45.0) ** 2 + ((yy - 120) / 60.0) ** 2 <= 1
    img = np.full((H, W), 0.08, np.float32) + 0.02 * rng.random((H, W)).astype(np.float32)
    shell = 0.6 + 0.1 * rng.random((H, W)).astype(np.float32)
    spots = cv2.GaussianBlur((rng.random((H, W)) < 0.01).astype(np.float32), (0, 0), 1.5) * 8
    img[mask] = np.clip(shell - 0.5 * spots, 0.05, 1.0)[mask]
    for L in (3.0, 7.5):
        test = np.roll(box_along0(img, L), (4, -3), axis=(0, 1))
        fit = fit_kernel(img, test, mask, (3, -2), half=10, ell=L, method_tests={"sharp": np.roll(img, (4, -3), axis=(0, 1))})
        assert fit is not None and fit["ncc"] > 0.95
        assert abs(fit["input"]["box_eq"] - L) < 0.4, (L, fit["input"]["box_eq"])
        assert fit["sharp"]["box_eq"] < 0.5
    assert fit_kernel(img, img, mask, (0, 0), half=10)["input"]["box_eq"] < 0.5


def test_detached_occupancy_head_leaves_the_trunk_alone():
    """With occ_detach the occupancy loss reaches the head only; without it the trunk gets its gradient too."""
    from beltfold.losses import occupancy_loss

    for detach in (True, False):
        torch.manual_seed(0)
        net = BeltFoldNet(BeltFoldConfig(width=16, n_blocks=2, occ_head=True, occ_detach=detach))
        torch.nn.init.normal_(net.head_occ.weight, std=0.1)                           # the head starts at zero weights, which would hide the gradient
        b = torch.rand(2, 3, 32, 48)
        target = (torch.rand(2, 1, 32, 48) > 0.5).float()
        o = net(b)
        occupancy_loss(o["occ_logits"], target).backward()
        trunk = [p.grad for n, p in net.named_parameters() if not n.startswith("head_occ") and p.grad is not None]
        head = [p.grad for n, p in net.named_parameters() if n.startswith("head_occ")]
        assert head and all(g is not None and g.abs().sum() > 0 for g in head)
        if detach:
            assert not any(g.abs().sum() > 0 for g in trunk), "the trunk received a gradient through a detached head"
        else:
            assert any(g.abs().sum() > 0 for g in trunk)


def test_static_scene_reports_no_belt_motion():
    rng = np.random.default_rng(5)
    scene = _speckle(240, 320, 6)
    a = scene + 0.01 * rng.standard_normal(scene.shape)
    b = scene + 0.01 * rng.standard_normal(scene.shape)                          # same scene, fresh sensor noise
    dx, dy, q = phase_correlation(a, b, min_shift=1.5)                           # the flank of the zero-shift peak is no belt
    assert q < QUALITY_MIN, (dx, dy, q)
    sx, sy, sq = phase_correlation(a, b, min_shift=0.0, max_shift=1.45)
    assert abs(sx) < 0.1 and abs(sy) < 0.1 and sq > QUALITY_MIN
    n1, n2 = rng.standard_normal((2, 240, 320))                                  # two unrelated frames: nothing to find
    assert phase_correlation(n1, n2, min_shift=0.0)[2] < QUALITY_MIN
    trk = KinematicsTracker(duty_init=0.5)
    trk.update(20.0)
    trk.stop()
    assert trk.blur_length is None


def test_tracker_fuses_shift_and_duty():
    trk = KinematicsTracker()
    for S, L, c in [(40.0, 20.0, 0.6), (40.4, 19.6, 0.5), (39.8, 33.0, 0.05), (40.1, 20.3, 0.7)]:
        trk.update(S, L, c)                                                  # the third blur reading is low-confidence
    assert abs(trk.duty - 0.5) < 0.02 and abs(trk.blur_length - 20.0) < 1.0


def test_onnx_export_matches_pytorch():
    try:
        import onnxruntime as ort
    except ImportError:
        return
    import tempfile

    torch.manual_seed(0)
    net = BeltFoldNet(BeltFoldConfig(width=16, n_blocks=2, use_bank=True)).eval()     # the variant with the most operators
    for p in net.parameters():                                               # make the zero-initialised heads non-trivial
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    b = torch.rand(1, 3, 24, 96)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            o = self.m(x)
            return o["out"], o["ell"]

    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "m.onnx")
        torch.onnx.export(Wrap(net), (b,), path, opset_version=17, input_names=["blur"], output_names=["out", "ell"], dynamo=False)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out, ell = sess.run(None, {"blur": b.numpy()})
    with torch.no_grad():
        ref = net(b)
    assert np.abs(out - ref["out"].numpy()).max() < 1e-4 and np.abs(ell - ref["ell"].numpy()).max() < 1e-3



# ------------------------------------------------------------------ cross-validation by stops (tools/cv_v3.py)
def test_cv_folds_are_blocks_of_consecutive_stops_and_pooling_is_exact():
    """cv_stops.py: the folds are blocks of consecutive stops in frame order (not name order), gathered from several folders;
    every stop with eggs is tested once, a frame whose egg mask is empty always trains; the training side gets the frames and
    their egg masks, the test side the frames and their outlines (where drawn), the track side the test frames left after
    --track-exclude; the pooled mean and standard error of per-fold summaries equal those of all values together; split
    records pool back unchanged."""
    import argparse
    import json
    import tempfile

    import cv2
    import cv_stops

    b = cv_stops.assign_folds(20, 5)
    assert [len(x) for x in b] == [4] * 5 and sum(b, []) == list(range(20))
    assert all(x == list(range(x[0], x[-1] + 1)) for x in b)
    b7 = cv_stops.assign_folds(7, 3)
    assert sum(b7, []) == list(range(7)) and [len(x) for x in b7] == [3, 2, 2]
    b8 = cv_stops.assign_folds(8, 5)
    assert [len(x) for x in b8] == [2, 2, 2, 1, 1]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fa, fb, ma, mb = d / "fa", d / "fb", d / "ma", d / "mb"
        for q in (fa, fb, ma, mb):
            q.mkdir()
        idx = [900, 15, 120, 4000, 33, 70]
        empty, outlined = 500, {15, 120, 4000}
        for i in idx + [empty]:
            img = np.full((40, 30, 3), i % 255, np.uint8)
            fr, mk = (fa, ma) if i < 200 else (fb, mb)                                 # two folders of frames and of masks
            cv2.imwrite(str(fr / f"v_{i:d}.png"), img)                               # unpadded names: name order is not frame order
            cv2.imwrite(str(mk / f"v_{i:d}.png"), np.zeros((40, 30), np.uint8) if i == empty else img[..., 0])
            if i in outlined:
                (fr / f"v_{i:d}.json").write_text("{}")
        args = argparse.Namespace(frames=[str(fa), str(fb)], masks=[str(ma), str(mb)], folds=3, out=str(d / "cv"), belt_axis="y",
                                  object_size=51.0, check=False, min_consistent=12, require_truth=False, track_exclude=[15])
        cv_stops.cmd_folds(args)
        rep = json.loads((d / "cv" / "folds.json").read_text())
        assert rep["train_only"] == [f"v_{empty}.png"]
        assert [f["test_stops"] for f in rep["folds"]] == [[15, 33], [70, 120], [900, 4000]]
        assert [f["track_stops"] for f in rep["folds"]] == [[33], [70, 120], [900, 4000]]
        for f in rep["folds"]:
            k = d / "cv" / f"fold{f['fold']}"
            test = sorted(p.name for p in (k / "test").glob("*.png"))
            train = sorted(p.name for p in (k / "train").glob("*.png"))
            masks = sorted(p.name for p in (k / "train_masks").glob("*.png"))
            track = sorted(p.name for p in (k / "track").glob("*.png"))
            assert not set(test) & set(train) and len(test) + len(train) == len(idx) + 1 and masks == train
            assert f"v_{empty}.png" in train and track == sorted(f"v_{i}.png" for i in f["track_stops"])
            assert sorted(p.stem for p in (k / "test").glob("*.json")) == sorted(f"v_{i}" for i in f["test_stops"] if i in outlined)
            assert not list((k / "train").glob("*.json"))
        args.require_truth = True                                                    # 33 has no outlines
        try:
            cv_stops.cmd_folds(args)
            raise AssertionError("--require-truth accepted a test frame without outlines")
        except SystemExit:
            pass
        assert not (d / "cv" / "folds.json").exists()                                # an incomplete run leaves no assignment
        cv2.imwrite(str(fb / "v_15.png"), np.zeros((40, 30, 3), np.uint8))           # the same stop in two folders
        try:
            cv_stops.stop_frames([fa, fb])
            raise AssertionError("a stop given twice was accepted")
        except SystemExit:
            pass
        # records split by fold pool back to the same records, in time order
        recs = {"blur": {"6": [{"frame": f"v_{i:d}.png", "egg": 0, "truth": {"area": float(i)}, "human": None, "methods": {}} for i in sorted(idx)]}}
        parts = [{**recs, "blur": {"6": [r for r in recs["blur"]["6"] if r["frame"] in f["test"]]}} for f in rep["folds"]]
        assert cv_stops.concat_shape_records(parts)["blur"]["6"] == recs["blur"]["6"]
    rng = np.random.default_rng(3)
    groups = [rng.normal(rng.normal(), 1 + rng.random(), size=n) for n in (5, 12, 1, 30)]
    parts = [(len(g), float(g.mean()), float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else None) for g in groups]
    p = cv_stops.pool_mean_se(parts)
    v = np.concatenate(groups)
    assert p["n"] == len(v) and abs(p["mean"] - v.mean()) < 1e-12
    assert abs(p["se"] - v.std(ddof=1) / np.sqrt(len(v))) < 1e-12
    assert [m[0] for m in cv_stops.models("trained v2", "trained v3")] == ["beltfold", "blind", "beltfold_other", "blind_other"]

def test_restorer_settings_tables_and_the_classical_fit_are_consistent():
    """--restorer-set values are typed; the Wiener and Richardson-Lucy restorers take the TABLE entry of the nearest blur
    length; the Wiener restorer is the scorers' Wiener filter for the same key; fit_classical's one-pass Richardson-Lucy
    snapshots equal rl.restore with the same settings."""
    import json
    import tempfile

    from beltfold.restorers import load_restorer, parse_settings
    from evaluate import wiener_one
    from fit_classical import rl_snapshots

    assert parse_settings(["ITERS=30", "TV=0.002", "TABLE=a b/c.json"]) == {"ITERS": 30, "TV": 0.002, "TABLE": "a b/c.json"}
    try:
        parse_settings(["ITERS"])
        raise AssertionError("a setting without '=' was accepted")
    except ValueError:
        pass
    root = Path(__file__).resolve().parents[1] / "tools" / "restorers"
    img = np.random.default_rng(4).random((48, 70, 3)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        table = Path(d) / "classical.json"
        table.write_text(json.dumps({"wiener": {"2.5": ["gamma", 0.05, 1.0], "9.5": ["linear", 0.002, 3.0]},
                                     "rl": {"2.5": {"ITERS": 4, "TV": 0.0}, "9.5": {"ITERS": 9, "TV": 0.004}}}))
        rl = load_restorer(root / "rl.py", {"TABLE": str(table)})
        assert rl.module.settings_for(3.0) == (4, 0.0) and rl.module.settings_for(8.0) == (9, 0.004)
        wi = load_restorer(root / "wiener.py", {"TABLE": str(table)})
        assert wi.module.key_for(2.0) == ("gamma", 0.05, 1.0) and wi.module.key_for(7.0) == ("linear", 0.002, 3.0)
        out = wi([img], 9.5)
        ref = wiener_one(torch.from_numpy(img).permute(2, 0, 1)[None], 9.5, ("linear", 0.002, 3.0))[0].permute(1, 2, 0).numpy()
        assert float(np.abs(out - np.clip(ref, 0, 1)).max()) < 1e-5
        plain = load_restorer(root / "rl.py")
        snaps = rl_snapshots(plain.module, img, 5.0, [2, 5], 0.004)
        for n in (2, 5):
            again = load_restorer(root / "rl.py", {"ITERS": n, "TV": 0.004})
            assert float(np.abs(again([img], 5.0) - snaps[n]).max()) == 0.0


def test_cv_pick_lr_sync_truth_and_stop_clustered_grading():
    """pick-lr chooses the best mean egg PSNR and writes it as one word; sync-truth copies outlines drawn later into the test
    folders and moves the reports of a fold that gained them aside; synthetic_grading counts misgraded eggs with
    boundaries from the eggs read in the blurred frame and a stop-clustered standard error."""
    import argparse
    import json
    import tempfile

    import cv_stops

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for lr, vals in (("1e-4", (25.0, 22.0)), ("3e-4", (25.5, 22.4)), ("1e-3", (24.0, 21.0))):
            rows = [{"region": "objects", "blur_px": b, "length_error_pct": 0.0, "network_psnr": v} for b, v in zip((4.4, 9.5), vals)]
            rows.append({"region": "frame", "blur_px": 4.4, "length_error_pct": 0.0, "network_psnr": 99.0})
            (d / f"ev_{lr}.json").write_text(json.dumps({"rows": rows}))
        cv_stops.cmd_pick_lr(argparse.Namespace(candidates=[f"{lr}={d / f'ev_{lr}.json'}" for lr in ("1e-4", "3e-4", "1e-3", "3e-5")],
                                                region="objects", out_txt=str(d / "lr.txt"), out_json=str(d / "lr.json")))
        assert (d / "lr.txt").read_bytes() == b"3e-4\r\n"
        src, fold1 = d / "frames", d / "cv" / "fold1" / "test"
        src.mkdir()
        fold1.mkdir(parents=True)
        (src / "v_15.png").write_bytes(b"x")
        (src / "v_15.json").write_text("{}")
        (d / "cv" / "folds.json").write_text(json.dumps({"frames": [str(src)], "folds": [{"fold": 1, "test": ["v_15.png"], "outlined": []}]}))
        res = d / "res"
        res.mkdir()
        for name in ("shape_beltfold_f1.json", "records_beltfold_f1.json", "eval_beltfold_f1.json", "shape_beltfold_f2.json"):
            (res / name).write_text("{}")
        cv_stops.cmd_sync_truth(argparse.Namespace(folds_json=str(d / "cv" / "folds.json"), results=[str(res)]))
        assert (fold1 / "v_15.json").is_file()
        assert not (res / "shape_beltfold_f1.json").exists() and (res / "superseded_without_outlines" / "shape_beltfold_f1.json").is_file()
        assert (res / "eval_beltfold_f1.json").is_file() and (res / "shape_beltfold_f2.json").is_file()
        assert json.loads((d / "cv" / "folds.json").read_text())["folds"][0]["outlined"] == ["v_15.png"]
    # grading: four stops, the blurred frame reads every egg 10 % larger, the method gets every egg right but one
    rng = np.random.default_rng(7)
    recs = {"m": []}
    areas = rng.uniform(800, 1200, 40)
    for i, a in enumerate(areas):
        r = {"frame": f"s{i % 4}.png", "egg": i // 4, "truth": {"area": float(a)}, "human": None,
             "methods": {"blurred": {"area": float(a * 1.10)}, "network": {"area": float(a * (1.3 if i == 0 else 1.0))}}}
        recs["m"].append(r)
    g = cv_stops.synthetic_grading(recs, {"m": "network"}, "m", False, 3, {f"s{k}.png": k + 1 for k in range(4)})
    bnd = np.quantile(areas, [1 / 3, 2 / 3])
    cls = lambda v: np.searchsorted(bnd, v, side="right")
    want = 100.0 * np.mean(cls(areas * 1.10) != cls(areas))
    assert abs(g["methods"]["blurred"]["misgraded_pct"] - want) < 1e-9
    assert abs(g["methods"]["m"]["misgraded_pct"] - 100.0 * float(cls(areas[0] * 1.3) != cls(areas[0])) / 40) < 1e-9
    x = (cls(areas * 1.10) != cls(areas)).astype(float)
    groups = np.array([i % 4 for i in range(40)])
    m = x.mean()
    se = np.sqrt(sum(((x[groups == s] - m).sum()) ** 2 for s in range(4)) * 4 / 3) / 40
    assert abs(g["methods"]["blurred"]["se_stop_clustered"] - 100.0 * se) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:                                                # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
