"""Template of a --restorer file for tools/evaluate.py and tools/shape_eval.py: copy it, fill in restore()
(or restore_sequence() for a video method), and point the scorers at your copy:

    python tools/evaluate.py --restorer my_restorer.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150
    python tools/shape_eval.py --restorer my_restorer.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150 --segmenter tools/my_segmenter.py

The scorers then judge your method exactly as they judge the BeltFold network: the same degraded frames,
the same PSNR / SSIM on the frame and on the eggs, the same silhouette errors through the same segmenter.
The ready-made wrappers in this folder (rl.py, nafnet.py, deblurganv2.py, fftformer.py, estrnn.py) are
filled-in copies.

Contract (beltfold/restorers.py):
  restore(img, blur_px) -> img
      img: [H, W, 3] float32 RGB in [0, 1], the belt along x (the blur runs along x); blur_px: the blur
      length the method is told, in px (ignore it in a blind method). Return the same shape and range.
  restore_sequence(frames, blur_px) -> img   and   FRAMES = 5
      for a video method: `frames` is a list of FRAMES consecutive frames (an odd number), the frame to
      restore in the middle. The scorers build the sequence from the sharp frame moving along the belt
      (--restorer-shift px per frame; default twice the blur length).
Upper-case constants are settings; a model loaded lazily on the first call is loaded once per run.
"""
from __future__ import annotations

import numpy as np

WEIGHTS = r"C:\path\to\weights.pth"
HALF = False

_model = None


def _load():
    global _model
    if _model is None:
        # import torch; _model = build_my_network(); _model.load_state_dict(torch.load(WEIGHTS)); _model.eval().cuda()
        raise NotImplementedError("fill in _load() with your network")
    return _model


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    """[H, W, 3] float32 RGB in [0, 1] with the belt along x -> the restored frame, same shape and range."""
    model = _load()
    # x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda()        # [1, 3, H, W]
    # with torch.inference_mode(): y = model(x)
    # return y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    raise NotImplementedError
