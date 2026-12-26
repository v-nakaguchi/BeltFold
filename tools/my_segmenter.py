"""The egg segmenter of this line: RF-DETR Seg Medium (432 px) trained on quail eggs, for
tools/shape_eval.py --segmenter and tools/make_masks.py --segmenter.

    python tools/shape_eval.py --ckpt runs/m6/ckpt.pt --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150 --segmenter tools/my_segmenter.py --save shape_check_rfdetr --out experiments/results/shape_m6_rfdetr.json
    python tools/make_masks.py --sharp-dir tools/data/sharp --belt-axis y --object-size 150 --segmenter tools/my_segmenter.py --out tools/data/sharp_masks --overlay tools/data/sharp_masks_check

Settings: WEIGHTS points at the checkpoint; MODE picks how the frame is segmented; HALF runs the model in
FP16 on the GPU (several times faster; the outlines can differ from the FP32 ones by a pixel here and
there, so the measurements of the study were made with HALF = False). compare_video.py and
demo_video.py switch HALF on with --fast-segmenter.
  "frame"  the model sees the whole frame resized to 432 px, the outline comes from a grid of about 108
           cells and is upsampled: this is what the line runs, judged on its own outline.
  "crops"  the model runs again on a square crop around each detected egg (the egg at about 250 px of
           the 432, five times the training scale), where a mask cell is under a pixel.
Both are tested in the README (Research programme, H2); "frame" is the production instrument.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

WEIGHTS = os.environ.get("EGG_SEG_WEIGHTS", "segmenter/checkpoint_best_ema.pth")
RESOLUTION = 432                                              # must match the training resolution
THRESHOLD = 0.5
MODE = os.environ.get("EGG_SEG_MODE", "frame")                # "frame" or "crops"
HALF = os.environ.get("EGG_SEG_HALF", "0") == "1"             # FP16 on the GPU (viewer and demo: --fast-segmenter)
CROP_MARGIN = 0.35                                            # crops: margin around the box, as a share of its size
CROP_MIN = 288                                                # crops: smallest crop side (px)

_model = None


def _get_model():
    global _model
    if _model is None:
        import torch
        from rfdetr import RFDETRSegMedium
        if not Path(WEIGHTS).is_file():
            raise FileNotFoundError(f"RF-DETR weights not found: {WEIGHTS} (set WEIGHTS in {__file__} or the EGG_SEG_WEIGHTS variable)")
        _model = RFDETRSegMedium(pretrain_weights=WEIGHTS, resolution=RESOLUTION, device="cuda" if torch.cuda.is_available() else "cpu")
        if HALF and torch.cuda.is_available():
            for name in ("inference", "optimize_for_inference"):                 # rfdetr 1.10+ / 1.9: the same call under two names
                fn = getattr(_model, name, None)
                if fn is not None:
                    try:
                        fn(compile=False, dtype=torch.float16)
                    except Exception as e:                                       # noqa: BLE001 - an old build without dtype: stay in FP32
                        print(f"my_segmenter: FP16 not applied ({e}); running in FP32", flush=True)
                    break
    return _model


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bgr[..., ::-1])


def _predict(bgr: np.ndarray):
    det = _get_model().predict(_rgb(bgr), threshold=THRESHOLD)
    if det is None or len(det) == 0 or det.mask is None:
        return np.zeros((0, 4), np.float32), np.zeros((0,) + bgr.shape[:2], bool)
    return np.asarray(det.xyxy, np.float32), np.asarray(det.mask, bool)


def segment(bgr: np.ndarray) -> list[np.ndarray]:
    """One [H, W] bool mask per egg, in the frame's own pixels (BGR uint8 in, as OpenCV reads it)."""
    boxes, masks = _predict(bgr)
    if MODE == "frame" or len(boxes) == 0:
        return [m for m in masks]
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))             # the crop helpers live beside this file
    from segmenter_template import pick_mask, segment_in_crops

    def segment_crop(crop: np.ndarray, box) -> np.ndarray | None:
        _, crop_masks = _predict(crop)
        return pick_mask(crop_masks, box) if len(crop_masks) else None

    return segment_in_crops(bgr, boxes, segment_crop, margin=CROP_MARGIN, crop_min=CROP_MIN)
