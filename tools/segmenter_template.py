"""Your own instance segmenter for tools/shape_eval.py --segmenter and tools/make_masks.py --segmenter.

Copy this file (say to my_segmenter.py), fill in ONE of the three variants at the bottom, point `segment`
at it, and pass the copy (every command is one line):

    python tools/shape_eval.py --ckpt runs/m6/ckpt.pt --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150 --segmenter my_segmenter.py --save shape_check --out experiments/results/shape_m6_own_segmenter.json
    python tools/make_masks.py --sharp-dir tools/data/sharp --belt-axis y --object-size 150 --segmenter my_segmenter.py --out tools/data/sharp_masks --overlay tools/data/sharp_masks_check

The only contract:

    segment(bgr: np.ndarray) -> list[np.ndarray]      one [H, W] bool mask per egg, in the frame's own pixels

The frame arrives as BGR uint8 (OpenCV order) at the size of the sharp frames (1640x1080 for video 2 with
its ROI). The file is imported once per run, so a model loaded at the top level, or cached on first use as
below, is loaded once.

Resolution matters more than the choice of model. RF-DETR Seg and most instance segmenters resize the
frame to a square of 432 to 640 px and decode the masks on a coarser grid (RF-DETR Seg: 432 px input,
masks upsampled from a grid of about 108 cells), so on a whole 1640x1080 frame one mask cell spans 10 to
15 px and the outline is good to a few px at best: coarser than the 1 to 4 px silhouette effects that
shape_eval measures. Segment each egg in a crop at native resolution instead: `segment_in_crops` runs
your detector on the whole frame, cuts a square crop with a margin around each box, segments the crop,
and pastes the mask back. With a 300 px crop one mask cell is under a pixel. The variants below all work
that way; variant A can also run on the whole frame (set CROPS = False) to see the difference.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

# --------------------------------------------------------------------------------------------------
# Helpers (no changes needed)
# --------------------------------------------------------------------------------------------------

Box = tuple[float, float, float, float]                                        # x0, y0, x1, y1 in frame pixels


def segment_in_crops(bgr: np.ndarray, boxes: list[Box] | np.ndarray,
                     segment_crop: Callable[[np.ndarray, Box], np.ndarray | None],
                     margin: float = 0.35, crop_min: int = 288) -> list[np.ndarray]:
    """Masks at native resolution: for each detector box a square crop (the box plus a margin on every side,
    at least crop_min px) is cut from the frame, `segment_crop(crop_bgr, box_in_crop)` returns the egg's
    mask in the crop (or None), and the mask is pasted back into a frame-sized boolean mask."""
    H, W = bgr.shape[:2]
    masks: list[np.ndarray] = []
    for x0, y0, x1, y1 in boxes:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(max(x1 - x0, y1 - y0) * (1.0 + 2.0 * margin), float(crop_min))
        xa, ya = max(int(round(cx - side / 2)), 0), max(int(round(cy - side / 2)), 0)
        xb, yb = min(int(round(cx + side / 2)), W), min(int(round(cy + side / 2)), H)
        if xb - xa < 8 or yb - ya < 8:
            continue
        crop = np.ascontiguousarray(bgr[ya:yb, xa:xb])
        box_in_crop = (float(x0 - xa), float(y0 - ya), float(x1 - xa), float(y1 - ya))
        m = segment_crop(crop, box_in_crop)
        if m is None:
            continue
        full = np.zeros((H, W), bool)
        full[ya:yb, xa:xb] = np.asarray(m, bool)
        masks.append(full)
    return masks


def pick_mask(masks: np.ndarray | list[np.ndarray], box: Box) -> np.ndarray | None:
    """Of the masks a segmenter found in a crop, the one that covers the centre of the box (the egg the crop
    was cut for); failing that, the one with the most pixels inside the box."""
    if masks is None or len(masks) == 0:
        return None
    x0, y0, x1, y1 = box
    cx, cy = int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))
    best, best_n = None, 0
    for m in masks:
        m = np.asarray(m, bool)
        if 0 <= cy < m.shape[0] and 0 <= cx < m.shape[1] and m[cy, cx]:
            return m
        n = int(m[max(int(y0), 0):int(y1) + 1, max(int(x0), 0):int(x1) + 1].sum())
        if n > best_n:
            best, best_n = m, n
    return best


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bgr[..., ::-1])


# --------------------------------------------------------------------------------------------------
# Variant A: an RF-DETR Seg model fine-tuned on your eggs (masks straight from the model)
#   pip install rfdetr          checkpoint: the .pth that your training run wrote
# --------------------------------------------------------------------------------------------------

RFDETR_SEG_WEIGHTS = r"C:\path\to\your\rfdetr_seg_checkpoint.pth"             # <- fill in
RFDETR_SEG_VARIANT = "RFDETRSegMedium"                                          # the class you trained: RFDETRSegNano/Small/Medium/Large
THRESHOLD = 0.5
CROPS = True                                                                     # False: whole frame (coarse outline, see above)
_seg_model = None


def segment_rfdetr_seg(bgr: np.ndarray) -> list[np.ndarray]:
    global _seg_model
    if _seg_model is None:
        import rfdetr
        _seg_model = getattr(rfdetr, RFDETR_SEG_VARIANT)(pretrain_weights=RFDETR_SEG_WEIGHTS)
    det = _seg_model.predict(_rgb(bgr), threshold=THRESHOLD)                    # supervision Detections: xyxy [N, 4], mask [N, H, W]
    if det.mask is None or len(det) == 0:
        return []
    if not CROPS:
        return [np.asarray(m, bool) for m in det.mask]

    def segment_crop(crop: np.ndarray, box: Box) -> np.ndarray | None:
        d = _seg_model.predict(_rgb(crop), threshold=THRESHOLD)
        return pick_mask(d.mask, box) if d.mask is not None else None

    return segment_in_crops(bgr, det.xyxy, segment_crop)


# --------------------------------------------------------------------------------------------------
# Variant B: your RF-DETR detector (boxes) + Segment Anything prompted with each box (no mask training)
#   pip install rfdetr segment-anything      SAM checkpoint: sam_vit_b_01ec64.pth (375 MB, from the SAM repository)
# --------------------------------------------------------------------------------------------------

RFDETR_DET_WEIGHTS = r"C:\path\to\your\rfdetr_detector_checkpoint.pth"         # <- fill in
RFDETR_DET_VARIANT = "RFDETRMedium"                                             # the class you trained: RFDETRNano/Small/Medium/Large
SAM_WEIGHTS = r"C:\path\to\sam_vit_b_01ec64.pth"                                # <- fill in
SAM_TYPE = "vit_b"
_det_model = None
_sam = None


def segment_detector_plus_sam(bgr: np.ndarray) -> list[np.ndarray]:
    global _det_model, _sam
    if _det_model is None:
        import rfdetr
        _det_model = getattr(rfdetr, RFDETR_DET_VARIANT)(pretrain_weights=RFDETR_DET_WEIGHTS)
    if _sam is None:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_WEIGHTS)
        _sam = SamPredictor(sam.to("cuda" if torch.cuda.is_available() else "cpu"))
    det = _det_model.predict(_rgb(bgr), threshold=THRESHOLD)

    def segment_crop(crop: np.ndarray, box: Box) -> np.ndarray | None:
        _sam.set_image(_rgb(crop))                                               # SAM works at 1024 px: a 300 px crop is magnified 3x
        m, _, _ = _sam.predict(box=np.asarray(box, np.float32), multimask_output=False)
        return m[0]

    return segment_in_crops(bgr, det.xyxy, segment_crop)


# --------------------------------------------------------------------------------------------------
# Variant C: an Ultralytics YOLO segmentation model (yolo11n-seg and the like) trained on your eggs
#   pip install ultralytics
# --------------------------------------------------------------------------------------------------

YOLO_WEIGHTS = r"C:\path\to\your\yolo_seg_best.pt"                              # <- fill in
_yolo = None


def segment_yolo_seg(bgr: np.ndarray) -> list[np.ndarray]:
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(YOLO_WEIGHTS)
    r = _yolo(bgr, conf=THRESHOLD, verbose=False)[0]                            # Ultralytics takes BGR
    if r.boxes is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy()

    def segment_crop(crop: np.ndarray, box: Box) -> np.ndarray | None:
        rc = _yolo(crop, conf=THRESHOLD, retina_masks=True, verbose=False)[0]  # retina_masks: masks at the crop's own resolution
        if rc.masks is None:
            return None
        return pick_mask(rc.masks.data.cpu().numpy() > 0.5, box)

    return segment_in_crops(bgr, boxes, segment_crop)


# --------------------------------------------------------------------------------------------------
# Pick the variant you filled in. shape_eval.py and make_masks.py call `segment`.
# --------------------------------------------------------------------------------------------------

segment = segment_detector_plus_sam
