"""NAFNet (Chen et al., ECCV 2022) with the published GoPro weights, as a --restorer of tools/evaluate.py and
tools/shape_eval.py. Blind: the blur length is ignored.

    python tools/evaluate.py --restorer tools/restorers/nafnet.py --sharp-dir tools/data/sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150

Needs the cloned repository (github.com/megvii-research/NAFNet) and its weights: by default
..\\baselines\\NAFNet\\NAFNet-GoPro-width32.pth next to this project (NAFNET_REPO and NAFNET_WEIGHTS override).
The repository is used only for its architecture file; none of its other dependencies is imported. The
network is the test-time form of the paper (NAFNetLocal: the global pooling of the channel attention
replaced by local pooling, as in the repository's own test configuration). Frames are padded by the
network itself to a multiple of 16.

Settings: WIDTH / ENC / MID / DEC describe the checkpoint (width 32: [1, 1, 1, 28], 1, [1, 1, 1, 1];
width 64 uses the same block layout: NAFNET_WIDTH=64 NAFNET_WEIGHTS=...NAFNet-GoPro-width64.pth); TRAIN_SIZE
(NAFNET_TRAIN_SIZE) is the crop size the weights were trained on, which sets the window of the test-time local
pooling (1.5 x the crop, as in the repository): 256 for the published weights, 192 for the weights fine-tuned
on the line's own stops by tools/finetune.py (a checkpoint that records its crop overrides it); HALF runs it in
FP16 on the GPU; TILE is the tile size used only if the whole frame does not fit in memory.

Known behaviour: on the 650 x 720 frames of video 3 the width-32 GoPro model diverges (activations of
the bottleneck a thousand times their usual size, output 5 to 19 dB, with or without the test-time local
pooling, in tiles as well as whole, while crops of 600 rows of the same frames restore normally and the
1640 x 1080 frames of video 2 do too). It is a property of those weights on that frame size and content,
not of the wrapper; the report of a run on such frames shows it as a PSNR below the input.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BASELINES, crop_to, device, forward_whole_or_tiled, load_state, shim_package, to_image, to_tensor  # noqa: E402

REPO = Path(os.environ.get("NAFNET_REPO", BASELINES / "NAFNet"))
WEIGHTS = Path(os.environ.get("NAFNET_WEIGHTS", REPO / "NAFNet-GoPro-width32.pth"))
WIDTH = int(os.environ.get("NAFNET_WIDTH", "32"))
TRAIN_SIZE = int(os.environ.get("NAFNET_TRAIN_SIZE", "256"))
ENC = [1, 1, 1, 28]
MID = 1
DEC = [1, 1, 1, 1]
HALF = os.environ.get("RESTORER_HALF", "0") == "1"
TILE = 768

_net = None


def _load():
    global _net
    if _net is None:
        import logging
        arch_dir = REPO / "basicsr" / "models" / "archs"
        if not (arch_dir / "NAFNet_arch.py").is_file():
            raise FileNotFoundError(f"NAFNet repository not found at {REPO} (clone github.com/megvii-research/NAFNet there or set NAFNET_REPO)")
        shim_package("basicsr", REPO / "basicsr")
        shim_package("basicsr.utils", get_root_logger=lambda *a, **k: logging.getLogger("basicsr"))
        shim_package("basicsr.models", REPO / "basicsr" / "models")
        shim_package("basicsr.models.archs", arch_dir)
        from basicsr.models.archs.NAFNet_arch import NAFNetLocal                   # noqa: E402 - from the stand-in package
        size = TRAIN_SIZE
        raw = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False) if Path(WEIGHTS).is_file() else None
        if isinstance(raw, dict) and raw.get("crop"):                               # a checkpoint of tools/finetune.py
            size = int(raw["crop"][0])
        net = NAFNetLocal(img_channel=3, width=WIDTH, middle_blk_num=MID, enc_blk_nums=ENC, dec_blk_nums=DEC,
                          train_size=(1, 3, size, size))
        net.load_state_dict(load_state(WEIGHTS), strict=True)
        net = net.eval().to(device())
        if HALF and device().type == "cuda":
            net = net.half()
        _net = net
    return _net


def restore(img: np.ndarray, blur_px: float) -> np.ndarray:
    net = _load()
    x = to_tensor(img, device())
    if HALF and x.device.type == "cuda":
        x = x.half()
    with torch.inference_mode():
        y = forward_whole_or_tiled(lambda t: net(t), x, TILE)
    return to_image(crop_to(y, img.shape[:2]))
