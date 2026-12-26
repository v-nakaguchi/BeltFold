"""Image files and regions of interest for the command-line tools (NumPy and OpenCV only).

`cv2.imread` and `cv2.imwrite` fail without an error on Windows when the path holds non-ASCII
characters (a user or desktop folder with an accent in its name); these wrappers go through NumPy
file I/O instead and report failures.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

__all__ = ["imread", "imwrite", "check_roi"]


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image from any path. Returns None if the file is missing, empty or not an image."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path: str | Path, img: np.ndarray, params: Sequence[int] = ()) -> None:
    """Write an image to any path; the format follows the file extension. Raises OSError on failure."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, img, list(params))
    if not ok:
        raise OSError(f"could not encode {path.name}")
    buf.tofile(str(path))                                   # raises OSError if the folder is missing or read-only


def check_roi(roi: Sequence[int] | None, width: int, height: int, min_side: int = 64) -> tuple[int, int, int, int] | None:
    """Validate an X0 Y0 X1 Y1 region against the frame size and clip it to the frame.

    Exits with a plain message (SystemExit) if the region is not two corners in order, lies outside
    the frame, or is smaller than `min_side` on either side.
    """
    if roi is None:
        return None
    x0, y0, x1, y1 = (int(v) for v in roi)
    if x1 <= x0 or y1 <= y0:
        raise SystemExit(f"--roi takes two corners, X0 Y0 X1 Y1 with X1 > X0 and Y1 > Y0 (not x y width height); got {x0} {y0} {x1} {y1}")
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    if cx1 - cx0 < min_side or cy1 - cy0 < min_side:
        raise SystemExit(f"--roi {x0} {y0} {x1} {y1} leaves less than {min_side} px inside the {width}x{height} frame")
    return cx0, cy0, cx1, cy1
