"""Color-change mask shared by the motion scanner and the screen watcher."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def numpy_mask(prev: np.ndarray, cur: np.ndarray, threshold: int) -> np.ndarray:
    delta = cv2.absdiff(prev, cur)
    if (
        delta.ndim == 3 and delta.shape[2] in (3, 4) and delta.dtype == np.uint8
        and isinstance(threshold, (int, np.integer)) and 0 <= threshold <= 255
    ):
        t = int(threshold)
        unchanged = cv2.inRange(delta, (0, 0, 0, 0), (t, t, t, 255))
        # inRange tests all BGR channels inclusively. Ignore alpha; return writable 0/1.
        return np.equal(unchanged, 0, out=unchanged)
    if delta.ndim == 3:
        delta = np.maximum(np.maximum(delta[:, :, 0], delta[:, :, 1]), delta[:, :, 2])
    return (delta > threshold).astype(np.uint8)


@lru_cache(maxsize=1)
def _kernel():
    """Resolve once per process, including failed loads. Use only an explicit library location."""
    setting = os.environ.get("MOTIONSPEC_MASK_LIBRARY")
    if setting == "off":
        return None
    if setting:
        library = Path(setting)
        if not library.is_absolute():
            return None
    else:
        suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
        library = Path(__file__).resolve().parent / "native" / ("motionspec_mask" + suffix)
    try:
        fn = ctypes.CDLL(str(library)).motionspec_changed_mask_u8_v1
    except (OSError, AttributeError):
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ssize_t,
        ctypes.c_ssize_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


def backend_name() -> str:
    """Name of the available implementation for packed uint8 frames."""
    return "cpp" if _kernel() is not None else "numpy"


def changed_mask(prev: np.ndarray, cur: np.ndarray, threshold: int) -> np.ndarray:
    """Return a writable 0/1 mask. For BGRA inputs the alpha channel is ignored."""
    fn = _kernel()
    if (
        fn is None
        or not isinstance(threshold, (int, np.integer))
        or not 0 <= threshold <= 255
        or not isinstance(prev, np.ndarray)
        or not isinstance(cur, np.ndarray)
        or prev.shape != cur.shape
        or prev.ndim not in (2, 3)
        or not prev.size
    ):
        return numpy_mask(prev, cur, threshold)
    h, w = prev.shape[:2]
    channels = prev.shape[2] if prev.ndim == 3 else 1
    if (
        channels not in (1, 3, 4)
        or h >= 2**31
        or w >= 2**31 // channels
        or any(
            x.dtype != np.uint8 or x.strides[1] != channels or x.strides[-1] != 1
            for x in (prev, cur)
        )
    ):
        return numpy_mask(prev, cur, threshold)
    mask = np.empty((h, w), dtype=np.uint8)
    fn(
        prev.ctypes.data,
        cur.ctypes.data,
        prev.strides[0],
        cur.strides[0],
        h,
        w,
        channels,
        int(threshold),
        mask.ctypes.data,
    )
    return mask
