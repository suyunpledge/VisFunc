"""Bidirectional optical-flow checks shared by all motion encoders."""

import cv2
import numpy as np


def track_backwards(grays, anchors):
    """Track final-frame anchors backwards. Once lost, their earlier observations stay missing."""
    h, w = grays[-1].shape
    shape = (len(grays), len(anchors), 2)
    history = np.full(shape, np.nan, dtype=np.float32)
    history[-1] = anchors
    for i in range(len(grays) - 1, 0, -1):
        valid = np.where(np.isfinite(history[i, :, 0]))[0]
        if valid.size == 0:
            break
        a = history[i, valid].reshape(-1, 1, 2)
        b, ok, err = cv2.calcOpticalFlowPyrLK(
            grays[i], grays[i - 1], a, np.empty_like(a), winSize=(15, 15), maxLevel=2
        )
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(
            grays[i - 1], grays[i], b, np.empty_like(b), winSize=(15, 15), maxLevel=2
        )
        b = b[:, 0]
        trusted = (ok.ravel() > 0) & (ok2.ravel() > 0) & (err.ravel() <= 22)
        trusted &= np.linalg.norm(back[:, 0] - a[:, 0], axis=1) <= 1.25
        trusted &= (b[:, 0] >= 0) & (b[:, 0] < w) & (b[:, 1] >= 0) & (b[:, 1] < h)
        history[i - 1, valid[trusted]] = b[trusted]
    return history
