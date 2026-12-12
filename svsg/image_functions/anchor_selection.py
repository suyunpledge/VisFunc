"""Spatially diverse foreground anchor selection shared by v6 and v7."""

import numpy as np


def _observed_strength(path, maps):
    visible = np.isfinite(path[:, :, 0])
    values = np.zeros(visible.shape, np.float32)
    for t, field in enumerate(maps):
        h, w = field.shape
        ids = np.flatnonzero(visible[t])
        x, y = np.rint(path[t, ids]).astype(int).T
        values[t, ids] = field[y.clip(0, h - 1), x.clip(0, w - 1)]
    return visible, values


def allocate_foreground(path, maps, limit, verified, shape, prior=None):
    """Reserve foreground endpoints and discount repeated spatiotemporal support."""
    visible, raw = _observed_strength(path, maps)
    n, count = visible.shape
    if not count or limit <= 0:
        return []
    strength = raw / (raw + 12)
    duration = visible.sum(axis=0)
    average = strength.sum(axis=0) / np.maximum(1, duration)
    good = (raw >= 7).sum(axis=0)
    fg = average * (0.5 + 0.5 * np.minimum(good, 3) / 3)
    end = visible[-1]
    gap = np.zeros(count, bool)
    for right in range(2, n):
        gap |= visible[right] & ~visible[right - 1] & visible[: right - 1].any(axis=0)
    long_score = fg * (0.50 + 0.50 * np.minimum(duration, 6) / min(6, n))
    score = long_score + 0.12 * fg * verified + 0.10 * fg * gap
    spread = max(3, 0.030 * min(shape))
    penalty = np.ones(count)
    chosen: list[int] = []
    available = np.ones(count, bool)

    def pick(mask, slots):
        for _ in range(slots):
            rank = np.where(available & mask, (score + 0.005 * duration) * penalty, -np.inf)
            k = int(rank.argmax())
            if not np.isfinite(rank[k]):
                break
            chosen.append(k)
            shared = visible & visible[:, k, None]
            dist = np.linalg.norm(path - path[:, k, None, :], axis=2)
            common = shared.sum(axis=0)
            near = (dist <= spread).sum(axis=0) / np.maximum(1, common)
            penalty[:] *= 1 - 0.85 * near
            duplicate = ((dist <= spread / 2).sum(axis=0) >= 0.75 * common) & (common > 0)
            available[duplicate] = False
            available[k] = False

    if prior is not None:
        incumbent = score.copy()
        detail, births = prior
        score[:] = detail + 0.10 * fg
        pick(end & gap & (detail > 0), limit // 6)
        # Give small, newly measured regions with a strong local disocclusion
        # one chance per onset. Same-time spatial duplicates still compete.
        score[:] = births * (0.5 + fg)
        for t in range(n - 1, 0, -1):
            first = end & visible[t] & ~visible[:t].any(axis=0)
            if (births[first] > 0).any() and len(chosen) < limit // 3:
                pick(first & (births > 0), 1)
        score[:] = incumbent
    pick(end & gap & (fg > 0.12), min(limit // 6, limit - len(chosen)))
    pick(end & (duration >= 2), max(0, limit - limit // 8 - len(chosen)))
    pick(np.ones(count, bool), max(0, limit - len(chosen)))
    return chosen
