"""Measure sub-grid contrast ridges and allocate a bounded set of return observations."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ReturnEvidence:
    original: int
    onset: np.ndarray
    score: np.ndarray


def _ridge_points(image):
    """One local extremum per contrast channel, scale and 16-pixel tile."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    smooth = cv2.GaussianBlur(lab, (3, 3), 0.65)
    h, w = image.shape[:2]
    points = []
    for radius in (2, 4, 8):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        dark = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
        light = cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, kernel)
        extrema = np.maximum(dark, light)
        for field in (np.linalg.norm(extrema[:, :, 1:], axis=2), extrema[:, :, 0]):
            local = field / (1.8 + cv2.GaussianBlur(field, (0, 0), 5))
            peak = local >= cv2.dilate(local, np.ones((5, 5), np.uint8))
            y, x = np.nonzero(peak & (field > 2.5))
            order = np.argsort(-local[y, x], kind="stable")
            tiles = (y // 16) * (w // 16 + 1) + x // 16
            _, first = np.unique(tiles[order], return_index=True)
            chosen = order[first]
            points.append(np.column_stack((x[chosen], y[chosen])))
    return np.unique(np.concatenate(points), axis=0).astype(np.float32)


def _return_maps(fine, maps, camera, ratio):
    """Local appearance changes relative to the previous registered frame."""
    h, w = fine[0].shape[:2]
    labs = [cv2.cvtColor(im, cv2.COLOR_RGB2LAB) for im in fine]
    out = [np.zeros((h, w), np.float32)]
    lift = np.diag([*ratio, 1.0])
    lift[:2, 2] = (ratio - 1) / 2
    for t, step in enumerate(camera, 1):
        if step is None:
            out.append(np.zeros_like(out[0]))
            continue
        mat = (lift @ np.vstack((step, [0, 0, 1])) @ np.linalg.inv(lift))[:2]
        prev = cv2.warpAffine(labs[t - 1], mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # An edge translated a fraction of a pixel is weak evidence of a new feature.
        lo = cv2.erode(prev, np.ones((3, 3), np.uint8))
        hi = cv2.dilate(prev, np.ones((3, 3), np.uint8))
        dist = np.maximum(cv2.subtract(lo, labs[t]), cv2.subtract(labs[t], hi)).astype(np.float32)
        change = np.hypot(0.65 * dist[:, :, 0], np.linalg.norm(dist[:, :, 1:], axis=2))
        # Discount extensive, uniformly changing surfaces. Prefer local contrast
        # changes on material that also disagrees with the registered background.
        isol = change / (6 + cv2.GaussianBlur(change, (0, 0), 5))
        field = (change / (change + 12)) * (maps[t] / (maps[t] + 8)) * np.minimum(isol, 3)
        coverage = cv2.warpAffine(np.ones((h, w), np.float32), mat, (w, h))
        out.append(field * (coverage > 0.99))
    return out


def _observe_next(path, ids, t, grays, fine):
    """Accept adjacent, reciprocal observations. Never leap over a failed check."""
    h, w = grays[t].shape
    for right in range(t + 1, len(grays)):
        if not len(ids):
            break
        xy = path[right - 1, ids].reshape(-1, 1, 2)
        opts = dict(winSize=(9, 9), maxLevel=2)
        # OpenCV allocates nextPts for None; the Python type stubs require a Mat.
        nxt, ok, err = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            grays[right - 1], grays[right], xy, None, **opts
        )
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            grays[right], grays[right - 1], nxt, None, **opts
        )
        a, b = xy[:, 0], nxt[:, 0]
        keep = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (err[:, 0] < 10)
        keep &= np.linalg.norm(back[:, 0] - a, axis=1) < 0.7
        keep &= np.all((b >= 0) & (b <= [w - 1, h - 1]), axis=1)
        ay, ax = np.rint(a).astype(int).T[::-1]
        bx, by = np.rint(b).astype(int).T
        before = fine[right - 1][ay, ax].astype(np.float32)
        after = fine[right][by.clip(0, h - 1), bx.clip(0, w - 1)].astype(np.float32)
        keep &= np.abs(before - after).mean(axis=1) < 14
        ids = ids[keep]
        path[right, ids] = b[keep]


def _repeat_support(labs, poses, t, points):
    """Look for a compact colour patch present on both sides of a changed view."""
    if not len(points) or t < 2 or t + 1 >= len(labs):
        return np.zeros(len(points), np.float32)
    h, w = labs[t].shape[:2]
    x, y = np.rint(points).astype(int).T
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    color = labs[t][y, x]
    axes = np.arange(-8, 9, 2)
    offsets = np.array(np.meshgrid(axes, axes)).reshape(2, -1).T
    result = []
    for j in (t - 2, t - 1, t, t + 1):
        if poses[j][0] != poses[t][0]:
            return np.zeros(len(points), np.float32)
        mat = (poses[j][1] @ np.linalg.inv(poses[t][1]))[:2]
        center = np.rint(points @ mat[:, :2].T + mat[:, 2]).astype(int)
        occupancies = []
        for start in range(0, len(points), 512):
            block = center[start : start + 512, None] + offsets
            bx, by = block[:, :, 0], block[:, :, 1]
            valid = (bx >= 0) & (bx < w) & (by >= 0) & (by < h)
            lab = labs[j][by.clip(0, h - 1), bx.clip(0, w - 1)]
            delta = lab - color[start : start + 512, None]
            delta[:, :, 0] *= 0.65
            match = np.maximum(0, 1 - (delta**2).sum(axis=2) / 180)
            occupancies.append((match * valid).sum(axis=1))
        result.append(np.concatenate(occupancies))
    before, hidden, current, future = result
    # Both a loss of matching material and a later recovery are necessary.
    # A uniformly coloured wall that stays visible has no contrast across time.
    witness = np.minimum(before, future)
    return ((witness - hidden).clip(0) / (5 + witness + hidden)) * (future / (5 + current + future))


def _poses(camera, ratio):
    lift = np.diag([*ratio, 1.0])
    lift[:2, 2] = (ratio - 1) / 2
    poses = [(0, np.eye(3))]
    for step in camera:
        shot, previous = poses[-1]
        if step is None:
            poses.append((shot + 1, np.eye(3)))
        else:
            poses.append(
                (shot, lift @ np.vstack((step, [0, 0, 1])) @ np.linalg.inv(lift) @ previous)
            )
    return poses


def measure_returns(micro_frames, fine, maps, camera, ratio, original):
    """Keep all measured ridge maxima; optical flow is bounded independently of bank size."""
    n, base_count = original.shape[:2]
    h, w = fine[0].shape[:2]
    fields = _return_maps(fine, maps, camera, ratio)
    grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in fine]
    points = [np.empty((0, 2), np.float32)]
    for im in micro_frames[1:]:
        ih, iw = im.shape[:2]
        xy = (_ridge_points(im) + 0.5) * [w / iw, h / ih] - 0.5
        points.append(np.clip(xy, [0, 0], [w - 1, h - 1]).astype(np.float32))
    count = sum(map(len, points))
    path = np.full((n, count, 2), np.nan, np.float32)
    score = np.zeros(base_count + count, np.float32)
    labs = [cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32) for im in fine]
    poses = _poses(camera, ratio)
    onset = np.zeros(base_count + count, np.int32)
    # Any true onset or restart is eligible, including a row without a final point.
    visible = np.isfinite(original[:, :, 0])
    for t in range(1, n):
        ids = np.flatnonzero(visible[t] & ~visible[t - 1])
        x, y = np.rint(original[t, ids]).astype(int).T
        value = fields[t][y.clip(0, h - 1), x.clip(0, w - 1)]
        repeat = _repeat_support(labs, poses, t, original[t, ids])
        value *= 0.15 + 4 * repeat
        best = value > score[ids]
        onset[ids[best]], score[ids[best]] = t, value[best]
    offset = 0
    for t, xy in enumerate(points):
        if not len(xy):
            continue
        ids = np.arange(offset, offset + len(xy))
        path[t, ids] = xy
        x, y = xy.round().astype(int).T
        value = fields[t][y, x].copy()
        repeat = _repeat_support(labs, poses, t, xy)
        value *= 0.15 + 4 * repeat
        onset[base_count + ids] = t
        score[base_count + ids] = value
        if min(h, w) >= 12:
            good = np.flatnonzero(value > 0.05)
            best = good[np.argsort(-value[good], kind="stable")[:192]]
            _observe_next(path, ids[best], t, grays, fine)
        offset += len(xy)
    return path, ReturnEvidence(base_count, onset, score)


def _covering_row(path, visible, duration, k, candidates):
    """Choose one measured history when its entire shorter suffix is duplicated."""
    times = np.flatnonzero(visible[:, k])
    if len(times) < 2 or not (np.diff(times) == 1).any():
        return k
    possible = candidates[duration[candidates] >= len(times)]
    if not len(possible):
        return k
    delta = path[times[:, None], possible] - path[times, k, None]
    near = ((delta * delta).sum(axis=2) <= 4).all(axis=0)
    matches = possible[near]
    # Candidates start with the baseline. A complete original wins ties against
    # an equivalent new suffix, even if its old rank would only enter at backfill.
    return int(matches[np.argmax(duration[matches])]) if len(matches) else k


def select_returns(path, maps, limit, verified, shape, prior, evidence):
    """Protect incumbent histories and reserve a few distinct measured onsets."""
    from .foreground_motion import _allocate_foreground

    count = evidence.original
    original = path[:, :count]
    baseline = _allocate_foreground(original, maps, limit, verified, shape, prior)
    if limit < 6 or len(path) < 2 or not np.any(evidence.score):
        return baseline
    reserve = min((limit + 4) // 5, len(path) - 1)
    selected = baseline[: limit - reserve]
    visible = np.isfinite(path[:, :, 0])
    eligible = visible.argmax(axis=0) == evidence.onset
    eligible[:count] |= verified
    h, w = shape
    proposals = []
    for t in range(1, len(path)):
        ids = np.flatnonzero((evidence.onset == t) & visible[t])
        if not len(ids):
            continue
        # Multiple genuine maxima on the same returning fragment reinforce each
        # other. Quantize once so repeated scales at one pixel cast only one vote.
        xy = path[t, ids]
        x, y = np.rint(xy).astype(int).T
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        score = evidence.score[ids]
        votes = np.zeros(shape, np.float32)
        np.maximum.at(votes, (y, x), score)
        votes = np.minimum(votes, np.float32(np.quantile(score, 0.98)))
        nearby = cv2.GaussianBlur(votes, (0, 0), 4)
        quality = nearby[y, x] * (0.3 + np.sqrt(score))
        quality[~eligible[ids]] = 0
        for j in np.argsort(-quality, kind="stable")[:25]:
            if quality[j] < 0.004:
                break
            k = int(ids[j])
            if k not in selected:
                proposals.append((float(quality[j]), t, k))

    ranked = sorted(proposals, reverse=True)
    candidates = np.array(list(dict.fromkeys([*baseline, *(k for _, _, k in ranked)])), dtype=int)
    duration = visible.sum(axis=0)
    seen = set(selected)
    used_onsets = set()
    for _, t, k in ranked:
        if t in used_onsets:
            continue
        row = _covering_row(path, visible, duration, k, candidates)
        if row in seen:
            continue
        selected.append(row)
        used_onsets.add(t)
        seen.add(row)
        if len(used_onsets) == reserve:
            break
    for k in baseline:
        if len(selected) >= limit:
            break
        if (
            k not in seen
            and _covering_row(path, visible, duration, k, np.array(selected, int)) == k
        ):
            selected.append(k)
            seen.add(k)
    return selected


def describe_spot(path, fine, nx, ny):
    """Trace the last observed spot's connected local colour support."""
    t = np.flatnonzero(np.isfinite(path[:, 0]))[-1]
    xy = path[t]
    image = fine[t]
    h, w = image.shape[:2]
    x, y = np.rint(xy).astype(int)
    x0, y0 = max(0, x - 3), max(0, y - 3)
    patch = image[y0 : y + 4, x0 : x + 4].astype(np.int16)
    match = (np.abs(patch - image[y, x]).max(axis=2) <= 12).astype(np.uint8)
    _, labels = cv2.connectedComponents(match, connectivity=8)
    component = (labels == labels[y - y0, x - x0]).astype(np.uint8)
    outlines, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = cv2.approxPolyDP(outlines[0], 0.7, True)[:, 0] + [x0, y0]
    tile = int(y * ny / h) * nx + int(x * nx / w)
    return (tile, 0, poly, xy), bytes(image[y, x]).hex()
