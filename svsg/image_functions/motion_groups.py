"""Local contour correspondence and conservative co-motion grouping on decoded rasters."""

from __future__ import annotations

import cv2
import numpy as np

from .optical_flow import track_backwards

PATCH = 5
MAX_GAP = 2


def local_curves(gray, edges, nx, ny):
    """Keep local sections of edge chains near well-separated textured corners."""
    h, w = gray.shape
    chains, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    owner = np.full((h, w), -1, np.int32)
    offset = np.zeros_like(owner)
    chains = sorted((c[:, 0, :] for c in chains if len(c) >= 9), key=len)
    for index, chain in enumerate(chains):
        x, y = chain.T
        owner[y, x], offset[y, x] = index, np.arange(len(chain))
    corners = cv2.goodFeaturesToTrack(gray, 180, 0.008, 5, mask=edges, blockSize=3)
    curves = []
    for point in [] if corners is None else corners[:, 0]:
        x, y = np.rint(point).astype(int)
        if owner[y, x] < 0 or min(x, y, w - x - 1, h - y - 1) < PATCH:
            continue
        chain = chains[owner[y, x]]
        radius = min(11, (len(chain) - 1) // 2)
        arc = chain[(offset[y, x] + np.arange(-radius, radius + 1)) % len(chain)]
        poly = cv2.approxPolyDP(arc, 1.3, False)[:, 0, :]
        if len(poly) >= 2:
            tile = (((y + 1) * ny - 1) // h) * nx + ((x + 1) * nx - 1) // w
            curves.append((int(tile), 0, poly, point))
    return curves


def _patch(image, point):
    x, y = np.rint(point).astype(int)
    h, w = image.shape[:2]
    if min(x, y, w - 1 - x, h - 1 - y) < PATCH:
        return None
    return image[y - PATCH : y + PATCH + 1, x - PATCH : x + PATCH + 1]


def _unique_peak(image, template, center, radius):
    h, w = image.shape[:2]
    x, y = np.rint(center).astype(int)
    left, top = max(0, x - radius - PATCH), max(0, y - radius - PATCH)
    right, bottom = min(w, x + radius + PATCH + 1), min(h, y + radius + PATCH + 1)
    if right <= left or bottom <= top:
        return None
    region = image[top:bottom, left:right]
    if min(region.shape[:2]) < 2 * PATCH + 1 or template.std(axis=(0, 1)).max() < 9:
        return None
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    if best < 0.82:
        return None
    scores[max(0, v - 3) : v + 4, max(0, u - 3) : u + 4] = -1
    if best - float(scores.max()) < 0.09:
        return None
    return np.array([left + PATCH + u, top + PATCH + v], np.float32)


def _compatible(template, observed, tolerance):
    if template is None or observed is None:
        return False
    difference = np.abs(template.astype(np.float32) - observed)
    return difference.mean() <= tolerance


def _repair_trails(images, grays, points, times):
    """Backward tracking. A missing sample stays absent even after an earlier match."""
    n = len(images)
    path = np.full((n, len(points), 2), np.nan, np.float32)
    path[-1] = points
    if not len(points):
        return path
    seen = np.full(len(points), n - 1, dtype=int)
    originals = [_patch(images[-1], p) for p in points]
    spacing = float(np.median(np.diff(times))) if n > 1 else 0
    for i in reversed(range(n - 1)):
        direct = np.where(seen == i + 1)[0]
        for_lk = path[i + 1, direct].reshape(-1, 1, 2)
        if len(direct):
            flow = cv2.calcOpticalFlowPyrLK
            pred, ok, err = flow(
                grays[i + 1], grays[i], for_lk, np.empty_like(for_lk), winSize=(15, 15), maxLevel=2
            )
            back, ok2, _ = flow(
                grays[i], grays[i + 1], pred, np.empty_like(pred), winSize=(15, 15), maxLevel=2
            )
            good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (err.ravel() <= 22)
            good &= np.linalg.norm(back[:, 0] - for_lk[:, 0], axis=1) <= 1.1
            for j, xy in zip(direct[good], pred[good, 0], strict=True):
                observed = _patch(images[i], xy)
                if _compatible(originals[j], observed, 40) and _compatible(
                    _patch(images[i + 1], path[i + 1, j]), observed, 27
                ):
                    path[i, j], seen[j] = xy, i

        # Skip at most two absent observations, never bridge an arbitrarily large time gap.
        for j in np.where((seen - i >= 2) & (seen - i <= MAX_GAP + 1))[0]:
            last = seen[j]
            dt = times[last] - times[i]
            if dt > min(650, 3.2 * spacing):
                continue
            xy = path[last, j]
            center = xy.copy()
            if last + 1 < n and np.isfinite(path[last + 1, j]).all():
                velocity = (xy - path[last + 1, j]) / (times[last + 1] - times[last])
                center += np.clip(velocity * dt, -28, 28)
            template = _patch(images[last], xy)
            if template is None:
                continue
            match = _unique_peak(images[i], template, center, min(22, 6 + 4 * (last - i)))
            if match is None:
                continue
            patch = _patch(images[i], match)
            if not _compatible(originals[j], patch, 33) or not _compatible(template, patch, 22):
                continue
            reverse = _unique_peak(images[last], patch, xy, 18)
            if reverse is not None and np.linalg.norm(reverse - xy) <= 2:
                path[i, j], seen[j] = match, i
    # Check each reappearance against independently observed neighbouring points.
    # A lone texture match cannot establish ownership across an occlusion.
    observed = path.copy()
    for j in range(len(points)):
        indices = np.flatnonzero(np.isfinite(observed[:, j, 0]))
        for first, last in reversed(list(zip(indices[:-1], indices[1:], strict=True))):
            if last - first <= 1:
                continue
            near = observed[last] - observed[last, j]
            far = observed[first] - observed[first, j]
            radius = np.linalg.norm(near, axis=1)
            witness = (
                (radius >= 5)
                & (radius <= 32)
                & (np.linalg.norm(far - near, axis=1) <= 3)
                & (np.linalg.norm(far, axis=1) >= 4)
            )
            if not witness.any():
                path[: first + 1, j] = np.nan
                break
    return path


def _common_steps(grays):
    steps = np.full((len(grays) - 1, 2), np.nan)
    for i, (a, b) in enumerate(zip(grays[:-1], grays[1:], strict=True)):
        features = cv2.goodFeaturesToTrack(b, 120, 0.02, 7)
        if features is None:
            continue
        points = track_backwards([a, b], features[:, 0])
        shifts = points[1] - points[0]
        valid = np.isfinite(shifts[:, 0])
        if valid.sum() >= 8:
            steps[i] = np.median(shifts[valid], axis=0)
    return steps


def co_motion_groups(path, residual, diagonal):
    """Complete-link groups: every pair must share local motion over multiple intervals."""
    count = path.shape[1]
    compatible = np.eye(count, dtype=bool)
    edges = []
    for j in range(count):
        for k in range(j):
            a, b = residual[:, j], residual[:, k]
            valid = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
            if valid.sum() < 2:
                continue
            a, b = a[valid], b[valid]
            speed = min(np.median(np.linalg.norm(z, axis=1)) for z in (a, b))
            separation = np.linalg.norm(path[-1, j] - path[-1, k])
            if speed < 1.1 or separation > 0.18 * diagonal:
                continue
            discrepancy = np.linalg.norm(a - b, axis=1)
            if np.quantile(discrepancy, 0.85) > min(3.0, 0.65 + 0.28 * speed):
                continue
            compatible[j, k] = compatible[k, j] = True
            edges.append((float(discrepancy.mean() + separation / diagonal), j, k))
    groups = [[j] for j in range(count)]
    for _, j, k in sorted(edges):
        a = next(g for g in groups if j in g)
        b = next(g for g in groups if k in g)
        if a is not b and compatible[np.ix_(a, b)].all():
            a.extend(b)
            groups.remove(b)
    return sorted((sorted(g) for g in groups if len(g) >= 2), key=lambda g: g[0])


def measure_groups(images, grays, times, edges, nx, ny, limit):
    h, w = grays[-1].shape
    curves = local_curves(grays[-1], edges, nx, ny) if min(h, w) >= 12 else []
    points = np.asarray([c[3] for c in curves], np.float32).reshape(-1, 2)
    path = _repair_trails(images, grays, points, times)
    common = _common_steps(grays) if min(h, w) >= 8 else np.full((len(times) - 1, 2), np.nan)
    residual = np.diff(path, axis=0) - common[:, None]
    rank = []
    for j in range(len(curves)):
        speeds = np.linalg.norm(residual[:, j], axis=1)
        speeds = speeds[np.isfinite(speeds)]
        score = min(15, np.median(speeds)) * min(1, len(speeds) / 3) if len(speeds) else 0
        rank.append((float(score), int(np.isfinite(path[:, j, 0]).sum())))
    order = sorted(range(len(curves)), key=rank.__getitem__, reverse=True)
    selected: list[int] = []
    per_cell: dict[int, int] = {}
    for j in order:
        tile = curves[j][0]
        if per_cell.get(tile, 0) >= 4:
            continue
        selected.append(j)
        per_cell[tile] = per_cell.get(tile, 0) + 1
        if len(selected) == limit:
            break
    path = path[:, selected]
    groups = co_motion_groups(path, residual[:, selected], np.hypot(w, h))
    return [curves[j] for j in selected], path, common, groups
