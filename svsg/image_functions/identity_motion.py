"""Camera-compensated motion and reciprocal correspondence of measured colour islands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from .motion_groups import _repair_trails, co_motion_groups, local_curves
from .optical_flow import track_backwards
from .small_motion import export_order, fine_trails


@dataclass
class Islands:
    """Rows contain mean Lab, context Lab, log area/aspect, anchor x/y, quantization layer."""

    owner: np.ndarray
    curves: list
    features: np.ndarray


def _islands(rgb, nx, ny):
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
    lightness, a, b = lab.astype(np.int32).transpose(2, 0, 1)
    codes = (lightness // 52 * 20 + a // 14) * 20 + b // 14
    angle = np.arctan2(b - 128, a - 128)
    hue = np.rint(12 * angle / (2 * np.pi)).astype(int) % 12
    hue[np.hypot(a - 128, b - 128) < 17] = -1
    candidates = []
    for layer, field in enumerate((codes, hue)):
        layer_candidates = []
        keys, counts = np.unique(field, return_counts=True)
        for key in keys[(counts >= 10) & (keys >= 0)]:
            outlines, _ = cv2.findContours(
                (field == key).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for outline in outlines:
                area = cv2.contourArea(outline)
                if 7 <= area <= 0.20 * w * h:
                    layer_candidates.append((area, int(key), outline, layer))
        layer_candidates.sort(key=lambda row: -row[0])
        candidates.extend(layer_candidates[: 220 if layer == 0 else 80])
    owner = np.full((h, w), -1, dtype=np.int32)
    curves: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    features = []
    for area, key, outline, layer in candidates:
        x, y, bw, bh = cv2.boundingRect(outline)
        box = np.s_[y : y + bh, x : x + bw]
        inside = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(inside, [outline - np.array([x, y], np.int32)], -1, 1, -1)
        inside &= ((hue if layer else codes)[box] == key).astype(np.uint8)
        if not inside.any():
            continue
        dist = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        v, u = np.unravel_index(dist.argmax(), dist.shape)
        center = np.array([x + u, y + v], np.float32)
        tile = int((((y + v + 1) * ny - 1) // h) * nx + ((x + u + 1) * nx - 1) // w)
        if layer == 0:
            owner[box][inside.astype(bool)] = len(curves)
        color = lab[box][inside.astype(bool)].mean(axis=0)
        radius = max(3, int(np.sqrt(area) * 0.7))
        cx, cy = center.astype(int)
        context = lab[
            max(0, cy - radius) : cy + radius + 1, max(0, cx - radius) : cx + radius + 1
        ].mean(axis=(0, 1))
        eps = max(1.0, 0.025 * cv2.arcLength(outline, True))
        poly = cv2.approxPolyDP(outline, eps, True)[:, 0]
        if len(poly) > 8:
            poly = poly[np.linspace(0, len(poly) - 1, 8, dtype=int)]
        curves.append((tile, 0, poly, center))
        features.append(
            [*color, *context, np.log(area), np.log((bw + 1) / (bh + 1)), *center, layer]
        )
    return Islands(owner, curves, np.asarray(features, np.float32).reshape(-1, 11))


def _camera(grays):
    """Forward affine motion with independent corner inliers dispersed across the image."""
    result = []
    for a, b in zip(grays[:-1], grays[1:], strict=True):
        mat = None
        corners = cv2.goodFeaturesToTrack(b, 150, 0.015, 6) if min(b.shape) >= 8 else None
        if corners is not None and len(corners) >= 8:
            path = track_backwards([a, b], corners[:, 0])
            valid = np.isfinite(path[0, :, 0])
            if valid.sum() >= 8:
                left, right = [np.ascontiguousarray(coords[valid]) for coords in path]
                fit, mask = cv2.estimateAffinePartial2D(
                    left, right, method=cv2.RANSAC, ransacReprojThreshold=1.8, maxIters=800
                )
                if fit is not None and mask is not None:
                    inliers = right[mask.ravel() > 0]
                    if (
                        len(inliers) >= max(8, 0.45 * len(right))
                        and np.all(np.ptp(inliers, axis=0) >= 0.32 * np.array(b.shape[::-1]))
                        and 0.6 < np.linalg.det(fit[:, :2]) < 1.7
                    ):
                        mat = fit
        result.append(mat)
    return result


def _foreground(images, camera):
    maps = [np.zeros(im.shape[:2], np.uint8) for im in images]
    for i, mat in enumerate(camera):
        if mat is None:
            continue
        for src, dst, m in [(i, i + 1, mat), (i + 1, i, cv2.invertAffineTransform(mat))]:
            h, w = maps[dst].shape
            warped = cv2.warpAffine(images[src], m, (w, h), borderMode=cv2.BORDER_REPLICATE)
            valid = cv2.warpAffine(np.ones((h, w), np.uint8), m, (w, h), borderValue=0)
            diff = np.abs(warped.astype(np.int16) - images[dst]).max(axis=2)
            moving = cv2.medianBlur(((diff >= 18) & (valid > 0)).astype(np.uint8), 3)
            moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            maps[dst] = np.maximum(maps[dst], moving)
    return maps


def _foreground_support(path, moving):
    """Mean of observed 5x5 neighbourhood densities, clipped to each frame."""
    samples = np.full(path.shape[:2], np.nan)
    for t, mask in enumerate(moving):
        ids = np.flatnonzero(np.isfinite(path[t, :, 0]))
        if not len(ids):
            continue
        h, w = mask.shape
        x, y = np.rint(path[t, ids]).astype(int).T
        left, right = np.maximum(0, x - 2), np.minimum(w, x + 3)
        top, bottom = np.maximum(0, y - 2), np.minimum(h, y + 3)
        integral = cv2.integral(mask)
        count = (
            integral[bottom, right]
            - integral[top, right]
            - integral[bottom, left]
            + integral[top, left]
        )
        samples[t, ids] = count / ((bottom - top) * (right - left))
    return np.nanmean(samples, axis=0)


def _reciprocal(earlier, later, gap, dt, camera):
    """One-to-one appearance matches; all simultaneous islands compete in both directions."""
    a, b = earlier.features, later.features
    dest = np.full(len(b), -1, int)
    if not len(a) or not len(b):
        return dest
    delta = np.abs(a[:, None, :8] - b[None, :, :8])
    color = (delta[:, :, :3] * [0.045, 0.11, 0.11]).sum(axis=2)
    context = (delta[:, :, 3:6] * [0.018, 0.032, 0.032]).sum(axis=2)
    appearance = color + context + 0.65 * delta[:, :, 6] + 0.34 * delta[:, :, 7]
    centers = a[:, 8:10]
    for m in camera:
        if m is not None:
            centers = centers @ m[:, :2].T + m[:, 2]
    distance = np.linalg.norm(centers[:, None, :] - b[None, :, 8:10], axis=2)
    radius = min(115.0, 12 + dt * 0.17)
    cost = appearance + distance / (16 if gap == 1 else 38)
    cost[(distance > radius) | (a[:, None, 10] != b[None, :, 10])] = np.inf
    best = np.argmin(cost, axis=0)
    rev = np.argmin(cost, axis=1)
    for j, k in enumerate(best):
        value = cost[k, j]
        if rev[k] != j or not np.isfinite(value) or value > (5.4 if gap == 1 else 4.4):
            continue
        # Absolute appearance and a margin against *both* alternative assignments.
        if appearance[k, j] > (4.1 if gap == 1 else 3.1):
            continue
        rival = min(
            np.min(np.delete(cost[:, j], k), initial=np.inf),
            np.min(np.delete(cost[k], j), initial=np.inf),
        )
        if rival - value < (0.52 if gap == 1 else 0.9):
            continue
        dest[j] = k
    return dest


def _verify_adjacent(lookup, earlier, later, a, b):
    # Component interiors deform. An independently tracked textured point can veto
    # a jump outside the earlier outline, even when two shirts have similar colour.
    indices = np.flatnonzero(lookup >= 0)
    if not len(indices) or min(a.shape) < 8:
        return
    points = later.features[indices, 8:10].copy()
    checked = track_backwards([a, b], points)[0]
    for q, j in enumerate(indices):
        k = lookup[j]
        polygon = earlier.curves[k][2].astype(np.float32)
        if np.isfinite(checked[q]).all():
            distance = cv2.pointPolygonTest(polygon, tuple(map(float, checked[q])), True)
            if distance < -2.0:
                lookup[j] = -1


def _island_trails(banks, times, camera, grays):
    n = len(banks)
    ids = np.full((n, len(banks[-1].curves)), -1, int)
    ids[-1] = np.arange(ids.shape[1])
    pairs = {}
    for i in range(n):
        for j in range(i + 1, min(n, i + 7)):
            gap = j - i
            dt = times[j] - times[i]
            if gap > 1 and dt > 1500:
                continue
            match = _reciprocal(banks[i], banks[j], gap, dt, camera[i:j])
            if gap == 1:
                _verify_adjacent(match, banks[i], banks[j], grays[i], grays[j])
            pairs[i, j] = match
    links = {i: pairs[i, i + 1] for i in range(n - 1)}
    for i in reversed(range(n - 1)):
        occupied = set()
        for j in range(i + 1, min(n, i + 7)):
            if (i, j) not in pairs:
                continue
            lookup = pairs[i, j]
            if j > i + 1:
                lookup = lookup.copy()
                good = np.flatnonzero(lookup >= 0)
                start = banks[i].features[lookup[good], 8:10]
                end = banks[j].features[good, 8:10]
                delta = end - start
                for q, u in enumerate(good):
                    source = lookup[u]
                    distance = np.linalg.norm(end - end[q], axis=1)
                    witnesses = (
                        (distance >= 4)
                        & (distance <= 38)
                        & (np.linalg.norm(delta - delta[q], axis=1) <= 3.5)
                    )
                    # Alternative independent support: close a correspondence triangle on
                    # a third observed frame; both routes must name the same island.
                    cycle = False
                    for t in range(max(0, i - 2), i):
                        if (
                            (t, j) in pairs
                            and pairs[t, i][source] >= 0
                            and pairs[t, i][source] == pairs[t, j][u]
                        ):
                            cycle = True
                    for t in range(j + 1, min(n, j + 3)):
                        if (i, t) in pairs and np.any((pairs[j, t] == u) & (pairs[i, t] == source)):
                            cycle = True
                    distinctive = np.linalg.norm(banks[j].features[u, 1:3] - 128) >= 26
                    if not witnesses.any() and not (cycle and distinctive):
                        lookup[u] = -1
            for k in np.flatnonzero(ids[j] >= 0):
                if ids[i, k] >= 0 or (ids[i + 1 : j, k] >= 0).any():
                    continue
                candidate = lookup[ids[j, k]]
                if candidate < 0 or candidate in occupied:
                    continue
                # A later reference helps prevent gradual substitution during crossings.
                ref = banks[-1].features[k, :3]
                diff = np.abs(banks[i].features[candidate, :3] - ref)
                if diff[0] > 38 or np.linalg.norm(diff[1:]) > 17:
                    continue
                ids[i, k] = candidate
                occupied.add(candidate)
    path = np.full((*ids.shape, 2), np.nan, np.float32)
    for i, bank in enumerate(banks):
        ok = ids[i] >= 0
        path[i, ok] = bank.features[ids[i, ok], 8:10]
    return path, links


def _owner(bank, xy):
    x, y = np.rint(xy).astype(int)
    h, w = bank.owner.shape
    return int(bank.owner[y, x]) if 0 <= x < w and 0 <= y < h else -1


def _validate_flow(path, banks, links, images):
    for k in range(path.shape[1]):
        seen = np.flatnonzero(np.isfinite(path[:, k, 0]))
        for i, j in reversed(list(zip(seen[:-1], seen[1:], strict=True))):
            source = _owner(banks[j], path[j, k])
            target = _owner(banks[i], path[i, k])
            conflict = False
            if j == i + 1 and source >= 0 and links[i][source] >= 0:
                conflict = target != links[i][source]
            x, y = np.rint(path[i, k]).astype(int)
            u, v = np.rint(path[j, k]).astype(int)
            colors = [
                image[cy - 1 : cy + 2, cx - 1 : cx + 2].mean(axis=(0, 1))
                for image, cx, cy in ((images[i], x, y), (images[j], u, v))
            ]
            if conflict or np.linalg.norm(colors[1] - colors[0]) > 48:
                path[: i + 1, k] = np.nan
                break


def _foreground_groups(path, residual, camera, grays, moving, support):
    h, w = grays[-1].shape
    # Reject co-motion shared by the surrounding layer (parallax and camera pans).
    # Sample an annulus in the dense flow field independently of the chosen anchors.
    distinct = np.zeros((len(camera), path.shape[1]), bool)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.concatenate([np.c_[np.cos(angles), np.sin(angles)] * r for r in (18, 32, 48)])
    for i, mat in enumerate(camera):
        if mat is None or path.shape[1] < 2:
            continue
        field = cv2.calcOpticalFlowFarneback(
            grays[i], grays[i + 1], np.empty((h, w, 2), np.float32), 0.5, 3, 17, 3, 5, 1.2, 0
        )
        for q in np.flatnonzero(np.isfinite(residual[i, :, 0])):
            origin = path[i, q]
            points = np.rint(origin + ring).astype(int)
            points = points[
                (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
            ]
            if len(points) < 12:
                continue
            surrounding = field[points[:, 1], points[:, 0]] - (
                points @ mat[:, :2].T + mat[:, 2] - points
            )
            local = np.median(surrounding, axis=0)
            spread = np.median(np.linalg.norm(surrounding - local, axis=1))
            distinct[i, q] = np.linalg.norm(residual[i, q] - local) > max(1.25, 1.25 * spread)
    groups = []
    for group in co_motion_groups(path, residual, np.hypot(h, w)):
        supported = [q for q in group if support[q] >= 0.32 and distinct[:, q].sum() >= 2]
        # Require a majority of foreground-change pixels along every connecting chord.
        accepted: list[int] = []
        for q in supported:
            valid = True
            for p in accepted:
                shared = np.flatnonzero(np.isfinite(path[:, p, 0]) & np.isfinite(path[:, q, 0]))
                votes = []
                for frame in shared:
                    line = np.rint(np.linspace(path[frame, p], path[frame, q], 11)).astype(int)
                    votes.append(moving[frame][line[:, 1], line[:, 0]].mean())
                if votes[-1] < 0.65 or np.count_nonzero(np.asarray(votes) >= 0.62) < 2:
                    valid = False
                    break
            if valid:
                accepted.append(q)
        if len(accepted) >= 2:
            groups.append(accepted)
    return groups


class IdentityPool(NamedTuple):
    """Unranked track evidence. The tuple order is also used by historical audit scripts."""

    curves: list
    path: np.ndarray
    common: np.ndarray
    residual: np.ndarray
    camera: list
    moving: list
    support: list[float]
    rank: list[float]
    cutoff: int
    novelty: np.ndarray | None
    legacy_count: int


def _identity_pool(images, grays, times, edges, nx, ny, fine=None, *, camera=None):
    h, w = grays[-1].shape
    if camera is None:
        camera = _camera(grays)
    moving = _foreground(images, camera)
    banks = [_islands(rgb, nx, ny) for rgb in images]
    islands, links = _island_trails(banks, times, camera, grays)
    local = local_curves(grays[-1], edges, nx, ny) if min(h, w) >= 12 else []
    xy = np.asarray([c[3] for c in local], np.float32).reshape(-1, 2)
    flow = _repair_trails(images, grays, xy, times)
    _validate_flow(flow, banks, links, images)
    curves = banks[-1].curves + local
    cutoff = islands.shape[1]
    path = np.concatenate([islands, flow], axis=1)
    legacy_count = len(curves)
    novelty = None
    if fine is not None:
        extra, trails, novelty = fine_trails(fine, (h, w), camera, times, nx, ny)
        curves.extend(extra)
        path = np.concatenate([path, trails], axis=1)
    residual = np.full((len(camera), len(curves), 2), np.nan)
    common = np.full((len(camera), 2), np.nan)
    center = np.array([w / 2, h / 2])
    for i, m in enumerate(camera):
        if m is not None:
            residual[i] = path[i + 1] - (path[i] @ m[:, :2].T + m[:, 2])
            common[i] = m[:, :2] @ center + m[:, 2] - center
    support = _foreground_support(path, moving).tolist()
    rank = []
    speeds = np.linalg.norm(residual, axis=2)
    for k, density in enumerate(support):
        observed = np.flatnonzero(np.isfinite(path[:, k, 0]))
        measured = speeds[np.isfinite(speeds[:, k]), k]
        velocity = min(12, float(np.median(measured))) if len(measured) else 0.0
        gap_bonus = 4 if k < cutoff and (np.diff(observed) > 1).any() else 0
        rank.append((density * (1.5 + velocity) + gap_bonus) * min(1, len(observed) / 3))
    return IdentityPool(
        curves,
        path,
        common,
        residual,
        camera,
        moving,
        support,
        rank,
        cutoff,
        novelty,
        legacy_count,
    )


def _legacy_order(curves, path, rank, limit):
    order = sorted(range(len(curves)), key=rank.__getitem__, reverse=True)
    chosen: list[int] = []
    cells: dict[int, int] = {}
    for k in order:
        tile = curves[k][0]
        if cells.get(tile, 0) >= 4 or any(
            np.linalg.norm(path[-1, k] - path[-1, q]) < 4 for q in chosen
        ):
            continue
        chosen.append(k)
        cells[tile] = cells.get(tile, 0) + 1
        if len(chosen) == limit:
            break
    return chosen


def identity_groups(images, grays, times, edges, nx, ny, limit, *, fine=None):
    pool = _identity_pool(images, grays, times, edges, nx, ny, fine)
    if pool.novelty is None:
        chosen = _legacy_order(pool.curves, pool.path, pool.rank, limit)
    else:
        chosen = export_order(
            pool.curves,
            pool.path,
            pool.residual,
            pool.support,
            pool.novelty,
            grays[-1].shape,
            limit,
        )
    path = pool.path[:, chosen]
    groups = _foreground_groups(
        path,
        pool.residual[:, chosen],
        pool.camera,
        grays,
        pool.moving,
        np.asarray(pool.support)[chosen],
    )
    return (
        [pool.curves[k] for k in chosen],
        path,
        pool.common,
        groups,
        [i for i, k in enumerate(chosen) if k < pool.cutoff],
    )
