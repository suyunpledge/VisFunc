"""Allocate contour histories using measured disagreement with the registered background."""

from __future__ import annotations

import cv2
import numpy as np

from .anchor_selection import allocate_foreground
from .identity_motion import _camera, _identity_pool
from .micro_motion import describe_spot, measure_returns, select_returns
from .reappearance import _choose, _export_regions, _region_tracklets, _terminal_groups
from .small_motion import export_order


def _recover_camera(grays, camera):
    """Use independently matched patches for a camera step that had too few flow inliers."""
    if all(m is not None for m in camera) or min(grays[0].shape) < 24:
        return camera
    orb = cv2.ORB.create(nfeatures=900, edgeThreshold=10, fastThreshold=8)
    features = [orb.detectAndCompute(g, None) for g in grays]
    result = list(camera)
    for t, original in enumerate(camera):
        if original is not None:
            continue
        a, da = features[t]
        b, db = features[t + 1]
        if da is None or db is None or min(len(da), len(db)) < 8:
            continue
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        pairs = [m for m in pairs if m.distance < 58]
        if len(pairs) < 10:
            continue
        src = np.asarray([a[m.queryIdx].pt for m in pairs], dtype=np.float32)
        dst = np.asarray([b[m.trainIdx].pt for m in pairs], dtype=np.float32)
        fit, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if fit is not None and mask is not None:
            pts = src[mask.ravel() > 0]
            if (
                len(pts) >= max(10, 0.25 * len(src))
                and np.all(np.ptp(pts, axis=0) > 0.32 * np.array(grays[t].shape[::-1]))
                and 0.6 < np.linalg.det(fit[:, :2]) < 1.7
            ):
                result[t] = fit
    return result


def _background_evidence(images, camera, ratio):
    """Compare observed colour with other registered views, allowing for edge jitter."""
    h, w = images[-1].shape[:2]
    lift = np.diag([*ratio, 1.0])
    lift[:2, 2] = (ratio - 1) / 2
    poses = [np.eye(3)]
    sections = [0]
    for step in camera:
        sections.append(sections[-1] + int(step is None))
        delta = np.vstack((step, [0, 0, 1])) if step is not None else np.eye(3)
        poses.append(lift @ delta @ np.linalg.inv(lift) @ poses[-1])
    labs = [cv2.cvtColor(cv2.GaussianBlur(im, (3, 3), 0), cv2.COLOR_RGB2LAB) for im in images]
    limits = np.ones((3, 3), np.uint8)
    field = np.ones((h, w), np.uint8)
    maps = []
    for i, target in enumerate(labs):
        evidence = []
        for j, src in enumerate(labs):
            if j == i or sections[i] != sections[j]:
                continue
            mat = (poses[i] @ np.linalg.inv(poses[j]))[:2]
            aligned = cv2.warpAffine(src, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
            valid = cv2.warpAffine(field, mat, (w, h))
            # A small registration error on a stationary edge is common. Demand
            # colour outside the neighbourhood's observed range in that other view.
            below = cv2.subtract(cv2.erode(aligned, limits), target)
            above = cv2.subtract(target, cv2.dilate(aligned, limits))
            delta = cv2.max(above, below).astype(np.float32)
            error = np.maximum(0.65 * delta[:, :, 0], np.hypot(delta[:, :, 1], delta[:, :, 2]))
            evidence.append(error * valid)
        if evidence:
            stack = np.stack(evidence)
            rank = (len(stack) - 1) // 2
            value = cv2.GaussianBlur(np.partition(stack, rank, axis=0)[rank], (3, 3), 0.8)
        else:
            value = np.zeros((h, w), np.float32)
        maps.append(value)
    return maps


def _allocate(path, maps, limit, verified, shape, prior=None, *, micro=None):
    if micro is not None:
        return select_returns(path, maps, limit, verified, shape, prior, micro)
    return allocate_foreground(path, maps, limit, verified, shape, prior)


def _continue_to_end(path, terminal, checked, fine):
    """Use a separately observed terminal path when two consecutive positions agree."""
    h, w = fine[-1].shape[:2]
    sources = {}
    smooth = [cv2.medianBlur(im, 3) for im in fine]
    for j in np.flatnonzero(checked & ~np.isfinite(path[-1, :, 0])):
        seen = np.flatnonzero(np.isfinite(path[:, j, 0]))
        if len(seen) < 2 or seen[-1] != seen[-2] + 1:
            continue
        t = seen[-1]
        distance = np.linalg.norm(terminal[t - 1 : t + 1] - path[t - 1 : t + 1, j, None], axis=2)
        valid = np.isfinite(terminal[t - 1 :, :, 0]).all(axis=0)
        error = distance.max(axis=0)
        matches = np.flatnonzero(valid & (error <= 2.5))
        if not len(matches):
            continue
        k = matches[error[matches].argmin()]
        # Resolve duplicate observations only when the supported suffix agrees;
        # two agreeing endpoints followed by divergent paths leave identity ambiguous.
        if (
            np.linalg.norm(terminal[t + 1 :, matches] - terminal[t + 1 :, k, None], axis=2).max()
            > 4
        ):
            continue
        xy = terminal[t:, k].round().astype(int)
        color = np.array(
            [
                im[y.clip(0, h - 1), x.clip(0, w - 1)]
                for im, (x, y) in zip(smooth[t:], xy, strict=True)
            ],
            dtype=float,
        )
        if np.abs(color[1:] - color[0]).mean(axis=1).max() > 25:
            continue
        path[t + 1 :, j] = terminal[t + 1 :, k]
        sources[int(j)] = int(k)
    return sources


def foreground_groups(images, grays, fine, times, edges, nx, ny, limit, *, micro_frames=None):
    camera = _recover_camera(grays, _camera(grays))
    start = 0
    for t, mat in enumerate(camera):
        if mat is not None:
            continue
        a, b = grays[t], grays[t + 1]
        if cv2.absdiff(a, b).mean() < 22:
            continue
        centered = [x.astype(np.float32) - x.mean() for x in (a, b)]
        denom = np.linalg.norm(centered[0]) * np.linalg.norm(centered[1])
        if denom < 1 or np.sum(centered[0] * centered[1]) / denom < 0.16:
            start = t + 1
    if start:
        curves, path, shifts, groups, checks, colors, islands = foreground_groups(
            images[start:],
            grays[start:],
            fine[start:],
            times[start:],
            edges,
            nx,
            ny,
            limit,
            micro_frames=micro_frames[start:] if micro_frames is not None else None,
        )
        path = np.pad(path, ((start, 0), (0, 0), (0, 0)), constant_values=np.nan)
        shifts = np.pad(shifts, ((start, 0), (0, 0)), constant_values=np.nan)
        for check in checks:
            check[1] += start
            check[2] += start
        return curves, path, shifts, groups, checks, colors, islands
    pool = _identity_pool(images, grays, times, edges, nx, ny, fine, camera=camera)
    h, w = grays[-1].shape
    fh, fw = fine[-1].shape[:2]
    ratio = np.array([fw / w, fh / h])
    detail_order = (
        export_order(
            pool.curves, pool.path, pool.residual, pool.support, pool.novelty, (h, w), limit
        )
        if pool.curves
        else []
    )
    curves = pool.curves
    path = ((pool.path + 0.5) * ratio - 0.5).astype(np.float32)
    maps = _background_evidence(fine, camera, ratio)
    tracks, banks, stabilized = _region_tracklets(images, grays, fine, times, nx, ny, camera)
    region_path = np.full((len(fine), len(tracks), 2), np.nan, np.float32)
    for k, track in enumerate(tracks):
        for t, j in track.observations:
            region_path[t, k] = banks[t].points[j]
    checked = np.array([bool(tr.checks) for tr in tracks], bool)
    suffix = _continue_to_end(region_path, path, checked, fine)
    n = len(curves)
    merged = np.concatenate((path, region_path), axis=1)
    verified = np.r_[np.zeros(n, bool), checked]
    detail = np.zeros(merged.shape[1])
    births = np.zeros_like(detail)
    for rank, idx in enumerate(detail_order):
        detail[idx] = 1 / (1 + rank * 0.1)
    shortlisted = _choose(tracks, banks, stabilized, limit, nx, ny, (fh, fw))
    lookup = {id(tr): i for i, tr in enumerate(tracks)}
    for rank, tr in enumerate(shortlisted):
        t, j = tr.observations[0]
        births[n + lookup[id(tr)]] = min(5, banks[t].back_error[j]) / (1 + rank * 0.04)
    region_end = merged.shape[1]
    micro = None
    if micro_frames is not None:
        new_paths, micro = measure_returns(micro_frames, fine, maps, camera, ratio, merged)
        merged = np.concatenate((merged, new_paths), axis=1)
    allocation = (merged, maps, limit, verified, (fh, fw), (detail, births))
    selected = _allocate(*allocation) if micro is None else _allocate(*allocation, micro=micro)
    region_slots = [j for j, k in enumerate(selected) if n <= k < region_end]
    regions, _, checks, region_colors = _export_regions(
        [tracks[selected[j] - n] for j in region_slots], banks, nx, ny, (fh, fw)
    )
    for check in checks:
        check[0] = region_slots[check[0]]
    region_index = {slot: i for i, slot in enumerate(region_slots)}
    paths = merged[:, selected]
    rgb = cv2.medianBlur(fine[-1], 3)
    colors = []
    result = []
    island_slots = []
    for j, k in enumerate(selected):
        if k >= region_end:
            curve, color = describe_spot(paths[:, j], fine, nx, ny)
            result.append(curve)
            colors.append(color)
            continue
        if k >= n and k - n not in suffix:
            idx = region_index[j]
            result.append(regions[idx])
            colors.append(region_colors[idx])
            island_slots.append(j)
            continue
        if k >= n:
            k = suffix[k - n]
        tile, layer, poly, point = curves[k]
        result.append((tile, layer, (poly + 0.5) * ratio - 0.5, (point + 0.5) * ratio - 0.5))
        x, y = np.rint(paths[-1, j]).astype(int)
        colors.append(bytes(rgb[y.clip(0, fh - 1), x.clip(0, fw - 1)]).hex())
        if k < pool.cutoff:
            island_slots.append(j)
    groups = _terminal_groups(paths, images, grays, camera, ratio, moving=pool.moving)
    return result, paths, pool.common * ratio, groups, checks, colors, island_slots
