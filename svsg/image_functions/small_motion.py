"""Fine-scale pixel measurements and spatially balanced export of corroborated trails."""

from __future__ import annotations

import cv2
import numpy as np

from .motion_groups import _repair_trails
from .optical_flow import track_backwards


def _novelty(images, camera, ratio):
    """Measure local colour changes relative to recently registered frames and nearby pixels."""
    last = images[-1]
    h, w = last.shape[:2]
    values: list[np.ndarray] = []
    transform = np.eye(3)
    lift = np.diag([*ratio, 1.0])
    lift[:2, 2] = (ratio - 1) / 2
    for step in reversed(camera[-4:]):
        if step is None:
            break
        transform = transform @ np.vstack([step, [0, 0, 1]])
        affine = (lift @ transform @ np.linalg.inv(lift))[:2]
        src = images[-2 - len(values)]
        warped = cv2.warpAffine(src, affine, (w, h), borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpAffine(np.ones((h, w), np.uint8), affine, (w, h))
        diff = cv2.absdiff(last, warped).max(axis=2)
        values.append(cv2.medianBlur(diff, 3) * valid)
    temporal = (
        np.median(values, axis=0).astype(np.float32) if values else np.zeros((h, w), np.float32)
    )
    return np.maximum(0, temporal - 0.65 * cv2.blur(temporal, (25, 25)))


def _fine_points(image, gray, novelty, nx, ny):
    h, w = gray.shape
    corner = cv2.cornerMinEigenVal(gray, 3)
    color = image.astype(np.float32)
    smoothed = cv2.blur(color, (3, 3))
    contrast = np.linalg.norm(smoothed - cv2.blur(color, (11, 11)), axis=2)
    salience = (
        (novelty + 3) * (np.minimum(contrast, 80) + 8) * (1 + 16 * np.sqrt(np.maximum(corner, 0)))
    )
    # Local maxima compete within their own tile, including in a newly uncovered region.
    # No initial object proposal, spatial prior about people, or semantic score is used.
    peaks = (salience >= cv2.dilate(salience, np.ones((7, 7), np.uint8))) & (contrast > 6)
    peaks[:5] = peaks[-5:] = False
    peaks[:, :5] = peaks[:, -5:] = False
    # Edges often belong to the nearer occluder. Also measure a compact colour interior
    # per subtile, even when its texture is too weak to supply a corner by itself.
    variation = cv2.blur(np.linalg.norm(color - smoothed, axis=2), (3, 3))
    interior = (cv2.blur(novelty, (3, 3)) + 4) * (contrast + 6) / (variation + 4)
    interior[(contrast <= 3) & (novelty <= 5)] = 0
    interior[:5] = interior[-5:] = 0
    interior[:, :5] = interior[:, -5:] = 0
    points = []
    sx, sy = min(w, 4 * nx), min(h, 3 * ny)
    for row in range(sy):
        for col in range(sx):
            y0, y1 = row * h // sy, (row + 1) * h // sy
            x0, x1 = col * w // sx, (col + 1) * w // sx
            ys, xs = np.nonzero(peaks[y0:y1, x0:x1])
            xs, ys = xs + x0, ys + y0
            window = interior[y0:y1, x0:x1]
            iy, ix = np.unravel_index(np.argmax(window), window.shape)
            candidates = [(xs[j], ys[j]) for j in np.argsort(-salience[ys, xs], kind="stable")]
            if window[iy, ix] > 5:
                candidates.insert(0, (ix + x0, iy + y0))
            kept: list[tuple[int, int]] = []
            for px, py in candidates:
                x, y = int(px), int(py)
                if any((x - u) ** 2 + (y - v) ** 2 < 36 for u, v in kept):
                    continue
                points.append((x, y))
                kept.append((x, y))
                if len(kept) == 3:
                    break
    return np.asarray(points, np.float32).reshape(-1, 2)


def _outline(color, x, y, radius):
    patch = color[y - radius : y + radius + 1, x - radius : x + radius + 1].astype(np.int16)
    mask = (np.linalg.norm(patch - patch[radius, radius], axis=2) <= 25).astype(np.uint8)
    cv2.floodFill(mask, None, (radius, radius), 2)
    outlines, _ = cv2.findContours(
        (mask == 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return cv2.approxPolyDP(outlines[0], 1, True)[:, 0] + [x - radius, y - radius]


def _micro_match(target, template, center, search):
    r = template.shape[0] // 2
    x, y = np.rint(center).astype(int)
    h, w = target.shape[:2]
    x0, y0 = max(0, x - search - r), max(0, y - search - r)
    window = target[
        y0 : max(0, min(h, y + search + r + 1)), x0 : max(0, min(w, x + search + r + 1))
    ]
    if min(window.shape[:2]) < 2 * r + 1 or template.std(axis=(0, 1)).max() < 8:
        return None
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    if best < 0.87:
        return None
    scores[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3] = -1
    if best - scores.max() < 0.085:
        return None
    observed = window[v : v + 2 * r + 1, u : u + 2 * r + 1]
    if cv2.absdiff(observed, template).mean() > 18:
        return None
    return np.array([x0 + u + r, y0 + v + r], np.float32)


def _extend_micro(images, path, camera, ratio):
    # A five-pixel patch can fit on a sliver of clothing before its wider support
    # becomes visible. Only extend into adjacent samples with a distinctive return match.
    h, w = images[-1].shape[:2]
    for i in reversed(range(len(camera))):
        need = np.flatnonzero(
            np.isfinite(path[i + 1, :, 0]) & ~np.isfinite(path[: i + 1, :, 0]).any(axis=0)
        )
        inverse = cv2.invertAffineTransform(camera[i]) if camera[i] is not None else None
        for k in need:
            xy = path[i + 1, k]
            x, y = np.rint(xy).astype(int)
            if min(x, y, w - 1 - x, h - 1 - y) < 2:
                continue
            center = xy
            if inverse is not None:
                coarse = (xy + 0.5) / ratio - 0.5
                center = (inverse[:, :2] @ coarse + inverse[:, 2] + 0.5) * ratio - 0.5
            template = images[i + 1][y - 2 : y + 3, x - 2 : x + 3]
            previous = _micro_match(images[i], template, center, 24)
            if previous is None:
                continue
            u, v = previous.astype(int)
            reverse = _micro_match(images[i + 1], images[i][v - 2 : v + 3, u - 2 : u + 3], xy, 24)
            if reverse is not None and np.linalg.norm(reverse - xy) <= 1.5:
                path[i, k] = previous


def fine_trails(images, coarse_shape, camera, times, nx, ny):
    h, w = images[-1].shape[:2]
    ratio = np.array([w, h]) / coarse_shape[::-1]
    grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in images]
    novelty = _novelty(images, camera, ratio)
    points = _fine_points(images[-1], grays[-1], novelty, nx, ny)
    lab = cv2.cvtColor(images[-1], cv2.COLOR_RGB2LAB)
    curves = []
    for x, y in points.astype(int):
        poly = _outline(lab, x, y, 5)
        if len(poly) > 6:
            poly = poly[np.linspace(0, len(poly) - 1, 6, dtype=int)]
        center = (np.array([x, y]) + 0.5) / ratio - 0.5
        tile = int((y * ny // h) * nx + x * nx // w)
        curves.append((tile, 0, (poly + 0.5) / ratio - 0.5, center))
    path = _repair_trails(images, grays, points, times)
    _extend_micro(images, path, camera, ratio)
    pieces = [path]
    # A newly exposed patch may have no strong corner in the last sample. Seed it when
    # it is visible and transport it forward only while independent round-trip flow
    # and local colour support agree. Earlier samples stay explicitly missing.
    for start in range(max(0, len(images) - 4), len(images) - 1):
        signal = _novelty(images[: start + 1], camera[:start], ratio)
        seeds = _fine_points(images[start], grays[start], signal, nx, ny)
        if not len(seeds):
            continue
        forward = track_backwards(grays[start:][::-1], seeds)[::-1]
        active = np.flatnonzero(np.isfinite(forward[-1, :, 0]))
        if not len(active):
            continue
        first = seeds[active].astype(int)
        prior = cv2.blur(images[start], (3, 3))[first[:, 1], first[:, 0]].astype(float)
        keep = np.ones(len(active), bool)
        for i in range(1, len(forward)):
            rounded = np.rint(forward[i, active]).astype(int)
            x, y = rounded.T
            keep &= (x >= 5) & (x < w - 5) & (y >= 5) & (y < h - 5)
            now = cv2.blur(images[start + i], (3, 3))[y.clip(0, h - 1), x.clip(0, w - 1)]
            keep &= np.abs(prior - now).mean(axis=1) <= 20
        active = active[keep]
        if not len(active):
            continue
        # Keep at most four independent forward observations per texture tile. Suppress
        # duplicate measurements when backward tracking already covers the seed.
        seeded = np.zeros((h, w), np.uint8)
        for old in pieces:
            seen = old[start, np.isfinite(old[start, :, 0])]
            for x, y in np.rint(seen).astype(int):
                cv2.circle(seeded, (x, y), 2, 1, -1)
        signal_values = signal[seeds[active, 1].astype(int), seeds[active, 0].astype(int)]
        used: dict[int, int] = {}
        accepted = []
        for k in active[np.argsort(-signal_values, kind="stable")]:
            u, v = np.rint(seeds[k]).astype(int)
            x, y = np.rint(forward[-1, k]).astype(int)
            tile = int((y * ny // h) * nx + x * nx // w)
            if seeded[v, u] or used.get(tile, 0) >= 4:
                continue
            poly = _outline(images[-1], x, y, 3)
            center = (forward[-1, k] + 0.5) / ratio - 0.5
            curves.append((tile, 0, (poly + 0.5) / ratio - 0.5, center))
            accepted.append(k)
            used[tile] = used.get(tile, 0) + 1
            cv2.circle(seeded, (u, v), 2, 1, -1)
        if accepted:
            suffix = np.full((len(images), len(accepted), 2), np.nan, np.float32)
            suffix[start:] = forward[:, accepted]
            pieces.append(suffix)
    path = np.concatenate(pieces, axis=1)
    return curves, ((path + 0.5) / ratio - 0.5).astype(np.float32), novelty


def _neighbour_motion(points, vectors):
    """Subtract the componentwise median of the local annulus in bounded row blocks."""
    adjusted = vectors.copy()
    for start in range(0, len(points), 128):
        block = points[start : start + 128]
        dx = block[:, None, 0] - points[:, 0]
        dy = block[:, None, 1] - points[:, 1]
        d2 = dx * dx + dy * dy
        ring = (d2 > 8**2) & (d2 < 38**2)
        counts = ring.sum(axis=1)
        # Equal-length rows can share a median reduction without padded values.
        for n in np.unique(counts[counts >= 4]):
            rows = np.flatnonzero(counts == n)
            neighbours = np.nonzero(ring[rows])[1].reshape(len(rows), n)
            adjusted[start + rows] -= np.median(vectors[neighbours], axis=1)
    return np.minimum(5, np.linalg.norm(adjusted, axis=1))


def export_order(curves, path, residual, support, novelty, shape, limit):
    """Reserve capacity for verified gaps, then continuous tracks and newly visible detail."""
    h, w = shape
    temporal = np.isfinite(path[:, :, 0])
    counts = temporal.sum(axis=0)
    gaps = (temporal[1:] & ~temporal[:-1] & np.logical_or.accumulate(temporal[:-1])).any(axis=0)
    fh, fw = novelty.shape
    u, v = np.rint((path[-1] + 0.5) * [fw / w, fh / h] - 0.5).astype(int).T
    salience = np.minimum(3, novelty[v.clip(0, fh - 1), u.clip(0, fw - 1)] / 18)
    # Discount residual shared with other tracks nearby, as in camera parallax.
    motion = np.zeros(len(curves))
    for i, step in enumerate(residual):
        valid = np.flatnonzero(np.isfinite(step[:, 0]))
        if not len(valid):
            continue
        motion[valid] += _neighbour_motion(path[i, valid], step[valid])
    motion /= np.maximum(1, np.isfinite(residual[:, :, 0]).sum(axis=0))
    base = salience + np.array(support) + motion
    continuity = np.minimum(counts, 6) / 6

    def gap_priority(k):
        seen = np.flatnonzero(temporal[:, k])
        cuts = np.flatnonzero(np.diff(seen) > 1)
        runs = np.split(seen, cuts + 1)
        left, right = runs[-2:]
        # A contiguous identity history before a recent return is stronger than several
        # isolated matches. Speed alone also rewards foreground camera parallax.
        support_score = min(4, len(left)) + min(2, len(right))
        freshness = (right[0] + 1) / len(temporal)
        missing = min(3, right[0] - left[-1] - 1)
        return support_score + freshness + 0.55 * missing - len(cuts) + 0.15 * base[k]

    gap_order = sorted(np.flatnonzero(gaps), key=gap_priority, reverse=True)
    stable = sorted(range(len(curves)), key=lambda k: (base[k] + 1) * continuity[k], reverse=True)
    emerging = sorted(
        range(len(curves)), key=lambda k: salience[k] + 0.35 * motion[k], reverse=True
    )
    chosen: list[int] = []
    cells: dict[int, int] = {}

    def take(order, target, cell_cap):
        for k in order:
            if len(chosen) >= target:
                break
            cell = curves[k][0]
            if cells.get(cell, 0) >= cell_cap or any(
                np.linalg.norm(path[-1, k] - path[-1, q]) < 3 for q in chosen
            ):
                continue
            chosen.append(int(k))
            cells[cell] = cells.get(cell, 0) + 1

    take(gap_order, (limit + 2) // 3, 2)
    take(stable, limit - limit // 4, 3)
    take(emerging, limit, 3)
    take(stable, limit, limit)
    return chosen
