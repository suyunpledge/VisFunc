"""Track measured colour/texture regions across the window, including short-lived returns."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .identity_motion import _camera, _foreground, _foreground_groups, _foreground_support
from .small_motion import _fine_points


@dataclass
class FrameRegions:
    points: np.ndarray
    shape: np.ndarray
    texture: np.ndarray
    outlines: list
    novelty: np.ndarray
    back_error: np.ndarray


@dataclass
class Tracklet:
    observations: list[tuple[int, int]]
    checks: list = field(default_factory=list)


def _motion_maps(images, grays, camera):
    """Separate change against the registered scene from pairwise flow disagreement."""
    n = len(grays)
    h, w = grays[0].shape
    y, x = np.indices((h, w), dtype=np.float32)
    xy = np.dstack((x, y))
    back_error = [np.zeros((h, w), np.float32)]
    motion = [np.zeros((h, w), np.float32) for _ in grays]
    flows = []
    affine = [np.eye(3)]
    for i in range(1, n):
        a, b = grays[i - 1], grays[i]
        step = camera[i - 1]
        affine.append(np.vstack([step, [0, 0, 1]]) @ affine[-1] if step is not None else affine[-1])
        flow = cv2.calcOpticalFlowFarneback(
            a, b, np.empty((h, w, 2), np.float32), 0.5, 3, 15, 3, 5, 1.2, 0
        )
        reverse = cv2.calcOpticalFlowFarneback(
            b, a, np.empty((h, w, 2), np.float32), 0.5, 3, 15, 3, 5, 1.2, 0
        )
        for j, vec in [(i - 1, flow), (i, reverse)]:
            local = cv2.blur(vec, (21, 21))
            residual = np.linalg.norm(vec - local, axis=2)
            motion[j] = np.maximum(motion[j], residual)
        mapped = xy + reverse
        prev = cv2.remap(
            images[i - 1],
            mapped[:, :, 0],
            mapped[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        cycle = (
            cv2.remap(
                flow,
                mapped[:, :, 0],
                mapped[:, :, 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            + reverse
        )
        back_error.append(
            np.minimum(3, np.linalg.norm(cycle, axis=2))
            + np.minimum(3, cv2.absdiff(prev, images[i]).mean(axis=2) / 20)
        )
        flows.append((flow, reverse))
    novelty = []
    for i in range(n):
        differences = []
        for j in range(max(0, i - 3), min(n, i + 4)):
            if j == i:
                continue
            m = (affine[i] @ np.linalg.inv(affine[j]))[:2]
            warped = cv2.warpAffine(images[j], m, (w, h), borderMode=cv2.BORDER_REPLICATE)
            differences.append(cv2.medianBlur(cv2.absdiff(warped, images[i]).max(axis=2), 3))
        diff = np.median(differences, axis=0).astype(np.float32) if differences else motion[i]
        novelty.append(
            np.minimum(4, np.maximum(0, diff - 0.7 * cv2.blur(diff, (27, 27))) / 18)
            + np.minimum(4, motion[i])
        )
    return novelty, back_error, flows, affine


def _color_masks(codes):
    """Visit quantized colours in numeric order, within their exact support bounds."""
    h, w = codes.shape
    counts = np.bincount(codes.ravel())
    # A component with fewer than five support pixels cannot pass _components.
    colors = np.flatnonzero(counts >= 5)
    if len(colors) < 12:
        for code in colors:
            yield (codes == code).astype(np.uint8), 0, 0
        return
    # Stable grouping keeps each colour's pixels in row order. Min/max column
    # reductions and the first/last row give the bounds without per-colour scans.
    order = codes.argsort(axis=None, kind="stable")
    stops = counts.cumsum()
    starts = stops - counts
    columns = order % w
    live = np.flatnonzero(counts)
    xmin = np.minimum.reduceat(columns, starts[live])
    xmax = np.maximum.reduceat(columns, starts[live])
    for k in np.flatnonzero(counts[live] >= 5):
        code = live[k]
        x0 = int(xmin[k])
        y0 = int(order[starts[code]] // w)
        y1 = int(order[stops[code] - 1] // w) + 1
        crop = codes[y0:y1, x0 : xmax[k] + 1]
        yield (crop == code).astype(np.uint8), x0, y0


def _components(mask, max_area, *, origin=(0, 0), max_extent=None):
    """Return global support pixels for each accepted component, preserving holes."""
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ox, oy = origin
    for contour in outlines:
        if not 4 <= cv2.contourArea(contour) <= max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if max_extent is not None and (min(bw, bh) < 2 or max(bw, bh) > max_extent):
            continue
        sub = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(sub, [contour], -1, 1, -1, offset=(-x, -y))
        yy, xx = np.nonzero(sub & mask[y : y + bh, x : x + bw])
        if len(xx) < 5:
            continue
        pixels = np.column_stack((xx + x + ox, yy + y + oy)).astype(np.int32)
        u, v = np.rint(pixels.mean(axis=0)).astype(int)
        yield pixels, x + ox, y + oy, bw, bh, u, v


def _regions(rgb, novelty, error, nx, ny):
    """Extract stable connected intensity/colour regions with an interior anchor on every sample."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    orientation = (np.nan_to_num(ang / 45, nan=0).astype(np.int32) % 4).astype(np.uint8)
    contrast = np.linalg.norm(cv2.blur(lab, (3, 3)).astype(float) - cv2.blur(lab, (17, 17)), axis=2)
    ch = [
        gray,
        np.clip(4 * (lab[:, :, 1].astype(np.int16) - 128) + 128, 0, 255).astype(np.uint8),
        np.clip(4 * (lab[:, :, 2].astype(np.int16) - 128) + 128, 0, 255).astype(np.uint8),
    ]
    found = []
    if min(h, w) >= 12:
        mser = cv2.MSER.create(6, 5, max(6, min(12000, h * w // 6)), 0.35, 0.10)
        for channel in ch:
            regions, boxes = mser.detectRegions(channel)
            for region, (x, y, bw, bh) in zip(regions, boxes, strict=True):
                pixels = np.asarray(region, dtype=np.int32)
                if len(pixels) < 5 or min(bw, bh) < 2 or max(bw, bh) > 0.6 * max(h, w):
                    continue
                # Only use the centroid to shortlist candidates; the exported point is in the mask.
                u, v = np.rint(pixels.mean(axis=0)).astype(int)
                priority = float(
                    novelty[v, u]
                    + min(2, contrast[v, u] / 20)
                    + 0.15 * min(4, len(pixels) / (bw * bh) * 4)
                )
                found.append((priority, pixels, x, y, bw, bh, u, v))
    # Connected quantized colours also cover flat patches for which a scale-stable
    # extremum does not exist. Keep the actual support pixels rather than a rectangle.
    L, A, B = cv2.GaussianBlur(lab, (3, 3), 0).astype(np.int32).transpose(2, 0, 1)
    codes = (L // 40 * 24 + A // 12) * 24 + B // 12
    for mask, x0, y0 in _color_masks(codes):
        components = _components(
            mask, min(11000, h * w * 0.14), origin=(x0, y0), max_extent=max(h, w) * 0.6
        )
        for pixels, x, y, bw, bh, u, v in components:
            priority = float(novelty[v, u] + min(2, contrast[v, u] / 20) + 0.4)
            found.append((priority, pixels, x, y, bw, bh, u, v))
    # The preceding image can fail to explain tiny newly visible patches whose
    # brightness/color are not stable extrema. Trace the connected disocclusion residual.
    for level in (0.8, 1.8):
        changed = ((error > level) & (novelty > 0.6)).astype(np.uint8)
        for pixels, x, y, bw, bh, u, v in _components(changed, 1600):
            priority = float(novelty[v, u] + min(2, contrast[v, u] / 20) + 1)
            found.append((priority, pixels, x, y, bw, bh, u, v))
    extra = _fine_points(rgb, gray, novelty + error, nx, ny)
    for u, v in extra.astype(int):
        x, y = u - 3, v - 3
        patch = lab[y : y + 7, x : x + 7].astype(np.int16)
        mask = (np.linalg.norm(patch - patch[3, 3], axis=2) <= 21).astype(np.uint8)
        cv2.floodFill(mask, None, (3, 3), 2)
        yy, xx = np.nonzero(mask == 2)
        if len(xx) < 3:
            continue
        pixels = np.c_[xx + x, yy + y].astype(np.int32)
        priority = float(novelty[v, u] + 0.65 * min(3, error[v, u]) + min(2, contrast[v, u] / 20))
        cx, cy = np.rint(pixels.mean(axis=0)).astype(int)
        found.append((priority, pixels, x, y, 7, 7, cx, cy))
    rows = []
    shape = []
    texture = []
    polys = []
    scores = []
    births = []
    count: dict[tuple[int, int], int] = {}
    occupied = np.zeros((h, w), np.uint8)
    for _priority, pixels, x, y, bw, bh, cx, cy in sorted(found, key=lambda row: -row[0]):
        tile = (min(2 * nx - 1, cx * 2 * nx // w), min(2 * ny - 1, cy * 2 * ny // h))
        if occupied[cy, cx] or count.get(tile, 0) >= 5:
            continue
        xx, yy = pixels.T
        mask = np.zeros((bh + 2, bw + 2), np.uint8)
        mask[yy - y + 1, xx - x + 1] = 1
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        # The most central of similarly thick pixels avoids anchoring a long coat at an edge.
        local_y, local_x = np.nonzero(distance >= 0.75 * distance.max())
        j = np.argmin((local_x + x - 1 - cx) ** 2 + (local_y + y - 1 - cy) ** 2)
        u, v = int(local_x[j] + x - 1), int(local_y[j] + y - 1)
        if occupied[v, u]:
            continue
        cv2.circle(occupied, (u, v), max(2, min(6, round(np.sqrt(len(xx)) / 5))), 1, -1)
        count[tile] = count.get(tile, 0) + 1
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        poly = cv2.approxPolyDP(contour, max(0.6, 0.018 * cv2.arcLength(contour, True)), True)[:, 0]
        if len(poly) > 8:
            poly = poly[np.linspace(0, len(poly) - 1, 8, dtype=int)]
        color = lab[yy, xx].mean(axis=0)
        hist = np.bincount(orientation[yy, xx], weights=mag[yy, xx], minlength=4)
        hist /= max(1, hist.sum())
        # Four-way occupancy of the region is translation and size invariant.
        quadrants = (xx >= cx).astype(int) + 2 * (yy >= cy)
        shape.append(
            [
                np.log(len(xx)),
                np.log(bw / bh),
                len(xx) / (bw * bh),
                *(np.bincount(quadrants, minlength=4) / len(xx)),
            ]
        )
        texture.append([*color, *hist, gray[yy, xx].std()])
        rows.append((u, v))
        polys.append(poly + [x - 1, y - 1])
        scores.append(float(novelty[v, u]))
        births.append(float(error[v, u]))
    return FrameRegions(
        np.asarray(rows, np.float32).reshape(-1, 2),
        np.asarray(shape, np.float32).reshape(-1, 7),
        np.asarray(texture, np.float32).reshape(-1, 8),
        polys,
        np.asarray(scores),
        np.asarray(births),
    )


def _appearance_errors(shape_a, shape_b, tex_a, tex_b):
    delta = np.abs(shape_a - shape_b)
    shape = (
        0.27 * delta[..., 0]
        + 0.33 * delta[..., 1]
        + 0.7 * delta[..., 2]
        + 0.55 * delta[..., 3:].sum(axis=-1)
    )
    delta = np.abs(tex_a - tex_b)
    texture = (delta[..., :3] * [1 / 43, 1 / 16, 1 / 16]).sum(axis=-1)
    texture += 0.9 * delta[..., 3:7].sum(axis=-1) + delta[..., 7] / 40
    return shape, texture


def _errors(shape_a, shape_b, tex_a, tex_b):
    return _appearance_errors(shape_a[:, None], shape_b[None, :], tex_a[:, None], tex_b[None, :])


def _predict(points, flow, ratio):
    coarse = np.rint((points + 0.5) / ratio - 0.5).astype(int)
    return (
        points
        + flow[
            coarse[:, 1].clip(0, flow.shape[0] - 1),
            coarse[:, 0].clip(0, flow.shape[1] - 1),
        ]
        * ratio
    )


def _adjacent_cost(a: FrameRegions, b: FrameRegions, forward, reverse, ratio):
    """Keep the full competition matrix but measure appearance only for reachable pairs."""
    predicted_b = _predict(a.points, forward, ratio)
    predicted_a = _predict(b.points, reverse, ratio)
    cost = np.full((len(a.points), len(b.points)), np.inf)
    max_distance = 22.0
    # If the mean of two lengths is <= 22, each component of each vector is <= 44.
    # Limit temporary storage even on frames with many similar or overlapping regions.
    for start in range(0, len(a.points), 64):
        block = predicted_b[start : start + 64]
        near = np.abs(block[:, None, 0] - b.points[:, 0]) <= 2 * max_distance
        near &= np.abs(block[:, None, 1] - b.points[:, 1]) <= 2 * max_distance
        i, j = np.nonzero(near)
        if not len(i):
            continue
        i += start
        left = np.linalg.norm(predicted_b[i] - b.points[j], axis=1)
        right = np.linalg.norm(a.points[i] - predicted_a[j], axis=1)
        distance = (left + right) / 2
        eligible = distance <= max_distance
        i, j, distance = i[eligible], j[eligible], distance[eligible]
        contour, texture = _appearance_errors(a.shape[i], b.shape[j], a.texture[i], b.texture[j])
        valid = (texture <= 2.6) & (contour <= 1.5)
        # Dense flow can map a newly visible patch onto its former occluder.
        valid &= (b.back_error[j] <= 4.5) | ((distance <= 2.5) & (texture <= 0.7))
        values = contour + texture + distance / 9
        cost[i[valid], j[valid]] = values[valid]
    return cost


def _mutual(cost, cap, margin):
    if not cost.size:
        return []
    forward = cost.argmin(axis=1)
    backward = cost.argmin(axis=0)
    row2 = np.partition(cost, 1, axis=1)[:, 1] if cost.shape[1] > 1 else np.full(len(cost), np.inf)
    col2 = np.partition(cost, 1, axis=0)[1] if len(cost) > 1 else np.full(cost.shape[1], np.inf)
    return [
        (i, int(j))
        for i, j in enumerate(forward)
        if backward[j] == i and cost[i, j] < cap and cost[i, j] + margin < min(row2[i], col2[j])
    ]


def _tracklets(banks, flows, ratio):
    tracks: list[Tracklet] = []
    previous: list[int] = []
    for t, b in enumerate(banks):
        chosen = {}
        if t and len(previous) and len(b.points):
            a = banks[t - 1]
            forward, reverse = flows[t - 1]

            cost = _adjacent_cost(a, b, forward, reverse, ratio)
            for i, j in _mutual(cost, 3.3, 0.25):
                chosen[j] = previous[i]
        current = []
        for k in range(len(b.points)):
            if k not in chosen:
                chosen[k] = len(tracks)
                tracks.append(Tracklet([]))
            tracks[chosen[k]].observations.append((t, k))
            current.append(chosen[k])
        previous = current
    return tracks


def _summaries(tracks, ids, banks, stabilized, times, left):
    shapes, textures, xy, velocities = [], [], [], []
    for k in ids:
        obs = tracks[k].observations
        flank = obs[-3:] if left else obs[:3]
        shapes.append(np.median([banks[t].shape[q] for t, q in flank], axis=0))
        textures.append(np.median([banks[t].texture[q] for t, q in flank], axis=0))
        points = np.array([stabilized[t][q] for t, q in flank])
        dt = np.diff([times[t] for t, _ in flank])
        velocities.append(np.median(np.diff(points, axis=0) / dt[:, None], axis=0))
        xy.append(points[-1] if left else points[0])
    return tuple(np.asarray(v) for v in (shapes, textures, xy, velocities))


def _join(tracks, banks, stabilized, affine, times, labs):
    """Require observed runs on both sides and competing hypotheses in both temporal directions."""
    ends: dict[int, list[int]] = {}
    starts: dict[int, list[int]] = {}
    for k, tr in enumerate(tracks):
        if len(tr.observations) >= 2:
            lo, hi = tr.observations[0][0], tr.observations[-1][0]
            ends.setdefault(hi, []).append(k)
            starts.setdefault(lo, []).append(k)
    proposals = []
    right_summaries = {}
    for end, left in ends.items():
        eligible = [
            start
            for start in range(end + 2, min(len(banks), end + 6))
            if start in starts and times[start] - times[end] <= 1500
        ]
        if not eligible:
            continue
        a, ta, pa, va = _summaries(tracks, left, banks, stabilized, times, True)
        ai = [tracks[k].observations[-1][1] for k in left]
        for start in eligible:
            right = starts[start]
            if start not in right_summaries:
                right_summaries[start] = _summaries(tracks, right, banks, stabilized, times, False)
            b, tb, pb, vb = right_summaries[start]
            dt = times[start] - times[end]
            err_a = np.linalg.norm((pa + va * dt)[:, None] - pb[None, :], axis=2)
            err_b = np.linalg.norm(pa[:, None] - (pb - vb * dt)[None, :], axis=2)
            motion = (err_a + err_b) / 2
            contour, texture = _errors(a, b, ta, tb)
            # Also compare both actual endpoint observations; an unstable segment must not
            # pass solely because two multi-frame averages happen to coincide.
            bi = [tracks[k].observations[0][1] for k in right]
            edge_shape, edge_texture = _errors(
                banks[end].shape[ai],
                banks[start].shape[bi],
                banks[end].texture[ai],
                banks[start].texture[bi],
            )
            contour = np.maximum(contour, 0.75 * edge_shape)
            texture = np.maximum(texture, 0.75 * edge_texture)
            cost = contour + texture + motion / 18
            cost[(motion > max(10, min(32, dt * 0.065))) | (texture > 1.65) | (contour > 1)] = (
                np.inf
            )
            for i, j in _mutual(cost, 2.8, 0.45):
                ref = (ta[i, :3] + tb[j, :3]) / 2
                # At least once in the gap the neighbourhood at the motion-predicted
                # position must have lost the old colour. This vetoes temporary
                # segmentation dropout on an unchanged background region.
                hidden = []
                for t in range(end + 1, start):
                    u = (times[t] - times[end]) / dt
                    point = pa[i] * (1 - u) + pb[j] * u
                    x, y = np.rint(affine[t][:2, :2] @ point + affine[t][:2, 2]).astype(int)
                    h, w = labs[t].shape[:2]
                    if not (1 <= x < w - 1 and 1 <= y < h - 1):
                        continue
                    color = np.median(labs[t][y - 1 : y + 2, x - 1 : x + 2], axis=(0, 1))
                    hidden.append(np.linalg.norm((color - ref) * [0.65, 1, 1]))
                if hidden and max(hidden) >= 15:
                    proposals.append(
                        (
                            float(cost[i, j]),
                            left[i],
                            right[j],
                            end,
                            start,
                            round(float(contour[i, j]) * 100),
                            round(float(texture[i, j]) * 100),
                            round(float(motion[i, j]), 1),
                        )
                    )
    # Resolve competitors across different gap lengths as well as within each frame pair.
    best_left: dict[int, list[float]] = {}
    best_right: dict[int, list[float]] = {}
    for cost, before, after, *_ in proposals:
        best_left.setdefault(before, []).append(cost)
        best_right.setdefault(after, []).append(cost)

    def wins(value, rivals):
        if len(rivals) == 1:
            return True
        best, second = sorted(rivals)[:2]
        return value == best and value + 0.45 < second

    predecessor = {}
    for cost, before, after, end, start, se, te, me in sorted(proposals):
        if wins(cost, best_left[before]) and wins(cost, best_right[after]):
            predecessor[after] = (before, [end, start, se, te, me])
    used = {before for before, _ in predecessor.values()}
    for k in range(len(tracks)):
        if k in used:
            continue
        item = tracks[k]
        root = k
        while root in predecessor:
            root, check = predecessor[root]
            item = Tracklet(tracks[root].observations + item.observations, [check] + item.checks)
        yield item


def _choose(tracks, banks, stable, limit, nx, ny, shape):
    """Protect new observations from different samples, including tracks ending early."""
    scores = []
    birth = []
    location = []
    for tr in tracks:
        i, k = tr.observations[0]
        n = len(tr.observations)
        samples = np.array([banks[t].novelty[p] for t, p in tr.observations])
        xy = np.array([stable[t][p] for t, p in tr.observations])
        # Reward coherent moving regions, including small nearly achromatic interiors.
        velocity = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        motion = min(4, float(np.median(velocity))) if len(velocity) else 0.0
        area = np.exp(banks[i].shape[k, 0])
        small = 1 / (1 + area / 220)
        independence = min(4, float(np.median(samples))) + 0.45 * motion
        novelty = min(6, banks[i].back_error[k]) if i else 0.0
        score = independence + min(n, 5) * 0.32
        scores.append(score)
        birth.append(0.55 * independence + 1.7 * small + 1.35 * novelty + 0.32 * min(n, 3))
        location.append(banks[i].points[k])
    selected: list[int] = []
    occupied: dict[tuple[int, int], int] = {}
    h, w = shape

    def take(i):
        if i in selected or len(selected) >= limit:
            return False
        tr = tracks[i]
        # Compare co-observed positions, so consecutive observations at a crossing
        # aren't mistaken for duplicate simultaneous tracks.
        t0, p = tr.observations[0]
        xy = location[i]
        cell = (int(xy[0] * nx / w), int(xy[1] * ny / h))
        if occupied.get(cell, 0) >= 3:
            return False
        for j in selected:
            others = dict(tracks[j].observations)
            close = []
            for t, k in tr.observations:
                if t in others:
                    close.append(
                        np.linalg.norm(banks[t].points[k] - banks[t].points[others[t]]) < 8
                    )
            if close and sum(close) >= 0.75 * len(close):
                return False
        selected.append(i)
        occupied[cell] = occupied.get(cell, 0) + 1
        return True

    verified = [i for i, tr in enumerate(tracks) if tr.checks]
    for i in sorted(verified, key=lambda j: scores[j], reverse=True):
        if len(selected) >= limit // 3:
            break
        take(i)
    ranked = sorted(range(len(tracks)), key=birth.__getitem__, reverse=True)
    # First pass sweeps time. Each birth competes with its own sample's observations.
    for t in range(1, len(banks)):
        for i in ranked:
            if tracks[i].observations[0][0] == t and birth[i] >= 3 and take(i):
                break
    for i in ranked:
        if len(selected) >= limit * 2 // 3:
            break
        if tracks[i].observations[0][0] > 0 and len(tracks[i].observations) >= 2:
            take(i)
    for i in sorted(
        range(len(tracks)),
        key=lambda k: (tracks[k].observations[-1][0] == len(banks) - 1, scores[k]),
        reverse=True,
    ):
        if len(selected) >= limit:
            break
        take(i)
    return [tracks[i] for i in selected]


def _terminal_groups(paths, images, grays, camera, ratio, *, moving=None):
    # V4's grouping assumes a shared measured endpoint. Partial tracks still retain
    # temporal evidence but cannot provide that terminal spatial relationship.
    terminal = np.flatnonzero(np.isfinite(paths[-1, :, 0]))
    if len(terminal) < 2 or not camera:
        return []
    sub = (paths[:, terminal] + 0.5) / ratio - 0.5
    residual = np.full((len(camera), len(terminal), 2), np.nan)
    for t, m in enumerate(camera):
        if m is not None:
            residual[t] = sub[t + 1] - (sub[t] @ m[:, :2].T + m[:, 2])
    if moving is None:
        moving = _foreground(images, camera)
    support = _foreground_support(sub, moving)
    return [
        [int(terminal[k]) for k in g]
        for g in _foreground_groups(sub, residual, camera, grays, moving, support)
    ]


def _region_tracklets(images, grays, fine, times, nx, ny, camera):
    h, w = grays[-1].shape
    fh, fw = fine[-1].shape[:2]
    ratio = np.array([fw / w, fh / h])
    novelty, error, flows, affine = _motion_maps(images, grays, camera)
    lift = np.diag([*ratio, 1.0])
    lift[:2, 2] = (ratio - 1) / 2
    affine = [lift @ m @ np.linalg.inv(lift) for m in affine]
    banks = [
        _regions(rgb, cv2.resize(nv, (fw, fh)), cv2.resize(err, (fw, fh)), nx, ny)
        for rgb, nv, err in zip(fine, novelty, error, strict=True)
    ]
    stable = []
    for bank, mat in zip(banks, affine, strict=True):
        inverse = np.linalg.inv(mat)
        stable.append(bank.points @ inverse[:2, :2].T + inverse[:2, 2])
    labs = [cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB) for rgb in fine]
    tracks = list(_join(_tracklets(banks, flows, ratio), banks, stable, affine, times, labs))
    return tracks, banks, stable


def _export_regions(selected, banks, nx, ny, shape):
    fh, fw = shape
    paths = np.full((len(banks), len(selected), 2), np.nan, np.float32)
    curves = []
    checks = []
    colors = []
    for i, tr in enumerate(selected):
        for t, k in tr.observations:
            paths[t, i] = banks[t].points[k]
        t, k = tr.observations[-1]
        xy = banks[t].points[k]
        tile = int(xy[1] * ny / fh) * nx + int(xy[0] * nx / fw)
        curves.append((tile, 0, banks[t].outlines[k], xy))
        lab = banks[t].texture[k, :3].round().astype(np.uint8).reshape(1, 1, 3)
        colors.append(bytes(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0]).hex())
        # [part, last pre-gap sample, first post-gap sample, shape and texture
        # distances times 100 (not probabilities), motion residual in analysis pixels].
        checks.extend([[i, *e] for e in tr.checks])
    return curves, paths, checks, colors


def reappearance_groups(images, grays, fine, times, nx, ny, limit):
    h, w = grays[-1].shape
    fh, fw = fine[-1].shape[:2]
    ratio = np.array([fw / w, fh / h])
    camera = _camera(grays)
    tracks, banks, stable = _region_tracklets(images, grays, fine, times, nx, ny, camera)
    selected = _choose(tracks, banks, stable, limit, nx, ny, (fh, fw))
    curves, paths, checks, colors = _export_regions(selected, banks, nx, ny, (fh, fw))
    center = np.array([w / 2, h / 2])
    shifts = np.array(
        [
            (m[:, :2] @ center + m[:, 2] - center) * ratio if m is not None else [np.nan, np.nan]
            for m in camera
        ]
    ).reshape(-1, 2)
    groups = _terminal_groups(paths, images, grays, camera, ratio)
    return curves, paths, shifts, groups, checks, colors
