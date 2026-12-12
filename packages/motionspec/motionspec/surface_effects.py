"""Measure a travelling fill or an oblique wipe from a single isolated surface.

Only claim observable RGB and area. Composited pixels cannot identify a material
alpha, the CSS property used, or the hidden extent of the original layer.
"""

import cv2
import numpy as np

from .element_evidence import _background
from .motion import _fit_channel, _r
from .reflow import _geometry, _segment


def _footprint(frame, low, high):
    raw = cv2.bitwise_not(cv2.inRange(frame, low, high))
    mask = cv2.medianBlur(raw, 3)
    return mask, _rectangle(mask, raw)


def _rectangle(mask, raw):
    x, y, w, h = cv2.boundingRect(mask)
    if (
        min(w, h) < 16
        or min(x, y, mask.shape[1] - x - w, mask.shape[0] - y - h) < 2
        or cv2.countNonZero(mask) < 0.83 * w * h
    ):
        return None
    # A single codec fringe pixel can shift a bounding box for several frames
    # after the motion stops. Require majority support along each visible side.
    cols = np.flatnonzero(np.count_nonzero(mask, axis=0) > h / 2)
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) > w / 2)
    x, y, r, b = int(cols[0]), int(rows[0]), int(cols[-1] + 1), int(rows[-1] + 1)
    # Filtering can bridge the one-pixel seam between two controls. Check the
    # original pixels with 4-connectivity, including gaps that cross diagonally.
    # A few disconnected compression speckles are not a second surface.
    core = raw[y:b, x:r]
    if not core.any(axis=0).all() or not core.any(axis=1).all():
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    if stats[1:, cv2.CC_STAT_AREA].max() < 0.98 * cv2.countNonZero(core):
        return None
    return x, y, r, b


def _fill(frame, box):
    x, y, r, b = box
    step = max(1, (max(r - x, b - y) + 63) // 64)
    pixels = frame[y + 3 : b - 3 : step, x + 3 : r - 3 : step].reshape(-1, 3)
    tone = np.median(pixels, axis=0)
    if np.mean((np.abs(pixels - tone) <= 12).all(axis=1)) < 0.52:
        return None
    return tone[::-1]  # BGR decoder -> RGB


def _timed(times, start, end, curve):
    return {
        "t_start_ms": _r(times[start], 3),
        "t_end_ms": _r(times[end], 3),
        "duration_ms": _r(times[end] - times[start], 3),
        "easing": curve,
        "estimated": True,
    }


def _settle_translation(edges):
    """De-jitter *only* contiguous plateaus, without borrowing the colour clock."""
    geometry = _geometry(edges)
    if geometry is None or geometry[0] != "translate":
        return None
    # Fit the same center that will be reported and sampled. A codec fringe
    # can shift an individual side by two pixels while the other stays put.
    center = (edges[:, :2] + edges[:, 2:]) / 2
    delta = center[-1] - center[0]
    distance = np.linalg.norm(delta)
    if distance < 5:
        return None
    travel = (center - center[0]) @ (delta / distance)
    steps = np.diff(travel)[(travel[:-1] > 0.1 * distance) & (travel[1:] < 0.9 * distance)]
    if len(steps) >= 3:
        # Preserve genuinely slow (e.g. 1 px/frame) motion. Large jumps in the
        # middle cannot hide more than two pixels at either boundary.
        tolerance = min(2.0, max(0.0, 0.45 * np.median(steps)))
        for order in (slice(None), slice(None, None, -1)):
            gap = np.linalg.norm(center[order] - center[order][0], axis=1)
            count = int(np.argmax(gap > tolerance))
            edges[order][:count] = edges[order][0]
            travel[order][:count] = travel[order][0]
    return "translate", travel


def _recolor(crops, times, origin, scale, bounds, boxes, background):
    # Require a well-defined, moving rectangle at BOTH ends before tracking.
    a, b = np.asarray(boxes)
    if np.linalg.norm(a[:2] - b[:2]) < 5 or np.max(abs((a[2:] - a[:2]) - (b[2:] - b[:2]))) > 4:
        return None
    first, last = _fill(crops[0], a), _fill(crops[-1], b)
    if first is None or last is None:
        return None
    delta = last - first
    distance = np.linalg.norm(delta)
    # An opacity change over a solid background can also change the observed RGB.
    # Reject collinear contrast changes, including partially transparent motion.
    contrast = first - background[::-1]
    if (
        distance < 32
        or np.linalg.norm(delta - (delta @ contrast) * contrast / max(1, contrast @ contrast)) < 18
    ):
        return None
    edges, colors = [a], [first]
    for frame in crops[1:-1]:
        _, box = _footprint(frame, *bounds)
        if box is None:
            return None
        tone = _fill(frame, box)
        if tone is None:
            return None
        edges.append(box)
        colors.append(tone)
    edges = np.asarray([*edges, b], dtype=float)
    geometry = _settle_translation(edges)
    if geometry is None:
        return None
    rgb = np.asarray([*colors, last])
    fraction = (rgb - first) @ delta / distance**2
    residual = np.linalg.norm(rgb - first - fraction[:, None] * delta, axis=1)
    if (
        residual.max() > max(13, 0.12 * distance)
        or np.diff(fraction).min() < -0.09
        or np.diff(fraction).max() > 0.38
        or np.count_nonzero((fraction > 0.1) & (fraction < 0.9)) < 3
    ):
        return None
    result = _segment(edges, geometry, times, origin, scale)
    if result is None:
        return None
    start, end, _, progress, curve = _fit_channel(times, fraction, max(0.015, 3 / distance), False)
    if curve is None or curve["rmse"] > 0.065:
        return None
    view = result["_view"]
    # Keep independent time bases. Rebuild the samples over the union, so a
    # delayed colour transition is not cut off at the last position change.
    lo, hi = min(start, view["start"]), max(end, view["end"])
    mid = (lo + hi) // 2
    view.update(start=lo, end=hi, keys=[(lo, "start"), (mid, "midpoint"), (hi, "end")])
    result["model"] = "moving-fill"
    rgb = (rgb / 255).round(5)
    result["channels"]["color"] = {
        **_timed(times, start, end, curve),
        "reference": "tracked_visible_fill",
        "from": rgb[start].tolist(),
        "to": rgb[end].tolist(),
        "distance": _r(np.linalg.norm(rgb[end] - rgb[start]), 5),
    }
    result["notes"].append("RGB is the median decoded fill. Material alpha is unknown.")
    center = ((edges[:, :2] + edges[:, 2:]) / 2 + origin) * scale
    size = (edges[:, 2:] - edges[:, :2]) * scale
    result["samples"] = []
    for k in range(lo, hi + 1):
        p = _r(view["progress"][k], 4)
        result["samples"].append(
            {
                "t_ms": _r(times[k], 3),
                "progress": p,
                "channel_progress": {"translate": p, "color": _r(progress[k], 4)},
                "x": _r(center[k, 0]),
                "y": _r(center[k, 1]),
                "width": _r(size[k, 0]),
                "height": _r(size[k, 1]),
                **{
                    f"color.{name}": float(value) for name, value in zip("rgb", rgb[k], strict=True)
                },
            }
        )
    return result


def _normal(state, support):
    """Fit only the internal moving boundary, excluding the stationary frame."""
    edge = cv2.morphologyEx(state.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    y, x = np.nonzero(edge & cv2.erode(support.astype(np.uint8), np.ones((3, 3), np.uint8)))
    if len(x) < 12:
        return None
    vx, vy, _, _ = cv2.fitLine(
        np.column_stack((x, y)).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01
    ).ravel()
    normal = np.array([vy, -vx], dtype=float)
    if np.min(abs(normal)) < 0.14:  # an axis-aligned growing panel is ambiguous
        return None
    return normal


def _wipe(crops, times, box, enter, threshold):
    x, y, r, b = box
    step = max(1, (max(r - x, b - y) + 127) // 128)
    roi = np.s_[y:b:step, x:r:step]
    old, new = crops[0][roi], crops[-1][roi]
    contrast = cv2.absdiff(old, new).max(axis=2)
    support = contrast > max(28, threshold)
    if support.mean() < 0.78:
        return None
    # Pixels should switch between the same two endpoint appearances, not
    # blend between them or drift with the texture of a moving object.
    states = []
    tolerance = np.maximum(16, contrast[support] * 0.22)
    outside = np.ones(crops[0].shape[:2], np.uint8)
    outside[max(y - 3, 0) : b + 3, max(x - 3, 0) : r + 3] = 0
    outside = outside[::step, ::step].astype(bool)
    static = crops[0][::step, ::step][outside]
    for frame in crops:
        # A second object may move out and back outside the revealed rectangle.
        if len(static):
            changes = cv2.absdiff(frame[::step, ::step][outside], static)
            if np.count_nonzero(changes.max(axis=1) > max(20, threshold)) > max(
                12, 0.02 * support.size
            ):
                return None
        dist0 = cv2.absdiff(frame[roi], old).max(axis=2)[support]
        dist1 = cv2.absdiff(frame[roi], new).max(axis=2)[support]
        if np.mean(np.minimum(dist0, dist1) > tolerance) > 0.11:
            return None
        states.append(dist1 < dist0)
    states = np.array(states)
    area = states.mean(axis=1)
    if (
        np.diff(area).min() < -0.02
        or np.count_nonzero((area > 0.05) & (area < 0.95)) < 4
        or np.min(abs(area - 0.5)) > 0.2
    ):
        return None
    mid = int(np.argmin(abs(area - 0.5)))
    state = np.zeros_like(support)
    state[support] = states[mid]
    normal = _normal(state, support)
    if normal is None:
        return None
    yy, xx = np.nonzero(support)
    projection = xx * normal[0] + yy * normal[1]
    if projection[states[mid]].mean() > projection.mean():
        normal *= -1
        projection *= -1
    # Area is nonlinear even for a constant-speed diagonal cut. Invert the
    # projected area CDF, then check the predicted half-plane at EVERY frame.
    edge = np.quantile(projection, area)
    for observed, limit in zip(states, edge, strict=True):
        if np.mean(observed != (projection <= limit)) > 0.045:
            return None
    start, end, _, progress, curve = _fit_channel(times, edge - edge[0], 0.01, False)
    if curve is None or curve["rmse"] > 0.065:
        return None
    coverage = area if enter else 1 - area
    channel = {
        **_timed(times, start, end, curve),
        "reference": "visible_endpoint_area",
        "coverage_from": _r(coverage[start], 5),
        "coverage_to": _r(coverage[end], 5),
        "front_normal": normal.round(5).tolist(),
    }
    samples = []
    for k in range(start, end + 1):
        p = _r(progress[k], 5)
        samples.append(
            {
                "t_ms": _r(times[k], 3),
                "progress": p,
                "channel_progress": {"clip": p},
                "clip.coverage": _r(coverage[k], 5),
            }
        )
    return {
        "kind": "transform",
        "model": "diagonal-wipe",
        "confidence": "medium",
        "channels": {"clip": channel},
        "dominant": "clip",
        "easing": curve,
        "samples": samples,
        "notes": [
            "Progress is boundary travel. Coverage is area relative to the visible endpoint."
        ],
        "_roi": box,
        "_view": {
            "start": start,
            "end": end,
            "progress": progress,
            "keys": [(start, "start"), (mid, "midpoint"), (end, "end")],
        },
    }


def _contrast_bounds(crops, threshold):
    if not 7 <= len(crops) <= 180 or crops[0].size > 3 * 512 * 512:
        return None
    bg = _background(crops[0])
    if bg is None:
        return None
    tail = _background(crops[-1])
    if tail is None or abs(bg - tail).max() > 6:
        return None
    band = max(28, threshold)
    return bg, (np.maximum(bg - band, 0), np.minimum(bg + band, 255))


def measure_bordered_resize(crops, times, origin, scale, threshold):
    """Verify paired edges against the connected outer silhouette, including its border."""
    contrast = _contrast_bounds(crops, threshold)
    if contrast is None:
        return None
    _, bounds = contrast
    edges = []
    for frame in crops:
        mask, box = _footprint(frame, *bounds)
        if box is None or cv2.connectedComponents(mask, connectivity=4)[0] != 2:
            return None
        edges.append(box)
    edges = np.array(edges, dtype=float)
    geometry = _geometry(edges, allow_center=True)
    if geometry is None or geometry[0] != "size":
        return None
    result = _segment(edges, geometry, np.asarray(times), origin, scale)
    if result is None or result["channels"]["size"]["anchor"] != "center":
        return None
    result["notes"] = ["Both edges belong to one connected silhouette on every frame."]
    return result


def measure_surface_effect(crops, times, origin, scale, threshold):
    """Return None on ambiguous evidence to leave the regular analyzer in control."""
    contrast = _contrast_bounds(crops, threshold)
    if contrast is None:
        return None
    bg, bounds = contrast
    masks, boxes = zip(
        *(_footprint(frame, *bounds) for frame in (crops[0], crops[-1])), strict=True
    )
    if all(box is not None for box in boxes):
        return _recolor(crops, np.asarray(times), origin, scale, bounds, boxes, bg)
    for i in (0, 1):
        if boxes[1 - i] is not None and not cv2.countNonZero(masks[i]):
            return _wipe(crops, np.asarray(times), boxes[1 - i], i == 0, threshold)
    return None
