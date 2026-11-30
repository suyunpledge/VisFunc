"""Independent rotation of fully visible rectangular UI surfaces.

The box's centre, long/short sides and angle are measured independently. AABB
width is never used as scale. This deliberately narrow path leaves ambiguous,
clipped, occluded and poorly rectangular surfaces to the existing feature tracker.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .element_evidence import _background
from .motion import _fit_channel, _r


def _edge_error(contour, center, long, short, angle):
    """Fit edge interiors; rasterized corners are too noisy to define directions."""
    theta = math.radians(angle)
    basis = np.array([[math.cos(theta), -math.sin(theta)],
                      [math.sin(theta), math.cos(theta)]])
    points = contour.reshape(-1, 2).astype(np.float32)
    local = (points - center) @ basis
    distances = np.column_stack((np.abs(local[:, 0] + long / 2),
                                 np.abs(local[:, 1] + short / 2),
                                 np.abs(local[:, 0] - long / 2),
                                 np.abs(local[:, 1] - short / 2)))
    nearest = np.argmin(distances, axis=1)
    directions = []
    for edge in range(4):
        tangent, span = (1, short) if edge % 2 == 0 else (0, long)
        keep = (nearest == edge) & (np.abs(local[:, tangent]) < 0.35 * span)
        if np.count_nonzero(keep) < 6:
            return math.inf
        line = cv2.fitLine(points[keep], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        directions.append(line[:2])
    directions = np.array(directions)
    corners = np.abs(np.sum(directions * np.roll(directions, -1, axis=0), axis=1))
    return float(corners.max())


def _surfaces(frame, background, threshold):
    distance = np.abs(frame.astype(np.int16) - background).max(axis=2)
    # Chroma ringing creates isolated protrusions around an encoded rectangle;
    # those outliers can rotate its minimum-area box. Clean the binary mask only.
    mask = (distance > max(12, threshold * 1.25)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = mask.shape
    surfaces = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 12 or x <= 0 or y <= 0 or x + w >= width or y + h >= height:
            continue
        rect = cv2.minAreaRect(contour)
        center, size, angle = rect
        long, short = size
        if short > long:
            long, short, angle = short, long, angle + 90.0
        # Near-squares have an unstable long axis. Do not turn a 90-degree box
        # convention switch into measured rotation or swap width with height.
        if short < 10 or long / short < 1.15:
            continue
        if cv2.contourArea(contour) < 0.88 * long * short:
            continue
        # A sheared parallelogram can almost fill its OBB but does not rotate as
        # a rigid rectangle. Check the visible corner angles as well as area.
        edge_error = _edge_error(contour, center, long, short, angle)
        if edge_error > 0.18:
            continue
        local = np.zeros((h, w), np.uint8)
        cv2.drawContours(local, [contour - [x, y]], -1, 1, cv2.FILLED)
        tone = np.median(frame[y:y + h, x:x + w][local > 0], axis=0)
        surfaces.append({
            "center": np.asarray(center), "size": np.array([long, short]),
            "angle": angle % 180.0, "box": np.array([x, y, x + w, y + h]),
            "tone": tone, "edge_error": edge_error,
        })
    return sorted(surfaces, key=lambda surface: tuple(surface["center"]))


def _association(previous, choices):
    """Conservative one-to-one association; never guess between nearby surfaces."""
    if len(previous) != len(choices):
        return None
    chosen = []
    for old in previous:
        scores = []
        for index, new in enumerate(choices):
            distance = float(np.linalg.norm(new["center"] - old["center"]))
            size_ratio = new["size"] / old["size"]
            tone_gap = float(np.max(np.abs(new["tone"] - old["tone"])))
            if (distance > max(12, 0.3 * old["size"][0]) or tone_gap > 18
                    or np.max(np.abs(size_ratio - 1)) > 0.15):
                continue
            scores.append((distance + 0.15 * tone_gap, index))
        scores.sort()
        if not scores or (len(scores) > 1 and scores[1][0] - scores[0][0] < 3):
            return None
        chosen.append(scores[0][1])
    if len(set(chosen)) != len(chosen):
        return None
    return [choices[index] for index in chosen]


def _geometry(history):
    centers = np.array([row["center"] for row in history])
    sizes = np.array([row["size"] for row in history])
    tones = np.array([row["tone"] for row in history])
    # Consecutive colour differences alone would accept a slow fade. A geometry
    # replacement must not consume a separate photometric transition.
    if np.max(np.abs(tones - tones[0])) > 18:
        return None
    raw = np.radians([row["angle"] for row in history])
    # A non-square rectangle has 180-degree symmetry, rather than the 360-degree
    # period of a directed feature. Doubling before unwrap handles both 0/180
    # and minAreaRect's width/height convention without an artificial jump.
    angles = np.degrees(np.unwrap(2 * raw)) / 2
    angles -= angles[0]
    if np.max(np.abs(np.diff(angles))) > 30:
        return None
    # A codec can perturb one short edge for a single frame. Keep that observed
    # box only if both neighbours are rectangular and its angle, centre and size
    # remain inside their geometric envelope. Persistent shear and isolated
    # deformation spikes still fail; no missing component is interpolated.
    poor_edges = np.array([row["edge_error"] > 0.085 for row in history])
    for index in np.flatnonzero(poor_edges):
        if (index == 0 or index == len(history) - 1
                or poor_edges[index - 1] or poor_edges[index + 1]):
            return None
        neighbours = np.array([index - 1, index + 1])
        if not angles[neighbours].min() - 1.5 <= angles[index] <= angles[neighbours].max() + 1.5:
            return None
        for values, tolerance in ((centers, 2.0), (sizes, 3.0)):
            if (np.any(values[index] < values[neighbours].min(axis=0) - tolerance)
                    or np.any(values[index] > values[neighbours].max(axis=0) + tolerance)):
                return None
    ratios = sizes / sizes[0]
    # Similarity scale requires both oriented sides to agree; anisotropic resize
    # remains with the four-edge/feature paths instead of masquerading as zoom.
    if np.max(np.abs(ratios[:, 0] - ratios[:, 1])) > 0.06:
        return None
    scales = np.sqrt(np.prod(ratios, axis=1))
    return centers, sizes, angles, scales


def _segment(history, geometry, times, origin, inv_scale, shape):
    centers, sizes, angles, scales = geometry
    scale_noise = max(0.01, 1.0 / sizes[0, 1])

    def plateau(values, tolerance):
        """Keep measured endpoint amplitudes while discarding sub-pixel tail jitter."""
        values = values.copy()
        endpoint = float(np.median(values[-3:]))
        values[np.abs(values - endpoint) <= tolerance] = endpoint
        values[np.abs(values) <= tolerance] = 0.0
        return values

    # A larger trim epsilon alone shortens both the time and the measured scale
    # amplitude. Stabilize only endpoint plateaus within the contour resolution,
    # then fit their full endpoint values with the ordinary small trim epsilon.
    angles = plateau(angles, 1.0)
    scales = 1 + plateau(scales - 1, scale_noise)
    offset = centers - centers[0]
    far = int(np.argmax(np.linalg.norm(offset, axis=1)))
    reach = float(np.linalg.norm(offset[far]))
    values = {"rotate": angles}
    if reach >= 2.5:
        endpoint = offset[-1]
        target = offset[far] if np.linalg.norm(endpoint) < 0.3 * reach else endpoint
        values["translate"] = offset @ (target / np.linalg.norm(target))
    if np.max(np.abs(scales - 1)) >= max(0.05, 3.0 / sizes[0, 1]):
        values["scale"] = scales - 1
    channels, ranges, progresses = {}, {}, {}
    effects = {}
    half = float(sizes[0, 0] / 2)
    for name, value in values.items():
        peak_effect = float(np.max(np.abs(value)))
        if name == "rotate" and peak_effect < 3:
            continue
        returns = abs(float(value[-1])) < 0.3 * peak_effect
        eps = float(np.clip(0.35 / peak_effect, 0.002, 0.05)) if name == "translate" else 0.002
        first, last, peak, progress, curve = _fit_channel(times, value, eps, returns)
        if curve is not None and curve["rmse"] > 0.075:
            return None
        target = last if peak is None else peak
        data = {
            "t_start_ms": _r(times[first], 3), "t_end_ms": _r(times[last], 3),
            "duration_ms": _r(times[last] - times[first], 3), "easing": curve,
        }
        if peak is not None:
            data.update(pattern="out-and-back", peak_ms=_r(times[peak] - times[first], 1))
        if name == "rotate":
            data.update(from_deg=0.0, to_deg=_r(angles[target] - angles[first], 2),
                        reference="oriented_box_long_axis", symmetry_deg=180)
            effects[name] = math.radians(peak_effect) * half
        elif name == "translate":
            a, b = (centers[[first, target]] + origin) * inv_scale
            delta = b - a
            data.update({"from": a.round(2).tolist(), "to": b.round(2).tolist(),
                         "delta": delta.round(2).tolist(),
                         "distance_px": _r(np.linalg.norm(delta), 2),
                         "reference": "oriented_box_center"})
            effects[name] = peak_effect
        else:
            data.update({"from": 1.0, "to": _r(scales[target] / scales[first], 4),
                         "peak": _r(scales[first:last + 1].max() / scales[first], 4),
                         "reference": "oriented_box_sides"})
            effects[name] = peak_effect * half
        channels[name] = data
        ranges[name], progresses[name] = (first, last), progress
    if not channels:
        return None
    dominant = max(effects, key=effects.get)
    start, end = min(a for a, _ in ranges.values()), max(b for _, b in ranges.values())
    a, b = ranges[dominant]
    progress = progresses[dominant]
    boxes = np.array([row["box"] for row in history])
    height, width = shape[:2]
    lo = np.maximum(boxes[:, :2].min(axis=0) - 3, 0)
    hi = np.minimum(boxes[:, 2:].max(axis=0) + 3, [width, height])
    roi = tuple(map(int, [*lo, *hi]))
    samples = []
    for k in np.unique(np.linspace(start, end, min(end - start + 1, 40)).round().astype(int)):
        point = (centers[k] + origin) * inv_scale
        samples.append({
            "t_ms": _r(times[k], 3), "progress": _r(progress[k], 4),
            "channel_progress": {name: _r(p[k], 4) for name, p in progresses.items()},
            "x": _r(point[0], 2), "y": _r(point[1], 2),
            "width": _r(sizes[k, 0] * inv_scale, 2),
            "height": _r(sizes[k, 1] * inv_scale, 2),
            "rot_deg": _r(angles[k] - angles[start], 2),
            "scale": _r(scales[k] / scales[start], 4),
        })
    midpoint = a + int(np.argmin(np.abs(progress[a:b + 1] - 0.5)))
    keys = {midpoint: "midpoint", start: "start", end: "end"}
    result = {
        "kind": "transform", "model": "oriented-box", "confidence": "medium",
        "channels": channels, "dominant": dominant, "easing": channels[dominant]["easing"],
        "samples": samples,
        "transform_reference": {"type": "oriented_box_center",
                                "center": ((centers[0] + origin) * inv_scale).round(2).tolist(),
                                "size_axes": "oriented_long_short",
                                "rotation_reference": "relative_long_axis",
                                "rotation_symmetry_deg": 180},
        "notes": [
            "Measured each visible rectangular surface with a minimum-area oriented box; "
            "translation follows its center and scale follows its oriented sides.",
            "Rotation is relative to the first measured long axis, modulo 180 degrees; "
            "temporal unwrapping assumes less than 90 degrees between decoded frames "
            "and observed steps above 30 degrees are rejected. Near-square, clipped "
            "and merged surfaces use the other analysis paths.",
            "Sample width and height are the oriented long and short sides, not screen-axis bounds.",
        ],
        "_roi": roi,
        "_view": {"start": start, "end": end, "pos": centers - lo,
                  "progress": progress, "progress_range": (a, b), "keys": sorted(keys.items())},
    }
    if "pattern" in channels[dominant]:
        result.update(pattern=channels[dominant]["pattern"], peak_ms=channels[dominant]["peak_ms"])
    return result


def _appearance_outside_motion(crops, history, segment, threshold):
    """Do not hide a label change or fade that continues after geometry settles."""
    start, end = segment["_view"]["start"], segment["_view"]["end"]
    # Compare each quiet side with the actual window endpoint, rather than the
    # trim boundary (which can already contain sub-degree motion) or adjacent
    # frames (which can hide a gradual colour change below the per-step threshold).
    for anchor, indices in ((0, range(max(0, start - 2))),
                            (len(crops) - 1, range(end + 3, len(crops)))):
        surface = history[anchor]
        mask = np.zeros(crops[0].shape[:2], np.uint8)
        rect = (tuple(surface["center"]), tuple(np.maximum(surface["size"] - 8, 1)), surface["angle"])
        cv2.fillConvexPoly(mask, cv2.boxPoints(rect).round().astype(np.int32), 1)
        inside = mask > 0
        allowance = max(20, 0.025 * int(inside.sum()))
        reference = cv2.GaussianBlur(crops[anchor], (3, 3), 0)
        for index in indices:
            blurred = cv2.GaussianBlur(crops[index], (3, 3), 0)
            changed = cv2.absdiff(reference, blurred).max(axis=2) > max(16, threshold)
            if np.count_nonzero(changed & inside) > allowance:
                return True
    return False


def measure_oriented_surfaces(crops, times, origin, inv_scale, focus, threshold):
    """Replace a complete window only when separate boxes explain its changes.

    At least one surface must actually rotate. Pure translation, resize and fade
    keep their existing paths. Every accepted surface is visible in every frame;
    there is no interpolation across missing/occluded components.
    """
    if not 7 <= len(crops) <= 180 or crops[0].shape[0] * crops[0].shape[1] > 600_000:
        return None
    background, final = _background(crops[0]), _background(crops[-1])
    if background is None or final is None or np.max(np.abs(background - final)) > 6:
        return None
    first = _surfaces(crops[0], background, threshold)
    if not 1 <= len(first) <= 12:
        return None
    histories = [[surface] for surface in first]
    for frame in crops[1:]:
        current = _surfaces(frame, background, threshold)
        assigned = _association([history[-1] for history in histories], current)
        if assigned is None:
            return None
        for history, surface in zip(histories, assigned, strict=True):
            history.append(surface)
    x, y, right, bottom = focus
    change = np.zeros((bottom - y, right - x), dtype=bool)
    for frame in crops[1:]:
        change |= cv2.absdiff(crops[0][y:bottom, x:right], frame[y:bottom, x:right]).max(axis=2) > threshold
    if change.sum() < 30:
        return None
    segments, remainder = [], change.copy()
    for history in histories:
        geometry = _geometry(history)
        if geometry is None:
            return None
        centers, _, angles, scales = geometry
        if (np.max(np.abs(angles)) < 3 and np.max(np.linalg.norm(centers - centers[0], axis=1)) < 2.5
                and np.max(np.abs(scales - 1)) < 0.04):
            continue
        segment = _segment(history, geometry, np.asarray(times), np.asarray(origin), inv_scale, crops[0].shape)
        if segment is None:
            return None
        if _appearance_outside_motion(crops, history, segment, threshold):
            return None
        left, top, r, b = segment["_roi"]
        lx, ty, rx, by = max(left, x), max(top, y), min(r, right), min(b, bottom)
        if rx <= lx or by <= ty or change[ty - y:by - y, lx - x:rx - x].sum() < 20:
            continue
        remainder[ty - y:by - y, lx - x:rx - x] = False
        segments.append(segment)
    if not any("rotate" in segment["channels"] for segment in segments):
        return None
    if remainder.sum() > max(20, 0.06 * change.sum()):
        return None
    return segments
