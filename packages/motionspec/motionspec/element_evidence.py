"""Evidence from the endpoints of a complete candidate window."""

import cv2
import numpy as np

from .reflow import _geometry, _segment


def _background(frame):
    border = np.concatenate((frame[0], frame[-1], frame[:, 0], frame[:, -1]))
    color = np.median(border, axis=0).astype(np.int16)
    if np.percentile(np.abs(border - color).max(axis=1), 90) > 8:
        return None
    return color


def _surface_boxes(frame, background, threshold):
    distance = np.abs(frame.astype(np.int16) - background).max(axis=2)
    mask = (distance > max(8, threshold * 0.75)).astype(np.uint8)
    h, w = mask.shape
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
    return [
        (int(x), int(y), int(x + width), int(y + height))
        for x, y, width, height, area in stats
        if min(width, height) >= 12
        and area >= 0.72 * width * height
        and x > 0
        and y > 0
        and x + width < w
        and y + height < h
    ]


def measure_fade_endpoints(segment, crops, threshold):
    """Estimate opacity relative to a stable, visible textured surface on a flat background."""
    blend = segment["channels"].get("blend")
    if not blend or blend["residual"] > 0.12 or len(crops) < 7 or "opacity" in segment["channels"]:
        return
    for hidden, shown, near_hidden, near_shown, enter in (
        (crops[0], crops[-1], crops[1], crops[-2], True),
        (crops[-1], crops[0], crops[-2], crops[1], False),
    ):
        bg = _background(hidden)
        if bg is None:
            continue
        boxes = _surface_boxes(shown, bg, threshold)
        if len(boxes) != 1:
            continue
        x, y, r, b = boxes[0]
        roi = np.s_[y:b, x:r]
        if np.percentile(np.abs(hidden[roi].astype(np.int16) - bg).max(axis=2), 99) > 6:
            continue
        # A border moving around an unchanged label, or a solid patch changing hue,
        # cannot establish a foreground opacity endpoint.
        inside = shown[y + 3 : b - 3, x + 3 : r - 3]
        texture = np.abs(inside.astype(np.int16) - np.median(inside, axis=(0, 1))).max(axis=2)
        if np.count_nonzero(texture > 24) < max(16, texture.size * 0.012):
            continue
        if any(
            np.mean(cv2.absdiff(a[roi], b_[roi])) > 2
            for a, b_ in ((hidden, near_hidden), (shown, near_shown))
        ):
            continue
        start, end = (0.0, 1.0) if enter else (1.0, 0.0)
        segment["channels"]["opacity"] = {
            **{k: blend[k] for k in ("easing", "t_start_ms", "t_end_ms", "duration_ms")},
            "from": start,
            "to": end,
            "reference": "visible_endpoint_contrast",
            "estimated": True,
        }
        segment["notes"].append(
            "Opacity is relative to the visible endpoint. Absolute material alpha is unknown."
        )
        for sample in segment["samples"]:
            p = float(np.clip(sample["progress"], 0, 1))
            sample["opacity"] = round(start + (end - start) * p, 4)
            sample.setdefault("channel_progress", {})["opacity"] = p
        return


def _texture(gray, box):
    """Use interior marks for identity; shared rectangular borders cannot distinguish rows."""
    x, y, r, b = box
    inside = gray[y + 3 : b - 3, x + 3 : r - 3]
    ink = np.abs(inside.astype(np.float32) - np.median(inside)) > 20
    if ink.sum() < 16:
        return None
    left, top, width, height = cv2.boundingRect(ink.astype(np.uint8))
    if min(width, height) < 4:
        return None
    return inside[top : top + height, left : left + width], (left + 3, top + 3)


def _locate(image, template, a, b, margin):
    h, w = template.shape
    x, y = np.maximum(np.minimum(a, b) - margin, 0)
    r, bottom = np.minimum(np.maximum(a, b) + margin + [w, h], image.shape[::-1])
    scores = cv2.matchTemplate(image[y:bottom, x:r], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (xx, yy) = cv2.minMaxLoc(scores)
    return score, np.array([x + xx, y + yy])


def _crossing_positions(grays, first, last):
    """Resolve identical-looking rows only when the visible front row crosses the midpoint."""
    if len(first) != 2 or any(
        np.max(np.abs(np.subtract(a, b))) > 3 for a, b in zip(first, last, strict=True)
    ):
        return None
    origins = np.array([box[:2] for box in first])
    vector = origins[1] - origins[0]
    axis = int(np.argmax(np.abs(vector)))
    if abs(vector[1 - axis]) > 2 or vector[axis] < 12:
        return None
    texture = _texture(grays[0], first[0])
    if texture is None:
        return None
    template, offset = texture
    a, b = origins + offset
    h, w = template.shape
    x, y = np.maximum(np.minimum(a, b) - 2, 0)
    right, bottom = np.minimum(np.maximum(a, b) + [w + 2, h + 2], grays[0].shape[::-1])
    peaks = []
    for gray in grays:
        scores = cv2.matchTemplate(gray[y:bottom, x:right], template, cv2.TM_CCOEFF_NORMED)
        line = scores.max(axis=axis)
        indices = np.flatnonzero(
            (line >= 0.88) & (line == cv2.dilate(line[:, None], np.ones((5, 1), np.uint8))[:, 0])
        )
        points = indices + (x, y)[axis] - a[axis]
        if len(points) not in (1, 2):
            return None
        peaks.append(points)
    span = vector[axis]
    if any(len(p) != 2 or np.max(np.abs(p - [0, span])) > 2 for p in (peaks[0], peaks[-1])):
        return None
    single = [i for i, p in enumerate(peaks) if len(p) == 1]
    if len(single) < 3 or single[-1] - single[0] + 1 != len(single):
        return None
    visible = np.array([peaks[i][0] for i in single])
    middle = span / 2
    if (
        min(visible) > middle - 2
        or max(visible) < middle + 2
        or np.abs(np.diff(visible)).sum() > abs(visible[-1] - visible[0]) + 2
    ):
        return None
    front = int(visible[-1] < visible[0])
    paths = np.full((2, len(grays), 2), np.nan)
    for i, points in enumerate(peaks):
        assignments = (
            [(front, points[0])]
            if len(points) == 1
            else list(enumerate(points if i < single[0] else points[::-1]))
        )
        for track, point in assignments:
            paths[track, i] = origins[track]
            paths[track, i, axis] = origins[0, axis] + point
    return paths


def measure_independent_surfaces(crops, times, origin, scale, threshold):
    """Resolve opposite or staggered translations when a single global fit hides a surface."""
    if not 7 <= len(crops) <= 180 or crops[0].shape[0] * crops[0].shape[1] > 240_000:
        return None
    bg, final_bg = _background(crops[0]), _background(crops[-1])
    if bg is None or final_bg is None or np.max(np.abs(bg - final_bg)) > 6:
        return None
    first, last = (_surface_boxes(f, bg, threshold) for f in (crops[0], crops[-1]))
    if not 2 <= len(first) <= 4 or len(first) != len(last):
        return None
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in crops]
    taken, tracks = set(), []
    crossing = None
    for slot, box in enumerate(first):
        texture = _texture(grays[0], box)
        if texture is None:
            return None
        template, offset = texture
        start = np.array(box[:2]) + offset
        size = np.subtract(box[2:], box[:2])
        candidates = []
        for index, target in enumerate(last):
            if np.max(np.abs(np.subtract(target[2:], target[:2]) - size)) > 4:
                continue
            expected = np.array(target[:2]) + offset
            score, end = _locate(grays[-1], template, expected, expected, 3)
            candidates.append((score, index, end))
        candidates.sort(key=lambda item: -item[0])
        if not candidates or candidates[0][0] < 0.91:
            return None
        ambiguous = len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.07
        _, index, end = candidates[0]
        if ambiguous:
            if crossing is None:
                crossing = _crossing_positions(grays, first, last)
            if crossing is None:
                return None
            index = 1 - slot
            end = crossing[slot, -1] + offset
        if index in taken:
            return None
        taken.add(index)
        if np.linalg.norm(end - start) < 5:
            continue
        # When an element is occluded, matching either the shared row border or the
        # occluder would switch identities. Interpolate only bounded internal gaps.
        positions = np.full((len(crops), 2), np.nan)
        positions[0], positions[-1] = start, end
        if ambiguous:
            positions = crossing[slot] + offset
        else:
            for k, frame in enumerate(grays[1:-1], 1):
                score, point = _locate(frame, template, start, end, 3)
                if score >= 0.88:
                    positions[k] = point
        valid = np.flatnonzero(np.isfinite(positions[:, 0]))
        if len(valid) < 0.6 * len(crops) or np.diff(valid).max() > 0.4 * len(crops):
            return None
        for axis in range(2):
            positions[:, axis] = np.interp(times, np.asarray(times)[valid], positions[valid, axis])
        shift = positions - start
        direction = (end - start) / np.linalg.norm(end - start)
        if np.max(np.abs(shift @ np.array([-direction[1], direction[0]]))) > 2.5:
            return None
        edges = np.array(box) + np.tile(shift, (1, 2))
        geometry = _geometry(edges)
        if geometry is None:
            return None
        seg = _segment(edges, geometry, np.asarray(times), np.asarray(origin), scale)
        if seg is None:
            return None
        seg["model"] = "surface-translation"
        seg["notes"] = [
            "Translation follows independently matched interior texture on a visible surface."
        ]
        if ambiguous:
            seg["notes"] = [
                "Similar surfaces cross. Track identity through occlusion is inferred from motion."
            ]
            seg["channels"]["translate"]["identity"] = "inferred_at_occlusion"
        if len(valid) < len(crops):
            seg["notes"].append(
                f"Interpolated {len(crops) - len(valid)} positions with no texture match."
            )
        tracks.append((shift, seg))
    if len(tracks) < 2 or all(
        np.linalg.norm(s - tracks[0][0], axis=1).max() < 4 for s, _ in tracks[1:]
    ):
        return None
    covered = np.zeros(grays[0].shape, bool)
    for _, seg in tracks:
        x, y, r, b = seg["_roi"]
        covered[max(0, y - 3) : b + 3, max(0, x - 3) : r + 3] = True
    changed = np.zeros_like(covered)
    for frame in crops[1:]:
        changed |= cv2.absdiff(crops[0], frame).max(axis=2) > threshold
    if np.count_nonzero(changed & ~covered) > max(20, 0.06 * changed.sum()):
        return None
    return [s for _, s in tracks]
