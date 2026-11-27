"""Observable endpoints and the evidence needed to split a shared motion window."""

import cv2
import numpy as np
import pytest
from motionspec.element_evidence import measure_fade_endpoints, measure_independent_surfaces


def surface(image, x, y, label):
    image[y : y + 26, x : x + 68] = 80
    cv2.putText(image, label, (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (227,) * 3, 1)


@pytest.mark.parametrize("enter", [False, True])
def test_fade_estimates_relative_endpoints_and_matching_samples(enter):
    bg = np.full((72, 104, 3), 30, np.uint8)
    shown = bg.copy()
    surface(shown, 15, 22, "Text")
    weights = np.r_[0.0, np.linspace(0, 1, 7), 1.0]
    if not enter:
        weights = weights[::-1]
    frames = [cv2.addWeighted(bg, 1 - p, shown, p, 0) for p in weights]
    blend = dict(residual=0.01, easing=None, t_start_ms=0.0, t_end_ms=80.0, duration_ms=80.0)
    segment = dict(
        channels={"blend": blend}, notes=[], samples=[{"progress": p} for p in (0, 0.5, 1)]
    )
    measure_fade_endpoints(segment, frames, 12)
    opacity = segment["channels"]["opacity"]
    assert [opacity["from"], opacity["to"]] == [weights[0], weights[-1]]
    assert opacity["reference"] == "visible_endpoint_contrast" and opacity["estimated"]
    assert [s["opacity"] for s in segment["samples"]] == [weights[0], 0.5, weights[-1]]
    # A persistent surface changes its fill colour but keeps its opaque label.
    tint = shown.copy()
    tint[shown[:, :, 0] == 80] = 160
    segment["channels"].pop("opacity")
    measure_fade_endpoints(segment, [shown] * 4 + [tint] * 5, 12)
    assert "opacity" not in segment["channels"]


def concurrent(shared=False):
    frames = []
    for t in range(30):
        p = int(np.clip(t - 4, 0, 16))
        q = p if shared else -int(np.clip(t - 8, 0, 16))
        im = np.full((110, 160, 3), 25, np.uint8)
        surface(im, 20 + 2 * p, 12, "Sync")
        surface(im, 60 + 2 * q, 68, "Hold")
        frames.append(im)
    return frames


def test_overlapping_time_windows_keep_both_onsets_and_source_coordinates():
    frames = concurrent()
    parts = measure_independent_surfaces(frames, np.arange(30) * 20.0, (15, 20), 2.0, 12)
    left, right = [p["channels"]["translate"] for p in parts]
    assert left["delta"] == [64.0, 0.0] and right["delta"] == [-64.0, 0.0]
    assert right["t_start_ms"] - left["t_start_ms"] == 80.0
    assert left["from"] == [138.0, 90.0]
    assert (
        measure_independent_surfaces(concurrent(True), np.arange(30) * 20.0, (0, 0), 1.0, 12)
        is None
    )


@pytest.mark.parametrize("bounce", [False, True])
def test_crossing_needs_evidence_that_the_visible_row_passed_the_midpoint(bounce):
    frames = []
    for t in range(35):
        p = int(np.clip(t - 4, 0, 24))
        if bounce:
            p = min(p, 24 - p)
        im = np.full((115, 104, 3), 25, np.uint8)
        surface(im, 18, 16 + 2 * p, "Row")
        surface(im, 18, 64 - 2 * p, "Row")
        frames.append(im)
    parts = measure_independent_surfaces(frames, np.arange(35) * 20.0, (0, 0), 1.0, 12)
    if bounce:
        assert parts is None
    else:
        moves = [p["channels"]["translate"] for p in parts]
        assert [m["delta"] for m in moves] == [[0.0, 48.0], [0.0, -48.0]]
        assert all(m["identity"] == "inferred_at_occlusion" for m in moves)
