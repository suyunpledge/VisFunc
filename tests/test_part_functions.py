"""Regression coverage for detector-free texture/contour anchors and missing observations."""

import json

import cv2
import numpy as np
import pytest

from svsg.image_functions.parts import compile_parts
from svsg.image_functions.raster import RasterFunction


def raster(rgb):
    rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
    h, w = rgb.shape[:2]
    return RasterFunction(w, h, rgba.tobytes())


def test_contours_reference_texture_and_recover_motion():
    rng = np.random.default_rng(31)
    rgb = rng.integers(0, 2, (72, 96, 3), dtype=np.uint8) * 255
    # Block texture supplies stable corners and connected boundaries.
    rgb = cv2.resize(rgb[::4, ::4], (96, 72), interpolation=cv2.INTER_NEAREST)
    frames = [(i, i * 120, raster(np.roll(rgb, 2 * i, axis=1))) for i in range(4)]
    result = compile_parts(frames)
    assert json.dumps(result, allow_nan=False) == json.dumps(compile_parts(frames), allow_nan=False)
    assert 0 < len(result["parts"]) <= 24 and len(result["texture_cells"]) == 48
    steps = np.asarray(result["common_step_xy"])
    np.testing.assert_allclose(steps[:, 0], 2 * 1000 / 96, atol=2)
    np.testing.assert_allclose(steps[:, 1], 0, atol=2)
    tracks = [part for part in result["parts"] if None not in part["earlier_xy"]]
    assert tracks
    for part in tracks:
        assert 0 <= part["cell"] < 48 and len(part["poly"]) <= 12
    dx = [p["anchor"][0] - p["earlier_xy"][0][0] for p in tracks]
    assert np.median(dx) == pytest.approx(6 * 1000 / 96, abs=3)


def test_disappearance_is_not_interpolated():
    rng = np.random.default_rng(59)
    r = raster(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8))
    flat = raster(np.zeros((96, 96, 3), np.uint8))
    result = compile_parts([(0, 0, r), (1, 100, flat), (2, 200, r)])
    assert result["parts"] and all(p["earlier_xy"] == [None, None] for p in result["parts"])
    assert result["common_step_xy"] == [None, None]


def test_transparency_is_composited_and_tiny_frames_supported():
    a = RasterFunction(1, 1, bytes([255, 0, 255, 0]))
    b = RasterFunction(1, 1, bytes([0, 255, 0, 0]))
    assert compile_parts([(1, 0, a)]) == compile_parts([(1, 0, b)])
    assert compile_parts([(1, 0, a)])["parts"] == []


def test_time_geometry_and_budget():
    r = RasterFunction(1, 1, bytes(4))
    big = RasterFunction(2, 1, bytes(8))
    for samples in [
        [],
        [(0, -1, r)],
        [(0, 0, r), (0, 5, r)],
        [(0, 8, r), (1, 6, r)],
        [(0, 0, r), (1, 5, big)],
        [(i, i, r) for i in range(13)],
    ]:
        with pytest.raises(ValueError):
            compile_parts(samples)
