import cv2
import numpy as np

from svsg.image_functions.motion_groups import _repair_trails, _unique_peak, co_motion_groups
from svsg.image_functions.parts import compile_parts
from svsg.image_functions.raster import RasterFunction


def scene_pair():
    rng = np.random.default_rng(517)
    first, other = [rng.integers(25, 245, (25, 25, 3), dtype=np.uint8) for _ in range(2)]
    frames = []
    for i in range(6):
        image = np.full((76, 110, 3), 90, np.uint8)
        # A second, differently textured actor remains visible near the predicted location.
        image[25:50, 55 - 2 * i : 80 - 2 * i] = other
        if i != 2:
            image[25:50, 14 + 2 * i : 39 + 2 * i] = first
        frames.append(image)
    return frames


def test_gap_relinks_unique_texture_with_neighbour_support_without_filling_hole():
    rgb = scene_pair()
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]
    points = np.float32([[33, 33], [41, 40]])
    trail = _repair_trails(rgb, gray, points, list(range(0, 480, 80)))
    assert not np.isfinite(trail[2]).any()
    np.testing.assert_allclose(trail[0], points - [10, 0], atol=1)
    assert np.isfinite(trail[[0, 1, 3, 4, 5]]).all()
    solo = _repair_trails(rgb, gray, points[:1], list(range(0, 480, 80)))
    assert np.isnan(solo[:3]).all()
    delayed = _repair_trails(rgb, gray, points, [0, 80, 160, 960, 1040, 1120])
    assert np.isnan(delayed[:3]).all()


def test_ambiguous_clothing_matches_abstain():
    rng = np.random.default_rng(91)
    patch = rng.integers(10, 240, (11, 11, 3), dtype=np.uint8)
    image = np.full((50, 80, 3), 80, np.uint8)
    image[15:26, 20:31] = patch
    image[15:26, 40:51] = patch
    assert _unique_peak(image, patch, [35, 20], 20) is None
    assert _unique_peak(image, patch, [-30, 20], 8) is None


def test_co_motion_requires_every_pair_and_compensated_motion():
    end = np.float32([[20, 20], [29, 22], [38, 22], [23, 28], [20, 40]])
    velocities = np.float32([[4, 0], [4, 0], [4, 0], [-4, 0], [0, 0]])
    path = np.stack([end + (i - 3) * velocities for i in range(4)])
    groups = co_motion_groups(path, np.diff(path, axis=0), 90)
    assert groups == [[1, 2]]
    assert not co_motion_groups(path, np.zeros_like(np.diff(path, axis=0)), 90)


def test_grouped_protocol_bounds_and_references():
    rasters = []
    for i, f in enumerate(scene_pair()):
        rgba = cv2.cvtColor(f, cv2.COLOR_RGB2RGBA)
        rasters.append((i, i * 80, RasterFunction(f.shape[1], f.shape[0], rgba.tobytes())))
    result = compile_parts(rasters, group_motion=True)
    assert result["version"].endswith("/2")
    assert len(result["parts"]) <= 24
    assert result["co_motion"]
    indices = [j for g in result["co_motion"] for j in g]
    assert len(indices) == len(set(indices)) and max(indices) < len(result["parts"])
    blank = RasterFunction(1, 1, bytes(4))
    assert compile_parts([(0, 0, blank)], group_motion=True)["parts"] == []
