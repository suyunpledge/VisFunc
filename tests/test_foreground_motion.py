import cv2
import numpy as np

from svsg.image_functions.foreground_motion import _allocate, _background_evidence, _continue_to_end
from svsg.image_functions.parts import compile_parts
from svsg.image_functions.raster import RasterFunction


def _samples(frames):
    return [
        (
            t,
            t * 100,
            RasterFunction(
                im.shape[1], im.shape[0], cv2.cvtColor(im, cv2.COLOR_RGB2RGBA).tobytes()
            ),
        )
        for t, im in enumerate(frames)
    ]


def test_registered_texture_agrees_but_moving_interior_ranks_above_it():
    rng = np.random.default_rng(38)
    bg = rng.integers(70, 140, (48, 80, 3), dtype=np.uint8)
    ims = []
    path = np.empty((5, 2, 2), np.float32)
    for t in range(5):
        im = bg.copy()
        x = 7 + 9 * t
        im[20:26, x : x + 6] = (230, 35, 45)
        ims.append(im)
        path[t] = [(66, 9), (x + 2, 23)]
    maps = _background_evidence(ims, [np.eye(2, 3)] * 4, np.ones(2))
    assert all(m[9, 66] == 0 for m in maps)
    assert _allocate(path, maps, 1, np.zeros(2, bool), (48, 80)) == [1]


def test_two_matching_returns_can_continue_only_when_observed_suffixes_agree():
    imgs = [np.full((32, 36, 3), 80, np.uint8) for _ in range(6)]
    p = np.array(
        [[[3, 10]], [[5, 10]], [[np.nan, np.nan]], [[9, 10]], [[11, 10]], [[np.nan, np.nan]]],
        np.float32,
    )
    tail = p.copy()
    tail[-1, 0] = [13, 10]
    observed = p.copy()
    assert _continue_to_end(observed, tail, np.array([True]), imgs) == {0: 0}
    assert np.isnan(observed[2]).all() and np.array_equal(observed[-1], tail[-1])
    competing = tail.copy()
    competing[-1, 0] = [23, 10]
    observed = p.copy()
    assert (
        _continue_to_end(
            observed, np.concatenate([tail, competing], axis=1), np.array([True]), imgs
        )
        == {}
    )
    assert np.isnan(observed[-1]).all()


def test_cut_removes_cross_scene_coordinates_and_checks():
    rng = np.random.default_rng(730)
    a, b = (rng.integers(0, 256, (48, 80, 3), dtype=np.uint8) for _ in range(2))
    out = compile_parts(_samples([a] * 4 + [b] * 4), foreground_motion=True)
    assert out["version"].endswith("/6") and 0 < len(out["parts"]) <= 24
    assert all(p["earlier_xy"][:4] == [None] * 4 for p in out["parts"])
    assert all(check[1] >= 4 for check in out["bridge_checks"])
    assert out["common_step_xy"][3] is None


def test_recovered_camera_matches_exported_step_and_tiny_inputs_are_valid():
    a = np.random.default_rng(44).integers(0, 256, (96, 144, 3), dtype=np.uint8)
    b = cv2.warpAffine(a, np.float32([[1, 0, 21], [0, 1, 0]]), (144, 96))
    result = compile_parts(_samples([a, b]), foreground_motion=True)
    assert abs(result["common_step_xy"][0][0] - 1000 * 21 / 144) < 3
    tiny = compile_parts(_samples([np.zeros((1, 12, 3), np.uint8)]), foreground_motion=True)
    assert tiny["parts"] == tiny["region_rgb"] == tiny["bridge_checks"] == []
