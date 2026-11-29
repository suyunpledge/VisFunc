import cv2
import numpy as np

from bench.identity_occlusion_eval import episode_audit
from bench.motion_group_eval import compact
from svsg.image_functions.identity_motion import Islands, _reciprocal
from svsg.image_functions.parts import compile_parts
from svsg.image_functions.raster import RasterFunction


def test_occluded_colour_island_returns_to_same_actor():
    rng = np.random.default_rng(55)
    background = rng.integers(55, 110, (88, 140, 3), np.uint8)
    samples = []
    masks = []
    for i in range(7):
        image = background.copy()
        mask = np.zeros(image.shape[:2], np.uint16)
        x = 26 + i * 4
        if i not in (2, 3):
            image[25:60, x : x + 22] = [220, 54, 123]
            image[33:40, x + 5 : x + 12] = [96, 31, 38]
            mask[25:60, x : x + 22] = 2001
        # Similar scale and crossing movement; neighbouring actor has a distinct appearance.
        y = 82 - i * 4
        image[30:65, y : y + 19] = [35, 80, 210]
        mask[30:65, y : y + 19] = 2002
        h, w = mask.shape
        samples.append(
            (i, i * 100, RasterFunction(w, h, cv2.cvtColor(image, cv2.COLOR_RGB2RGBA).tobytes()))
        )
        masks.append(mask)
    part = compact(compile_parts(samples, identity_motion=True))
    assert part["island_parts"] and len(part["parts"]) <= 24
    stats = episode_audit(
        {"parts": part},
        masks,
        {"frame_ids": list(range(7)), "disappearances": [[2002, 2001, 1, 4]]},
    )
    assert stats["bridged"] == 1 and stats["adjacent_switches"] == 0


def test_appearance_tie_and_camera_only_motion():
    def bank(xs):
        feats = np.zeros((len(xs), 11), np.float32)
        feats[:, 8] = xs
        return Islands(np.zeros((1, 1), int), [], feats)

    assert _reciprocal(bank([20, 40]), bank([30]), 2, 200, [None, None]).tolist() == [-1]
    rng = np.random.default_rng(83)
    base = rng.integers(35, 195, (72, 108, 3), dtype=np.uint8)
    samples = []
    for i in range(5):
        image = np.roll(base, i, axis=1)
        samples.append(
            (i, 100 * i, RasterFunction(108, 72, cv2.cvtColor(image, cv2.COLOR_RGB2RGBA).tobytes()))
        )
    result = compile_parts(samples, identity_motion=True)
    assert result["co_motion"] == []
    assert (
        compile_parts([(0, 0, RasterFunction(1, 1, bytes(4)))], identity_motion=True)["parts"] == []
    )


def test_wrong_final_identity_does_not_get_credit_for_bridge():
    mask = np.zeros((8, 8), np.uint16)
    mask[1, 1] = 2001
    mask[4, 4] = 2002
    hidden = mask.copy()
    hidden[1, 1] = 0
    part = {
        "parts": [[0, [], [500, 500], [[125, 125], None, [125, 125]]]],
        "analysis_size": [8, 8],
        "xy_scale": 1000,
    }
    result = episode_audit(
        {"parts": part},
        [mask, hidden, mask, mask],
        {"frame_ids": [0, 1, 2, 3], "disappearances": [[2002, 2001, 0, 2]]},
    )
    assert (
        result["endpoint_bridges"] == 1
        and result["bridged"] == 0
        and result["adjacent_switches"] == 1
    )


def test_verified_gap_keeps_a_slot_against_faster_continuous_clutter():
    from svsg.image_functions.small_motion import export_order

    count = 40
    xy = np.array([[6 + 9 * (i % 10), 7 + 12 * (i // 10)] for i in range(count)], np.float32)
    path = np.broadcast_to(xy, (7, count, 2)).copy()
    path[3:6, 0] = np.nan
    residual = np.diff(path, axis=0)
    curves = [(i % 12, 0, [p], p) for i, p in enumerate(xy)]
    signal = np.full((60, 100), 100, np.float32)
    signal[7, 6] = 0
    result = export_order(curves, path, residual, [0] + [1] * (count - 1), signal, signal.shape, 24)
    assert len(set(result)) == 24 and 0 in result
    assert np.isnan(path[3:6, 0]).all()


def test_fine_pixel_coordinates_and_opaque_compositing():
    rng = np.random.default_rng(2006)
    image = rng.integers(50, 140, (80, 672, 4), np.uint8)
    image[:, :, 3] = 255
    r = RasterFunction(672, 80, image.tobytes())
    detail = compile_parts([(0, 0, r)], detail_motion=True)
    assert detail["analysis_size"] == [640, 76]
    assert detail["version"].endswith("/4")
    assert 0 < len(detail["parts"]) <= 24
    for part in detail["parts"]:
        assert part["earlier_xy"] == [] and all(0 <= v <= 1000 for v in part["anchor"])
    assert compile_parts([(0, 0, r)], identity_motion=True)["analysis_size"] == [320, 38]
    image[:, :, 3] = 0
    transparent = RasterFunction(672, 80, image.tobytes())
    assert not compile_parts([(0, 0, transparent)], detail_motion=True)["parts"]
    dot = RasterFunction(1, 1, bytes(4))
    assert not compile_parts([(0, 0, dot), (1, 100, dot)], detail_motion=True)["parts"]


def test_micro_match_recovers_unique_small_patch_and_rejects_identical_rival():
    from svsg.image_functions.small_motion import _extend_micro

    rng = np.random.default_rng(29)
    mark = rng.integers(0, 255, (5, 5, 3), np.uint8)
    left = np.full((52, 72, 3), 110, np.uint8)
    right = left.copy()
    left[21:26, 17:22] = right[21:26, 31:36] = mark
    path = np.array([[[np.nan, np.nan]], [[33, 23]]], np.float32)
    _extend_micro([left, right], path, [None], np.ones(2))
    assert path[0, 0].tolist() == [19, 23]
    left[21:26, 37:42] = mark
    path[0] = np.nan
    _extend_micro([left, right], path, [None], np.ones(2))
    assert np.isnan(path[0]).all()
