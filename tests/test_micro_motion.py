import cv2
import numpy as np

from svsg.image_functions.foreground_motion import _allocate
from svsg.image_functions.micro_motion import ReturnEvidence, _ridge_points, measure_returns
from svsg.image_functions.parts import compile_parts
from svsg.image_functions.raster import RasterFunction


def test_micro_ridges_measure_a_tiny_return_without_bridging_through_the_occluder():
    image = np.full((72, 112, 3), 100, np.uint8)
    exposed = image.copy()
    exposed[29:32, 61:64] = [197, 31, 43]
    frames = [exposed, image, exposed, exposed]
    assert not len(_ridge_points(image))
    rgb = [cv2.resize(im, (56, 36), interpolation=cv2.INTER_AREA) for im in frames]
    maps = [np.full((36, 56), 25, np.float32)] * 4
    path, evidence = measure_returns(
        frames, rgb, maps, [np.eye(2, 3)] * 3, np.ones(2), np.empty((4, 0, 2), np.float32)
    )
    born = np.flatnonzero(evidence.onset == 2)
    assert np.linalg.norm(path[2, born] - [30.75, 14.75], axis=1).min() < 1.5
    assert not np.isfinite(path[:2, born]).any()
    for row in path[:, :, 0].T:
        seen = np.flatnonzero(np.isfinite(row))
        assert (np.diff(seen) == 1).all()


def test_corroborated_first_observation_survives_without_a_final_anchor():
    original = np.array([(8 + 11 * x, 8 + 11 * y) for y in range(4) for x in range(6)])
    baseline = np.tile(original.astype(np.float32), (4, 1, 1))
    # Coincident scale maxima describe only one pixel on the isolated distractor.
    cluster = [(85 + x, 46 + y) for x in range(4) for y in range(4)]
    extra = np.full((4, len(cluster) + 6, 2), np.nan, np.float32)
    extra[2] = [*cluster, *([(94, 12)] * 6)]
    rows = np.concatenate((baseline, extra), axis=1)
    evidence = ReturnEvidence(
        len(original),
        np.r_[np.zeros(24, int), np.full(extra.shape[1], 2)],
        np.r_[np.zeros(24), np.ones(len(cluster)), np.full(6, 1.3)].astype(np.float32),
    )
    maps = [np.full((64, 104), 12, np.float32)] * 4
    chosen = _allocate(
        rows,
        maps,
        24,
        np.zeros(24, bool),
        maps[0].shape,
        (np.zeros(24), np.zeros(24)),
        micro=evidence,
    )
    assert len(chosen) == len(set(chosen)) == 24
    selected = [k for k in chosen if k >= len(original)]
    assert len(selected) == 1 and selected[0] < 24 + len(cluster)
    assert np.isfinite(rows[2, selected]).all() and np.isnan(rows[-1, selected]).all()


def test_micro_protocol_matches_foreground_layout_on_still_and_cut():
    rng = np.random.default_rng(8601)
    a, b = (rng.integers(0, 256, (48, 80, 3), np.uint8) for _ in range(2))
    frames = [a] * 3 + [b] * 3
    samples = [
        (t, t * 100, RasterFunction(80, 48, cv2.cvtColor(im, cv2.COLOR_RGB2RGBA).tobytes()))
        for t, im in enumerate(frames)
    ]
    v6 = compile_parts(samples, foreground_motion=True)
    v7 = compile_parts(samples, micro_motion=True)
    assert v7.keys() == v6.keys() and v7["version"].endswith("/7")
    assert v6["version"].endswith("/6") and len(v7["parts"]) <= 24
    assert all(p["earlier_xy"][:3] == [None] * 3 for p in v7["parts"])
    assert all(c[1] >= 3 for c in v7["bridge_checks"])
    still = compile_parts(samples[:1], micro_motion=True)
    assert all(part["earlier_xy"] == [] for part in still["parts"])


def test_return_ranking_keeps_complete_original_and_allows_one_frame_crossings():
    original = np.array([(8 + 12 * x, 8) for x in range(24)], np.float32)
    baseline = np.tile(original, (8, 1, 1))
    maps = [np.full((64, 312), 20, np.float32)] * 8
    checked = np.zeros(24, bool)
    old_order = _allocate(baseline, maps, 24, checked, maps[0].shape)
    # This original enters only at backfill unless a redundant suffix promotes it.
    tail = old_order[-2]
    extra = np.full((8, 2, 2), np.nan, np.float32)
    extra[4:, 0] = original[tail] + [0.8, 0]
    cross = old_order[0]
    extra[3:, 1] = original[cross] + np.array([(0, j * 6) for j in range(5)])
    rows = np.concatenate((baseline, extra), axis=1)
    evidence = ReturnEvidence(24, np.r_[np.zeros(24, int), 4, 3], np.r_[np.zeros(24), 1.0, 0.9])
    chosen = _allocate(rows, maps, 24, checked, maps[0].shape, micro=evidence)
    assert len(set(chosen)) == 24
    assert tail in chosen and 24 not in chosen
    assert cross in chosen and 25 in chosen
