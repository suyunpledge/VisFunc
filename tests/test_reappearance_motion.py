import cv2
import numpy as np
import pytest

from svsg.image_functions.parts import compile_parts
from svsg.image_functions.raster import RasterFunction
from svsg.image_functions.reappearance import FrameRegions, Tracklet, _join


def _flanks(*, rival=False, gap_colour=210):
    # Two clean observations on both flanks, plus a wholly unobserved middle sample.
    positions = [[12], [14], [], [18], [20]]
    if rival:
        positions[3].append(18)
        positions[4].append(20)
    banks = []
    labs = []
    for xs in positions:
        pts = np.array([[x, 15] for x in xs], np.float32).reshape(-1, 2)
        n = len(pts)
        banks.append(
            FrameRegions(
                pts,
                np.tile([3.0, 0.2, 0.6, 0.25, 0.25, 0.25, 0.25], (n, 1)),
                np.tile([72.0, 103.0, 166.0, 0.1, 0.4, 0.3, 0.2, 20.0], (n, 1)),
                [],
                np.zeros(n),
                np.zeros(n),
            )
        )
        labs.append(np.full((32, 40, 3), [gap_colour, 103, 166], np.uint8))
    tracks = [Tracklet([(0, 0), (1, 0)]), Tracklet([(3, 0), (4, 0)])]
    if rival:
        tracks.append(Tracklet([(3, 1), (4, 1)]))
    return tracks, banks, [b.points for b in banks], [np.eye(3)] * 5, [0, 100, 200, 300, 400], labs


def test_bridge_needs_two_flanks_an_absence_and_unique_identity():
    good = list(_join(*_flanks()))
    assert len(good) == 1 and good[0].observations == [(0, 0), (1, 0), (3, 0), (4, 0)]
    assert good[0].checks == [[1, 3, 0, 0, 0.0]]
    assert all(not tr.checks for tr in _join(*_flanks(rival=True)))
    assert all(not tr.checks for tr in _join(*_flanks(gap_colour=72)))
    tracks, banks, xy, affine, times, labs = _flanks()
    tracks[-1].observations.pop()
    assert all(not tr.checks for tr in _join(tracks, banks, xy, affine, times, labs))


@pytest.mark.parametrize("evidence", ["shape", "texture", "motion"])
def test_inconsistent_flank_evidence_rejects_bridge(evidence):
    tracks, banks, xy, affine, times, labs = _flanks()
    for bank in banks[3:]:
        if evidence == "shape":
            bank.shape[:, 0] += 6
        elif evidence == "texture":
            bank.texture[:, 1] += 60
        else:
            bank.points[:, 0] += 55
    assert all(not tr.checks for tr in _join(tracks, banks, xy, affine, times, labs))


def test_transient_return_and_null_terminal_observation_are_serializable():
    import json

    rng = np.random.default_rng(4)
    background = rng.integers(110, 128, (96, 160, 3), dtype=np.uint8)
    samples = []
    for t in range(8):
        im = background.copy()
        if t not in (3, 4):
            x = 28 + 3 * t
            im[37:57, x : x + 13] = [181, 42, 65]
            im[40:44, x + 3 : x + 7] = [245, 152, 126]
        if t < 4:
            im[12:29, 101 - t : 111 - t] = [21, 58, 219]
        raster = RasterFunction(160, 96, cv2.cvtColor(im, cv2.COLOR_RGB2RGBA).tobytes())
        samples.append((t, t * 100, raster))
    out = compile_parts(samples, reappearance_motion=True)
    assert json.loads(json.dumps(out))["version"].endswith("/5")
    assert len(out["region_rgb"]) == len(out["parts"]) <= 24
    assert any(
        p["anchor"] is None and any(x is not None for x in p["earlier_xy"]) and p["poly"]
        for p in out["parts"]
    )
    assert all(out["parts"][k]["anchor"] is not None for g in out["co_motion"] for k in g)
    matches = []
    for k, lo, hi, *_ in out["bridge_checks"]:
        seq = out["parts"][k]["earlier_xy"] + [out["parts"][k]["anchor"]]
        if lo <= 2 and hi >= 5 and seq[3:5] == [None, None] and seq[7] is not None:
            # After the return, the observation remains on the red object.
            x, y = seq[7]
            if 49 <= x * 160 / 1000 < 62 and 37 <= y * 96 / 1000 < 57:
                matches.append(k)
    assert matches
    # The first reappearing sample has its own measured point even if the stricter
    # identity link is only established one sample later.
    first_returns = [p["earlier_xy"][5] for p in out["parts"]]
    assert any(
        xy is not None and 43 <= xy[0] * 160 / 1000 < 56 and 37 <= xy[1] * 96 / 1000 < 57
        for xy in first_returns
    )
    old = compile_parts(samples, detail_motion=True)
    assert old["version"].endswith("/4") and "bridge_checks" not in old
    assert all(p["anchor"] is not None for p in old["parts"])


def test_tiny_transparent_input_has_no_invented_tracks():
    dot = RasterFunction(1, 1, bytes(4))
    result = compile_parts([(0, 0, dot), (1, 100, dot)], reappearance_motion=True)
    assert result["parts"] == [] and result["bridge_checks"] == []


def test_twelve_samples_and_fully_transparent_single_frame():
    rng = np.random.default_rng(391)
    for width, height in ((1, 22), (25, 4), (31, 25)):
        rgba = rng.integers(0, 256, (height, width, 4), np.uint8)
        rgba[:, :, 3] = 0
        raster = RasterFunction(width, height, rgba.tobytes())
        result = compile_parts([(0, 0, raster)], reappearance_motion=True)
        assert result["parts"] == result["region_rgb"] == result["co_motion"] == []
    dot = RasterFunction(1, 1, bytes(4))
    samples = [(i, i * 100, dot) for i in range(13)]
    result = compile_parts(samples[:12], reappearance_motion=True)
    assert len(result["samples"]) == 12 and not result["parts"]
    with pytest.raises(ValueError, match="at most 12"):
        compile_parts(samples, reappearance_motion=True)
