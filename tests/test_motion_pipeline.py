"""Guard numerical equivalence of the shared matte and sparse correspondence pipeline."""

import cv2
import numpy as np
import pytest
from PIL import Image

from svsg.image_functions import parts, reappearance
from svsg.image_functions.raster import RasterFunction
from svsg.image_functions.reappearance import FrameRegions


@pytest.mark.parametrize("width", [17, 320, 321, 640, 641, 1281])
@pytest.mark.parametrize("opaque", [True, False])
def test_pyramid_uses_one_source_matte_and_preserves_pixels(width, opaque, monkeypatch):
    height = width // 3 + 1
    pixels = np.random.default_rng(width).integers(0, 256, (height, width, 4), dtype=np.uint8)
    if opaque:
        pixels[..., 3] = 255
    raster = RasterFunction(width, height, pixels.tobytes())
    original = RasterFunction.to_image
    calls = []

    def counted(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(RasterFunction, "to_image", counted)
    actual = parts._working_scales(raster, detail=True, micro=True)
    assert calls == [raster]
    with original(raster) as source, Image.new("RGB", source.size, (127, 127, 127)) as matte:
        matte.paste(source, mask=source.getchannel("A"))
        for level, limit in zip(actual, (320, 640, 1280), strict=True):
            scale = min(1, limit / width)
            size = (round(width * scale), round(height * scale))
            if limit == 1280 and scale < 1:
                expected = cv2.resize(np.asarray(matte), size, interpolation=cv2.INTER_AREA)
            else:
                expected = np.array(matte.resize(size, Image.Resampling.BOX))
            np.testing.assert_array_equal(level, expected)


def _bank(points, rng):
    n = len(points)
    return FrameRegions(
        np.asarray(points, np.float32).reshape(-1, 2),
        rng.uniform(0, 0.55, (n, 7)).astype(np.float32),
        rng.uniform(0, 0.6, (n, 8)).astype(np.float32),
        [],
        np.zeros(n),
        rng.uniform(0, 6, n),
    )


@pytest.mark.parametrize("m,n", [(0, 8), (8, 0), (1, 1), (65, 121), (262, 199)])
def test_sparse_adjacency_matches_dense_competition(m, n, monkeypatch):
    rng = np.random.default_rng(742)
    a = _bank(rng.uniform(0, 180, (m, 2)), rng)
    b = _bank(rng.uniform(0, 180, (n, 2)), rng)
    forward, reverse = rng.uniform(-9, 9, (2, 90, 90, 2)).astype(np.float32)
    ratio = np.asarray([2.003, 2.01])
    left = reappearance._predict(a.points, forward, ratio)
    right = reappearance._predict(b.points, reverse, ratio)
    d = (
        np.linalg.norm(left[:, None] - b.points, axis=2)
        + np.linalg.norm(a.points[:, None] - right, axis=2)
    ) / 2
    shape, tex = reappearance._errors(a.shape, b.shape, a.texture, b.texture)
    expected = shape + tex + d / 9
    expected[(d > 22) | (tex > 2.6) | (shape > 1.5)] = np.inf
    expected[(b.back_error[None, :] > 4.5) & ((d > 2.5) | (tex > 0.7))] = np.inf

    compared = []
    compare = reappearance._appearance_errors

    def counted(sa, sb, ta, tb):
        compared.append(len(sa))
        return compare(sa, sb, ta, tb)

    monkeypatch.setattr(reappearance, "_appearance_errors", counted)
    actual = reappearance._adjacent_cost(a, b, forward, reverse, ratio)
    np.testing.assert_array_equal(actual, expected)
    assert sum(compared) == np.count_nonzero(d <= 22)
    if m > 64:
        assert sum(compared) < m * n / 4


def test_reachable_pairs_include_exact_boundary_and_occlusion_veto():
    rng = np.random.default_rng(3)
    a = _bank([(0, 0)], rng)
    b = _bank([(44, 0), (44.01, 0), (44, 0)], rng)
    for bank in (a, b):
        bank.shape.fill(0)
        bank.texture.fill(0)
    b.back_error[:] = [4.5, 0, 4.51]
    zero = np.zeros((1, 45, 2))
    reverse = zero.copy()
    reverse[..., 0] = -44
    costs = reappearance._adjacent_cost(a, b, zero, reverse, np.ones(2))
    np.testing.assert_array_equal(costs, [[22 / 9, np.inf, np.inf]])


def test_cropped_color_components_match_full_masks_with_holes_and_edges():
    codes = np.zeros((73, 103), np.int32)
    for i in range(18):
        x, y = 17 * (i % 6), 23 * (i // 6)
        codes[y : y + 18, x : x + 13] = i + 1
        codes[y + 5 : y + 11, x + 4 : x + 8] = 0
    codes[-1, -1] = 31  # too few supporting pixels
    codes[-7:, -8:] = 33
    codes[0, -1] = 99

    def collected(masks):
        return [
            (pixels.tolist(), *bbox)
            for mask, x, y in masks
            for pixels, *bbox in reappearance._components(mask, 255, origin=(x, y))
        ]

    full = (((codes == c).astype(np.uint8), 0, 0) for c in np.unique(codes))
    assert collected(reappearance._color_masks(codes)) == collected(full)


def test_motion_support_matches_edge_clipped_patches_with_missing_steps():
    from svsg.image_functions.identity_motion import _foreground_support

    rng = np.random.default_rng(801)
    moving = rng.integers(0, 2, (7, 19, 29), dtype=np.uint8)
    path = rng.uniform(0, [29, 19], (7, 70, 2))
    path[:, 0] = [0, 0]
    path[:, 1] = [28.8, 18.8]
    path[1:4, 2:40] = np.nan
    expected = []
    for track in path.transpose(1, 0, 2):
        votes = []
        for sample, mask in zip(track, moving, strict=True):
            if np.isfinite(sample).all():
                x, y = np.rint(sample).astype(int)
                votes.append(mask[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].mean())
        expected.append(np.mean(votes))
    np.testing.assert_allclose(_foreground_support(path, moving), expected, rtol=1e-14)


def test_annular_motion_matches_individual_medians_including_block_edges():
    from svsg.image_functions.small_motion import _neighbour_motion

    rng = np.random.default_rng(245)
    points = rng.uniform(0, 200, (264, 2)).astype(np.float32)
    points[:4] = [[0, 0], [8, 0], [0, 38], [0, 37.999]]
    vectors = rng.normal(0, 4, points.shape)
    expected = []
    for xy, vector in zip(points, vectors, strict=True):
        delta = points - xy
        d2 = np.einsum("ij,ij->i", delta, delta)
        ring = (d2 > 8**2) & (d2 < 38**2)
        local = np.median(vectors[ring], axis=0) if ring.sum() >= 4 else 0.0
        expected.append(min(5, np.linalg.norm(vector - local)))
    np.testing.assert_allclose(_neighbour_motion(points, vectors), expected, rtol=1e-14)
