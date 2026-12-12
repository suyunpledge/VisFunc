"""Bounded detector-free contour, texture and motion measurements on decoded evidence frames."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import cv2
import numpy as np
from PIL import Image

from .optical_flow import track_backwards
from .raster import RasterFunction

MAX_FRAMES = 12
MAX_PARTS = 24
LONG_SIDE = 320


@contextmanager
def _composite(raster: RasterFunction) -> Iterator[Image.Image]:
    """Flatten hidden RGB once, before any independent downsampling."""
    with raster.to_image() as image, image.getchannel("A") as alpha:
        if alpha.getextrema() == (255, 255):
            with image.convert("RGB") as opaque:
                yield opaque
        else:
            with Image.new("RGB", image.size, (127, 127, 127)) as matte:
                matte.paste(image, mask=alpha)
                yield matte


def _resize(matte: Image.Image, long_side: int, *, area_average: bool = False) -> np.ndarray:
    scale = min(1.0, long_side / max(matte.size))
    if scale == 1.0:
        return np.array(matte)
    size = (max(1, round(matte.width * scale)), max(1, round(matte.height * scale)))
    if area_average:
        return cv2.resize(np.asarray(matte), size, interpolation=cv2.INTER_AREA)
    with matte.resize(size, Image.Resampling.BOX) as small:
        return np.array(small)


def _working_rgb(
    raster: RasterFunction, long_side: int = LONG_SIDE, *, area_average: bool = False
) -> np.ndarray:
    with _composite(raster) as matte:
        return _resize(matte, long_side, area_average=area_average)


def _working_scales(raster: RasterFunction, *, detail: bool, micro: bool) -> list[np.ndarray]:
    """Build requested levels from the original matte, never from a smaller level."""
    with _composite(raster) as matte:
        levels = [_resize(matte, LONG_SIDE)]
        if detail:
            levels.append(
                levels[-1] if max(matte.size) <= LONG_SIDE else _resize(matte, LONG_SIDE * 2)
            )
        if micro:
            levels.append(
                levels[-1]
                if max(matte.size) <= LONG_SIDE * 2
                else _resize(matte, LONG_SIDE * 4, area_average=True)
            )
        return levels


def _texture(rgb, gray, edges, nx, ny):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = ((angle + 22.5) // 45).astype(np.uint8) % 4
    h, w = gray.shape
    cells = []
    for row in range(ny):
        for col in range(nx):
            area = np.s_[row * h // ny : (row + 1) * h // ny, col * w // nx : (col + 1) * w // nx]
            hist = np.bincount(bins[area].ravel(), weights=magnitude[area].ravel(), minlength=4)
            hist = np.rint(100 * hist / max(1, hist.sum())).astype(int).tolist()
            cells.append(
                [
                    bytes(rgb[area].mean(axis=(0, 1)).round().astype(np.uint8)).hex(),
                    round(float(gray[area].std())),
                    round(100 * float((edges[area] > 0).mean())),
                    *hist,
                ]
            )
    return cells


def _contours(gray, edges, nx, ny):
    h, w = gray.shape
    raw, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    strength = cv2.cornerMinEigenVal(gray, 3)
    per_tile: dict[int, list[np.ndarray]] = {}
    kept = []
    for c in sorted(raw, key=lambda v: cv2.arcLength(v, True), reverse=True):
        length = cv2.arcLength(c, True)
        if length < max(9, 0.05 * max(w, h)):
            break
        points = c[:, 0, :]
        anchor = points[np.argmax(strength[points[:, 1], points[:, 0]])]
        x, y = map(int, anchor)
        tile = (((y + 1) * ny - 1) // h) * nx + ((x + 1) * nx - 1) // w
        # Thin doubled Canny boundaries and allow small details away from the longest edges.
        if any(np.linalg.norm(anchor - p) < 5 for p in per_tile.get(tile, [])):
            continue
        if len(per_tile.get(tile, [])) >= 3:
            continue
        eps = max(1.2, 0.007 * length)
        poly = cv2.approxPolyDP(c, eps, True)
        while len(poly) > 12:
            eps *= 1.4
            poly = cv2.approxPolyDP(c, eps, True)
        if len(poly) < 2:
            continue
        per_tile.setdefault(tile, []).append(anchor)
        kept.append((tile, len(per_tile[tile]), poly[:, 0, :], anchor))
    kept.sort(key=lambda v: v[1])  # First fragment from each tile before its second.
    return kept[:MAX_PARTS]


def compile_parts(
    samples: Iterable[tuple[int, float, RasterFunction]],
    *,
    group_motion: bool = False,
    identity_motion: bool = False,
    detail_motion: bool = False,
    reappearance_motion: bool = False,
    foreground_motion: bool = False,
    micro_motion: bool = False,
) -> dict:
    """Consume ordered (source index, timestamp in ms, decoded raster) without semantic inputs."""
    # Each wire version includes all measurements of the previous versions.
    modes = (
        group_motion,
        identity_motion,
        detail_motion,
        reappearance_motion,
        foreground_motion,
        micro_motion,
    )
    version = max((v for v, enabled in enumerate(modes, 2) if enabled), default=1)
    group_motion, identity_motion, detail_motion = version >= 2, version >= 3, version >= 4
    reappearance_motion, foreground_motion = version >= 5, version >= 6
    times: list[list[int | float]] = []
    grays = []
    colors = []
    fine = []
    micro_frames = []
    size = None
    for index, t, raster in samples:
        if (
            len(times) >= MAX_FRAMES
            or type(index) is not int
            or index < 0
            or type(t) not in (int, float)
            or not math.isfinite(t)
            or t < 0
            or (times and (index <= times[-1][0] or t <= times[-1][1]))
        ):
            raise ValueError("require at most 12 frames with increasing indices and timestamps")
        if size is not None and size != (raster.width, raster.height):
            raise ValueError("evidence dimensions changed")
        size = (raster.width, raster.height)
        levels = _working_scales(raster, detail=detail_motion, micro=micro_motion)
        rgb = levels[0]
        if detail_motion:
            fine.append(levels[1])
        if micro_motion:
            micro_frames.append(levels[2])
        if group_motion:
            colors.append(rgb)
        grays.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        times.append([index, t])
    if not times:
        raise ValueError("at least one pixel evidence frame is required")
    gray = grays[-1]
    h, w = gray.shape
    nx, ny = min(8, w), min(6, h)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 95)
    scale = np.array([1000 / w, 1000 / h])
    groups = []
    if group_motion:
        from .motion_groups import measure_groups

        timestamps = [t for _, t in times]
        args = (colors, grays, timestamps, edges, nx, ny, MAX_PARTS)
        if foreground_motion:
            from .foreground_motion import foreground_groups

            curves, path, shifts, groups, checks, region_rgb, islands = foreground_groups(
                colors,
                grays,
                fine,
                timestamps,
                edges,
                nx,
                ny,
                MAX_PARTS,
                micro_frames=micro_frames or None,
            )
        elif reappearance_motion:
            from .reappearance import reappearance_groups

            curves, path, shifts, groups, checks, region_rgb = reappearance_groups(
                colors, grays, fine, timestamps, nx, ny, MAX_PARTS
            )
            islands = list(range(len(curves)))
        elif identity_motion:
            from .identity_motion import identity_groups

            curves, path, shifts, groups, islands = identity_groups(*args, fine=fine or None)
        else:
            curves, path, shifts, groups = measure_groups(*args)
        if detail_motion:
            fh, fw = fine[-1].shape[:2]
            if not reappearance_motion:
                ratio = np.array([fw / w, fh / h])
                # Pixel centres in the two resampled rasters need the half-pixel offset.
                curves = [(t, n, (poly + 0.5) * ratio - 0.5, p) for t, n, poly, p in curves]
                path = (path + 0.5) * ratio - 0.5
                shifts = shifts * ratio
            h, w = fh, fw
            scale = np.array([1000 / w, 1000 / h])
        common = [
            np.rint(shift * scale).astype(int).tolist() if np.isfinite(shift).all() else None
            for shift in shifts
        ]
    else:
        curves = _contours(gray, edges, nx, ny) if min(w, h) >= 4 else []
        anchors = np.asarray([c[3] for c in curves], np.float32).reshape(-1, 2)
        # Distributed texture corners give a separate estimate of common image translation.
        ref = (
            cv2.goodFeaturesToTrack(gray, maxCorners=128, qualityLevel=0.02, minDistance=8)
            if (len(times) > 1 and min(w, h) >= 8)
            else None
        )
        points = anchors if ref is None else np.concatenate([anchors, ref[:, 0]], axis=0)
        path = track_backwards(grays, points)
        common = []
        for a, b in zip(path[:-1, len(curves) :], path[1:, len(curves) :], strict=True):
            valid = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
            common.append(
                np.rint(np.median(b[valid] - a[valid], axis=0) * scale).astype(int).tolist()
                if valid.sum() >= 8
                else None
            )
    parts = []
    for j, (tile, _, poly, _) in enumerate(curves):
        trajectory = [
            np.rint(p * scale).astype(int).tolist() if np.isfinite(p).all() else None
            for p in path[:, j]
        ]
        parts.append(
            dict(
                cell=tile,
                poly=np.rint(poly * scale).astype(int).tolist(),
                anchor=trajectory[-1],
                earlier_xy=trajectory[:-1],
            )
        )
    return dict(
        version=f"svsg.contour-texture-motion/{version}",
        **({"bridge_checks": checks, "region_rgb": region_rgb} if reappearance_motion else {}),
        **({"co_motion": groups} if group_motion else {}),
        **({"island_parts": islands} if identity_motion else {}),
        source_size=size,
        analysis_size=[w, h],
        samples=times,
        xy_scale=1000,
        grid=[nx, ny],
        texture_fields=[
            "mean_rgb_hex",
            "luma_sd",
            "edge_pct",
            "gradient_0_pct",
            "gradient_45_pct",
            "gradient_90_pct",
            "gradient_135_pct",
        ],
        texture_cells=_texture(rgb, gray, edges, nx, ny),
        common_step_xy=common,
        parts=parts,
    )
