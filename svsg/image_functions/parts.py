"""Bounded detector-free contour, texture and motion measurements on decoded evidence frames."""

from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np

from .raster import RasterFunction

MAX_FRAMES = 12
MAX_PARTS = 24
LONG_SIDE = 320


def _working_rgb(
    raster: RasterFunction, long_side: int = LONG_SIDE, *, area_average: bool = False
) -> np.ndarray:
    scale = min(1.0, long_side / max(raster.height, raster.width))
    size = (max(1, round(raster.width * scale)), max(1, round(raster.height * scale)))
    # Composite before shrinking so invisible RGB cannot create edges or texture.
    with raster.to_image() as image:
        from PIL import Image

        with Image.new("RGB", image.size, (127, 127, 127)) as matte, image.getchannel("A") as alpha:
            matte.paste(image, mask=alpha)
            if area_average and size != image.size:
                return cv2.resize(np.asarray(matte), size, interpolation=cv2.INTER_AREA)
            with matte.resize(size, Image.Resampling.BOX) as small:
                return np.array(small)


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


def _trail(grays, anchors):
    """Track final-frame anchors backwards. Once lost, their earlier observations stay missing."""
    h, w = grays[-1].shape
    shape = (len(grays), len(anchors), 2)
    history = np.full(shape, np.nan, dtype=np.float32)
    history[-1] = anchors
    for i in range(len(grays) - 1, 0, -1):
        valid = np.where(np.isfinite(history[i, :, 0]))[0]
        if valid.size == 0:
            break
        a = history[i, valid].reshape(-1, 1, 2)
        b, ok, err = cv2.calcOpticalFlowPyrLK(
            grays[i], grays[i - 1], a, np.empty_like(a), winSize=(15, 15), maxLevel=2
        )
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(
            grays[i - 1], grays[i], b, np.empty_like(b), winSize=(15, 15), maxLevel=2
        )
        b = b[:, 0]
        trusted = (ok.ravel() > 0) & (ok2.ravel() > 0) & (err.ravel() <= 22)
        trusted &= np.linalg.norm(back[:, 0] - a[:, 0], axis=1) <= 1.25
        trusted &= (b[:, 0] >= 0) & (b[:, 0] < w) & (b[:, 1] >= 0) & (b[:, 1] < h)
        history[i - 1, valid[trusted]] = b[trusted]
    return history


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
    foreground_motion = foreground_motion or micro_motion
    reappearance_motion = reappearance_motion or foreground_motion
    detail_motion = detail_motion or reappearance_motion
    identity_motion = identity_motion or detail_motion
    group_motion = group_motion or identity_motion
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
        rgb = _working_rgb(raster)
        if detail_motion:
            fine.append(
                rgb
                if max(raster.width, raster.height) <= LONG_SIDE
                else _working_rgb(raster, LONG_SIDE * 2)
            )
        if micro_motion:
            micro_frames.append(
                fine[-1]
                if max(size) <= LONG_SIDE * 2
                else _working_rgb(raster, LONG_SIDE * 4, area_average=True)
            )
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

        args = (colors, grays, [t for _, t in times], edges, nx, ny, MAX_PARTS)
        if foreground_motion:
            from .foreground_motion import foreground_groups

            curves, path, shifts, groups, checks, region_rgb, islands = foreground_groups(
                colors,
                grays,
                fine,
                [t for _, t in times],
                edges,
                nx,
                ny,
                MAX_PARTS,
                micro_frames=micro_frames or None,
            )
        elif reappearance_motion:
            from .reappearance import reappearance_groups

            curves, path, shifts, groups, checks, region_rgb = reappearance_groups(
                colors, grays, fine, [t for _, t in times], nx, ny, MAX_PARTS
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
        path = _trail(grays, points)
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
        version="svsg.contour-texture-motion/7"
        if micro_motion
        else "svsg.contour-texture-motion/6"
        if foreground_motion
        else "svsg.contour-texture-motion/5"
        if reappearance_motion
        else "svsg.contour-texture-motion/4"
        if detail_motion
        else "svsg.contour-texture-motion/3"
        if identity_motion
        else "svsg.contour-texture-motion/2"
        if group_motion
        else "svsg.contour-texture-motion/1",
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
