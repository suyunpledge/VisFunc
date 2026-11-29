"""Audit acquisition and selection separately, without calling a model or providing labels to it."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from bench import identity_occlusion_eval as trial
from bench import pure_parts_eval as base
from svsg.image_functions.identity_motion import _identity_pool, _legacy_order
from svsg.image_functions.parts import LONG_SIDE, MAX_PARTS, _working_rgb
from svsg.image_functions.small_motion import export_order


def audit_path(path, coarse_shape, shape, masks, case):
    size = np.array(shape[::-1])
    ratio = size / coarse_shape[::-1]
    coords = np.rint(((path + 0.5) * ratio - 0.5) * (1000 / size))
    parts = []
    for col in coords.transpose(1, 0, 2):
        xy = [p.astype(int).tolist() if np.isfinite(p).all() else None for p in col]
        parts.append([None, None, xy[-1], xy[:-1]])
    packet = {"parts": {"parts": parts, "xy_scale": 1000, "analysis_size": size.tolist()}}
    stats = trial.episode_audit(packet, masks, case)
    stats["anchors"] = len(parts)
    first = []
    for index, (_, ident, _, right) in enumerate(case["disappearances"]):
        t = case["frame_ids"].index(right)
        points = coords[t]
        points = points[np.isfinite(points[:, 0])]
        if any(base.mask_instance(p, masks[t], size, 1000) == ident for p in points):
            first.append(index)
    stats["at_first_reappearance"] = first
    return stats


def audit(data, plan, out):
    result = {}
    for key, case in plan["cases"].items():
        folder = data / plan.get("dataset", "kitti") / case["source"]
        images, fine, masks = [], [], []
        for i, ih, mh in zip(
            case["frame_ids"], case["image_sha256"], case["mask_sha256"], strict=True
        ):
            raw = (folder / f"{i:06d}.png").read_bytes()
            mask = (folder / f"{i:06d}.mask.png").read_bytes()
            if base.sha(raw) != ih or base.sha(mask) != mh:
                raise ValueError("input changed")
            raster = base.RasterFunction.from_image(raw)
            images.append(_working_rgb(raster))
            fine.append(_working_rgb(raster, LONG_SIDE * 2))
            masks.append(cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_UNCHANGED))
        grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
        shape = grays[-1].shape
        edges = cv2.Canny(cv2.GaussianBlur(grays[-1], (3, 3), 0), 40, 95)
        times = [t * plan.get("sample_ms", 100) for t in case["frame_ids"]]
        curves, path, _, residual, _, _, support, rank, _, novelty, n = _identity_pool(
            images, grays, times, edges, min(8, shape[1]), min(6, shape[0]), fine
        )
        # Legacy fragments are unchanged by measuring the additional high-resolution layer.
        fine_grid = fine[-1].shape[:2]
        legacy = _legacy_order(curves[:n], path[:, :n], rank[:n], MAX_PARTS)
        old_rank = _legacy_order(curves, path, rank, MAX_PARTS)
        improved = export_order(curves, path, residual, support, novelty, shape, MAX_PARTS)
        result[key] = {
            label: audit_path(subset, shape, grid, masks, case)
            for label, subset, grid in (
                ("legacy_pool", path[:, :n], shape),
                ("detail_pool", path, fine_grid),
                ("legacy_export", path[:, legacy], shape),
                ("detail_old_rank", path[:, old_rank], fine_grid),
                ("detail_export", path[:, improved], fine_grid),
            )
        }
    base.save(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "plan", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    audit(args.data, base.read(args.plan), args.output)
