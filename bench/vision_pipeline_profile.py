"""Deterministic offline workload for the seven contour protocols and raster preparation."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import PIL

from svsg.image_functions import parts
from svsg.image_functions.raster import RasterFunction

MODES = (
    None,
    "group_motion",
    "identity_motion",
    "detail_motion",
    "reappearance_motion",
    "foreground_motion",
    "micro_motion",
)


def samples(width, height, alpha, count):
    rng = np.random.default_rng(92914)
    base = rng.integers(10, 235, (27, 48, 4), dtype=np.uint8)
    if not alpha:
        base[:, :, 3] = 255
    frame = cv2.resize(base, (width, height), interpolation=cv2.INTER_NEAREST)
    result = []
    for i in range(count):
        layer = np.roll(frame, max(1, width // 140) * i, axis=1)
        x = width * (i + 2) // 12
        layer[height // 3 : height // 2, x : x + width // 8] = (253, 189, 41, 255)
        result.append((i, 100 * i, RasterFunction(width, height, layer.tobytes())))
    return result


def digest(result):
    return hashlib.sha256(
        json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def load_baseline(root: Path):
    """Load only the baseline motion modules, sharing inputs and dependencies."""
    source = root / "svsg/image_functions/__init__.py"
    if not source.is_file():
        raise ValueError(f"no baseline package in {root}")
    name = "_baseline_image_functions"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(source)
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return importlib.import_module(f"{name}.parts")


def compile_one(module, frames, mode):
    cv2.setRNGSeed(731)
    return module.compile_parts(frames, **({mode: True} if mode else {}))


def paired_times(encoders, frames, mode, repeats):
    # Warm both encoders. Alternate first runner to reduce thermal/ordering bias.
    times = {name: [] for name in encoders}
    hashes = {name: digest(compile_one(module, frames, mode)) for name, module in encoders.items()}
    order = list(encoders)
    for _ in range(repeats):
        for name in order:
            start = time.perf_counter()
            result = compile_one(encoders[name], frames, mode)
            times[name].append(round(1000 * (time.perf_counter() - start), 3))
            if digest(result) != hashes[name]:
                raise RuntimeError(f"non-reproducible {mode} output from {name}")
        order.reverse()
    return hashes, {
        name: {"median_ms": statistics.median(values), "samples_ms": values}
        for name, values in times.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--compare-with", type=Path, help="root of a trusted baseline checkout")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    cv2.setNumThreads(1)
    encoders = {}
    if args.compare_with:
        encoders["before"] = load_baseline(args.compare_with)
    encoders["after"] = parts
    hashes = {}
    for width, height, alpha, n in [
        (47, 32, True, 1),
        (256, 144, False, 5),
        (641, 359, True, 4),
        (1281, 721, False, 4),
    ]:
        frames = samples(width, height, alpha, n)
        for i, mode in enumerate(MODES, 1):
            key = f"{width}x{height}-v{i}"
            hashes[key] = {
                name: digest(compile_one(module, frames, mode)) for name, module in encoders.items()
            }
    times = {}
    for alpha in (False, True):
        frames = samples(1920, 1080, alpha, 4)
        for mode in ("detail_motion", "micro_motion"):
            key = f"1920x1080-{mode}-alpha-{alpha}"
            hashes[key], times[key] = paired_times(encoders, frames, mode, args.repeats)
    mismatches = [k for k, values in hashes.items() if len(set(values.values())) > 1]
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "system": platform.system(),
                "cv2": cv2.__version__,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
                "hashes": hashes,
                "mismatches": mismatches,
                "timings": times,
            },
            indent=2,
        )
    )
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
