"""Compare two reference-update kernels on the actual settled masks from MotionSpec scan."""

import argparse
import hashlib
import importlib.util
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np
from motionspec import segment
from motionspec.frames import FrameSource


def collect(path, end_ms):
    original = cv2.copyTo
    pairs = []
    # The first reference update is made after LAG earlier frames have accumulated.
    index = segment.LAG

    def sample(src, mask, dst):
        nonlocal index
        if index % 11 == 0:
            pairs.append((dst.copy(), src.copy(), mask.astype(bool)))
        index += 1
        return original(src, mask, dst)

    with patch.object(cv2, "copyTo", sample):
        segment.scan(FrameSource(path, end_ms=end_ms))
    return pairs


def compare(path, seconds):
    pairs = collect(path, seconds * 1000)
    assert pairs
    times = {"numpy": [], "opencv": []}
    coverage = []
    for source, current, mask in pairs:
        coverage.append(float(mask.mean()))
        for i in range(7):
            outputs = {}
            for method in ("numpy", "opencv") if i % 2 == 0 else ("opencv", "numpy"):
                dst = source.copy()
                start = perf_counter_ns()
                if method == "numpy":
                    dst[mask] = current[mask]
                else:
                    cv2.copyTo(current, mask.view(np.uint8), dst)
                elapsed = (perf_counter_ns() - start) / 1e6
                if i:
                    times[method].append(elapsed)
                outputs[method] = dst
            assert np.array_equal(outputs["numpy"], outputs["opencv"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        file=path.name,
        sha256=digest,
        sample_masks=len(pairs),
        equal_pairs=len(pairs) * 7,
        timed_pairs=len(pairs) * 6,
        mean_mask_fraction=float(np.mean(coverage)),
        p50_ms={k: float(np.median(v)) for k, v in times.items()},
    )


def load_candidate(path):
    # Load a trusted local copy of segment.py under its package so relative imports work.
    spec = importlib.util.spec_from_file_location("motionspec._copy_candidate", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def scan_outputs(scan):
    return dict(
        times=list(scan.times),
        first=scan.first_id,
        size=scan.size,
        candidates=[asdict(c) for c in scan.candidates],
        dropped=scan.dropped,
        ambient=scan.ambient,
        ambient_cells=None if scan.ambient_cells is None else scan.ambient_cells.tolist(),
    )


def _numpy_update(src, mask, dst):
    selected = mask.view(np.bool_)
    dst[selected] = src[selected]
    return dst


def compare_scans(path, seconds, baseline, candidate):
    implementations = {"numpy": baseline or segment, "opencv": candidate}
    stats = {name: [] for name in implementations}
    truth = None
    for repeat in range(5):
        for name in ("numpy", "opencv") if repeat % 2 == 0 else ("opencv", "numpy"):
            elapsed = []
            source = FrameSource(path, end_ms=seconds * 1000)

            def frames(source=source, elapsed=elapsed):
                iterator = iter(source)
                try:
                    while True:
                        start = perf_counter_ns()
                        try:
                            frame = next(iterator)
                        except StopIteration:
                            break
                        yield frame
                        elapsed.append((perf_counter_ns() - start) / 1e6)
                finally:
                    iterator.close()

            # --candidate alone keeps the original comparison interface after promotion.
            # An explicit baseline executes the archived scanner, including its old write.
            fallback = baseline is None and name == "numpy"
            with patch.object(cv2, "copyTo", _numpy_update) if fallback else nullcontext():
                start = perf_counter_ns()
                result = implementations[name].scan(frames())
                wall = (perf_counter_ns() - start) / 1e6
            encoded = json.dumps(
                scan_outputs(result), sort_keys=True, separators=(",", ":")
            ).encode()
            fingerprint = hashlib.sha256(encoded).hexdigest()
            if truth is None:
                truth = fingerprint
            assert fingerprint == truth, "scan timestamps, candidates, or ambient output differ"
            if repeat:
                stats[name].append(
                    dict(total_ms=wall, p95_frame_ms=float(np.percentile(elapsed, 95)))
                )
    return dict(frames=len(result.times), scan_output_sha256=truth, runs=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path, nargs="+")
    p.add_argument("--seconds", type=float, default=6)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--baseline", type=Path, help="trusted pre-copyTo segment.py from the baseline commit"
    )
    p.add_argument(
        "--candidate", type=Path, help="trusted local copy of segment.py with the OpenCV update"
    )
    args = p.parse_args()
    result = [compare(path, args.seconds) for path in args.recordings]
    if args.baseline or args.candidate:
        baseline = load_candidate(args.baseline) if args.baseline else None
        candidate = load_candidate(args.candidate) if args.candidate else segment
        for row, path in zip(result, args.recordings, strict=True):
            row["scan_comparison"] = compare_scans(path, args.seconds, baseline, candidate)
    print(result)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
