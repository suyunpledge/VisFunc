"""Compare two reference-update kernels on the actual settled masks from MotionSpec scan."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from motionspec import segment
from motionspec.frames import FrameSource


def collect(path, end_ms):
    lines, first = inspect.getsourcelines(segment._scan)
    target = next(first + i for i, s in enumerate(lines) if "ref[settled] = blurred[settled]" in s)
    pairs = []

    def capture(code, line):
        if line == target:
            state = sys._getframe(1).f_locals
            if state["frame_id"] % 11 == 0:
                pairs.append(tuple(state[key].copy() for key in ("ref", "blurred", "settled")))

    mon = sys.monitoring
    tool = mon.PROFILER_ID
    mon.use_tool_id(tool, "svsg-reference-samples")
    try:
        mon.register_callback(tool, mon.events.LINE, capture)
        mon.set_local_events(tool, segment._scan.__code__, mon.events.LINE)
        segment.scan(FrameSource(path, end_ms=end_ms))
    finally:
        mon.set_local_events(tool, segment._scan.__code__, 0)
        mon.register_callback(tool, mon.events.LINE, None)
        mon.free_tool_id(tool)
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


def compare_scans(path, seconds, candidate):
    implementations = {"numpy": segment, "opencv": candidate}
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
        "--candidate", type=Path, help="trusted local copy of segment.py with the OpenCV update"
    )
    args = p.parse_args()
    result = [compare(path, args.seconds) for path in args.recordings]
    if args.candidate:
        candidate = load_candidate(args.candidate)
        for row, path in zip(result, args.recordings, strict=True):
            row["scan_comparison"] = compare_scans(path, args.seconds, candidate)
    print(result)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
