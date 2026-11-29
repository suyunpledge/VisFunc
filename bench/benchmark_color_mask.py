"""Compare equivalent color masks on recorded windows, against presentation timestamps."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from compare_reference_copy import scan_outputs
from motionspec import color_mask, segment, settle
from motionspec.color_mask import numpy_mask
from motionspec.frames import FrameSource
from profile_screen_frames import paced, probe, quantiles, replay

ORIGINAL = numpy_mask


def opencv_mask(a, b, threshold):
    delta = cv2.absdiff(a, b)
    if delta.ndim == 2:
        return (delta > threshold).astype(np.uint8)
    inside = cv2.inRange(delta[:, :, :3], (0, 0, 0), (threshold,) * 3)
    return (inside == 0).view(np.uint8)


def native_mask(library):
    dll = ctypes.CDLL(str(library.resolve()))
    fn = dll.changed_mask_u8
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ssize_t,
        ctypes.c_ssize_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None

    def compare(a, b, threshold):
        channels = a.shape[2] if a.ndim == 3 else 1
        if (
            a.ndim not in (2, 3)
            or a.shape != b.shape
            or channels not in (1, 3, 4)
            or not 0 <= threshold <= 255
            or a.shape[1] >= 2**31 // channels
            or any(
                x.dtype != np.uint8 or x.strides[1] != channels or x.strides[-1] != 1
                for x in (a, b)
            )
        ):
            return ORIGINAL(a, b, threshold)
        h, w = a.shape[:2]
        result = np.empty((h, w), dtype=np.uint8)
        fn(
            a.ctypes.data,
            b.ctypes.data,
            a.strides[0],
            b.strides[0],
            h,
            w,
            channels,
            threshold,
            result.ctypes.data,
        )
        return result

    return compare


@contextmanager
def using(mask):
    with patch.object(segment, "changed_mask", mask), patch.object(settle, "changed_mask", mask):
        yield


@contextmanager
def installed_backend(name):
    # Leave the real public paths untouched during timing. Configuration is read once per process.
    env = {"MOTIONSPEC_MASK_LIBRARY": "off"} if name == "numpy" else {}
    with patch.dict(os.environ, env):
        color_mask._kernel.cache_clear()
        try:
            if color_mask.backend_name() != name:
                raise RuntimeError(f"requested {name} backend, got {color_mask.backend_name()}")
            yield
        finally:
            color_mask._kernel.cache_clear()


def edge_checks(methods):
    rng = np.random.default_rng(1967)
    count = 0
    for channels in (1, 3, 4):
        for width in (1, 15, 16, 17, 63, 65):
            shape = (9, width + 2, channels) if channels > 1 else (9, width + 2)
            a = rng.integers(0, 256, shape, dtype=np.uint8)[:, 1:-1]
            b = rng.integers(0, 256, shape, dtype=np.uint8)[:, 1:-1]
            for threshold in (0, 4, 12, 14, 254, 255):
                cases = [(a, b), (b, a), (a, a), (a[::-1], b[::-1])]
                for channel in range(channels):
                    src = np.zeros(shape, dtype=np.uint8)
                    dst = src.copy()
                    plane = dst[:, :, channel] if channels > 1 else dst
                    plane[0, :] = threshold
                    plane[1, :] = min(255, threshold + 1)
                    cases.append((src, dst))
                for left, right in cases:
                    expected = ORIGINAL(left, right, threshold)
                    for method in methods.values():
                        result = method(left, right, threshold)
                        assert result.dtype == np.uint8 and np.array_equal(result, expected)
                    count += 1
    return count


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify_route(path, start, end, route, method, max_dim):
    matched = 0

    def compare(a, b, t):
        nonlocal matched
        actual = method(a, b, t)
        assert np.array_equal(actual, ORIGINAL(a, b, t))
        matched += 1
        return actual

    src = FrameSource(path, start_ms=start, end_ms=end, max_dim=max_dim)
    with using(compare):
        if route == "scan":
            result = scan_outputs(segment.scan(src))
        else:
            watch = settle.SettleWatcher(max_dim=max_dim)
            result = []
            for i, t, frame in src.selected_raw():
                if watch.push(frame, t):
                    result.append([i, watch.result()])
                    watch.rearm()
            result.append([i, watch.result()])
    return dict(mask_images=matched, output_sha256=fingerprint(result))


def elapsed_summary(runs, pts):
    # Startup includes opening the file and decoding up to the start. Steady state
    # measures subsequent frames; the last frame has no following presentation deadline.
    values = [r["total_ms"] for run in runs for r in run[1:]]
    gaps = np.diff(pts)[1:]
    counts = [
        sum(r["total_ms"] > float(budget) for r, budget in zip(run[1:-1], gaps, strict=True))
        for run in runs
    ]
    return dict(
        frame_ms=quantiles(values),
        startup_ms=[r[0]["total_ms"] for r in runs],
        over_next_pts=counts,
        deadlines=len(gaps) * len(runs),
        over_60hz=sum(ms > 1000 / 60 for ms in values),
        steady_observations=len(values),
        steady_ms=[[round(r["total_ms"], 4) for r in run[1:]] for run in runs],
    )


def compare_clip(path, variants, args):
    start, end = args.start_ms, args.end_ms
    pts = probe(path, end / 1000)
    ids = [i for i, t in enumerate(pts) if start - 1e-7 <= t <= end + 1e-7]
    selected = [pts[i] for i in ids]
    if len(selected) < 3:
        raise ValueError(f"{path}: at least three source frames are required in the interval")
    src = FrameSource(path, start_ms=start, end_ms=end)
    identical = []
    prev = None
    for i, _, frame in src.selected_raw():
        if prev is not None and np.array_equal(frame, prev):
            identical.append(i)
        prev = frame
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(
        file=path.name,
        sha256=digest,
        size=[src.info.width, src.info.height],
        frames=len(ids),
        first_id=ids[0],
        pts_ms=selected,
        effective_fps=(len(ids) - 1) * 1000 / (selected[-1] - selected[0]),
        source_gaps_over_25ms=int(sum(np.diff(selected) > 25)),
        identical_adjacent_frames=identical,
        routes={},
    )
    for route in ("scan", "settle"):
        rows = {}
        expected = None
        for name, activate in variants.items():
            with activate():
                verification = verify_route(
                    path, start, end, route, segment.changed_mask, args.max_dim
                )
            expected = expected or verification
            assert verification == expected, (name, route, verification, expected)
            rows[name] = dict(verification=verification, runs=[], paced=[])
        names = list(variants)
        for r in range(args.repeats):
            # Rotate which variant gets the first position each round.
            order = names[r % len(names) :] + names[: r % len(names)]
            for name in order:
                with variants[name]():
                    run = replay(path, end, route, False, start_ms=start, max_dim=args.max_dim)
                assert [x["frame"] for x in run] == ids
                err = max(abs(a["pts_ms"] - b) for a, b in zip(run, selected, strict=True))
                assert err < 0.01, "OpenCV and FFprobe timestamps differ"
                rows[name]["runs"].append(run)
                rows[name]["max_pts_error_ms"] = err
        for name, activate in variants.items():
            row = rows[name]
            row.update(elapsed_summary(row.pop("runs"), selected))
            with activate():
                details = replay(
                    path,
                    end,
                    route,
                    True,
                    start_ms=start,
                    max_dim=args.max_dim,
                    breakdown=args.installed,
                )[1:]
            stages = sorted({k for x in details for k in x["stages_ms"]})
            row["stage_mean_ms"] = {
                k: float(np.mean([x["stages_ms"].get(k, 0) for x in details])) for k in stages
            }
        for r in range(args.paced_runs):
            order = names[r % len(names) :] + names[: r % len(names)]
            for name in order:
                with variants[name]():
                    live = paced(
                        path,
                        end,
                        route,
                        start_ms=start,
                        max_dim=args.max_dim,
                        consumer_timing=args.installed,
                    )
                    assert live["offered"] == len(ids)
                    rows[name]["paced"].append(live)
        result["routes"][route] = rows
        print(
            path.name,
            route,
            {
                k: (v["frame_ms"]["p95"], [len(x["overwritten"]) for x in v["paced"]])
                for k, v in rows.items()
            },
            flush=True,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path, nargs="+")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path, help="original experiment DLL")
    mode.add_argument("--installed", action="store_true", help="test production dispatch on/off")
    p.add_argument("--max-dim", type=int, default=960)
    p.add_argument("--start-ms", type=float, default=1000)
    p.add_argument("--end-ms", type=float, default=7000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--paced-runs", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 0 <= a.start_ms < a.end_ms or a.repeats < 1 or a.paced_runs < 1 or a.max_dim < 16:
        p.error("require 0 <= start < end, positive repeat counts and --max-dim >= 16")
    if a.installed:
        variants = {name: partial(installed_backend, name) for name in ("numpy", "cpp")}
    else:
        methods = {"current": ORIGINAL, "opencv": opencv_mask, "cpp": native_mask(a.library)}
        variants = {name: partial(using, method) for name, method in methods.items()}
    for activate in variants.values():
        with activate():
            checks = edge_checks({"selected": segment.changed_mask})
    report = dict(
        installed_backends=a.installed,
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        cv_threads=cv2.getNumThreads(),
        analysis_max_dim=a.max_dim,
        start_ms=a.start_ms,
        end_ms=a.end_ms,
        repeats=a.repeats,
        paced_runs=a.paced_runs,
        edge_cases=checks,
        recordings=[],
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for path in a.recordings:
        report["recordings"].append(compare_clip(path, variants, a))
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
