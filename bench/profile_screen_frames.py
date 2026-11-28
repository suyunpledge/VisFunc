"""Profile the real scan/settle paths on source-timestamped screen recordings (Python 3.12+)."""

import argparse
import hashlib
import inspect
import json
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from motionspec import segment, settle
from motionspec.frames import FrameSource

clock = time.perf_counter_ns


def probe(path, seconds):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-read_intervals",
        f"%+{seconds + 2}",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "json",
        str(path),
    ]
    frames = json.loads(subprocess.check_output(command))["frames"]
    pts = [float(f["best_effort_timestamp_time"]) * 1000 for f in frames]
    return [t - pts[0] for t in pts if t - pts[0] <= seconds * 1000 + 1e-5]


def quantiles(values):
    return {
        k: round(float(np.percentile(values, q)), 4)
        for k, q in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
    }


class Meter:
    def __init__(self):
        self.stages = defaultdict(int)

    def wrap(self, fn, name):
        @wraps(fn)
        def measured(*args, **kwargs):
            start = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                self.stages[name] += clock() - start

        return measured

    @contextmanager
    def reference_write(self):
        # Time the existing NumPy masked assignment without replacing its implementation.
        source, first = inspect.getsourcelines(segment._scan)
        line = next(
            first + i for i, s in enumerate(source) if "ref[settled] = blurred[settled]" in s
        )
        start = None

        def event(code, lineno):
            nonlocal start
            if start is not None:
                self.stages["reference_write"] += clock() - start
                start = None
            if lineno == line:
                start = clock()

        mon = sys.monitoring
        tool = mon.PROFILER_ID
        mon.use_tool_id(tool, "svsg-profile")
        try:
            mon.register_callback(tool, mon.events.LINE, event)
            mon.set_local_events(tool, segment._scan.__code__, mon.events.LINE)
            yield
        finally:
            mon.set_local_events(tool, segment._scan.__code__, 0)
            mon.register_callback(tool, mon.events.LINE, None)
            mon.free_tool_id(tool)


def replay(path, end, route, detailed):
    src = FrameSource(path, end_ms=end)
    meter, rows = Meter(), []

    def stream():
        raw = src.selected_raw()
        try:
            while True:
                meter.stages.clear()
                start = clock()
                try:
                    i, t, frame = next(raw)
                except StopIteration:
                    break
                meter.stages["source_read"] = clock() - start
                yield i, t, src.resized(frame) if route == "scan" else frame
                total = clock() - start
                rows.append(
                    dict(
                        frame=i,
                        pts_ms=t,
                        total_ms=total / 1e6,
                        stages_ms={k: v / 1e6 for k, v in meter.stages.items()},
                    )
                )
        finally:
            raw.close()

    with ExitStack() as stack:
        if detailed:
            for module, name, stage in [
                (cv2, "resize", "resize"),
                (cv2, "GaussianBlur", "blur"),
                (segment if route == "scan" else settle, "changed_mask", "change_mask"),
            ]:
                stack.enter_context(
                    patch.object(module, name, meter.wrap(getattr(module, name), stage))
                )
            if route == "scan":
                stack.enter_context(meter.reference_write())
        if route == "scan":
            result = segment.scan(stream())
            assert len(result.times) == len(rows)
        else:
            watch = settle.SettleWatcher()
            for _, t, frame in stream():
                if watch.push(frame, t):
                    watch.rearm()
    return rows


def paced(path, end, route):
    # The producer decodes all frames on an independent PTS clock. A busy consumer sees
    # only the newest frame; each overwrite is recorded at the handoff, without imputation.
    source = FrameSource(path, end_ms=end)
    cv = threading.Condition()
    slot = None
    done = False
    errors, lost, taken, offered, late = [], [], [], [], []

    def produce():
        nonlocal slot, done
        try:
            epoch = None
            for i, t, frame in source.selected_raw():
                if epoch is None:
                    epoch = time.perf_counter() - t / 1000
                due = epoch + t / 1000
                delay = due - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                with cv:
                    late.append(max(0, (time.perf_counter() - due) * 1000))
                    if slot is not None:
                        lost.append(slot[0])
                    slot = (i, t, frame)
                    offered.append(i)
                    cv.notify()
        except Exception as exc:
            errors.append(exc)
        finally:
            with cv:
                done = True
                cv.notify_all()

    def ready():
        return done or slot is not None

    def consume():
        nonlocal slot
        while True:
            with cv:
                cv.wait_for(ready)
                if slot is None:
                    return
                i, t, frame = slot
                slot = None
            taken.append(i)
            yield i, t, source.resized(frame) if route == "scan" else frame

    worker = threading.Thread(target=produce)
    worker.start()
    try:
        if route == "scan":
            segment.scan(consume())
        else:
            watch = settle.SettleWatcher()
            for _, t, frame in consume():
                if watch.push(frame, t):
                    watch.rearm()
    finally:
        worker.join()
    if errors:
        raise errors[0]
    assert sorted(taken + lost) == offered
    return dict(
        offered=len(offered),
        processed=len(taken),
        overwritten=lost,
        producer_late_ms=quantiles(late),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = []
    for path in args.recordings:
        expected = probe(path, args.seconds)
        with path.open("rb") as stream:
            file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        info = FrameSource(path).info
        budget = 1000 / info.fps
        clip = dict(
            file=path.name,
            sha256=file_hash,
            size=[info.width, info.height],
            fps=info.fps,
            pts=expected,
            gaps_over_1_5_periods=int(sum(np.diff(expected) > 1.5 * budget)),
            routes={},
        )
        for route in ("scan", "settle"):
            replay(path, min(800, args.seconds * 1000), route, False)
            runs = [replay(path, args.seconds * 1000, route, False) for _ in range(args.repeats)]
            details = replay(path, args.seconds * 1000, route, True)
            errors = []
            for run in [*runs, details]:
                assert [x["frame"] for x in run] == list(range(len(expected))), (
                    "decoder skipped a source frame"
                )
                errors.extend(abs(x["pts_ms"] - t) for x, t in zip(run, expected, strict=True))
            assert max(errors) < 0.01, "source clock differs from FFprobe"
            ms = [x["total_ms"] for run in runs for x in run]
            deadlines = [b - a for a, b in zip(expected, expected[1:], strict=False)]
            excess = sum(
                x["total_ms"] > d for run in runs for x, d in zip(run, deadlines, strict=False)
            )
            stages = defaultdict(float)
            for x in details:
                for k, v in x["stages_ms"].items():
                    stages[k] += v
                stages["other"] += x["total_ms"] - sum(x["stages_ms"].values())
            live = paced(path, args.seconds * 1000, route)
            assert live["offered"] == len(expected)
            clip["routes"][route] = dict(
                frames_per_run=len(expected),
                pts_max_error_ms=max(errors),
                frame_ms=quantiles(ms),
                over_next_pts=excess,
                deadlines=len(deadlines) * len(runs),
                stage_mean_ms={k: v / len(details) for k, v in stages.items()},
                profiled_mean_ms=float(np.mean([x["total_ms"] for x in details])),
                plain_mean_ms=float(np.mean(ms)),
                runs_ms=[[round(x["total_ms"], 4) for x in r] for r in runs],
                paced=live,
            )
            print(path.name, route, quantiles(ms), len(live["overwritten"]), flush=True)
        results.append(clip)
    output = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        opencv=cv2.__version__,
        opencv_threads=cv2.getNumThreads(),
        numpy=np.__version__,
        seconds=args.seconds,
        repeats=args.repeats,
        analysis_max_dim=960,
        recordings=results,
    )
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
