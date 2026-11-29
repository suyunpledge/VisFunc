"""Profile individual CPU operations on the same decoded frames as the 60 fps benchmark."""

import argparse
import cProfile
import json
import pstats
from collections import Counter
from pathlib import Path

from motionspec import color_mask, segment, settle
from motionspec.frames import FrameSource
from profile_screen_frames import probe


def measure(path, start, end, max_dim, ids, route):
    source = FrameSource(path, start_ms=start, end_ms=end, max_dim=max_dim)
    profile = cProfile.Profile()

    def frames():
        raw = source.selected_raw()
        try:
            for position, expected in enumerate(ids):
                if position == 1:
                    profile.enable()
                i, t, frame = next(raw)
                assert i == expected
                yield i, t, source.resized(frame) if route == "scan" else frame
        finally:
            profile.disable()
            raw.close()

    if route == "scan":
        segment.scan(frames())
    else:
        watch = settle.SettleWatcher(max_dim=max_dim)
        for _, t, frame in frames():
            if watch.push(frame, t):
                watch.rearm()
    times = Counter()
    for (filename, _, fn), (_, _, self_seconds, _, _) in pstats.Stats(profile).stats.items():
        key = fn if filename == "~" else f"{Path(filename).name}:{fn}"
        times[key] += self_seconds
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--start-ms", type=float, default=1000)
    p.add_argument("--end-ms", type=float, default=3000)
    p.add_argument("--max-dim", type=int, default=2560)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pts = probe(args.recording, args.end_ms / 1000)
    ids = [i for i, t in enumerate(pts) if args.start_ms <= t <= args.end_ms]
    if len(ids) < 2 or args.repeats < 1:
        p.error("provide at least two frames and one repeat")
    report = dict(
        file=args.recording.name,
        backend=color_mask.backend_name(),
        frames=len(ids),
        steady_frames=len(ids) - 1,
        repeats=args.repeats,
        start_ms=args.start_ms,
        end_ms=args.end_ms,
        max_dim=args.max_dim,
        routes={},
    )
    for route in ("scan", "settle"):
        times = Counter()
        for _ in range(args.repeats):
            times.update(
                measure(args.recording, args.start_ms, args.end_ms, args.max_dim, ids, route)
            )
        count = (len(ids) - 1) * args.repeats
        report["routes"][route] = {
            name: round(s * 1000 / count, 4) for name, s in times.most_common(25)
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
