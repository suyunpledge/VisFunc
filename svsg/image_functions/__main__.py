"""Encode or restore a raster, or measure contour, texture and movement from evidence frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .raster import RasterFunction


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m svsg.image_functions")
    parser.add_argument("operation", choices=("encode", "decode", "parts"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--last-frames", type=int, default=8, help="parts: number of exported frames, 1..12"
    )
    parser.add_argument(
        "--group-motion",
        action="store_true",
        help="parts: group moving contours and test short gaps",
    )
    parser.add_argument(
        "--identity-motion",
        action="store_true",
        help="parts: track distinct colour islands across occlusion and compensate camera motion",
    )
    parser.add_argument(
        "--detail-motion",
        action="store_true",
        help="parts: also track fine-scale motion and reserve space for verified gap tracks",
    )
    parser.add_argument(
        "--reappearance-motion",
        action="store_true",
        help="parts: retain early returns and cross-check tracklets on both sides of a gap",
    )
    parser.add_argument(
        "--foreground-motion",
        action="store_true",
        help="parts: select foreground-supported contours and verify terminal observations",
    )
    parser.add_argument(
        "--micro-motion",
        action="store_true",
        help="parts: also measure narrow contrast ridges and preserve supported early observations",
    )
    args = parser.parse_args()
    if (
        args.group_motion
        or args.identity_motion
        or args.detail_motion
        or args.reappearance_motion
        or args.foreground_motion
        or args.micro_motion
    ) and args.operation != "parts":
        parser.error("motion options require the parts operation")
    try:
        if args.operation == "parts":
            try:
                from .parts import MAX_FRAMES, compile_parts
            except ModuleNotFoundError as exc:
                if exc.name not in {"cv2", "numpy", "PIL"}:
                    raise
                parser.error('install optional dependencies with pip install "svsg[parts]"')

            if not 1 <= args.last_frames <= MAX_FRAMES:
                raise ValueError("last-frames must be between 1 and 12")
            if args.source.suffix.lower() == ".json":
                from svsg.video_functions.runtime import VideoRuntime

                runtime = VideoRuntime.load(args.source)
                data = compile_parts(
                    (
                        (f.frame_index, f.timestamp_ms, runtime.raster(f.frame_index))
                        for f in runtime.bundle.frames[-args.last_frames :]
                    ),
                    group_motion=args.group_motion,
                    identity_motion=args.identity_motion,
                    detail_motion=args.detail_motion,
                    reappearance_motion=args.reappearance_motion,
                    foreground_motion=args.foreground_motion,
                    micro_motion=args.micro_motion,
                )
            else:
                data = compile_parts(
                    [(0, 0, RasterFunction.from_image(args.source))],
                    group_motion=args.group_motion,
                    identity_motion=args.identity_motion,
                    detail_motion=args.detail_motion,
                    reappearance_motion=args.reappearance_motion,
                    foreground_motion=args.foreground_motion,
                    micro_motion=args.micro_motion,
                )
            args.output.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        elif args.operation == "encode":
            raster = RasterFunction.from_image(args.source)
            args.output.write_text(json.dumps(raster.to_program()), encoding="utf-8")
        else:
            program = json.loads(args.source.read_text(encoding="utf-8"))
            if not isinstance(program, dict):
                raise ValueError("invalid raster program")
            with RasterFunction.from_program(program).to_image() as image:
                image.save(args.output, "PNG")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
