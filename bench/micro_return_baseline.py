"""Freeze V6 measurements for the V7 paired trial using a separate V6 source checkout."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

from bench import identity_occlusion_eval as trial
from bench import motion_group_eval as groups
from bench import pure_parts_eval as base


def baseline_sources(source, previous):
    expected = dict(base.read(previous / "encoder-freeze.json")["files"])
    expected["svsg/image_functions/foreground_motion.py"] = base.read(
        previous / "wire-reproduction.json"
    )["release_foreground_module_sha256"]
    observed = {
        f"svsg/image_functions/{file.name}": base.sha(file.read_bytes().replace(b"\r\n", b"\n"))
        for file in sorted(source.glob("*.py"))
    }
    if observed != expected:
        raise ValueError("V6 snapshot differs from the previously verified release sources")
    return base.sha(json.dumps(observed, sort_keys=True, separators=(",", ":")).encode())


def freeze(data, out, source):
    previous = Path(__file__).parent / "results/20261129-foreground-retention"
    source_sha = baseline_sources(source, previous)
    package = ModuleType("frozen_v6_image_functions")
    package.__path__ = [str(source.resolve())]
    sys.modules[package.__name__] = package
    compile_parts = importlib.import_module(".parts", package.__name__).compile_parts
    raster = importlib.import_module(".raster", package.__name__).RasterFunction
    study = base.read(out / "study.json")
    sources = {s["sequence"]: s for s in base.read(out / "sources.json")["sequence_sources"]}
    digests = {}
    for index, (sequence, start, _) in enumerate(study["clips"], 1):
        samples = []
        for t, sha in zip(range(start, start + 8), sources[sequence]["rgb_sha256"], strict=True):
            rgb = (data / study["dataset"] / sequence / f"{t:06}.png").read_bytes()
            if base.sha(rgb) != sha:
                raise ValueError("input pixels differ from the source manifest")
            samples.append((t, t * study["sample_ms"], raster.from_image(rgb)))
        parts = trial.foreground_wire(
            groups.compact(compile_parts(samples, foreground_motion=True)), 6
        )
        digests[f"v{index}"] = base.sha(base.packed(parts).encode())
    design = {
        "baseline_encoder_sha256": source_sha,
        "baseline_parts_sha256": digests,
        "study_sha256": base.sha((out / "study.json").read_bytes()),
        "sources_sha256": base.sha((out / "sources.json").read_bytes()),
        "analysis_plan_sha256": base.sha(
            (out / "analysis-plan.json").read_bytes().replace(b"\r\n", b"\n")
        ),
        "repeats_per_clip_per_arm": 3,
        "token_budget": trial.BUDGET,
        "anchor_count": 24,
        "model": base.MODEL,
        "temperature": 0,
        "native_variants": ["svsg.contour-texture-motion/6", "svsg.contour-texture-motion/7"],
        "model_visible_wire_version": trial.FOREGROUND_WIRE_VERSION,
    }
    path = out / "design.json"
    if path.exists():
        if design != base.read(path):
            raise ValueError("existing design differs from independently recomputed baseline")
    else:
        base.save(path, design)
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", type=Path, help="frozen V6 svsg/image_functions directory")
    args = parser.parse_args()
    freeze(args.data, args.out, args.source)
