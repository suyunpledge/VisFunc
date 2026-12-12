"""Recompute fixed-budget geometry on the old development clips without model calls."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench import pure_parts_eval as base
from bench.foreground_anchor_audit import return_sizes, summarize
from bench.motion_group_eval import compact
from bench.reappearance_eval import audit, observed_instances

DEVELOPMENT = {"kitti": "20261129-identity-occlusion", "ovis": "20261129-small-reappearance"}


def load_samples(data, dataset, case, sample_ms):
    folder = data / dataset / case["source"]
    samples, masks = [], []
    for i, expected_image, expected_mask in zip(
        case["frame_ids"], case["image_sha256"], case["mask_sha256"], strict=True
    ):
        raw = (folder / f"{i:06d}.png").read_bytes()
        mask = (folder / f"{i:06d}.mask.png").read_bytes()
        if (base.sha(raw), base.sha(mask)) != (expected_image, expected_mask):
            raise ValueError(f"source differs from plan: {case['source']}/{i}")
        samples.append((i, i * sample_ms, base.RasterFunction.from_image(raw)))
        masks.append(cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_UNCHANGED))
    return samples, masks


def run(dataset, data, variant):
    source_trial = Path(__file__).parent / "results" / DEVELOPMENT[dataset]
    plan = base.read(source_trial / "plan.json")
    totals = Counter()
    cases = {}
    for key, case in plan["cases"].items():
        frames, events = case["frame_ids"], case["disappearances"]
        samples, masks = load_samples(data, dataset, case, plan.get("sample_ms", 100))
        parts = compact(base.compile_parts(samples, **{variant: True}))
        stats, details = audit(parts, masks, frames, events)
        slots, joint = summarize(list(observed_instances(parts, masks)), frames, events)
        if slots["events"] != stats["events"] or slots["slots"] != stats["fragments"]:
            raise ValueError("independent scoring denominators disagree")
        counts = dict(stats) | dict(slots)
        totals.update(counts)
        cases[key] = {
            "source": case["source"],
            "parts_sha256": base.sha(base.packed(parts).encode()),
            "counts": counts,
            "events": details,
            "boundary_events": joint,
            "return_size": return_sizes(masks, frames, events, parts["analysis_size"]),
        }
    return {
        "source_plan": DEVELOPMENT[dataset],
        "variant": variant,
        "totals": totals,
        "cases": cases,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=DEVELOPMENT)
    cli.add_argument("data", type=Path)
    cli.add_argument("variant", choices=("reappearance_motion", "foreground_motion"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base.save(args.output, run(args.dataset, args.data, args.variant))
