"""Diagnose acquisition versus the 24-slot selection after the blind trial."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import pure_parts_eval as base
from bench.foreground_development import load_samples
from bench.identity_occlusion_eval import foreground_wire
from bench.motion_group_eval import compact
from svsg.image_functions import foreground_motion


def mask_labels(paths, masks, size, scale):
    """Apply the same wire rounding and pixel-centre lookup to the entire measured pool."""
    size = np.asarray(size)
    labels = np.full(paths.shape[:2], -1, np.int32)
    for t, (positions, mask) in enumerate(zip(paths, masks, strict=True)):
        valid = np.isfinite(positions).all(axis=1)
        wire = np.rint(positions[valid] * (scale / size))
        centres = np.rint(wire * size / scale)
        src = np.asarray(mask.shape[::-1])
        px = np.clip(np.floor((centres + 0.5) * src / size).astype(int), 0, src - 1)
        labels[t, valid] = mask[px[:, 1], px[:, 0]]
    return labels


def event_counts(labels, frames, events):
    result = []
    for _, person, lo, hi in events:
        left, right = frames.index(lo), frames.index(hi)
        first = labels[right] == person
        crossed = first & (labels[left] == person) & (labels[left + 1 : right] == -1).all(axis=0)
        continuous = crossed & (labels[right:] == person).all(axis=0)
        result.append(
            {
                "person": person,
                "first_return": hi,
                "first": int(first.sum()),
                "both_boundaries": int(crossed.sum()),
                "continuous": int(continuous.sum()),
            }
        )
    return result


def run(trial, data):
    plan = base.read(trial / "plan.json")
    cases = {}
    original = foreground_motion._allocate
    captured = []

    def observe(paths, *args, **kwargs):
        captured.append(paths.copy())
        return original(paths, *args, **kwargs)

    for key, case in plan["cases"].items():
        samples, masks = load_samples(data, plan["dataset"], case, plan["sample_ms"])
        captured.clear()
        with patch.object(foreground_motion, "_allocate", observe):
            exported = foreground_wire(
                compact(base.compile_parts(samples, foreground_motion=True)), 6
            )
        sent = base.read(trial / "packets" / f"{key}-after.json")["parts"]
        if base.packed(exported) != base.packed(sent) or len(captured) != 1:
            raise ValueError(f"{key}: measured pool did not reproduce the blind request")
        # At a detected cut the compiler exports only the last shot, with null history
        # in the slots before that shot. Keep those positions in the scoring timeline.
        paths = captured[0]
        prefix = len(masks) - paths.shape[0]
        if prefix < 0:
            raise ValueError("candidate history exceeds source window")
        ids = mask_labels(paths, masks[prefix:], sent["analysis_size"], sent["xy_scale"])
        ids = np.pad(ids, ((prefix, 0), (0, 0)), constant_values=-1)
        cases[key] = {
            "source": case["source"],
            "pool_size": ids.shape[1],
            "samples_before_last_shot": prefix,
            "events": event_counts(ids, case["frame_ids"], case["disappearances"]),
        }
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base.save(args.output, run(args.trial, args.data))
