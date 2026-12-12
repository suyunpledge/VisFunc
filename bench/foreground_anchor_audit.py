"""Audit how the fixed anchor budget was spent, after both variants have been exported."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench import pure_parts_eval as base
from bench.reappearance_eval import observed_instances


def return_sizes(masks, frames, events, size):
    """Count source pixels and discrete analysis pixel centres on the returning individual."""
    width, height = size
    output = []
    for _, person, _, right in events:
        mask = masks[frames.index(right)]
        sy, sx = mask.shape
        x = np.floor((np.arange(width) + 0.5) * sx / width).astype(int)
        y = np.floor((np.arange(height) + 0.5) * sy / height).astype(int)
        output.append(
            {
                "person": person,
                "first_return": right,
                "source_mask_pixels": int(np.count_nonzero(mask == person)),
                "analysis_centres_on_person": int(np.count_nonzero(mask[np.ix_(y, x)] == person)),
            }
        )
    return output


def summarize(paths, frames, events):
    """Count each exported slot once and test joint, same-slot identity at both gap boundaries."""
    slots = Counter()
    for path in paths:
        if len(path) != len(frames) or all(v is None for v in path):
            raise ValueError("empty or misaligned anchor trajectory")
        people = [v for v in path if v is not None and 2000 <= v < 3000]
        if len(set(people)) > 1:
            category = "multiple_people"
        elif len(people) >= 2:
            category = "same_person_repeated"
        elif people:
            category = "one_person_sample"
        elif 10000 in path:
            category = "no_person_includes_ignored"
        else:
            category = "outside_all_people"
        slots[category] += 1
    counts = Counter(slots)
    counts["slots"] = len(paths)
    counts["events"] = len(events)
    details = []
    for actor, person, lo, hi in events:
        left, right = frames.index(lo), frames.index(hi)
        if actor == person or right <= left + 1:
            raise ValueError("expected two people and at least one fully hidden sample")
        persistent, continuous = [], []
        for k, path in enumerate(paths):
            if path[left] != person or path[right] != person or path[-1] != person:
                continue
            if any(v is not None for v in path[left + 1 : right]):
                continue
            returned = path[right:]
            if any(v is not None and v != person for v in returned):
                continue
            persistent.append(k)
            if all(v == person for v in returned):
                continuous.append(k)
        counts["same_slot_boundaries_and_final"] += bool(persistent)
        counts["same_slot_every_return_frame"] += bool(continuous)
        details.append(
            {
                "person": person,
                "last_before": lo,
                "first_return": hi,
                "boundaries_and_final_slots": persistent,
                "every_return_frame_slots": continuous,
            }
        )
    return counts, details


def run(trial: Path, data: Path):
    plan = base.read(trial / "plan.json")
    totals = {mode: Counter() for mode in ("before", "after")}
    cases = {}
    for key, case in plan["cases"].items():
        folder = data / plan["dataset"] / case["source"]
        frames = case["frame_ids"]
        masks = []
        for i, digest in zip(frames, case["mask_sha256"], strict=True):
            raw = (folder / f"{i:06d}.mask.png").read_bytes()
            if base.sha(raw) != digest:
                raise ValueError(f"scoring mask differs from plan: {case['source']} frame {i}")
            masks.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED))
        cases[key] = {}
        for mode in totals:
            parts = base.read(trial / "packets" / f"{key}-{mode}.json")["parts"]
            if len(parts["parts"]) != 24 or [s[0] for s in parts["samples"]] != frames:
                raise ValueError(f"anchor count or frame order changed: {key}-{mode}")
            counts, events = summarize(
                list(observed_instances(parts, masks)), frames, case["disappearances"]
            )
            totals[mode].update(counts)
            cases[key][mode] = {
                "counts": counts,
                "events": events,
                "analysis_size": parts["analysis_size"],
                "return_size": return_sizes(
                    masks, frames, case["disappearances"], parts["analysis_size"]
                ),
            }
    return {"variants": plan["variants"], "totals": totals, "cases": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "trial", type=Path, help="directory with frozen plan and actually exported packets"
    )
    cli.add_argument("data", type=Path, help="root containing the scoring masks")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base.save(args.output, run(args.trial, args.data))
