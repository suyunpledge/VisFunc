"""Count which real returns were measured and which survived the fixed export budget."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import pure_parts_eval as base
from bench.foreground_development import load_samples
from bench.foreground_pool_audit import mask_labels
from bench.identity_occlusion_eval import foreground_wire
from bench.motion_group_eval import compact
from bench.reappearance_eval import audit, observed_instances
from svsg.image_functions import foreground_motion


def displaced_hits(points, mask, person, size, scale):
    """Place the same points near the annotated return to check the effect of dense sampling."""
    size = np.asarray(size)
    points = points[np.isfinite(points).all(axis=1)]
    offsets = [(16, 0), (11, 11), (0, 16), (-11, 11), (-16, 0), (-11, -11), (0, -16), (11, -11)]
    hits = []
    for offset in offsets:
        shifted = points + np.asarray(offset) * max(size) / 640
        inside = ((shifted >= 0) & (shifted < size)).all(axis=1)
        ids = mask_labels(shifted[None, inside], [mask], size, scale)
        hits.append(int(np.count_nonzero(ids == person)))
    return hits


def on_return(labels, person, left, right):
    """Return row indices. -1 is missing; zero is a real observation off all people."""
    first = labels[right] == person
    gap_empty = (labels[left + 1 : right] == -1).all(axis=0)
    confirmed = first & gap_empty
    if right + 1 < len(labels):
        confirmed &= labels[right + 1] == person
    else:
        confirmed[:] = False
    continuous = gap_empty & (labels[left] == person) & (labels[right:] == person).all(axis=0)
    return {
        name: np.flatnonzero(values)
        for name, values in (
            ("first", first),
            ("confirmed", confirmed),
            ("continuous", continuous),
        )
    }


def score_events(pool_labels, selections, masks, case):
    frames = case["frame_ids"]
    events = []
    for actor, person, lo, hi in case["disappearances"]:
        left, right = frames.index(lo), frames.index(hi)
        mask = masks[right]
        area = int(np.count_nonzero(mask == person)) * (640 / max(mask.shape)) ** 2
        pool = on_return(pool_labels, person, left, right)
        record = {
            "actor": actor,
            "person": person,
            "last_before": lo,
            "return": hi,
            "area_at_640": round(area, 3),
            "smallest": area <= 16,
            "confirmed_eligible": right + 1 < len(frames)
            and bool(np.any(masks[right + 1] == person)),
            "pool": {name: len(indices) for name, indices in pool.items()},
            "pool_points_at_return": int(np.count_nonzero(pool_labels[right] != -1)),
        }
        for variant, labels in selections.items():
            picked = on_return(labels, person, left, right)
            if any(len(idx) > len(pool[name]) for name, idx in picked.items()):
                raise ValueError("selected observations missing from the recorded pool")
            record[variant] = {name: ids.tolist() for name, ids in picked.items()}
            record[variant + "_points_at_return"] = int(np.count_nonzero(labels[right] != -1))
        events.append(record)
    return events


def summarize(cases):
    totals = {"all": Counter(), "smallest": Counter()}
    for case in cases.values():
        for event in case["events"]:
            selected = event["selected"]
            for bucket in ["all", "smallest"] if event["smallest"] else ["all"]:
                out = totals[bucket]
                out["events"] += 1
                out["confirmed_eligible"] += event["confirmed_eligible"]
                for metric in ("first", "confirmed", "continuous"):
                    out["pool_" + metric] += bool(event["pool"][metric])
                    out["export_" + metric] += bool(selected[metric])
                    if "same_pool_v6_order" in event:
                        out["same_pool_v6_order_" + metric] += bool(
                            event["same_pool_v6_order"][metric]
                        )
                out["first_acquisition_miss"] += not event["pool"]["first"]
                out["first_selection_loss"] += (
                    bool(event["pool"]["first"]) and not selected["first"]
                )
    return totals


def replay(trial, data, mode, *, archive_arm=None):
    plan = base.read(trial / "plan.json")
    cases = {}
    rev = {"foreground_motion": 6, "micro_motion": 7}[mode]
    original = foreground_motion._allocate
    captured = []

    def observe(paths, maps, limit, verified, shape, prior=None, *, micro=None):
        selected = original(paths, maps, limit, verified, shape, prior, micro=micro)
        selections = {"selected": list(selected)}
        if micro is not None:
            # Give both selectors the same measured histories, including the new spots.
            # Newly born rows have neither a V6 shortlist rank nor a verified gap.
            extra = paths.shape[1] - len(verified)
            previous_order = original(
                paths,
                maps,
                limit,
                np.pad(verified, (0, extra)),
                shape,
                tuple(np.pad(values, (0, extra)) for values in prior),
            )
            selections["same_pool_v6_order"] = list(previous_order)
        captured.append((paths, selections))
        return selected

    for key, case in plan["cases"].items():
        samples, masks = load_samples(data, plan["dataset"], case, plan["sample_ms"])
        captured.clear()
        with patch.object(foreground_motion, "_allocate", observe):
            measured = compact(base.compile_parts(samples, **{mode: True}))
        wire = foreground_wire(measured, rev)
        if archive_arm:
            archived = base.read(trial / "packets" / f"{key}-{archive_arm}.json")["parts"]
            if base.packed(wire) != base.packed(archived):
                raise ValueError(f"{key}: replay differs from the submitted measurements")
        if len(captured) != 1:
            raise ValueError("expected one final candidate bank")
        paths, selections = captured[0]
        indices = selections["selected"]
        prefix = len(masks) - len(paths)
        if prefix < 0:
            raise ValueError("candidate history exceeds source window")
        labels = mask_labels(paths, masks[prefix:], measured["analysis_size"], measured["xy_scale"])
        labels = np.pad(labels, ((prefix, 0), (0, 0)), constant_values=-1)
        exported = (
            np.array(
                [
                    [-1 if ident is None else ident for ident in row]
                    for row in observed_instances(measured, masks)
                ],
                dtype=int,
            )
            .reshape(len(indices), len(masks))
            .T
        )
        if not np.array_equal(labels[:, indices], exported):
            raise ValueError(
                f"{key}: observed candidate indices do not reproduce all exported labels"
            )
        counts, _ = audit(measured, masks, case["frame_ids"], case["disappearances"])
        events = score_events(
            labels, {name: labels[:, ids] for name, ids in selections.items()}, masks, case
        )
        for event in events:
            if event["smallest"]:
                t = case["frame_ids"].index(event["return"])
                coords = paths[t - prefix] if t >= prefix else np.full_like(paths[-1], np.nan)
                args = masks[t], event["person"], measured["analysis_size"], measured["xy_scale"]
                event["nearby_pool_hits"] = displaced_hits(coords, *args)
                event["nearby_export_hits"] = displaced_hits(coords[indices], *args)
        cases[key] = {
            "source": case["source"],
            "candidate_rows": labels.shape[1],
            "export_rows": len(indices),
            "wire_parts_sha256": base.sha(base.packed(wire).encode()),
            "geometry": counts,
            "events": events,
        }
    return {"mode": mode, "totals": summarize(cases), "cases": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("mode", choices=("foreground_motion", "micro_motion"))
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--archive-arm", choices=("before", "after"), help="require equality to submitted arm"
    )
    args = cli.parse_args()
    base.save(args.output, replay(args.trial, args.data, args.mode, archive_arm=args.archive_arm))
