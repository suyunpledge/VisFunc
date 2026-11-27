"""Paired detection and measurement metrics for the frozen V3 evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np


def metrics(rows):
    objects = [obj for row in rows for obj in row["objects"]]
    matched = sum(obj["match"] is not None for obj in objects)
    fields = [obj["fields"] for obj in objects]
    alpha = [f for f in fields if "opacity_from" in f]
    return {
        "scenes": len(rows),
        "truth": len(objects),
        "hits": matched,
        "missed": len(objects) - matched,
        "extra": sum(len(row["extra"]) for row in rows),
        "alpha_pairs_correct": sum(
            all(f[k]["state"] == "correct" for k in ("opacity_from", "opacity_to")) for f in alpha
        ),
        "alpha_pairs_expected": len(alpha),
        "recolor_spurious_opacity": sum(
            any(p["opacity"] is not None for p in row["predictions"])
            for row in rows
            if row["family"] == "recolor"
        ),
        "all_correct": sum(row["all_correct"] for row in rows),
        "failures": sum(bool(row["failure"]) for row in rows),
        "scene_macro": float(np.mean([row["score"] for row in rows])),
    }


def compare(before, after):
    for key in ("source", "split", "protocol", "corpus_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"paired inputs differ in {key}")
    a, b = before["scenes"], after["scenes"]
    for x, y in zip(a, b, strict=True):
        if any(x[k] != y[k] for k in ("id", "family", "video_sha256", "truth_sha256")):
            raise ValueError("paired video or truth mismatch")
    groups = {}
    for family in ["all", *sorted({row["family"] for row in a})]:
        pairs = [(x, y) for x, y in zip(a, b, strict=True) if family in ("all", x["family"])]
        delta = np.array([y["score"] - x["score"] for x, y in pairs])
        rng = np.random.default_rng(61127)
        draws = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
        groups[family] = {
            "before": metrics([x for x, _ in pairs]),
            "after": metrics([y for _, y in pairs]),
            "scene_macro_delta_ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
        }
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(json.loads(args.before.read_bytes()), json.loads(args.after.read_bytes())),
            indent=2,
        )
    )
