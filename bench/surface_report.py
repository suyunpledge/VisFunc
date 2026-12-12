"""Offline paired scoring from local receipts. No prompts, keys or media in the export."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
from mimo_payg import RATES, charge
from surface_eval import ARMS, COMPACT_ARMS, KINDS, read_cases, score
from surface_payg import decode


def metrics(rows):
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "hit",
            "missed",
            "false_positive",
            "all_correct",
            "answer_wrong",
            "format_fail",
            "alias_correct",
            "prompt",
            "cached",
            "output",
            "nanoyuan",
        )
    }
    totals["cases"] = len(rows)
    totals["kind_correct"] = sum(r["fields"]["kind"] for r in rows)
    totals["negative_fp"] = sum(r["false_positive"] for r in rows if r["truth"] == "other")
    totals["correct_fields"] = sum(sum(r["fields"].values()) for r in rows)
    totals["fields"] = sum(len(r["fields"]) for r in rows)
    return totals


def paired(a, b):
    """Resample clips with replacement, using the same indices for both arms."""
    left = {r["id"]: r for r in a}
    right = {r["id"]: r for r in b}
    if (
        not left
        or len(left) != len(a)
        or len(right) != len(b)
        or left.keys() != right.keys()
        or any(left[k]["slot"] != right[k]["slot"] for k in left)
    ):
        raise ValueError("comparison has duplicate, missing or unpaired cases")
    delta = np.array([int(right[k]["all_correct"]) - int(left[k]["all_correct"]) for k in left])
    rng = np.random.default_rng(20261212)
    draws = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    return {
        "gain": int((delta > 0).sum()),
        "loss": int((delta < 0).sum()),
        "mean": float(delta.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def _public_answer(answer):
    """Only retain scoreable numbers and recognized labels, even for malformed replies."""
    if not isinstance(answer, dict):
        return {}
    data = {}
    if answer.get("kind") in (*KINDS, "fade"):
        data["kind"] = answer["kind"]
    for key in (
        "start_ms",
        "duration_ms",
        "dx",
        "dy",
        "nx",
        "ny",
        "width_delta",
        "coverage_from",
        "coverage_to",
        "rgb_from",
        "rgb_to",
    ):
        if key not in answer:
            continue
        v = answer[key]
        values = v if isinstance(v, list) else [v]
        if len(values) <= 3 and all(
            x is None or type(x) in (int, float) and -1e7 < x < 1e7 for x in values
        ):
            data[key] = v
    return data


def trial(case, model, slot, arm, amount, raw):
    """Recompute the fee and strict score before publishing a sanitized receipt."""
    if not raw or model not in RATES or slot not in ("A", "B"):
        raise ValueError("unexpected or incomplete request")
    r = json.loads(raw)
    recomputed = charge(
        model,
        {
            "prompt_tokens": r["prompt"],
            "completion_tokens": r["output"],
            "prompt_tokens_details": {"cached_tokens": r["cached"]},
        },
    )
    if r["model"] != model or amount != r.get("nanoyuan") or amount != recomputed:
        raise ValueError("usage mismatch")
    answer = decode(r)
    result = score(case, answer)
    public = _public_answer(answer)
    if score(case, public) != result:
        raise ValueError("sanitized answer changes the score")
    # Sensitivity analysis only. Keep the original strict score unchanged.
    alias = {**public, "kind": "other"} if public.get("kind") == "fade" else public
    return dict(
        id=case["id"],
        model=model,
        slot=slot,
        arm=arm,
        **{
            k: r[k]
            for k in ("digest", "status", "elapsed_ms", "nanoyuan", "prompt", "cached", "output")
        },
        **result,
        alias_correct=score(case, alias)["all_correct"],
        answer=public,
    )


def write_trials(path, data):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow(
                {
                    **row,
                    **{k: json.dumps(row[k], separators=(",", ":")) for k in ("fields", "answer")},
                }
            )


def export(root, out, *, compact_only=False):
    cases = {case["id"]: case for case, _ in read_cases(root / "chrome-holdout")}
    arms = COMPACT_ARMS if compact_only else ARMS + COMPACT_ARMS
    db = sqlite3.connect((root / "online.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    data = []
    try:
        for task, amount, raw in db.execute(
            "select task,amount,receipt from attempts order by task"
        ):
            name, model, slot, arm = task.split("/")
            if arm not in arms:
                raise ValueError("unexpected arm")
            data.append(trial(cases[name], model, slot, arm, amount, raw))
    finally:
        db.close()
    groups = {}
    for model in RATES:
        cohort = {a: [r for r in data if r["model"] == model and r["arm"] == a] for a in arms}
        if any(
            len(rows) != len(cases) or {r["id"] for r in rows} != cases.keys()
            for rows in cohort.values()
        ):
            raise ValueError("incomplete group")
        groups[model] = {"arms": {arm: metrics(rows) for arm, rows in cohort.items()}}
        if not compact_only:
            groups[model]["paired"] = {
                a + "->" + b: paired(cohort[a], cohort[b])
                for a, b in [
                    ("before", "after"),
                    ("frames_before", "frames_after"),
                    ("after", "compact"),
                    ("frames_after", "frames_compact"),
                    ("frames", "frames_after"),
                ]
            }
    out.mkdir(exist_ok=True, parents=True)
    write_trials(out / "trials.csv", data)
    (out / "scores.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compact-only", action="store_true")
    args = parser.parse_args()
    export(args.root, args.out, compact_only=args.compact_only)
