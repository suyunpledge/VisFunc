"""Audit prefix ordering using independent requests. Offline export is the default."""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import median

import numpy as np
from mimo_payg import RATES, Meter
from surface_payg import dispatch, inputs
from surface_report import trial, write_trials

ARMS = ("after", "compact", "frames", "frames_after", "frames_compact")
LAYOUTS = ("legacy", "prefix")


def prepare(root):
    cases = list(inputs(root, compact=True))
    if not cases or any("compact" not in s for _, _, s in cases):
        raise ValueError("expected both full and compact measurements")
    random.Random(20261212).shuffle(cases)
    return cases


def counts(rows):
    totals = Counter()
    for row in rows:
        for k in (
            "prompt",
            "cached",
            "output",
            "nanoyuan",
            "all_correct",
            "format_fail",
            "answer_wrong",
        ):
            totals[k] += row[k]
    return dict(
        **totals,
        input_discount_nanoyuan=sum(
            (RATES[r["model"]][1] - RATES[r["model"]][0]) * r["cached"] for r in rows
        ),
        output_nanoyuan=sum(RATES[r["model"]][2] * r["output"] for r in rows),
        calls=len(rows),
        requests_with_hits=sum(r["cached"] > 0 for r in rows),
        hit_fraction=totals["cached"] / totals["prompt"],
        median_ms=median(r["elapsed_ms"] for r in rows),
    )


def paired_intervals(rows):
    """Bootstrap whole clips. Do not treat the ten answers per clip as independent."""
    by_clip = {}
    for r in rows:
        key = (r["model"], r["arm"], r["slot"])
        answers = by_clip.setdefault(r["id"], {}).setdefault(r["layout"], {})
        if key in answers:
            raise ValueError("duplicate comparison")
        answers[key] = r
    data = []
    for name in sorted(by_clip):
        sides = by_clip[name]
        if sides.get("legacy", {}).keys() != sides.get("prefix", {}).keys() or len(
            sides["legacy"]
        ) != len(ARMS) * len(RATES):
            raise ValueError("missing or unpaired task")
        data.append(
            [
                sum(int(r[k]) for r in sides[layout].values())
                for layout in LAYOUTS
                for k in ("cached", "prompt", "all_correct", "nanoyuan")
            ]
        )
    n = len(data)
    indices = np.random.default_rng(20261212).integers(n, size=(10000, n))
    a_hits, a_in, a_ok, a_cost, b_hits, b_in, b_ok, b_cost = np.array(data)[indices].sum(axis=1).T
    return {
        k: np.quantile(delta, [0.025, 0.975]).tolist()
        for k, delta in {
            "hit_fraction_delta": b_hits / b_in - a_hits / a_in,
            "all_correct_fraction_delta": (b_ok - a_ok) / (n * len(ARMS) * len(RATES)),
            "cost_reduction_fraction": 1 - b_cost / a_cost,
        }.items()
    }


def aggregate(rows):
    """Token-weighted hit rates. Do not give tiny requests the weight of a large frame set."""
    result = {}
    for layout in sorted({r["layout"] for r in rows}):
        group = [r for r in rows if r["layout"] == layout]
        result[layout] = {
            "all": counts(group),
            "text": counts([r for r in group if not r["arm"].startswith("frames")]),
            "media": counts([r for r in group if r["arm"].startswith("frames")]),
            "models": {m: counts([r for r in group if r["model"] == m]) for m in RATES},
            "arms": {a: counts([r for r in group if r["arm"] == a]) for a in ARMS},
        }
    if set(result) == set(LAYOUTS):
        result["paired_ci95"] = paired_intervals(rows)
    return result


def export(cases, ledger, out, *, pilot=False):
    by_id = {c["id"]: c for c, _, _ in cases}
    layouts = ("pilot",) if pilot else LAYOUTS
    rows = []
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for task, cost, raw in db.execute(
            "select task,amount,receipt from attempts order by rowid"
        ):
            layout, name, model, slot, arm = task.split("/")
            if name not in by_id or layout not in layouts:
                continue
            case = by_id[name]
            expected = "AB"[(list(RATES).index(model) + case["repeat"]) % 2]
            if slot != expected or arm not in ARMS:
                raise ValueError("unpaired account or unexpected arm")
            rows.append(dict(layout=layout, **trial(case, model, slot, arm, cost, raw)))
    expected_count = len(cases) * len(layouts) * len(RATES) * len(ARMS)
    if len(rows) != expected_count or any(r["status"] != 200 for r in rows):
        raise ValueError("expected a complete comparison")
    out.mkdir(exist_ok=True, parents=True)
    write_trials(out / "trials.csv", rows)
    (out / "scores.json").write_text(json.dumps(aggregate(rows), indent=2) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="contains chrome-holdout and after-chrome.json")
    parser.add_argument("out", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--budget-cny", help="explicitly opt in to paid calls before export")
    args = parser.parse_args()
    cases = prepare(args.root)
    if args.budget_cny is not None:
        keys = {k: os.getenv("MIMO_PAYG_" + k) for k in "AB"}
        dispatch(cases, keys, Meter(args.ledger, args.budget_cny), ARMS, paired=True)
    export(cases, args.ledger, args.out)


if __name__ == "__main__":
    main()
