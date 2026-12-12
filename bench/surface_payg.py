"""Pair independent MiMo calls by clip and model. Only use generated fixtures here."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

from mimo_payg import RATES, Meter
from surface_eval import ARMS, COMPACT_ARMS, images, payload, read_cases, score


def inputs(root, *, compact=False):
    versions = ("after",) if compact else ("before", "after")
    snapshots = {v: json.loads((root / (v + "-chrome.json")).read_bytes()) for v in versions}
    for case, path in read_cases(root / "chrome-holdout"):
        summaries = {}
        for version, records in snapshots.items():
            row = records[case["id"]]
            if row["sha256"] != case["sha256"]:
                raise ValueError("measurement/clip mismatch")
            summaries[version] = row["summary"]
        if "compact" in snapshots["after"][case["id"]]:
            summaries["compact"] = snapshots["after"][case["id"]]["compact"]
        yield case, path, summaries


def decode(receipt):
    if receipt["status"] != 200 or receipt.get("finish") != "stop":
        return None
    try:
        return json.loads(receipt["answer"])
    except (ValueError, TypeError):
        return None


# A lane is one account/model pair. Related calls in a lane never race the
# first write of the shared prefix. Different models and accounts can overlap.
ORDER = ("before", "after", "compact", "frames", "frames_before", "frames_after", "frames_compact")


def _layout(meter, requested):
    """Preserve the wire format of a partially completed run, including pre-upgrade ledgers."""
    if requested not in (None, "legacy", "prefix"):
        raise ValueError("unknown prompt layout")
    with meter.db() as db:
        db.execute("begin immediate")
        db.execute("create table if not exists layout (version text not null)")
        prior = db.execute("select version from layout").fetchone()
        if prior:
            layout = prior[0]
        else:
            existing = db.execute("select 1 from attempts limit 1").fetchone()
            layout = "legacy" if existing else (requested or "prefix")
            db.execute("insert into layout values(?)", (layout,))
        if requested and layout != requested:
            raise ValueError("prompt layout does not match this ledger")
    return layout


def dispatch(cases, keys, meter, arms, *, layout=None, paired=False):
    """Process at most two clips at a time, keeping paired requests stateless."""
    if set(keys) != {"A", "B"} or not all(keys.values()) or keys["A"] == keys["B"]:
        raise ValueError("two distinct MiMo pay-as-you-go credentials are required")
    if not arms or not set(arms) <= set(ORDER) or len(arms) != len(set(arms)):
        raise ValueError("invalid arm list")
    order = [a for a in ORDER if a in arms]
    if not paired:
        layout = _layout(meter, layout)
    lanes = [[], []]
    for case in cases:
        lanes[case[0]["repeat"] % 2].append(case)
    stopped = threading.Event()

    def invoke(case, media, summaries, model, slot, layouts):
        rows = []
        try:
            for variant in layouts:
                for arm in order:
                    if stopped.is_set():
                        return rows
                    name = case["id"]
                    task = "/".join([name, model, slot, arm])
                    if paired:
                        task = variant + "/" + task
                    packet = payload(arm, media, summaries, layout=variant)
                    result = meter.call(task, model, keys[slot], packet)
                    if "nanoyuan" not in result:
                        raise RuntimeError(
                            f"unresolved receipt, no automatic retry: {result['status']}"
                        )
                    rows.append(
                        dict(
                            id=name,
                            slot=slot,
                            arm=arm,
                            layout=variant,
                            **{k: v for k, v in result.items() if k != "answer"},
                            **score(case, decode(result)),
                        )
                    )
        except Exception:
            stopped.set()
            raise
        return rows

    out = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, batch in enumerate(zip_longest(*lanes)):
            jobs = []
            for item in batch:
                if item is None:
                    continue
                case, video, summaries = item
                media = images(video, case["frames"])
                for m, model in enumerate(RATES):
                    slot = "AB"[(m + case["repeat"]) % 2]
                    layouts = (layout,)
                    if paired:
                        # Reverse every other pair in each lane to balance cache age.
                        layouts = ("legacy", "prefix")
                        if (index + m) % 2:
                            layouts = layouts[::-1]
                    jobs.append(pool.submit(invoke, case, media, summaries, model, slot, layouts))
            for job in jobs:
                out.extend(job.result())
            if index % 2 == 0 or index + 1 == max(map(len, lanes)):
                stats = meter.session()
                print(
                    f"{stats['sent']} sent, {stats['reused']} reused locally, "
                    f"{stats['cached']}/{stats['prompt']} input tokens cached by provider, "
                    f"{stats['nanoyuan'] / 1e9:.6f} CNY this session",
                    flush=True,
                )
    return out


def run(root, keys, budget_cny, *, limit=None, compact=False, all_arms=False, layout=None):
    if compact and all_arms:
        raise ValueError("select compact only or all arms")
    cases = list(inputs(root, compact=compact))
    if (compact or all_arms) and any("compact" not in s for _, _, s in cases):
        raise ValueError("generate compact summaries before dispatch")
    random.Random(20261212).shuffle(cases)
    if limit is not None:
        cases = cases[:limit]
    arms = ORDER if all_arms else (COMPACT_ARMS if compact else ARMS)
    meter = Meter(root / "online.sqlite", budget_cny)
    out = dispatch(cases, keys, meter, arms, layout=layout)
    if limit is None:
        for name, subset in (("online", ARMS), ("compact", COMPACT_ARMS)):
            group = [r for r in out if r["arm"] in subset]
            if group:
                path = root / (name + "-results.json")
                path.write_text(json.dumps(group, indent=2), encoding="utf-8")
                print("results SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--budget-cny", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compact", action="store_true", help="run only the two compact arms")
    modes.add_argument("--all-arms", action="store_true", help="group all seven arms per clip")
    parser.add_argument("--layout", choices=("legacy", "prefix"), help="default: resume or prefix")
    args = parser.parse_args()
    run(
        args.root,
        {k: os.getenv("MIMO_PAYG_" + k) for k in "AB"},
        args.budget_cny,
        compact=args.compact,
        all_arms=args.all_arms,
        layout=args.layout,
    )
