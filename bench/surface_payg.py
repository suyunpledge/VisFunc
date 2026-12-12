"""Pair independent MiMo calls by clip and model. Only use generated fixtures here."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

from mimo_cache import DEFAULT_HISTORY, LayoutHistory, Route, choose_route
from mimo_payg import RATES, Meter, encode_request
from surface_eval import ARMS, COMPACT_ARMS, images, payload, read_cases, score, valid_format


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


def lanes_for(case):
    for i, model in enumerate(RATES):
        yield model, "AB"[(i + case["repeat"]) % 2]


def routes_for(history, key, model, order, media, summaries, requested="auto", *, exact=True):
    """Fingerprint canonical input, independent of filename, arm name and wire order."""
    visual = [arm for arm in order if arm.startswith("frames")]
    media_tag = history.tag(key, model, media) if visual else None
    hint = history.choose(media_tag)
    decisions = {}
    for arm in order:
        tag = None
        if arm in visual and exact and media_tag:
            tag = history.tag(key, model, payload(arm, media, summaries, layout="prefix"))
        route = choose_route(
            requested,
            visual=arm in visual,
            media_route=hint,
            exact=history.choose(tag) if tag else None,
        )
        decisions[arm] = route, tag
    return media_tag, decisions


def _layout(meter, requested):
    """Preserve the wire format of a partially completed run, including pre-upgrade ledgers."""
    if requested not in (None, "auto", "legacy", "prefix"):
        raise ValueError("unknown prompt layout")
    with closing(meter.db()) as db, db:
        db.execute("begin immediate")
        db.execute("create table if not exists layout (version text not null)")
        prior = db.execute("select version from layout").fetchone()
        if prior:
            layout = prior[0]
        else:
            existing = db.execute("select 1 from attempts limit 1").fetchone()
            layout = "legacy" if existing else "auto"
            db.execute("insert into layout values(?)", (layout,))
        if layout == "auto":
            return requested or "auto"
        if layout not in ("legacy", "prefix") or requested not in (None, "auto", layout):
            raise ValueError("prompt layout does not match this ledger")
    return layout


def _pinned(digest, model, arm, media, summaries, requested):
    """A paid attempt always outranks an expiring, fallible history hint."""
    for variant in ("prefix", "legacy"):
        packet = payload(arm, media, summaries, layout=variant)
        if hashlib.sha256(encode_request(model, packet)).hexdigest() == digest:
            if requested not in ("auto", variant):
                raise ValueError("prompt layout does not match this task")
            return Route(variant, "ledger")
    raise RuntimeError("different request or unresolved dispatch for this task")


def dispatch(
    cases,
    keys,
    meter,
    arms,
    *,
    layout=None,
    paired=False,
    history=None,
    synchronized=False,
    namespace="",
    guard=True,
):
    """Serialize by account and model. Only comparison batches need a barrier."""
    if set(keys) != {"A", "B"} or not all(keys.values()) or keys["A"] == keys["B"]:
        raise ValueError("two distinct MiMo pay-as-you-go credentials are required")
    if not arms or not set(arms) <= set(ORDER) or len(arms) != len(set(arms)):
        raise ValueError("invalid arm list")
    if namespace and (not namespace.isidentifier() or namespace in ("legacy", "prefix") or paired):
        raise ValueError("invalid job namespace")
    prefix = namespace + "/" if namespace else ""
    meter.bind_slots(keys)
    order = [a for a in ORDER if a in arms]
    if not paired:
        layout = _layout(meter, layout)
        if history is None:
            history = LayoutHistory(meter.path.with_name("mimo-layout.sqlite"))
    lanes = [[], []]
    for case in cases:
        lanes[case[0]["repeat"] % 2].append(case)
    stopped = threading.Event()
    visual = any(a.startswith("frames") for a in order)
    decode_lock = threading.Lock()

    @lru_cache(maxsize=2)
    def load_media(video, count):
        return images(video, count) if visual else []

    def invoke(case, media, summaries, model, slot, layouts):
        rows = []
        observations = {}
        invalid = set()
        try:
            if not paired:
                media_tag, decisions = routes_for(
                    history, keys[slot], model, order, media, summaries, layout
                )
                with closing(meter.db()) as db:
                    prior = {
                        arm: db.execute(
                            "select digest from attempts where task=?",
                            (prefix + "/".join((case["id"], model, slot, arm)),),
                        ).fetchone()
                        for arm in order
                    }
            for variant in layouts:
                for arm in order:
                    if stopped.is_set():
                        return rows
                    name = case["id"]
                    task = prefix + "/".join([name, model, slot, arm])
                    if paired:
                        task = variant + "/" + task
                        route = Route(variant, "control")
                    elif prior[arm]:
                        route = _pinned(prior[arm][0], model, arm, media, summaries, layout)
                    else:
                        route = decisions[arm][0]
                    packet = payload(arm, media, summaries, layout=route.layout)
                    result, sent = meter.call_with_source(task, model, keys[slot], packet)
                    if sent and not paired and arm.startswith("frames"):
                        for tag in (media_tag, decisions[arm][1]):
                            if tag:
                                observations.setdefault((tag, route.layout), []).append(result)
                        if guard and "nanoyuan" in result and not valid_format(decode(result)):
                            invalid.add(decisions[arm][1])
                    if "nanoyuan" not in result:
                        raise RuntimeError(
                            f"unresolved receipt, no automatic retry: {result['status']}"
                        )
                    rows.append(
                        dict(
                            id=name,
                            slot=slot,
                            arm=arm,
                            layout=route.layout,
                            route=route.reason,
                            source="provider" if sent else "ledger",
                            **{k: v for k, v in result.items() if k != "answer"},
                            **score(case, decode(result)),
                        )
                    )
        except Exception:
            stopped.set()
            raise
        finally:
            for (tag, used), receipts in observations.items():
                if tag in invalid:
                    history.reject(tag)
                else:
                    history.record(tag, used, receipts)
        return rows

    def progress():
        stats = meter.session()
        print(
            f"{stats['sent']} sent, {stats['reused']} reused locally, "
            f"{stats['cached']}/{stats['prompt']} input tokens cached by provider, "
            f"{stats['nanoyuan'] / 1e9:.6f} CNY this session",
            flush=True,
        )

    def run_lane(parity, model_index):
        results = []
        model = tuple(RATES)[model_index]
        slot = "AB"[(model_index + parity) % 2]
        try:
            for index, (case, video, summaries) in enumerate(lanes[parity]):
                if stopped.is_set():
                    break
                # Serialize only the short decode, never a network round trip.
                with decode_lock:
                    media = load_media(video, case["frames"])
                rows = invoke(case, media, summaries, model, slot, (layout,))
                results.append(((index, parity, model_index), rows))
                if model_index == 0 and index % 4 == 0:
                    progress()
        except Exception:
            stopped.set()
            raise
        return results

    out = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        if not paired and not synchronized:
            jobs = [
                pool.submit(run_lane, parity, m)
                for parity in range(len(lanes))
                if lanes[parity]
                for m in range(len(RATES))
            ]
            ordered = sorted(item for job in jobs for item in job.result())
            progress()
            return [r for _, group in ordered for r in group]
        for index, batch in enumerate(zip_longest(*lanes)):
            jobs = []
            for item in batch:
                if item is None:
                    continue
                case, video, summaries = item
                media = load_media(video, case["frames"])
                for m, (model, slot) in enumerate(lanes_for(case)):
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
                progress()
    return out


def run(
    root,
    keys,
    budget_cny,
    *,
    limit=None,
    compact=False,
    all_arms=False,
    layout=None,
    history_path=DEFAULT_HISTORY,
):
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
    out = dispatch(cases, keys, meter, arms, layout=layout, history=LayoutHistory(history_path))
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
    parser.add_argument("--layout", choices=("auto", "legacy", "prefix"), default="auto")
    parser.add_argument(
        "--history",
        type=Path,
        default=DEFAULT_HISTORY,
        help="share media ordering hints between jobs; no answers stored",
    )
    args = parser.parse_args()
    run(
        args.root,
        {k: os.getenv("MIMO_PAYG_" + k) for k in "AB"},
        args.budget_cny,
        compact=args.compact,
        all_arms=args.all_arms,
        layout=args.layout,
        history_path=args.history,
    )
