"""Prospective MiMo layout evaluation. A plan is fixed before any paired call."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from itertools import zip_longest
from pathlib import Path

from mimo_cache import LayoutHistory
from mimo_payg import RATES, Meter, encode_request
from surface_cache import ARMS, LAYOUTS, counts, paired_intervals, prepare
from surface_eval import images, payload
from surface_payg import dispatch, lanes_for, routes_for
from surface_report import trial, write_trials

# The compact text is available, but the compact summary plus frames is withheld.
PRIME = tuple(a for a in ARMS if a != "frames_compact")


def batches(root):
    fresh = prepare(root / "new")
    repeated = prepare(root / "process")
    records = [c for c, _, _ in fresh + repeated]
    if any(len({c[k] for c in records}) != len(records) for k in ("id", "sha256")):
        raise ValueError("duplicate evaluation clip")
    return fresh, repeated


def cohort(case):
    # For each family, one clip per motion curve and per account/model assignment.
    return "legacy" if case["repeat"] in (0, 3) else "prefix"


def single_jobs(root):
    """Separate clips. One real layout per task, no paired control to warm the other order."""
    singles = prepare(root / "single")
    families = sorted({c["design"]["family"] for c, _, _ in singles})
    groups = [[], []]
    for item in singles:
        c = item[0]
        groups[(families.index(c["design"]["family"]) + c["repeat"]) % 2].append(item)
    old, new = groups
    return (
        ("single_seed", old, ("frames", "frames_after"), "legacy"),
        ("single_new", new, ARMS, "auto"),
        ("single_old", old, ARMS, "auto"),
        ("single_again", new, ARMS, "auto"),
        ("single_guard", old, ("frames_after",), "auto"),
    )


def run_single(root, work, keys, budget_cny):
    """Share all spending with the paired experiment, not its ordering metadata."""
    meter = Meter(work / "usage.sqlite", budget_cny)
    history = LayoutHistory(work / "single" / "mimo-layout.sqlite")
    for name, cases, arms, layout in single_jobs(root):
        print(name, len(cases), "clips", flush=True)
        guard_path = work / "guard-plan.json"
        if name == "single_guard" and not guard_path.exists():
            choices = {}
            for case, path, summaries in cases:
                media = images(path, case["frames"])
                for model, slot in lanes_for(case):
                    _, routes = routes_for(history, keys[slot], model, arms, media, summaries)
                    for arm in arms:
                        task = "/".join((case["id"], model, slot, arm))
                        choices[task] = routes[arm][0]
            guard_path.write_bytes((json.dumps(choices, sort_keys=True, indent=2) + "\n").encode())
        # The two original priming conditions predated format feedback. Preserve
        # them for comparison, then let the independent follow-up use feedback.
        rows = dispatch(
            cases,
            keys,
            meter,
            arms,
            history=history,
            layout=layout,
            namespace=name,
            guard=name != "single_seed",
        )
        print(name, len(rows), sum(r["layout"] == "legacy" for r in rows), "legacy", flush=True)
    return meter.session()


def plan(cases, history, keys, *, frozen=None, exact=False):
    """Read only the media, routing metadata and request bytes. Never consult scores."""
    proposals = {}
    for case, path, summaries in cases:
        media = images(path, case["frames"])
        for model, slot in lanes_for(case):
            if frozen is None:
                _, decisions = routes_for(
                    history, keys[slot], model, ARMS, media, summaries, exact=exact
                )
            for arm in ARMS:
                task = "/".join((case["id"], model, slot, arm))
                if frozen is None:
                    layout, reason = decisions[arm][0]
                else:
                    layout, reason = frozen[task]["layout"], frozen[task]["reason"]
                content = payload(arm, media, summaries, layout=layout)
                proposals[task] = dict(
                    layout=layout,
                    reason=reason,
                    digest=hashlib.sha256(encode_request(model, content)).hexdigest(),
                )
    return proposals


def freeze(work, name, cases, history, keys, meter):
    """Freeze decisions in the same transaction domain as the billing ledger."""
    with closing(meter.db()) as db, db:
        db.execute("begin immediate")
        db.execute("create table if not exists plans (name text primary key, data text)")
        row = db.execute("select data from plans where name=?", (name,)).fetchone()
        if row:
            data = row[0]
            frozen = json.loads(data)
            if plan(cases, history, keys, frozen=frozen) != frozen:
                raise ValueError("inputs changed since the pre-dispatch plan")
        else:
            existing = {
                row[0].split("/")[1]
                for row in db.execute(
                    "select task from attempts where task like 'prefix/%' or task like 'legacy/%'"
                )
            }
            if existing.intersection(c["id"] for c, _, _ in cases):
                raise ValueError("cannot create a retrospective plan")
            proposals = plan(cases, history, keys)
            data = json.dumps(proposals, sort_keys=True, indent=2) + "\n"
            db.execute("insert into plans values(?,?)", (name, data))
            if name == "repeat":
                order = trial_order(cases)
                followup = dict(
                    fit=order[:12],
                    held_out=order[12:],
                    n_started=db.execute("select count(*) from attempts").fetchone()[0],
                    paired_trial=hashlib.sha256(data.encode()).hexdigest(),
                    routes=plan(cases, history, keys, exact=True),
                )
                (work / "exact-plan.json").write_bytes(
                    (json.dumps(followup, sort_keys=True, indent=2) + "\n").encode()
                )
        print(
            name, "pre-dispatch plan SHA-256", hashlib.sha256(data.encode()).hexdigest(), flush=True
        )
    (work / f"{name}-plan.json").write_bytes(data.encode())


def trial_order(cases):
    lanes = [[c["id"] for c, _, _ in cases if c["repeat"] % 2 == p] for p in (0, 1)]
    return [item for pair in zip_longest(*lanes) for item in pair if item is not None]


def run(root, work, keys, budget_cny):
    work.mkdir(parents=True, exist_ok=True)
    fresh, repeated = batches(root)
    meter = Meter(work / "usage.sqlite", budget_cny)
    history = LayoutHistory(work / "mimo-layout.sqlite")
    if not all(keys.get(s) for s in "AB") or keys["A"] == keys["B"]:
        raise ValueError("two different pay-as-you-go credentials required")
    for layout in LAYOUTS:
        batch = [item for item in repeated if cohort(item[0]) == layout]
        print("prime", layout, len(batch), "clips", flush=True)
        rows = dispatch(
            batch,
            keys,
            meter,
            PRIME,
            layout="legacy" if layout == "legacy" else "auto",
            history=history,
            synchronized=True,
            guard=False,
        )
        if any(r["layout"] != layout for r in rows):
            raise ValueError("unexpected priming layout")
    # Both orders receive actual replies. One is the pre-selected automatic path.
    # The comparison requests never become hints for another phase.
    for name, cases in (("new", fresh), ("repeat", repeated)):
        freeze(work, name, cases, history, keys, meter)
        rows = dispatch(cases, keys, meter, ARMS, paired=True)
        chosen = json.loads((work / f"{name}-plan.json").read_bytes())
        if not {p["digest"] for p in chosen.values()} <= {r["digest"] for r in rows}:
            raise ValueError("planned request missing")
    return meter.session()


def group_counts(rows):
    return {
        "all": counts(rows),
        "text": counts([r for r in rows if not r["arm"].startswith("frames")]),
        "media": counts([r for r in rows if r["arm"].startswith("frames")]),
        "same_media_request": counts([r for r in rows if r["arm"] in ("frames", "frames_after")]),
        "changed_summary": counts([r for r in rows if r["arm"] == "frames_compact"]),
        "slots": {s: counts([r for r in rows if r["slot"] == s]) for s in "AB"},
        "models": {m: counts([r for r in rows if r["model"] == m]) for m in RATES},
    }


def compare(rows):
    """Select the frozen route, never the cheapest/correct answer after dispatch."""
    groups = {layout: [r for r in rows if r["layout"] == layout] for layout in LAYOUTS}
    if all(r["prior"] in LAYOUTS for r in rows):
        groups["retain"] = [r for r in rows if r["layout"] == r["prior"]]
    controls = tuple(groups)
    groups["auto"] = [r for r in rows if r["layout"] == r["planned"]]
    stats = {name: group_counts(group) for name, group in groups.items()}
    for control in controls:
        # Map to the generic paired bootstrap's two labels: B (auto) minus A (fixed).
        paired = [
            {**r, "layout": label}
            for strategy, label in ((control, "legacy"), ("auto", "prefix"))
            for r in groups[strategy]
        ]
        stats["vs_" + control] = paired_intervals(paired)
    return stats


def aggregate(rows):
    fresh = [r for r in rows if r["phase"] == "new"]
    repeat = [r for r in rows if r["phase"] == "repeat"]
    return {
        "physical_calls": counts(rows),
        "prime": counts([r for r in rows if r["phase"] == "prime"]),
        "new": compare(fresh),
        "repeat": compare(repeat),
        **{
            "repeat_" + prior: compare([r for r in repeat if r["prior"] == prior])
            for prior in LAYOUTS
        },
    }


def exact_estimates(rows, split):
    """Keep the provisional media-only rule separate from the full-request policy."""
    fixed = []
    for r in rows:
        if r["phase"] != "repeat":
            continue
        task = "/".join(r[k] for k in ("id", "model", "slot", "arm"))
        proposal = split["routes"][task]
        if r["layout"] == proposal["layout"] and r["digest"] != proposal["digest"]:
            raise ValueError("exact-route request mismatch")
        fixed.append({**r, "planned": proposal["layout"]})
    fit = set(split["fit"])
    test = set(split["held_out"])
    if fit & test or fit | test != {r["id"] for r in fixed}:
        raise ValueError("invalid prospective split")
    if any(int(r["seq"]) <= split["n_started"] for r in fixed if r["id"] in test):
        raise ValueError("held-out requests already started")
    return {
        "fit": compare([r for r in fixed if r["id"] in fit]),
        "held_out": compare([r for r in fixed if r["id"] in test]),
        "held_out_legacy": compare(
            [r for r in fixed if r["id"] in test and r["prior"] == "legacy"]
        ),
        "media_only_held_out": group_counts(
            [
                r
                for r in rows
                if r["phase"] == "repeat" and r["id"] in test and r["planned"] == r["layout"]
            ]
        ),
    }


def single_score(root, attempts):
    singles = []
    for name, cases, arms, _ in single_jobs(root):
        for case, path, summaries in cases:
            media = images(path, case["frames"])
            for model, slot in lanes_for(case):
                for arm in arms:
                    task = "/".join((name, case["id"], model, slot, arm))
                    digest, cost, raw = attempts.pop(task)
                    verified = trial(case, model, slot, arm, cost, raw)
                    matching = [
                        variant
                        for variant in LAYOUTS
                        if hashlib.sha256(
                            encode_request(model, payload(arm, media, summaries, layout=variant))
                        ).hexdigest()
                        == digest
                    ]
                    if (
                        len(matching) != 1
                        or verified["digest"] != digest
                        or verified["status"] != 200
                    ):
                        raise ValueError("invalid single-route receipt")
                    singles.append(dict(phase=name, layout=matching[0], **verified))
    return singles


def single_counts(rows):
    return {
        name: counts([r for r in rows if r["phase"] == name])
        for name in sorted({r["phase"] for r in rows})
    }


def export(root, work, out):
    """Verify every request digest, account pairing, cost, score and pre-dispatch choice."""
    fresh, repeated = batches(root)
    uri = (work / "usage.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        plans = dict(db.execute("select name,data from plans"))
        attempts = {
            t: (d, a, r)
            for t, d, a, r in db.execute(
                "select task,digest,amount,receipt from attempts order by rowid"
            )
        }
    sequence = {task: i for i, task in enumerate(attempts, start=1)}
    if set(plans) != {"new", "repeat"}:
        raise ValueError("missing pre-dispatch plan")
    rows = []
    for phase, cases in (("prime", repeated), ("new", fresh), ("repeat", repeated)):
        choices = json.loads(plans.get(phase, "{}"))
        for case, path, summaries in cases:
            media = images(path, case["frames"])
            prior = "none" if phase == "new" else cohort(case)
            for model, slot in lanes_for(case):
                for arm in PRIME if phase == "prime" else ARMS:
                    base = "/".join((case["id"], model, slot, arm))
                    choice = choices.pop(base) if phase != "prime" else None
                    layouts = (prior,) if phase == "prime" else LAYOUTS
                    if phase != "prime" and (
                        not isinstance(choice, dict)
                        or set(choice) != {"layout", "reason", "digest"}
                        or choice["layout"] not in LAYOUTS
                        or choice["reason"]
                        not in (
                            "new_media",
                            "recent_media",
                            "expired",
                            "cold_twice",
                            "no_history",
                            "shared_instruction",
                        )
                    ):
                        raise ValueError("invalid choice")
                    for layout in layouts:
                        name = base if phase == "prime" else layout + "/" + base
                        digest, amount, raw = attempts.pop(name)
                        packet = payload(arm, media, summaries, layout=layout)
                        expected = hashlib.sha256(encode_request(model, packet)).hexdigest()
                        result = trial(case, model, slot, arm, amount, raw)
                        if digest != expected or result["digest"] != expected:
                            raise ValueError("receipt content mismatch")
                        if choice and choice["layout"] == layout and choice["digest"] != digest:
                            raise ValueError("paid answer differs from plan")
                        if result["status"] != 200:
                            raise ValueError("incomplete comparison")
                        rows.append(
                            dict(
                                phase=phase,
                                seq=sequence[name],
                                prior=prior,
                                layout=layout,
                                planned=choice["layout"] if choice else "",
                                reason=choice["reason"] if choice else "",
                                sent_s=json.loads(raw)["sent_at"],
                                **result,
                            )
                        )
        if choices:
            raise ValueError("extraneous plan entry")
    singles = single_score(root, attempts) if any(k.startswith("single_") for k in attempts) else []
    if attempts:
        raise ValueError("unexpected additional receipts")
    origin = min(r["sent_s"] for r in rows)
    for r in rows:
        r["sent_s"] -= origin
    scores = aggregate(rows)
    exact_raw = (work / "exact-plan.json").read_bytes()
    split = json.loads(exact_raw)
    if (
        split["paired_trial"] != hashlib.sha256(plans["repeat"].encode()).hexdigest()
        or split["fit"] + split["held_out"] != trial_order(repeated)
        or len(split["fit"]) != 12
    ):
        raise ValueError("unexpected exact-route plan")
    scores["exact"] = exact_estimates(rows, split)
    if singles:
        scores["single"] = single_counts(singles)
        scores["physical_calls"] = counts(rows + singles)
    out.mkdir(parents=True, exist_ok=True)
    write_trials(out / "trials.csv", rows)
    if singles:
        write_trials(out / "single.csv", singles)
        guard = json.loads((work / "guard-plan.json").read_bytes())
        checked = {}
        for row in singles:
            if row["phase"] != "single_guard":
                continue
            task = "/".join(row[k] for k in ("id", "model", "slot", "arm"))
            layout, reason = guard[task]
            if layout != row["layout"] or reason not in (
                "recent_media",
                "cold_twice",
                "format_failure",
                "new_combination",
                "expired",
                "new_media",
                "no_history",
            ):
                raise ValueError("guard plan mismatch")
            checked[task] = [layout, reason]
        (out / "guard-plan.json").write_bytes(
            (json.dumps(checked, sort_keys=True, indent=2) + "\n").encode()
        )
    (out / "exact-plan.json").write_bytes(exact_raw)
    for name, data in plans.items():
        (out / f"{name}-plan.json").write_bytes(data.encode())
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return rows + singles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="extracted new/ and process/ clips")
    parser.add_argument("work", type=Path, help="private ledgers and layout history")
    parser.add_argument("out", type=Path, help="public, scoreable results")
    parser.add_argument("--budget-cny", help="opt in to paid calls before offline scoring")
    parser.add_argument("--single", action="store_true", help="include single-route validation")
    args = parser.parse_args()
    if args.budget_cny is not None:
        keys = {s: os.getenv("MIMO_PAYG_" + s) for s in "AB"}
        run(args.root, args.work, keys, args.budget_cny)
        if args.single:
            run_single(args.root, args.work, keys, args.budget_cny)
    export(args.root, args.work, args.out)


if __name__ == "__main__":
    main()
