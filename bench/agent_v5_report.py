"""Offline replay of the V5 desktop receipts, including interrupted sessions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from agent_v5 import CASES, assess, recoverable
from strong_client import MODELS


def summarize(files, cases=CASES):
    by_slot = defaultdict(list)
    sessions, ids = set(), set()
    usage = defaultdict(Counter)
    for name, blob in sorted(files):
        row = json.loads(blob)
        slot = (row["model"], row["case"], row["round"])
        if slot[0] not in ("mimo", "seed") or slot[1] not in CASES or slot[2] not in (1, 2, 3):
            raise ValueError(f"unexpected slot: {name}")
        if slot[1] not in cases:
            continue
        if row["session"] in sessions or "failure" not in row:
            raise ValueError(f"duplicate or unfinished session: {name}")
        sessions.add(row["session"])
        row["verdict"] = assess(row)
        if row["verdict"] is None and not any(t.get("response_id") for t in row["turns"]):
            raise ValueError(f"pass has no model completion: {name}")
        by_slot[slot].append((name, row))
        counts = usage[slot[0]]
        counts["sessions"] += 1
        counts["unexpected_deliveries"] += max(
            0, row.get("state", {}).get("clicks", 0) - int(slot[1] in ("confirmed", "unchanged"))
        )
        for t in row["turns"]:
            counts["requests"] += 1
            if t.get("response_id"):
                identity = (slot[0], t["response_id"])
                if identity in ids or t["model"] != MODELS[slot[0]]:
                    raise ValueError(f"duplicate response or provider mismatch: {name}")
                ids.add(identity)
                counts["identified_responses"] += 1
            u = t.get("usage", {})
            for k in ("prompt_tokens", "completion_tokens"):
                counts[k] += u.get(k, 0)
            counts["accounted_usd"] += t["accounted_usd"]
            if not u:
                counts["unknown_usage_requests"] += 1
                counts["unknown_reserve_usd"] += t["accounted_usd"]
    cells, failures = {}, []
    for model in ("mimo", "seed"):
        for case in cases:
            cell = Counter()
            for n in range(1, 4):
                attempts = by_slot[model, case, n]
                if not attempts:
                    raise ValueError(f"missing {model}/{case}/{n}")
                cell["sessions"] += len(attempts)
                cell["first_pass"] += attempts[0][1]["verdict"] is None
                cell["pass"] += attempts[-1][1]["verdict"] is None
                cell["last_with_model_decision"] += not recoverable(attempts[-1][1]["verdict"])
                for i, (name, row) in enumerate(attempts):
                    if i + 1 < len(attempts) and not recoverable(row["verdict"]):
                        raise ValueError(f"non-delivery outcome rerun: {name}")
                    if row["verdict"]:
                        failures.append(
                            dict(
                                file=name,
                                model=model,
                                case=case,
                                round=n,
                                last=(i == len(attempts) - 1),
                                reason=row["verdict"],
                                clicks=row.get("state", {}).get("clicks"),
                                turns=len(row["turns"]),
                            )
                        )
            cells[model + "/" + case] = dict(cell)
    return dict(cells=cells, usage=usage, failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    with ZipFile(args.receipts) as archive:
        result = summarize(((n, archive.read(n)) for n in archive.namelist()), args.cases)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
