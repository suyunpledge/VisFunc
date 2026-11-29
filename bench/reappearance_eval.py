"""Score retained observations independently from same-track identity across a full occlusion."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench import identity_occlusion_eval as trial
from bench import motion_group_eval as groups
from bench import pure_parts_eval as base


def matches_frozen_digest(raw: bytes, digest: str) -> bool:
    """The frozen Windows manifests used CRLF; Git's LF checkout must authenticate identically."""
    return (
        base.sha(raw) == digest
        or base.sha(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == digest
    )


def verify_inputs(out, tokenizer_path):
    """Check the pre-recorded baseline, sample hashes and complete requests before billing."""
    design = base.read(out / "design.json")
    for field in ("study", "sources"):
        if not matches_frozen_digest(
            (out / f"{field}.json").read_bytes(), design[field + "_sha256"]
        ):
            raise ValueError(f"frozen {field} manifest changed")
    plan = base.read(out / "plan.json")
    if plan["variants"] != ["detail_motion", "reappearance_motion"]:
        raise ValueError("wrong study variants")
    tokenizer, overhead = trial.local_budget(tokenizer_path)
    if (
        overhead != plan["wrapper_tokens"]
        or base.sha(tokenizer_path.read_bytes()) != plan["tokenizer_sha256"]
    ):
        raise ValueError("tokenizer differs from the frozen plan")
    sources = {r["sequence"]: r for r in base.read(out / "sources.json")["sequence_sources"]}
    for key, case in plan["cases"].items():
        src = sources[case["source"]]
        if (case["image_sha256"], case["mask_sha256"]) != (src["rgb_sha256"], src["mask_sha256"]):
            raise ValueError("case frames or scoring annotations changed")
        pair = {}
        for mode, revision in (("before", "/4"), ("after", "/5")):
            blocks = base.request_parts(out, plan, key, mode)
            if [p["type"] for p in blocks] != ["text", "text"] or case["source"] in blocks[1][
                "text"
            ]:
                raise ValueError("unexpected model-visible source information or media")
            message = "".join(p["text"] for p in blocks)
            if (
                len(tokenizer.encode(message, add_special_tokens=False).ids) + overhead
                != trial.BUDGET
            ):
                raise ValueError("request is not exactly 5,500 input tokens")
            pkt = base.read(out / "packets" / f"{key}-{mode}.json")
            measured = pkt["parts"]
            if len(measured["parts"]) != design["anchor_count"] or not measured["version"].endswith(
                revision
            ):
                raise ValueError("unexpected fragment count or measurement version")
            for _, _, anchor, earlier in measured["parts"]:
                if len(earlier) != len(case["frame_ids"]) - 1:
                    raise ValueError("trajectory and frame counts disagree")
                seen = [point for point in [*earlier, anchor] if point is not None]
                if not seen or any(
                    len(point) != 2 or not all(0 <= v <= measured["xy_scale"] for v in point)
                    for point in seen
                ):
                    raise ValueError("empty or invalid measured trajectory")
            if (
                mode == "before"
                and base.sha(base.packed(measured).encode()) != design["baseline_parts_sha256"][key]
            ):
                raise ValueError("V4 output differs from the frozen code")
            pair[mode] = pkt["geometry"]
        if pair["before"] != pair["after"]:
            raise ValueError("common geometry differs between arms")


def audit(parts, masks, frames, events):
    """Separate a measured reappearance from identity that persists through the final sample."""
    n = len(masks)
    size = np.asarray(parts["analysis_size"])
    scale = parts["xy_scale"]
    samples = [sample[0] for sample in parts["samples"]]
    if samples != frames or len(parts["parts"]) > 24:
        raise ValueError("unexpected source frames or fragment count")
    paths = []
    counts = Counter()
    covered = set()
    final_ids = {v for v in np.unique(masks[-1]) if 2000 <= v < 3000}
    visible = {
        (t, int(v)) for t, mask in enumerate(masks) for v in np.unique(mask) if v in final_ids
    }
    for _, _, final, earlier in parts["parts"]:
        values = [*earlier, final]
        ids = [
            None if point is None else base.mask_instance(point, mask, size, scale)
            for point, mask in zip(values, masks, strict=True)
        ]
        observations = [(t, ident) for t, ident in enumerate(ids) if ident is not None]
        if not observations:
            raise ValueError("fragment has no measured coordinate")
        paths.append(ids)
        counts["fragments"] += 1
        counts["historical_only"] += final is None
        for (t, a), (u, b) in zip(observations[:-1], observations[1:], strict=True):
            if 2000 <= a < 3000 and 2000 <= b < 3000:
                link = "adjacent" if u == t + 1 else "gap"
                counts[link + "_person_links"] += 1
                counts[link + "_switches"] += a != b
        # Maintain comparability with the prior benchmark: only the measured tail of a
        # track ending on the same final-frame individual contributes to track coverage.
        if ids[-1] in final_ids:
            tail = []
            for t, ident in reversed(observations):
                if ident != ids[-1]:
                    break
                tail.append((t, ident))
            if len(tail) >= 2:
                covered.update(tail)
    for part_index, left, right, *_ in parts.get("bridge_checks", ()):
        trail = paths[part_index]
        a, b = trail[left], trail[right]
        if (
            a is None
            or b is None
            or right <= left + 1
            or any(v is not None for v in trail[left + 1 : right])
        ):
            raise ValueError("bridge check disagrees with measured coordinates")
        counts["checked_bridges"] += 1
        if 2000 <= a < 3000 and 2000 <= b < 3000:
            counts["checked_same_person" if a == b else "checked_other_person"] += 1
        elif 2000 <= a < 3000 or 2000 <= b < 3000:
            counts["checked_one_person"] += 1
        else:
            counts["checked_neither_person"] += 1
    counts.update(eligible=len(visible), covered=len(covered))
    details = []
    for actor, hidden, lo, hi in events:
        left, right = frames.index(lo), frames.index(hi)
        if (
            right <= left + 1
            or actor not in final_ids
            or hidden not in final_ids
            or (left, hidden) not in visible
            or (right, hidden) not in visible
            or any((t, hidden) in visible for t in range(left + 1, right))
        ):
            raise ValueError("reference disappearance contradicts the scoring masks")
        first, historical, local, persistent, two_sided = [], [], [], [], []
        for k, ids in enumerate(paths):
            if ids[right] == hidden:
                first.append(k)
                if ids[-1] is None:
                    historical.append(k)
            before = [(t, v) for t, v in enumerate(ids[: left + 1]) if v is not None]
            after = [(t, ids[t]) for t in range(right, n) if ids[t] is not None]
            if (
                not before
                or not after
                or before[-1][1] != hidden
                or after[0][1] != hidden
                or any(v is not None for v in ids[left + 1 : right])
            ):
                continue
            local.append(k)
            if ids[-1] == hidden and all(v == hidden for _, v in after):
                persistent.append(k)
                if len(before) >= 2 and before[-2][1] == hidden and len(after) >= 2:
                    two_sided.append(k)
        row = {
            "actor": actor,
            "hidden": hidden,
            "left": lo,
            "right": hi,
            "first": first,
            "historical_first": historical,
            "local": local,
            "strict": persistent,
            "two_sided": two_sided,
        }
        details.append(row)
        counts["events"] += 1
        for field in ("first", "historical_first", "local", "strict", "two_sided"):
            counts[field] += bool(row[field])
    return counts, details


def score(data: Path, out: Path):
    plan = base.read(out / "plan.json")
    if plan["variants"] != ["detail_motion", "reappearance_motion"]:
        raise ValueError("expected the V4 and V5 comparison")
    base.score(out)
    rows = base.read(out / "scores.json")
    totals: dict[str, Counter] = {"before": Counter(), "after": Counter()}
    cases = {}
    for key, case in plan["cases"].items():
        masks = []
        for i, digest in zip(case["frame_ids"], case["mask_sha256"], strict=True):
            raw = (data / plan["dataset"] / case["source"] / f"{i:06d}.mask.png").read_bytes()
            if base.sha(raw) != digest:
                raise ValueError("scoring mask checksum changed")
            masks.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED))
        cases[key] = {}
        for mode in totals:
            packet = base.read(out / "packets" / f"{key}-{mode}.json")
            stats, details = audit(
                packet["parts"], masks, case["frame_ids"], case["disappearances"]
            )
            for row in rows:
                if (row["case"], row["mode"]) != (key, mode):
                    continue
                log = base.read(out / "calls" / f"{key}-{mode}-{row['repeat']}.json")
                if (
                    not log["ok"]
                    or log["served_model"] != plan["model"]
                    or log["usage"]["prompt_tokens"] != trial.BUDGET
                ):
                    raise ValueError("invalid model, delivery or provider token count")
                stats["prompt_tokens"] += log["usage"]["prompt_tokens"]
                stats["completion_tokens"] += log["usage"]["completion_tokens"]
                stats[row["status"]] += 1
                for name in ("objects", "grounded", "semantic"):
                    for kind in ("tp", "fn", "fp"):
                        stats[name + "_" + kind] += row[name][kind]
            totals[mode].update(stats)
            cases[key][mode] = {"counts": dict(stats), "events": details}
    base.save(
        out / "comparison.json",
        {"total": totals, "cases": cases, "sensitivity": groups.sensitivity(out, plan, rows)},
    )
