"""Score retained observations independently from same-track identity across a full occlusion."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench import identity_occlusion_eval as trial
from bench import motion_group_eval as groups
from bench import pure_parts_eval as base

GEOMETRY_FIELDS = {
    "frame_size_px",
    "last_frame_color_grid_size",
    "color_regions_in_grid_coordinates",
    "motion_segments_in_source_pixels",
    "meaning",
    "color_region_columns",
    "omitted_color_regions",
}


def check_paired_packet(packet):
    if set(packet) != {"kind", "geometry", "parts", "padding"} or packet["kind"] != "sequence":
        raise ValueError("unexpected model-visible packet fields")
    geometry = packet["geometry"]
    if set(geometry) != GEOMETRY_FIELDS or any(
        set(segment) != {"region", "t_start_ms", "t_end_ms", "kind", "confidence"}
        for segment in geometry["motion_segments_in_source_pixels"]
    ):
        raise ValueError("unexpected model-visible geometry fields")


def matches_frozen_digest(raw: bytes, digest: str) -> bool:
    """Accept LF and CRLF checkouts of the same frozen manifest."""
    lf = raw.replace(b"\r\n", b"\n")
    return any(base.sha(form) == digest for form in (raw, lf, lf.replace(b"\n", b"\r\n")))


def verify_inputs(out, tokenizer_path):
    """Check the pre-recorded baseline, sample hashes and complete requests before billing."""
    design = base.read(out / "design.json")
    for field in ("study", "sources"):
        if not matches_frozen_digest(
            (out / f"{field}.json").read_bytes(), design[field + "_sha256"]
        ):
            raise ValueError(f"frozen {field} manifest changed")
    plan = base.read(out / "plan.json")
    paired = plan["variants"] in (trial.FOREGROUND_VARIANTS, trial.MICRO_VARIANTS)
    if not paired and plan["variants"] != ["detail_motion", "reappearance_motion"]:
        raise ValueError("wrong study variants")
    if paired:
        study = base.read(out / "study.json")
        protocol = trial.PAIRED_PROTOCOLS.get(study["protocol"])
        expected_clips = [
            [case["source"], case["frame_ids"][0], case["disappearances"]]
            for case in plan["cases"].values()
        ]
        if (
            design["anchor_count"] != 24
            or design["model"] != plan["model"]
            or design["model_visible_wire_version"] != trial.FOREGROUND_WIRE_VERSION
            or design["token_budget"] != plan["input_tokens"]
            or plan["input_tokens"] != trial.BUDGET
            or design["repeats_per_clip_per_arm"] != plan["repeats"]
            or plan["repeats"] != 3
            or protocol is None
            or protocol[0] != plan["variants"]
            or design["native_variants"]
            != [f"svsg.contour-texture-motion/{v}" for v in protocol[1]]
            or (study["dataset"], study["sample_ms"]) != (plan["dataset"], plan["sample_ms"])
            or expected_clips != study["clips"]
        ):
            raise ValueError("plan disagrees with the frozen paired design")
        if plan["variants"] == trial.MICRO_VARIANTS and not matches_frozen_digest(
            (out / "analysis-plan.json").read_bytes(), design["analysis_plan_sha256"]
        ):
            raise ValueError("prespecified analysis plan changed")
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
        start = case["frame_ids"][0]
        if paired and (
            case["frame_ids"] != list(range(start, start + 8))
            or case["actions"]
            != [[a, "temporarily_occludes", b] for a, b, _, _ in case["disappearances"]]
        ):
            raise ValueError("frame sequence or reference actions differ from the frozen study")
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
            if paired:
                check_paired_packet(pkt)
            measured = pkt["parts"]
            version_ok = (
                measured["version"] == trial.FOREGROUND_WIRE_VERSION
                if paired
                else measured["version"].endswith(revision)
            )
            if paired and tuple(measured) != trial.FOREGROUND_FIELDS:
                raise ValueError("the model-visible wire layout changed")
            if len(measured["parts"]) != design["anchor_count"] or not version_ok:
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
                raise ValueError("baseline output differs from the frozen code")
            pair[mode] = pkt["geometry"]
        if pair["before"] != pair["after"]:
            raise ValueError("common geometry differs between arms")


def observed_instances(parts, masks):
    """Decode compact rows against scoring masks. None marks a missing measurement."""
    size = np.asarray(parts["analysis_size"])
    scale = parts["xy_scale"]
    for _, _, final, earlier in parts["parts"]:
        yield [
            None if point is None else base.mask_instance(point, mask, size, scale)
            for point, mask in zip([*earlier, final], masks, strict=True)
        ]


def audit(parts, masks, frames, events):
    """Separate a measured reappearance from identity that persists through the final sample."""
    n = len(masks)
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
    for ids in observed_instances(parts, masks):
        observations = [(t, ident) for t, ident in enumerate(ids) if ident is not None]
        if not observations:
            raise ValueError("fragment has no measured coordinate")
        paths.append(ids)
        counts["fragments"] += 1
        counts["historical_only"] += ids[-1] is None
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


def action_subsets(plan, rows, review):
    """Rescore entire clips with pre-reviewed actor identity and visually clear full hiding."""
    events = {
        (r["sequence"], r["occluder_id"], r["target_id"], r["last_seen"], r["first_return"]): r
        for r in review["events"]
    }
    cases = plan["cases"]
    expected = {(c["source"], *e) for c in cases.values() for e in c["disappearances"]}
    negatives = {c["source"] for c in cases.values() if not c["disappearances"]}
    if set(events) != expected or set(review["negative_sequences"]) != negatives:
        raise ValueError("action review does not match frozen cases and occlusion events")
    result = {}
    for name in ("clear_actor", "clear_actor_and_full_hide"):
        keys = []
        for key, case in cases.items():
            annotations = [events[(case["source"], *event)] for event in case["disappearances"]]
            if all(r["actor_attribution"] == "clear" for r in annotations) and (
                name == "clear_actor" or all(r["strict_action"] for r in annotations)
            ):
                keys.append(key)
        counts = {}
        for mode in ("before", "after"):
            subset = [r for r in rows if r["mode"] == mode and r["case"] in keys]
            counts[mode] = {
                field: sum(r["grounded"][field] for r in subset) for field in ("tp", "fp", "fn")
            }
            counts[mode]["format_fail"] = sum(r["status"] == "format_fail" for r in subset)
        result[name] = {"cases": keys, "grounded_actions": counts}
    return result


def recovered_localization(out, plan, rows):
    """Report valid boxes in format-failed answers without crediting an undelivered action."""
    totals = {mode: Counter() for mode in ("before", "after")}
    repairs = []
    for row in rows:
        key, mode, rep = row["case"], row["mode"], row["repeat"]
        obj = row["objects"]
        if row["status"] == "format_fail":
            totals[mode]["format_fail"] += 1
            raw = base.read(out / "calls" / f"{key}-{mode}-{rep}.json")["text"].strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = raw.partition("\n")[2][:-3]
            try:
                data = json.loads(raw)
                if isinstance(data, dict) and "objects" in data:
                    candidates = data["objects"]
                elif isinstance(data, dict) and "box" in data and "label" in data:
                    candidates = [data]
                elif isinstance(data, list) and data:
                    candidates = data
                else:
                    raise ValueError("unrecognized box envelope")
                pred, _ = base.parse(base.packed({"objects": candidates, "actions": []}))
                obj = base.score_objects(pred, plan["cases"][key]["targets"], plan["iou"])
                totals[mode]["recoverable_answers"] += 1
                repairs.append({"case": key, "mode": mode, "repeat": rep, "objects": obj})
            except (ValueError, KeyError, TypeError, IndexError):
                totals[mode]["unrecoverable_answers"] += 1
        for metric in ("tp", "fp", "fn"):
            totals[mode][metric] += obj[metric]
    return {"totals": totals, "recoverable_answers": repairs}


def check_foreground_lock(out, *, before_calls=False):
    """Seal model instructions and the independent action review before accepting answers."""
    path = out / "input-lock.json"
    filenames = ("design.json", "study.json", "sources.json", "source-validation.json", "plan.json")
    digests = {
        name: base.sha((out / name).read_bytes().replace(b"\r\n", b"\n")) for name in filenames
    }
    if path.exists():
        if base.read(path) != digests:
            raise ValueError("a locked input or action-reference file changed")
    elif before_calls and not (out / "calls").exists():
        action_subsets(base.read(out / "plan.json"), [], base.read(out / "source-validation.json"))
        base.save(path, digests)
    else:
        raise ValueError("missing input lock for foreground calls")


def score(data: Path, out: Path):
    plan = base.read(out / "plan.json")
    paired = plan["variants"] in (trial.FOREGROUND_VARIANTS, trial.MICRO_VARIANTS)
    if not paired and plan["variants"] != ["detail_motion", "reappearance_motion"]:
        raise ValueError("unexpected measurement variants for reappearance scoring")
    if paired:
        check_foreground_lock(out)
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
    report = {"total": totals, "cases": cases, "sensitivity": groups.sensitivity(out, plan, rows)}
    if paired:
        review = base.read(out / "source-validation.json")
        report["action_reference_sensitivity"] = action_subsets(plan, rows, review)
        report["localization_with_envelope_recovery"] = recovered_localization(out, plan, rows)
    base.save(out / "comparison.json", report)
