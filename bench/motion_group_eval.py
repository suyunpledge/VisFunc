"""Matched-budget text-only trial on held-back DAVIS person and animal occlusions."""

import argparse
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from motionspec import analyze
from PIL import Image

from bench import pure_parts_eval as base

# Ground truth was fixed using source images and annotation IDs before model calls.
CASES = {
    "judo": (12, {1: "person", 2: "person"}, [(1, "grapple", None), (2, "grapple", None)]),
    "lab-coat": (18, dict.fromkeys([3, 4, 5], "person"), []),
    "lindy-hop": (
        50,
        dict.fromkeys(range(1, 9), "person"),
        [(i, "dance", None) for i in range(1, 9)],
    ),
    "dogs-jump": (4, {1: "dog", 2: "dog", 3: "person"}, [(2, "jump", None)]),
}
VERBS = {**base.VERBS, "dance": False, "grapple": False}
PROMPT = base.PROMPT.replace(
    "fly(actor,null).", "fly(actor,null), dance(actor,null), grapple(actor,null)."
).replace(
    "Output only JSON.",
    "The packet declares fragment column order. co_motion lists zero-based fragment "
    "indices with similar movement, not certified object identities. Each coordinate is scaled "
    "independently. Ignore the trailing padding field. Output only JSON.",
)
BUDGET = 5500


def compact(parts):
    # Identical lossless wire layout for both protocols.
    keys = ["cell", "poly", "anchor", "earlier_xy"]
    return {**parts, "part_columns": keys, "parts": [[p[k] for k in keys] for p in parts["parts"]]}


def geometry_context(geometry):
    # Both arms retain the same eight largest available color-region records.
    field = "color_regions_in_grid_coordinates"
    rows = geometry[field]
    keys = ["box", "area_px", "rgba", "shape", "centroid_x", "centroid_y"]
    selected = sorted(rows, key=lambda row: -row["area_px"])[:8]
    return {
        **geometry,
        "color_region_columns": keys,
        "omitted_color_regions": len(rows) - len(selected),
        field: [
            [round(row[k], 1) if k.startswith("centroid_") else row[k] for k in keys]
            for row in selected
        ],
    }


def prepare(data, out, *, occlusion_stress=False):
    from pedestrian_clips import geometry_summary

    if (out / "plan.json").exists():
        raise ValueError("freeze into a new directory")
    plan = dict(
        model=base.MODEL,
        prompt=PROMPT,
        verbs=VERBS,
        repeats=3,
        iou=0.5,
        input_tokens=BUDGET,
        cases={},
    )
    # Separate acquisition focused on two verified disappearances after the original four clips.
    scenes = {"india": (26, {2: "person", 3: "person"}, [])} if occlusion_stress else CASES
    stride = 6 if occlusion_stress else 2
    for n, (source, (start, labels, actions)) in enumerate(scenes.items(), 1):
        key = f"v{n}"
        frames = list(range(start, start + 8 * stride, stride))
        folder = data / "davis" / source
        photos = [(folder / f"{i:05d}.jpg").read_bytes() for i in frames]
        masks = [(folder / f"{i:05d}.png").read_bytes() for i in frames]
        rasters = [base.RasterFunction.from_image(im) for im in photos]
        bgr = [cv2.cvtColor(np.asarray(r.to_image()), cv2.COLOR_RGBA2BGR) for r in rasters]
        segments = analyze(bgr, fps=25 / stride, sheets=False, max_dim=480)["segments"]
        geometry = geometry_context(geometry_summary(base.describe_raster(rasters[-1]), segments))
        samples = [(i, 40 * i, r) for i, r in zip(frames, rasters, strict=True)]
        hashes = {}
        for mode in ("before", "after"):
            parts = base.compile_parts(samples, group_motion=mode == "after")
            packet = dict(kind="sequence", geometry=geometry, parts=compact(parts), padding=".")
            base.save(out / "packets" / f"{key}-{mode}.json", packet)
            hashes[mode] = base.sha(base.packed(packet).encode())
        with Image.open(io.BytesIO(masks[-1])) as image:
            mask = np.array(image)
        targets = []
        for ident, label in labels.items():
            y, x = np.where(mask == ident)
            box = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1]) / np.tile(
                mask.shape[::-1], 2
            )
            targets.append(dict(id=ident, label=label, bbox_px=(1000 * box).tolist()))
        plan["cases"][key] = dict(
            source=source,
            frame_ids=frames,
            jpeg_sha256=list(map(base.sha, photos)),
            mask_sha256=list(map(base.sha, masks)),
            actions=actions,
            targets=targets,
            packets=hashes,
        )
    base.save(out / "plan.json", plan)


def calibrate(out):
    """Measure prompt length with independent one-output-token requests."""
    import client
    import providers

    if (out / "calls").exists():
        raise ValueError("cannot recalibrate a scored cohort")
    plan = base.read(out / "plan.json")
    p = providers.find(base.read(base.MOTION_BENCH / "providers-hard.json")[base.MODEL])
    if p.model != base.MODEL or urlsplit(p.base_url).hostname not in {
        "token-plan-cn.xiaomimimo.com",
        "token-plan.xiaomimimo.com",
    }:
        raise ValueError("expected MiMo Token Plan")

    def one(job):
        key, mode = job
        path = out / "packets" / f"{key}-{mode}.json"
        pkt = base.read(path)
        if base.sha(base.packed(pkt).encode()) != plan["cases"][key]["packets"][mode]:
            raise ValueError("uncalibrated packet digest mismatch")
        logs = []
        for _ in range(4):
            blocks = [client.text(plan["prompt"]), client.text(base.packed(pkt))]
            result = client.chat(
                p.base_url,
                p.key,
                p.model,
                blocks,
                max_tokens=1,
                extra={"temperature": 0, "thinking": {"type": "disabled"}},
            )
            logs.append(
                {k: result.get(k) for k in ("response_id", "ok", "status", "usage", "error")}
            )
            base.save(out / "calibration" / f"{key}-{mode}.json", logs)
            if not result["ok"]:
                raise RuntimeError(f"calibration {key}-{mode}: HTTP {result['status']}")
            delta = plan["input_tokens"] - result["usage"]["prompt_tokens"]
            if delta == 0:
                return key, mode, pkt
            dots = pkt["padding"].count(".") + delta
            if dots < 1:
                raise ValueError(f"{key}-{mode} exceeds the fixed budget")
            pkt["padding"] = "." + " ." * (dots - 1)
        raise RuntimeError("could not exactly match token budget")

    jobs = [(k, m) for k in plan["cases"] for m in ("before", "after")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        packets = list(pool.map(one, jobs))
    for key, mode, pkt in packets:
        base.save(out / "packets" / f"{key}-{mode}.json", pkt)
        plan["cases"][key]["packets"][mode] = base.sha(base.packed(pkt).encode())
    plan["calibrated"] = True
    base.save(out / "plan.json", plan)


def audit(packet, masks, labels, identity_labels=None):
    identity_labels = labels if identity_labels is None else identity_labels
    parts = packet["parts"]
    size = np.array(parts["analysis_size"])
    ids = []
    count = Counter()
    hits = set()
    eligible = {(i, k) for i, mask in enumerate(masks) for k in labels if np.any(mask == k)}
    # A brief total disappearance must be visible on both sides of 1-2 empty samples.
    short_absences = set()
    for ident in labels:
        visible = [i for i in range(len(masks)) if (i, ident) in eligible]
        for a, b in zip(visible[:-1], visible[1:], strict=True):
            if 2 <= b - a <= 3:
                short_absences.add((ident, a, b))
    bridged_absences = set()
    for _, _, anchor, earlier in parts["parts"]:
        trail = earlier + [anchor]
        identities = [
            None if xy is None else base.mask_instance(xy, m, size, parts["xy_scale"])
            for xy, m in zip(trail, masks, strict=True)
        ]
        ids.append(identities)
        final = identities[-1]
        count["anchors"] += 1
        if final in labels:
            count["foreground_anchors"] += 1
            count["complete_same_id"] += all(who == final for who in identities)
            observed = [i for i in reversed(range(len(trail))) if identities[i] is not None]
            # Credit an instance-frame only with at least two connected same-ID observations.
            clean = []
            for i in observed:
                if identities[i] != final:
                    break
                clean.append(i)
            if len(clean) >= 2:
                hits.update((i, final) for i in clean)
        observed = [i for i, x in enumerate(identities) if x is not None]
        for i, j in zip(observed[:-1], observed[1:], strict=True):
            a, b = identities[i], identities[j]
            if a in identity_labels and b in identity_labels:
                count["foreground_links"] += 1
                count["cross_instance"] += a != b
                if identity_labels[a] == identity_labels[b] == "person":
                    count["person_links"] += 1
                    count["cross_person"] += a != b
            if j - i > 1:
                count["gap_links"] += 1
                if a == b:
                    bridged_absences.update(
                        event
                        for event in short_absences
                        if event[0] == a and i <= event[1] and j >= event[2]
                    )
                if identity_labels.get(a) == identity_labels.get(b) == "person":
                    count["gap_person_links"] += 1
                    count["gap_person_switches"] += a != b
                if a in identity_labels and b in identity_labels:
                    count["gap_fg_correct" if a == b else "gap_fg_switch"] += 1
                elif a in identity_labels or b in identity_labels:
                    count["gap_fg_background"] += 1
                else:
                    count["gap_background"] += 1
    count.update(
        covered=len(hits),
        eligible=len(eligible),
        short_complete_absences=len(short_absences),
        bridged_complete_absences=len(bridged_absences),
    )
    for group in parts.get("co_motion", []):
        who = [ids[j][-1] for j in group]
        count["groups"] += 1
        if len(set(who)) == 1 and who[0] in labels:
            count["single_target_groups"] += 1
        elif len({k for k in who if k in labels}) >= 2:
            count["mixed_target_groups"] += 1
        else:
            count[
                "target_with_background_groups"
                if any(k in labels for k in who)
                else "background_groups"
            ] += 1
    return dict(count)


def sensitivity(out, plan, rows):
    """Paired-valid deliveries and independently readable object and action fields."""
    paired = {(r["case"], r["repeat"]) for r in rows}
    paired -= {(r["case"], r["repeat"]) for r in rows if r["status"] != "valid"}
    metrics = {}
    for mode in ("before", "after"):
        n = Counter()
        for r in rows:
            if r["mode"] != mode:
                continue
            key, rep = r["case"], r["repeat"]
            case = plan["cases"][key]
            if (key, rep) in paired:
                n["both_valid"] += 1
                for name in ("objects", "grounded"):
                    for k in ("tp", "fp", "fn"):
                        n[f"paired_{name}_{k}"] += r[name][k]
            log = base.read(out / "calls" / f"{key}-{mode}-{rep}.json")
            text = log["text"].strip()
            if text.startswith("```") and text.endswith("```"):
                text = text.partition("\n")[2][:-3]
            try:
                raw = json.loads(text)
                objects, _ = base.parse(base.packed({"objects": raw["objects"], "actions": []}))
            except (ValueError, TypeError, KeyError, IndexError):
                raw, objects = {}, []
            score = base.score_objects(objects, case["targets"], plan["iou"])
            for k in ("tp", "fp", "fn"):
                n["boxes_alone_" + k] += score[k]
            # Scene-level verb presence ignores subject, target and arity by design.
            actions = raw.get("actions")
            verbs = (
                {
                    a["verb"]
                    for a in actions
                    if isinstance(a, dict) and isinstance(a.get("verb"), str)
                }
                if isinstance(actions, list)
                else set()
            )
            for k, v in base.tally(verbs, {v for _, v, _ in case["actions"]}).items():
                n["scene_verbs_" + k] += v
        metrics[mode] = dict(n)
    return metrics


def summary(data, out):
    base.score(out)
    plan = base.read(out / "plan.json")
    rows = base.read(out / "scores.json")
    by_case = {}
    total = {"before": Counter(), "after": Counter()}
    for key, case in plan["cases"].items():
        masks = []
        for index, expected in zip(case["frame_ids"], case["mask_sha256"], strict=True):
            raw = (data / "davis" / case["source"] / f"{index:05d}.png").read_bytes()
            if base.sha(raw) != expected:
                raise ValueError("changed scoring mask")
            with Image.open(io.BytesIO(raw)) as image:
                masks.append(np.array(image))
        by_case[key] = {}
        for mode in total:
            packet = base.read(out / "packets" / f"{key}-{mode}.json")
            labels = {o["id"]: o["label"] for o in case["targets"]}
            # In India the third pedestrian exits before the final observation.
            identities = {1: "person", **labels} if case["source"] == "india" else labels
            counts = Counter(audit(packet, masks, labels, identities))
            for row in rows:
                if (row["case"], row["mode"]) != (key, mode):
                    continue
                log = base.read(out / "calls" / f"{key}-{mode}-{row['repeat']}.json")
                usage = log["usage"]
                if not log["ok"] or usage["prompt_tokens"] != plan["input_tokens"]:
                    raise ValueError("incomplete call or unbalanced input budget")
                counts.update(
                    prompt_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"]
                )
                counts[row["status"]] += 1
                for metric in ("objects", "grounded", "semantic", "classes"):
                    for field in ("tp", "fp", "fn"):
                        counts[f"{metric}_{field}"] += row[metric][field]
            by_case[key][mode] = dict(counts)
            total[mode].update(counts)
    base.save(
        out / "comparison.json",
        dict(
            cases=by_case,
            total={m: dict(v) for m, v in total.items()},
            sensitivity=sensitivity(out, plan, rows),
        ),
    )


def combine(out):
    """Merge independently scored cohorts with identical protocols and disjoint recordings."""
    totals = {k: {m: Counter() for m in ("before", "after")} for k in ("total", "sensitivity")}
    primary = base.read(out / "plan.json")
    seen_sources = set()
    seen_responses = set()
    for cohort in (out, out / "disappearances"):
        plan = base.read(cohort / "plan.json")
        if any(
            plan[k] != primary[k]
            for k in ("model", "prompt", "verbs", "input_tokens", "iou", "repeats")
        ):
            raise ValueError("cohort protocols differ")
        for key, case in plan["cases"].items():
            if case["source"] in seen_sources:
                raise ValueError("recording reused across cohorts")
            seen_sources.add(case["source"])
            for mode in ("before", "after"):
                for r in range(plan["repeats"]):
                    log = base.read(cohort / "calls" / f"{key}-{mode}-{r}.json")
                    rid = log["response_id"]
                    if not rid or rid in seen_responses or log["served_model"] != plan["model"]:
                        raise ValueError("reused response or different model")
                    seen_responses.add(rid)
        scored = base.read(cohort / "comparison.json")
        for metric, arms in totals.items():
            for mode in arms:
                arms[mode].update(scored[metric][mode])
    base.save(out / "combined.json", totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["prepare", "calibrate", "run", "score", "combine"])
    cli.add_argument("out", type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument(
        "--occlusion-stress",
        action="store_true",
        help="prepare the additional disappearance cohort",
    )
    args = cli.parse_args()
    if args.phase in ("prepare", "score") and args.data is None:
        cli.error("--data is required for this phase")
    if args.phase == "prepare":
        prepare(args.data, args.out, occlusion_stress=args.occlusion_stress)
    elif args.phase == "calibrate":
        calibrate(args.out)
    elif args.phase == "run":
        if not base.read(args.out / "plan.json").get("calibrated"):
            cli.error("calibrate exact input budgets first")
        base.run(args.out)
    elif args.phase == "score":
        summary(args.data, args.out)
    else:
        combine(args.out)
