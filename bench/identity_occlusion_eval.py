"""Identity revision vs grouped contours on unseen KITTI-MOTS recordings (text only)."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from motionspec import analyze
from PIL import Image

from bench import motion_group_eval as groups
from bench import pure_parts_eval as base

# (recording, first source frame, [occluder, reappearing pedestrian, last seen, next seen]).
CLIPS = [
    ("0011", 46, [(2045, 2049, 51, 53)]),
    ("0013", 260, [(2044, 2045, 264, 266)]),
    ("0015", 55, [(2014, 2010, 59, 61)]),
    ("0016", 42, [(2024, 2019, 44, 48), (2025, 2020, 46, 48)]),
    ("0017", 1, [(2000, 2007, 2, 4), (2000, 2008, 4, 7)]),
    ("0019", 227, [(2026, 2043, 228, 232)]),
]
PROMPT = (
    groups.PROMPT + "\nThis task scores visible pedestrians only. List every visible person in "
    "the final sample. Also allow temporarily_occludes(person,person): the first person completely "
    "hides the second for at least one sampled observation and the second reappears; both are "
    "visible in the final sample. The other verbs retain their stated signatures. Walking is "
    "outside this vocabulary. Island indices, when present, denote anchors inside measured colour "
    "regions. "
    "A missing anchor alone cannot establish an occlusion. Include only supported actions."
)
BUDGET = 5500
FOREGROUND_VARIANTS = ["reappearance_motion", "foreground_motion"]
MICRO_VARIANTS = ["foreground_motion", "micro_motion"]
PAIRED_PROTOCOLS = {
    "foreground": (FOREGROUND_VARIANTS, (5, 6)),
    "micro": (MICRO_VARIANTS, (6, 7)),
}
FOREGROUND_WIRE_VERSION = "anonymous-contour-texture-motion/1"
FOREGROUND_FIELDS = (
    "version",
    "bridge_checks",
    "region_rgb",
    "co_motion",
    "island_parts",
    "source_size",
    "analysis_size",
    "samples",
    "xy_scale",
    "grid",
    "texture_fields",
    "texture_cells",
    "common_step_xy",
    "parts",
    "part_columns",
)
DETAIL_PROMPT = (
    "Read anonymous function measurements of consecutive samples. List visible people in the "
    "final sample with tight boxes [left,top,right,bottom], axes normalized independently to "
    '0..1000. Output only JSON with objects [{"label":"person","box":[...]}] and actions '
    '[{"subject":0,"verb":"temporarily_occludes","target":1}]. Indices refer to the '
    "zero-based objects list. The only action being scored is a person completely hiding "
    "another person for at least one sampled observation before that person returns; both "
    "must be visible at the end. Return empty arrays where evidence is insufficient. Parts "
    "are local measured fragments; co_motion lists fragment indices, island_parts denotes "
    "colour-region fragments, and earlier_xy keeps missing observations null. A missing point "
    "alone does not establish an occlusion. The trailing padding field carries no information."
)


def local_budget(tokenizer_file):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    # The provider's wrapper overhead is measured using previous archived receipts.
    offsets = set()
    previous = Path(__file__).parent / "results/20261129-motion-groups"
    for cohort in (previous, previous / "disappearances"):
        plan = base.read(cohort / "plan.json")
        for k in plan["cases"]:
            for mode in ("before", "after"):
                text = plan["prompt"] + base.packed(
                    base.read(cohort / "packets" / f"{k}-{mode}.json")
                )
                log = base.read(cohort / "calls" / f"{k}-{mode}-0.json")
                offsets.add(
                    log["usage"]["prompt_tokens"]
                    - len(tokenizer.encode(text, add_special_tokens=False).ids)
                )
    if len(offsets) != 1:
        raise ValueError("local tokenizer does not reproduce historical provider counts")
    return tokenizer, offsets.pop()


def foreground_wire(compact, native_revision):
    """Keep the complete common layout while hiding which encoder supplied the rows."""
    if compact["version"] != f"svsg.contour-texture-motion/{native_revision}":
        raise ValueError("unexpected native measurement version")
    if set(compact) != set(FOREGROUND_FIELDS):
        raise ValueError("measurement fields differ from the paired foreground protocol")
    return {
        key: FOREGROUND_WIRE_VERSION if key == "version" else compact[key]
        for key in FOREGROUND_FIELDS
    }


def prepare(data, out, tokenizer_file, *, detail_study=None):
    from pedestrian_clips import geometry_summary

    if (out / "plan.json").exists() or (out / "calls").exists():
        raise ValueError("use a fresh output directory")
    tokenizer, overhead = local_budget(tokenizer_file)
    folder = detail_study["dataset"] if detail_study else "kitti"
    sample_ms = detail_study["sample_ms"] if detail_study else 100
    protocol = detail_study.get("protocol") if detail_study else None
    paired = PAIRED_PROTOCOLS.get(protocol)
    reappearance = paired is not None or protocol == "reappearance"
    prompt = DETAIL_PROMPT if detail_study else PROMPT
    if reappearance:
        prompt += (
            " The anchor field is the final sample and may be null. A retained earlier point "
            "does not imply the object was also seen in the final sample. poly and cell describe "
            "the last measured point. bridge_checks, when present, lists [part index, last "
            "pre-gap sample, first post-gap sample, contour distance times 100, texture distance "
            "times 100, motion error in analysis_size pixels]. Distances can exceed 100. Indices "
            "start at zero. region_rgb, when present, gives each row's last observed RGB "
            "hex colour."
        )
    plan = dict(
        model=base.MODEL,
        prompt=prompt,
        verbs={"temporarily_occludes": True}
        if detail_study
        else {**groups.VERBS, "temporarily_occludes": True},
        repeats=3,
        iou=0.5,
        input_tokens=BUDGET,
        tokenizer_sha256=hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
        wrapper_tokens=overhead,
        cases={},
    )
    if detail_study:
        plan.update(
            dataset=folder,
            sample_ms=sample_ms,
            variants=paired[0]
            if paired
            else (
                ["detail_motion", "reappearance_motion"]
                if reappearance
                else ["identity_motion", "detail_motion"]
            ),
        )
    for n, (seq, start, events) in enumerate(detail_study["clips"] if detail_study else CLIPS, 1):
        key = f"v{n}"
        src = data / folder / seq
        frames = list(range(start, start + 8))
        images = [(src / f"{i:06d}.png").read_bytes() for i in frames]
        masks = [(src / f"{i:06d}.mask.png").read_bytes() for i in frames]
        rasters = [base.RasterFunction.from_image(im) for im in images]
        bgr = [
            cv2.cvtColor(
                np.frombuffer(r.samples, np.uint8).reshape(r.height, r.width, 4), cv2.COLOR_RGBA2BGR
            )
            for r in rasters
        ]
        segments = analyze(bgr, fps=1000 / sample_ms, sheets=False, max_dim=480)["segments"]
        geom = groups.geometry_context(
            geometry_summary(base.describe_raster(rasters[-1]), segments)
        )
        samples = [(i, i * sample_ms, r) for i, r in zip(frames, rasters, strict=True)]
        hashes = {}
        pads = {}
        for mode in ("before", "after"):
            if reappearance:
                variant = plan["variants"][0 if mode == "before" else 1]
                parts = base.compile_parts(samples, **{variant: True})
            else:
                parts = base.compile_parts(
                    samples,
                    group_motion=True,
                    identity_motion=bool(detail_study) or mode == "after",
                    detail_motion=bool(detail_study) and mode == "after",
                )
            measured = groups.compact(parts)
            if paired:
                measured = foreground_wire(measured, paired[1][0 if mode == "before" else 1])
            packet = dict(kind="sequence", geometry=geom, parts=measured, padding=".")

            def count_tokens(measurements):
                return overhead + len(
                    tokenizer.encode(
                        prompt + base.packed(measurements), add_special_tokens=False
                    ).ids
                )

            count = count_tokens(packet)
            if count > BUDGET:
                raise ValueError(f"{key}-{mode} exceeds budget: {count}")
            packet["padding"] += " ." * (BUDGET - count)
            if count_tokens(packet) != BUDGET:
                raise ValueError("tokenizer budget mismatch")
            pads[mode] = BUDGET - count
            hashes[mode] = base.sha(base.packed(packet).encode())
            base.save(out / "packets" / f"{key}-{mode}.json", packet)
        final = cv2.imdecode(np.frombuffer(masks[-1], np.uint8), cv2.IMREAD_UNCHANGED)
        targets = []
        for ident in np.unique(final):
            if not 2000 <= ident < 3000:
                continue
            y, x = np.where(final == ident)
            box = (
                np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])
                * 1000
                / np.tile(final.shape[::-1], 2)
            )
            targets.append(dict(id=int(ident), label="person", bbox_px=box.tolist()))
        plan["cases"][key] = dict(
            source=seq,
            frame_ids=frames,
            image_sha256=list(map(base.sha, images)),
            mask_sha256=list(map(base.sha, masks)),
            targets=targets,
            actions=[[a, "temporarily_occludes", b] for a, b, _, _ in events],
            disappearances=events,
            padding_tokens=pads,
            packets=hashes,
        )
    base.save(out / "plan.json", plan)


def episode_audit(packet, masks, case):
    part = packet["parts"]
    size = np.array(part["analysis_size"])
    frames = case["frame_ids"]
    events = case["disappearances"]
    final_anchors = Counter()
    same_before = set()
    strict = set()
    endpoints = set()
    adjacent = switches = 0
    for _, _, xy, earlier in part["parts"]:
        ids = [
            None if p is None else base.mask_instance(p, m, size, part["xy_scale"])
            for p, m in zip([*earlier, xy], masks, strict=True)
        ]
        final_anchors[ids[-1]] += 1
        for event, (_, hidden, left, _) in enumerate(events):
            if ids[-1] == hidden and any(
                id_ == hidden and frames[t] <= left for t, id_ in enumerate(ids)
            ):
                same_before.add(event)
        valid = [i for i, id_ in enumerate(ids) if id_ is not None]
        for i, j in zip(valid[:-1], valid[1:], strict=True):
            a, b = ids[i], ids[j]
            if j == i + 1 and 2000 <= a < 3000 and 2000 <= b < 3000:
                adjacent += 1
                switches += a != b
            if j > i + 1 and a == b:
                for index, (_, person, lo, hi) in enumerate(events):
                    if a == person and frames[i] <= lo and frames[j] >= hi:
                        endpoints.add(index)
                        if all(ids[t] == person for t in valid if t >= j):
                            strict.add(index)
    return dict(
        events=len(events),
        bridged=len(strict),
        endpoint_bridges=len(endpoints),
        adjacent_person_links=adjacent,
        adjacent_switches=switches,
        recovered_event_indices=sorted(strict),
        events_with_final_anchor=sum(final_anchors[b] > 0 for _, b, _, _ in events),
        events_with_same_anchor_before=len(same_before),
    )


def inspect_candidate_pool(data, out):
    """Post-trial audit of all measured fragments before the 24-anchor export limit."""
    from svsg.image_functions.identity_motion import (
        _camera,
        _island_trails,
        _islands,
        _validate_flow,
    )
    from svsg.image_functions.motion_groups import _repair_trails, local_curves
    from svsg.image_functions.parts import _working_rgb

    result = {}
    for key, case in base.read(out / "plan.json")["cases"].items():
        src = data / "kitti" / case["source"]
        frames = case["frame_ids"]
        images = []
        masks = []
        for i, ih, mh in zip(frames, case["image_sha256"], case["mask_sha256"], strict=True):
            raw = (src / f"{i:06d}.png").read_bytes()
            mask = (src / f"{i:06d}.mask.png").read_bytes()
            if base.sha(raw) != ih or base.sha(mask) != mh:
                raise ValueError("candidate audit input changed")
            images.append(_working_rgb(base.RasterFunction.from_image(raw)))
            masks.append(cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_UNCHANGED))
        grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in images]
        h, w = grays[-1].shape
        edges = cv2.Canny(cv2.GaussianBlur(grays[-1], (3, 3), 0), 40, 95)
        xy = np.asarray([c[3] for c in local_curves(grays[-1], edges, 8, 6)], np.float32).reshape(
            -1, 2
        )
        times = [i * 100 for i in frames]
        flow = _repair_trails(images, grays, xy, times)
        banks = [_islands(rgb, 8, 6) for rgb in images]
        islands, links = _island_trails(banks, times, _camera(grays), grays)
        verified = flow.copy()
        _validate_flow(verified, banks, links, images)
        result[key] = {}
        for mode, path in (
            ("before", flow),
            ("after", np.concatenate([islands, verified], axis=1)),
        ):
            packed = []
            for trail in path.transpose(1, 0, 2):
                coords = [
                    np.rint(p * np.array([1000 / w, 1000 / h])).astype(int).tolist()
                    if np.isfinite(p).all()
                    else None
                    for p in trail
                ]
                packed.append([None, None, coords[-1], coords[:-1]])
            audit = episode_audit(
                {"parts": {"parts": packed, "analysis_size": [w, h], "xy_scale": 1000}}, masks, case
            )
            result[key][mode] = {**audit, "pool_size": len(packed)}
    base.save(out / "candidate_audit.json", result)


def score(data, out):
    variants = base.read(out / "plan.json").get("variants", ())
    if variants == MICRO_VARIANTS or "reappearance_motion" in variants:
        from bench.reappearance_eval import score as score_reappearance

        return score_reappearance(data, out)
    base.score(out)
    rows = base.read(out / "scores.json")
    plan = base.read(out / "plan.json")
    totals = {m: Counter() for m in ("before", "after")}
    cases = {}
    for k, case in plan["cases"].items():
        masks = []
        for i, h in zip(case["frame_ids"], case["mask_sha256"], strict=True):
            file = data / plan.get("dataset", "kitti") / case["source"] / f"{i:06d}.mask.png"
            if base.sha(file.read_bytes()) != h:
                raise ValueError("changed scoring mask")
            with Image.open(file) as im:
                masks.append(np.array(im))
        labels = {t["id"]: "person" for t in case["targets"]}
        people = {int(v): "person" for m in masks for v in np.unique(m) if 2000 <= v < 3000}
        for actor, hidden, left, right in case["disappearances"]:
            a, b = case["frame_ids"].index(left), case["frame_ids"].index(right)
            if (
                actor not in labels
                or hidden not in labels
                or b <= a + 1
                or not np.any(masks[a] == hidden)
                or not np.any(masks[b] == hidden)
                or any(np.any(m == hidden) for m in masks[a + 1 : b])
            ):
                raise ValueError("reference event disagrees with visible instance masks")
        cases[k] = {}
        for mode in totals:
            pkt = base.read(out / "packets" / f"{k}-{mode}.json")
            stats = Counter(groups.audit(pkt, masks, labels, people))
            part = pkt["parts"]
            for group in part["co_motion"]:
                owners = [
                    base.mask_instance(
                        part["parts"][q][2],
                        masks[-1],
                        np.array(part["analysis_size"]),
                        part["xy_scale"],
                    )
                    for q in group
                ]
                if 0 in owners:
                    stats["has_unlabelled_background"] += 1
                    if any(v in labels for v in owners):
                        stats["person_with_unlabelled_background"] += 1
                if 10000 in owners:
                    stats["contains_ignore"] += 1
                if any(1000 <= v < 2000 for v in owners):
                    stats["contains_car"] += 1
            audit = episode_audit(pkt, masks, case)
            indices = audit.pop("recovered_event_indices")
            stats.update(audit)
            for row in rows:
                if (row["case"], row["mode"]) != (k, mode):
                    continue
                log = base.read(out / "calls" / f"{k}-{mode}-{row['repeat']}.json")
                if (
                    not log["ok"]
                    or log["served_model"] != plan["model"]
                    or log["usage"]["prompt_tokens"] != BUDGET
                ):
                    raise ValueError("wrong model, input length or missing answer")
                stats.update(
                    prompt_tokens=BUDGET, completion_tokens=log["usage"]["completion_tokens"]
                )
                stats[row["status"]] += 1
                for name in ("objects", "grounded", "semantic"):
                    for field in ("tp", "fp", "fn"):
                        stats[f"{name}_{field}"] += row[name][field]
            cases[k][mode] = {**stats, "recovered_event_indices": indices}
            totals[mode].update(stats)
    base.save(
        out / "comparison.json",
        dict(cases=cases, total=totals, sensitivity=groups.sensitivity(out, plan, rows)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["prepare", "verify-inputs", "run", "score", "inspect-pool"])
    cli.add_argument("out", type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    cli.add_argument("--detail-study", type=Path, help="frozen dataset, sample interval and clips")
    args = cli.parse_args()
    if args.phase == "prepare":
        if not args.data or not args.tokenizer:
            cli.error("prepare requires --data and --tokenizer")
        prepare(
            args.data,
            args.out,
            args.tokenizer,
            detail_study=base.read(args.detail_study) if args.detail_study else None,
        )
    elif args.phase in ("verify-inputs", "run"):
        variants = base.read(args.out / "plan.json").get("variants", [])
        paired = variants in (FOREGROUND_VARIANTS, MICRO_VARIANTS)
        if args.phase == "verify-inputs" or paired:
            from bench.reappearance_eval import check_foreground_lock, verify_inputs

            if not args.tokenizer:
                cli.error("input verification requires --tokenizer")
            verify_inputs(args.out, args.tokenizer)
            if args.phase == "run" and paired:
                check_foreground_lock(args.out, before_calls=True)
        if args.phase == "run":
            base.run(args.out)
    else:
        if not args.data:
            cli.error("score requires --data")
        if args.phase == "inspect-pool":
            plan = base.read(args.out / "plan.json")
            if plan.get("variants") == MICRO_VARIANTS or "reappearance_motion" in plan.get(
                "variants", ()
            ):
                cli.error("exported-fragment audits are included in score")
            elif "detail_motion" in plan.get("variants", ()):
                from bench.detail_anchor_audit import audit

                audit(args.data, plan, args.out / "anchor-audit.json")
            else:
                inspect_candidate_pool(args.data, args.out)
        else:
            score(args.data, args.out)
