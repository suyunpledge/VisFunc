"""Freeze paired detector-free text packets, then issue stateless MiMo calls or rescore them."""

import argparse
import hashlib
import io
import json
import random
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from motionspec import analyze
from PIL import Image

from svsg.image_functions.compiler import describe_raster
from svsg.image_functions.parts import compile_parts
from svsg.image_functions.projection import function_context
from svsg.image_functions.raster import RasterFunction
from svsg.recognition.evaluation import score_objects

MOTION_BENCH = Path(__file__).resolve().parents[1] / "packages/motionspec/bench"
sys.path.insert(0, str(MOTION_BENCH))

COCO = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    8: "boat",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    32: "sports_ball",
    36: "skateboard",
    38: "tennis_racket",
}
VERBS = {
    "ride": True,
    "serve_with": True,
    "skate_on": True,
    "control_ball": True,
    "jump": False,
    "weave": False,
    "swim": False,
    "fly": False,
    "carry": True,
}
STILLS = [312, 349, 419, 502, 599, 634]
# Reference object IDs here are source annotation IDs (COCO label file rows are zero-based).
STILL_ACTIONS = {419: [(0, "serve_with", 1)], 634: [(0, "skate_on", 1)]}
VIDEOS = {
    "bmx-trees": (21, {1: "bicycle", 2: "person"}, [(2, "ride", 1)]),
    "horsejump-high": (18, {1: "horse", 2: "person"}, [(2, "ride", 1), (1, "jump", None)]),
    "dog-agility": (15, {1: "dog"}, [(1, "weave", None)]),
    "kid-football": (21, {1: "person", 2: "sports_ball"}, [(1, "control_ball", 2)]),
}
MODEL = "mimo-v2.6-flash"
PROMPT = (
    "Infer visible entities in the final observation solely from unlabeled numerical "
    "measurements.\n"
    "For a still, enumerate visible instances in the allowed classes. For a sequence, "
    "enumerate prominent foreground actors and their interacting objects in the final "
    "observation. Omit incidental background bystanders in sequences.\n"
    "Allowed classes: CLASSES. Allowed actions with subject and target: "
    "ride(person,vehicle or animal), serve_with(person,tennis_racket), "
    "skate_on(person,skateboard), control_ball(person,sports_ball), "
    "carry(actor,object), jump(actor,null), weave(actor,null), swim(actor,null), "
    "fly(actor,null). Use only supported actions in this vocabulary.\n"
    'Return JSON {"objects":[{"label":"...", '
    '"box":[left,top,right,bottom]}],"actions":[{"subject":0,"verb":"...","target":null}]}. '
    "Boxes tightly enclose the visible extent, normalized 0..1000 in each axis. Action "
    "subject/target are zero-based indices into your own objects. Empty lists are "
    "valid.\n"
    "Measurements can mix parts of an object and background. Color-region boxes use "
    "their stated grid. Optional fragment polylines and anchors use 0..1000 "
    "coordinates; texture cell ID = row*columns+column. Earlier anchor positions are "
    "ordered oldest first; null means loss of correspondence. Common translation is "
    "median observed forward translation per interval and may include foreground "
    "motion. Local tracks give evidence about motion but have no semantic identity. "
    "Output only JSON."
).replace("CLASSES", ", ".join(sorted(COCO.values())))


def packed(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf8"
    )


def read(path):
    return json.loads(path.read_bytes())


def prepare(data, out):
    from pedestrian_clips import geometry_summary

    if (out / "calls").exists():
        raise ValueError("use a fresh directory to freeze new inputs")
    tasks = {}
    with zipfile.ZipFile(data / "coco128.zip") as archive:
        for pos, num in enumerate(STILLS, 1):
            stem = f"{num:012d}"
            jpg = archive.read(f"coco128/images/train2017/{stem}.jpg")
            ann = archive.read(f"coco128/labels/train2017/{stem}.txt")
            truth = []
            for i, line in enumerate(ann.decode().splitlines()):
                code, x, y, w, h = map(float, line.split())
                if int(code) in COCO:
                    truth.append(
                        dict(
                            id=i,
                            label=COCO[int(code)],
                            bbox_px=[
                                1000 * max(0, x - w / 2),
                                1000 * max(0, y - h / 2),
                                1000 * min(1, x + w / 2),
                                1000 * min(1, y + h / 2),
                            ],
                        )
                    )
            tasks[f"i{pos}"] = (stem, [jpg], [0], truth, STILL_ACTIONS.get(num, []), sha(ann))
    for pos, (seq, (end, labels, actions)) in enumerate(VIDEOS.items(), 1):
        indices = list(range(0, end + 1, 3))
        folder = data / "davis" / seq
        frames = [(folder / f"{t:05d}.jpg").read_bytes() for t in indices]
        ann = (folder / f"{end:05d}.png").read_bytes()
        with Image.open(io.BytesIO(ann)) as mask:
            a = np.array(mask)
        truth = []
        for ident, label in labels.items():
            y, x = np.where(a == ident)
            truth.append(
                dict(
                    id=ident,
                    label=label,
                    bbox_px=[
                        1000 * int(x.min()) / a.shape[1],
                        1000 * int(y.min()) / a.shape[0],
                        1000 * (int(x.max()) + 1) / a.shape[1],
                        1000 * (int(y.max()) + 1) / a.shape[0],
                    ],
                )
            )
        tasks[f"v{pos}"] = (seq, frames, indices, truth, actions, sha(ann))
    frozen = {}
    for key, (source, images, ids, targets, actions, ann_hash) in tasks.items():
        rasters = [RasterFunction.from_image(im) for im in images]
        evidence = describe_raster(rasters[-1])
        if len(images) == 1:
            before = function_context(evidence)
            before.pop("pixel_sha256")
        else:
            bgr = [
                cv2.cvtColor(
                    np.frombuffer(r.samples, np.uint8).reshape(r.height, r.width, 4),
                    cv2.COLOR_RGBA2BGR,
                )
                for r in rasters
            ]
            spec = analyze(bgr, fps=1000 / 120, sheets=False, max_dim=480)
            before = geometry_summary(evidence, spec["segments"])
        base = {"kind": "still" if len(ids) == 1 else "sequence", "geometry": before}
        parts = compile_parts((i, i * 40, r) for i, r in zip(ids, rasters, strict=True))
        hashes = {}
        for mode, packet in [("before", base), ("after", {**base, "parts": parts})]:
            save(out / "packets" / f"{key}-{mode}.json", packet)
            hashes[mode] = sha(packed(packet).encode())
        frozen[key] = dict(
            source=source,
            frame_ids=ids,
            jpeg_sha256=[sha(im) for im in images],
            annotation_sha256=ann_hash,
            targets=targets,
            actions=actions,
            packets=hashes,
        )
    save(out / "plan.json", dict(model=MODEL, prompt=PROMPT, repeats=3, iou=0.5, cases=frozen))


def request_parts(out, plan, key, mode):
    payload = packed(read(out / "packets" / f"{key}-{mode}.json"))
    if sha(payload.encode()) != plan["cases"][key]["packets"][mode]:
        raise ValueError(f"{key}-{mode}: frozen packet changed")
    return [{"type": "text", "text": value} for value in (plan["prompt"], payload)]


def run(out):
    import client
    import providers

    plan = read(out / "plan.json")
    slots = read(MOTION_BENCH / "providers-hard.json")
    p = providers.find(slots[plan["model"]])
    if p.model != MODEL or urlsplit(p.base_url).hostname not in {
        "token-plan-cn.xiaomimimo.com",
        "token-plan.xiaomimimo.com",
    }:
        raise ValueError("expected MiMo Token Plan flash")
    jobs = [
        (key, mode, r)
        for key in plan["cases"]
        for mode in ("before", "after")
        for r in range(plan["repeats"])
    ]
    random.Random(17119).shuffle(jobs)

    def attempt(job):
        key, mode, r = job
        parts = request_parts(out, plan, key, mode)
        digest = sha(packed(parts).encode())
        path = out / "calls" / f"{key}-{mode}-{r}.json"
        if path.exists():
            old = read(path)
            if old["request_sha256"] != digest or old["model"] != MODEL:
                raise ValueError("cached request differs from plan")
            return old
        result = client.chat(
            p.base_url,
            p.key,
            MODEL,
            parts,
            max_tokens=1800,
            extra={"temperature": 0, "thinking": {"type": "disabled"}},
        )
        save(
            path,
            dict(
                case=key,
                mode=mode,
                repeat=r,
                model=MODEL,
                request_sha256=digest,
                media_parts=0,
                message_count=1,
                **result,
            ),
        )
        print(key, mode, r, result["status"], flush=True)
        return result

    def verify_budget(response):
        if (
            not response["ok"]
            or response.get("served_model") != plan["model"]
            or response["usage"].get("prompt_tokens") != plan["input_tokens"]
        ):
            raise ValueError("provider receipt disagrees with the requested model or input budget")

    budgeted = "input_tokens" in plan
    if budgeted and jobs:
        # Use the first randomized trial itself to check the actual provider tokenizer.
        verify_budget(attempt(jobs.pop(0)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for response in pool.map(attempt, jobs):
            if budgeted:
                verify_budget(response)


def parse(text, verbs=VERBS):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    raw = json.loads(text)
    objects = raw["objects"]
    actions = raw["actions"]
    if not isinstance(objects, list) or not isinstance(actions, list):
        raise ValueError("arrays required")
    predicted = []
    for obj in objects:
        box = obj["box"]
        if (
            obj["label"] not in COCO.values()
            or not isinstance(box, list)
            or len(box) != 4
            or not all(type(x) in (int, float) and 0 <= x <= 1000 for x in box)
            or not (box[0] < box[2] and box[1] < box[3])
        ):
            raise ValueError("bad object")
        predicted.append(dict(label=obj["label"], bbox_px=box))
    claims = []
    for act in actions:
        s, v, t = act["subject"], act["verb"], act["target"]
        if (
            v not in verbs
            or type(s) is not int
            or not 0 <= s < len(objects)
            or ((type(t) is not int or not 0 <= t < len(objects)) if verbs[v] else t is not None)
        ):
            raise ValueError("bad action")
        claims.append((s, v, t))
    return predicted, claims


def tally(pred, truth):
    # Preserve duplicates as false positives.
    remaining = list(truth)
    for item in pred:
        if item in remaining:
            remaining.remove(item)
    true = len(truth) - len(remaining)
    return dict(tp=true, fn=len(remaining), fp=len(pred) - true)


def mask_instance(point, mask, size, scale):
    # Undo normalized rounding and look up the center of the analysis pixel.
    source = np.array(mask.shape[::-1])
    low = np.rint(np.asarray(point) * size / scale)
    x, y = np.clip(np.floor((low + 0.5) * source / size).astype(int), 0, source - 1)
    return int(mask[y, x])


def audit_tracks(data, out):
    """Measure foreground coverage after inference using the held-back DAVIS masks."""
    records = {}
    for key, case in read(out / "plan.json")["cases"].items():
        if len(case["frame_ids"]) == 1:
            continue
        packet = read(out / "packets" / f"{key}-after.json")["parts"]
        size = np.array(packet["analysis_size"])
        source = np.array(packet["source_size"])
        scale = packet["xy_scale"]
        targets = {t["id"] for t in case["targets"]}
        masks = []
        hashes = []
        for index in case["frame_ids"]:
            raw = (data / "davis" / case["source"] / f"{index:05d}.png").read_bytes()
            with Image.open(io.BytesIO(raw)) as mask:
                if mask.size != tuple(source):
                    raise ValueError("annotation dimension mismatch")
                masks.append(np.array(mask))
            hashes.append(sha(raw))
        if hashes[-1] != case["annotation_sha256"]:
            raise ValueError("final annotation differs from frozen plan")

        foreground = continuous = same = 0
        for part in packet["parts"]:
            who = mask_instance(part["anchor"], masks[-1], size, scale)
            if who not in targets:
                continue
            foreground += 1
            trail = [*part["earlier_xy"], part["anchor"]]
            if None not in trail:
                continuous += 1
                same += all(
                    mask_instance(x, m, size, scale) == who
                    for x, m in zip(trail, masks, strict=True)
                )
        records[key] = dict(
            fragments=len(packet["parts"]),
            final_foreground=foreground,
            full_foreground_trails=continuous,
            same_id_every_sample=same,
            mask_sha256=hashes,
        )
    save(out / "track_audit.json", records)


def score(out):
    plan = read(out / "plan.json")
    rows = []
    response_ids = set()
    for key, case in plan["cases"].items():
        truth = case["targets"]
        expected_actions = [tuple(a) for a in case["actions"]]
        labels = {g["id"]: g["label"] for g in truth}
        semantic_truth = [(labels[s], v, labels.get(t)) for s, v, t in expected_actions]
        for mode in ("before", "after"):
            digest = sha(packed(request_parts(out, plan, key, mode)).encode())
            for r in range(plan["repeats"]):
                log = read(out / "calls" / f"{key}-{mode}-{r}.json")
                if (
                    (log["case"], log["mode"], log["repeat"]) != (key, mode, r)
                    or log["model"] != plan["model"]
                    or log["request_sha256"] != digest
                    or log["media_parts"] != 0
                    or log["message_count"] != 1
                ):
                    raise ValueError(f"{key}-{mode}-{r}: call does not match the frozen request")
                if log["ok"]:
                    rid = log["response_id"]
                    if not rid or rid in response_ids:
                        raise ValueError(f"{key}-{mode}-{r}: missing or reused response ID")
                    response_ids.add(rid)
                status = "valid"
                try:
                    if not log["ok"]:
                        status = "transport"
                        raise ValueError
                    pred, actions = parse(log["text"], plan.get("verbs", VERBS))
                except (ValueError, KeyError, IndexError, TypeError):
                    pred, actions = [], []
                    if status == "valid":
                        status = "format_fail"
                obj = score_objects(pred, truth, plan["iou"])
                match = {
                    m["prediction_index"]: truth[m["expected_index"]]["id"] for m in obj["matches"]
                }
                grounded = [
                    (match.get(s, -1), v, None if t is None else match.get(t, -1))
                    for s, v, t in actions
                ]
                sem = [
                    (pred[s]["label"], v, None if t is None else pred[t]["label"])
                    for s, v, t in actions
                ]
                rows.append(
                    dict(
                        case=key,
                        mode=mode,
                        repeat=r,
                        status=status,
                        objects=obj,
                        classes=tally(
                            sorted({x["label"] for x in pred}), sorted(set(labels.values()))
                        ),
                        grounded=tally(grounded, expected_actions),
                        semantic=tally(sem, semantic_truth),
                        action_predictions=sem,
                    )
                )
    save(out / "scores.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "run", "score"))
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path)
    a = p.parse_args()
    if a.phase == "prepare":
        if a.data is None:
            p.error("prepare requires --data")
        prepare(a.data, a.out)
    elif a.phase == "run":
        run(a.out)
    else:
        score(a.out)
        if a.data is not None:
            audit_tracks(a.data, a.out)
