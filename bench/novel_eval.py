"""Score the preregistered V2 holdout from verified bytes with the default analyzer."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
from analyzer_eval import analyze, fields, match, measured, summarize, validate
from motion_corpus import BENCH


def extra_measurements(seg):
    channels = seg["channels"]
    extra = {}
    scale = channels.get("scale", {})
    if scale.get("from", 0) > 0:
        extra["scale_ratio"] = scale["to"] / scale["from"]
        extra["peak_ratio"] = scale["peak"] / scale["from"]
    rotation = channels.get("rotate")
    if rotation:
        extra["rotation_deg"] = rotation["to_deg"] - rotation["from_deg"]
    color = channels.get("color")
    if color:
        for endpoint in ("from", "to"):
            extra["rgb_" + endpoint] = [v * 255 for v in color[endpoint][:3]]
    clip = channels.get("clip", {})
    if "coverage_from" in clip and "coverage_to" in clip:
        extra["clip_coverage_delta"] = clip["coverage_to"] - clip["coverage_from"]
    return extra


EXTRA_TOLERANCES = {
    "scale_ratio": 0.06,
    "peak_ratio": 0.08,
    "rotation_deg": 5,
    "clip_coverage_delta": 0.1,
    "rgb_from": 16,
    "rgb_to": 16,
}


def object_fields(want, pred):
    row = fields(want, pred, implicit_stationary=False)
    if not any(want["delta"]):
        # A stationary center is not evidence that rotation, zoom or reveal was measured.
        del row["direction"], row["distance_px"]
    for key, tolerance in EXTRA_TOLERANCES.items():
        if key not in want:
            continue
        actual = pred.get(key) if pred else None
        error = None
        if actual is not None:
            if key.startswith("rgb_"):
                error = max(abs(v - w) for v, w in zip(actual, want[key], strict=True))
            else:
                error = actual - want[key]
        row[key] = {
            "expected": want[key],
            "actual": actual,
            "error": error,
            "state": "missing"
            if error is None
            else "correct"
            if abs(error) <= tolerance
            else "wrong",
        }
    return row


def score_scene(case, truth, preds, failure):
    pairs = match(truth, preds)
    objects = []
    for want, pair in zip(truth, pairs, strict=True):
        checks = object_fields(want, preds[pair] if pair is not None else None)
        if failure:
            for check in checks.values():
                check["state"] = failure
        objects.append(
            dict(element=want["element"], region=want["rect"], match=pair, fields=checks)
        )
    extra = [i for i in range(len(preds)) if i not in pairs]
    count_ok = failure is None and len(preds) == len(truth)
    marks = [field["state"] == "correct" for obj in objects for field in obj["fields"].values()]
    return {
        "id": case["id"],
        "family": case["family"],
        "expected_count": len(truth),
        "failure": failure,
        "predictions": preds,
        "objects": objects,
        "extra": extra,
        "missed": pairs.count(None),
        "count_correct": count_ok,
        "score": (int(count_ok) + sum(marks)) / (1 + len(marks)),
        "all_correct": count_ok and not extra and all(marks),
    }


def group_summary(rows):
    report = summarize(rows)
    # Every reference with no prediction, including analyzer failures, is a missed object.
    report["missed_objects"] = sum(r["missed"] for r in rows)
    total = len(rows)
    hits = sum(r["all_correct"] for r in rows)
    z = 1.959964
    midpoint = (hits + z * z / 2) / (total + z * z)
    radius = z * math.sqrt(hits * (1 - hits / total) + z * z / 4) / (total + z * z)
    report["all_correct_count"] = hits
    report["all_correct_wilson95"] = [
        round(max(0, midpoint - radius), 6),
        round(min(1, midpoint + radius), 6),
    ]
    return report


def evaluate(manifest_path, archive_path):
    manifest = json.loads(manifest_path.read_bytes())
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != manifest["archive_sha256"]:
        raise ValueError("holdout archive SHA-256 mismatch")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(61127)
    cases = manifest["cases"]
    rows = []
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            for name in ("video.mp4", "truth.json"):
                data = archive.read(case["id"] + "/" + name)
                if hashlib.sha256(data).hexdigest() != case[name]:
                    raise ValueError(f"SHA-256 mismatch: {case['id']}/{name}")
        video = Path(tmp) / "clip.mp4"
        for case in cases:
            video.write_bytes(archive.read(case["id"] + "/video.mp4"))
            failure, detail, preds = None, None, []
            try:
                spec = analyze(video, raw_frames=False, sheets=False)
            except Exception as exc:
                failure = (
                    "format_fail"
                    if str(exc).startswith("generated invalid motion spec:")
                    else "analyzer_error"
                )
                detail = f"{type(exc).__name__}: {exc}"
            else:
                problems = validate(spec)
                if problems:
                    failure, detail = "format_fail", "; ".join(problems)
                else:
                    preds = [{**measured(s), **extra_measurements(s)} for s in spec["segments"]]
            truth = json.loads(archive.read(case["id"] + "/truth.json"))["segments"]
            row = score_scene(case, truth, preds, failure)
            if detail:
                row["detail"] = detail
            rows.append(row)
    return {
        "protocol": manifest["protocol"],
        "archive_sha256": digest,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "summary": group_summary(rows),
        "families": {
            f: group_summary([r for r in rows if r["family"] == f])
            for f in sorted({r["family"] for r in rows})
        },
        "scenes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BENCH / "corpus")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.directory / "novel-v2.json", args.directory / "novel-v2.zip")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
