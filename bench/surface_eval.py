"""Score anonymous screen effects with a fixed rubric independent of the analyzer."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np

ARMS = ("frames", "before", "after", "frames_before", "frames_after")
COMPACT_ARMS = ("compact", "frames_compact")
KINDS = ("recolor", "reveal", "conceal", "grow", "other", "unknown")
TARGETS = KINDS[:4]
PROMPT = """同一段无声界面动画，画面坐标原点在左上，右为正 x，下为正 y。
按提供的证据返回一个 JSON 对象，不输出解释。摘要按逐帧测量得到，可能不完整或有误。
必填 kind、start_ms、duration_ms。时间填估计的设计起点、时长（毫秒）。不能确定的数值填 null。
kind 只能取以下之一。附加字段也都为数值，RGB 为三个 0..255 整数的数组。
recolor = 色块移动同时填充色改变，另填 rgb_from、rgb_to、dx、dy（有符号像素位移）。
reveal = 静止内容被斜向边界逐渐揭开，conceal = 静止内容被斜向边界逐渐遮住。
这两类另填 coverage_from、coverage_to（可见面积占比 0..1）、nx、ny（边界运动的单位法向量）。
grow = 以中心为锚仅改变宽度，另填 width_delta（有符号像素变化）。
other = 其他效果，包括纯移动、淡入、边移动边淡入、等比缩放。透明度变化不算填充变色。
unknown = 证据不足。不要从文件名或任务顺序猜测。"""


def read_cases(root):
    data = json.loads((root / "manifest.json").read_bytes())
    if (data["width"], data["height"], data["fps"]) != (448, 256, 30):
        raise ValueError("unexpected capture format")
    seen = set()
    for case in data["rows"]:
        name = case["id"]
        if not re.fullmatch("[0-9a-f]{12}", name) or name in seen:
            raise ValueError("invalid case identifier")
        seen.add(name)
        video = root / (name + ".mp4")
        if hashlib.sha256(video.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError("clip digest mismatch")
        yield case, video


def observe(spec):
    segments = spec["segments"]
    if len(segments) != 1:
        return {"kind": "unknown"}
    seg = segments[0]
    channels = seg["channels"]
    design = seg["timing"]["estimated_design"] or {}
    row = {"start_ms": design.get("t_start_ms"), "duration_ms": design.get("duration_ms")}
    if "color" in channels and "translate" in channels:
        row["kind"] = "recolor"
        for k in ("from", "to"):
            row["rgb_" + k] = [round(255 * v) for v in channels["color"][k][:3]]
        row["dx"], row["dy"] = channels["translate"]["delta"]
    elif clip := channels.get("clip"):
        row["nx"], row["ny"] = clip["front_normal"]
        row["coverage_from"], row["coverage_to"] = clip["coverage_from"], clip["coverage_to"]
        row["kind"] = "reveal" if row["coverage_from"] < row["coverage_to"] else "conceal"
    elif (size := channels.get("size")) and size.get("anchor") == "center":
        row["kind"] = "grow"
        row["width_delta"] = size["width_to"] - size["width_from"]
    else:
        row["kind"] = "other"
    return row


def measure(root, output, *, compact=False):
    from motionspec import analyze
    from motionspec.spec import summarize, validate

    cv2.setNumThreads(1)
    cv2.setRNGSeed(61127)
    rows = {}
    for case, video in read_cases(root):
        start = time.perf_counter()
        spec = analyze(video, sheets=False, raw_frames=False)
        elapsed = time.perf_counter() - start
        if errors := validate(spec):
            raise ValueError(errors)
        rows[case["id"]] = dict(
            sha256=case["sha256"],
            summary=summarize(spec, mark_uncertain=True),
            **({"compact": summarize(spec, compact=True)} if compact else {}),
            observed=observe(spec),
            count=len(spec["segments"]),
            seconds=round(elapsed, 5),
        )
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def images(path, count):
    """Always send identical timestamps and bytes in the three visual arms."""
    pick = set(np.linspace(0, count - 1, 7).round().astype(int))
    media = []
    cap = cv2.VideoCapture(str(path))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.01:
            raise ValueError("unexpected frame rate")
        for i in range(count):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (256, 448):
                raise ValueError("incomplete clip or wrong dimensions")
            if i in pick:
                ok, png = cv2.imencode(".png", frame)
                if not ok:
                    raise ValueError("PNG encoding failed")
                url = "data:image/png;base64," + base64.b64encode(png).decode()
                media.extend(
                    [
                        dict(type="text", text=f"{i * 1000 / 30:.1f} ms"),
                        dict(type="image_url", image_url={"url": url}),
                    ]
                )
        if cap.grab():
            raise ValueError("unexpected trailing frame")
    finally:
        cap.release()
    return media


def payload(arm, media, summaries, *, layout="prefix"):
    """Keep common instructions ahead of the shared frames and the varying evidence.

    The legacy order is retained for exact replays of previously metered tasks.
    No answer, case identifier or timestamp from a different task is included.
    """
    if arm not in ARMS + COMPACT_ARMS:
        raise ValueError("unknown arm")
    if layout not in ("prefix", "legacy"):
        raise ValueError("unknown prompt layout")
    content = list(media) if arm.startswith("frames") else []
    if arm != "frames":
        content.append(dict(type="text", text=summaries[arm.split("_")[-1]]))
    content.insert(0 if layout == "prefix" else len(content), dict(type="text", text=PROMPT))
    return content


def _number(v):
    return type(v) in (int, float) and -1e7 < v < 1e7


def valid_format(answer):
    """Check the response contract without consulting a clip or its ground truth."""
    return (
        isinstance(answer, dict)
        and answer.get("kind") in KINDS
        and "start_ms" in answer
        and "duration_ms" in answer
    )


def score(case, answer):
    """Count unparseable responses as misses, separate from valid wrong answers."""
    c = case["design"]
    family = c["family"]
    want = family if family in TARGETS else "other"
    bad = not valid_format(answer)
    if bad:
        answer = {}
    kind = answer.get("kind")
    fields = {"kind": kind == want}

    def check(key, expected, tolerance):
        v = answer.get(key)
        fields[key] = _number(v) and abs(expected - v) <= tolerance

    check("start_ms", c["start"] * 1000 / 30, 34)
    check("duration_ms", c["duration"] * 1000 / 30, c["duration"] * 5)
    if want == "recolor":
        for key, truth in (("rgb_from", c["rgb"]), ("rgb_to", c["end"])):
            rgb = answer.get(key)
            fields[key] = (
                isinstance(rgb, list)
                and len(rgb) == 3
                and all(
                    type(v) is int and 0 <= v <= 255 and abs(v - t) <= 16
                    for v, t in zip(rgb, truth, strict=True)
                )
            )
        for key in ("dx", "dy"):
            check(key, c[key], max(3, abs(c[key]) * 0.1))
    elif want in ("reveal", "conceal"):
        enter = want == "reveal"
        check("coverage_from", int(not enter), 0.1)
        check("coverage_to", int(enter), 0.1)
        x, y = answer.get("nx"), answer.get("ny")
        # Normal of x/w+y/h=2p, reflected by the CSS flips and by time reversal.
        tx = (-1 if c["flipX"] == enter else 1) / c["width"]
        ty = (-1 if c["flipY"] == enter else 1) / c["height"]
        fields["front"] = (
            _number(x)
            and _number(y)
            and 0.9 <= math.hypot(x, y) <= 1.1
            and (x * tx + y * ty)
            >= math.cos(math.radians(15)) * math.hypot(tx, ty) * math.hypot(x, y)
        )
    elif want == "grow":
        check("width_delta", 74, 7.4)
    return dict(
        family=family,
        truth=want,
        predicted=kind,
        format_fail=bad,
        fields=fields,
        all_correct=all(fields.values()),
        answer_wrong=not bad and not all(fields.values()),
        hit=want in TARGETS and kind == want,
        missed=want in TARGETS and kind != want,
        false_positive=kind in TARGETS and kind != want,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compact", action="store_true")
    opts = parser.parse_args()
    measure(opts.root, opts.output, compact=opts.compact)
