"""Render the V2 synthetic holdout and its design truth without importing the analyzer."""

import argparse
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import cv2
import numpy as np
from motion_corpus import BENCH

FAMILIES = (
    "pivot_zoom",
    "dial_rotation",
    "diagonal_clip",
    "travel_recolor",
    "staggered_turns",
    "spring_zoom",
    "scroll_parallax",
    "paired_panels",
)
FPS = 60
SIZE = (384, 240)
PER_FAMILY = 8


def case_config(family, seed):
    rng = random.Random(seed)
    start, duration = rng.randint(10, 16), rng.randint(21, 32)
    dx, dy = rng.randint(-8, 8), rng.randint(-6, 6)
    objects = []

    def add(x, y, w, h, *, delay=0, **props):
        objects.append(
            dict(
                center=[x + dx, y + dy],
                size=[w, h],
                start=start + delay,
                duration=duration,
                rgb=[rng.randint(75, 165), rng.randint(95, 190), rng.randint(110, 205)],
                **props,
            )
        )

    angle = rng.choice((-1, 1)) * rng.randint(34, 72)
    travel = rng.randint(45, 73)
    if family == "pivot_zoom":
        gain = rng.uniform(0.33, 0.58)
        add(153, 105, 92, 57, gain=gain, travel=[gain * 46, gain * 28.5])
    elif family == "dial_rotation":
        add(183, 125, 96, 48, angle=angle)
    elif family == "diagonal_clip":
        add(172, 122, rng.randint(104, 145), rng.randint(58, 84), wipe=True)
    elif family == "travel_recolor":
        add(128, 126, 86, 47, travel=[travel, -19], end_rgb=[215, 76, 52])
    elif family == "staggered_turns":
        for i in range(3):
            add(87 + 102 * i, 102, 64, 38, delay=i * 5, angle=angle * (-1) ** i)
    elif family == "spring_zoom":
        add(185, 122, 91, 58, gain=rng.uniform(0.32, 0.58), spring=True)
    elif family == "scroll_parallax":
        # Both tracks are driven by the same scroll offset, at different depths.
        add(203, 78, 98, 40, travel=[-travel * 0.43, 0])
        add(211, 161, 116, 44, travel=[-travel, 0])
    elif family == "paired_panels":
        add(82, 90, 76, 44, resize=[travel, 0])
        add(263, 104, 85, 39, resize=[0, travel])
    else:
        raise ValueError(family)
    return objects


def progress(obj, frame):
    t = np.clip((frame - obj["start"]) / obj["duration"], 0, 1)
    if obj.get("spring") and 0 < t < 1:
        return 1 - math.exp(-4.5 * t) * (
            math.cos(4 * math.pi * t) + 4.5 / (4 * math.pi) * math.sin(4 * math.pi * t)
        )
    return float(t)


def draw(img, obj, frame):
    p = progress(obj, frame)
    resize = np.array(obj.get("resize", (0, 0))) * p
    scale = 1 + obj.get("gain", 0) * p
    size = (np.array(obj["size"]) + resize) * scale
    center = obj["center"] + np.array(obj.get("travel", (0, 0))) * p + resize / 2
    angle = math.radians(obj.get("angle", 0) * p)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])

    def points(local):
        return np.array(local) @ rot.T + center

    w, h = size / 2
    corners = points([(-w, -h), (w, -h), (w, h), (-w, h)])
    layer = img.copy() if obj.get("wipe") else img
    rgb = np.array(obj["rgb"])
    rgb = rgb + (np.array(obj.get("end_rgb", rgb)) - rgb) * p
    cv2.fillConvexPoly(layer, corners.round().astype("int32"), rgb[::-1].tolist(), cv2.LINE_AA)
    # Asymmetric high-contrast marks make rotation and scale visually observable.
    for u, v, length in [(-0.65, -0.48, 0.6), (-0.65, -0.04, 0.94), (-0.65, 0.40, 0.4)]:
        ends = points([(u * w, v * h), ((u + length) * w, v * h)]).round().astype(int)
        cv2.line(layer, ends[0], ends[1], (218, 231, 235), max(1, round(2 * scale)), cv2.LINE_AA)
    if obj.get("wipe"):
        yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
        boundary = (xx - center[0] + w) / size[0] + (yy - center[1] + h) / size[1]
        mask = boundary <= 2 * p if p > 0 else np.zeros_like(boundary, dtype=bool)
        img[mask] = layer[mask]
    return corners


def make_clip(path, objects):
    frames = max(obj["start"] + obj["duration"] for obj in objects) + 17
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError("MPEG-4 writer unavailable")
    bounds = [[] for _ in objects]
    try:
        for frame in range(frames):
            img = np.full((SIZE[1], SIZE[0], 3), (43, 32, 27), dtype=np.uint8)
            cv2.line(img, (16, 29), (SIZE[0] - 16, 29), (69, 61, 55), 1)
            for obj, history in zip(objects, bounds, strict=True):
                history.append(draw(img, obj, frame))
            writer.write(img)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    try:
        decoded = 0
        while cap.grab():
            decoded += 1
        if decoded != frames or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
            raise ValueError("encoded timebase or frame count mismatch")
    finally:
        cap.release()
    truth = []
    for index, (obj, polygons) in enumerate(zip(objects, bounds, strict=True)):
        xy = np.vstack(polygons)
        lo, hi = np.floor(xy.min(axis=0)), np.ceil(xy.max(axis=0)) + 1
        if (lo < 0).any() or (hi > SIZE).any():
            raise ValueError("unintended viewport clipping")
        item = dict(
            element=f"object-{index + 1}",
            rect=[*lo.astype(int).tolist(), *hi.astype(int).tolist()],
            start_ms=obj["start"] * 1000 / FPS,
            duration_ms=obj["duration"] * 1000 / FPS,
            easing="overshoot" if obj.get("spring") else "linear",
            delta=obj.get("travel", [0, 0]),
            resize=obj.get("resize", [0, 0]),
        )
        if "gain" in obj:
            item["scale_ratio"] = 1 + obj["gain"]
        if obj.get("spring"):
            item["peak_ratio"] = 1 + obj["gain"] * max(progress(obj, i) for i in range(frames))
        if "angle" in obj:
            item["rotation_deg"] = obj["angle"]
        if obj.get("wipe"):
            item["clip_coverage_delta"] = 1.0
        if "end_rgb" in obj:
            item["rgb_from"], item["rgb_to"] = obj["rgb"], obj["end_rgb"]
        truth.append(item)
    return frames, truth


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "novel-v2.zip"
    manifest_path = directory / "novel-v2.json"
    if target.exists() or manifest_path.exists():
        raise FileExistsError("Use a fresh directory to regenerate the frozen holdout.")
    rows = []
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        tmp = Path(tmp)
        archive = tmp / target.name
        with ZipFile(archive, "w") as z:
            for family_index, family in enumerate(FAMILIES):
                for i in range(PER_FAMILY):
                    seed = 86112700 + 100 * family_index + i
                    key = f"{family}-{i + 1:02}"
                    objects = case_config(family, seed)
                    video = tmp / "clip.mp4"
                    frames, truth = make_clip(video, objects)
                    row = {"id": key, "family": family, "seed": seed, "frames": frames}
                    for name, data in [
                        ("video.mp4", video.read_bytes()),
                        ("truth.json", encoded({"objects": objects, "segments": truth})),
                    ]:
                        z.writestr(ZipInfo(f"{key}/{name}"), data, compress_type=ZIP_DEFLATED)
                        row[name] = hashlib.sha256(data).hexdigest()
                    rows.append(row)
        manifest = {
            "protocol": "novel-v2/1",
            "fps": FPS,
            "size": SIZE,
            "cases": rows,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        }
        manifest_tmp = tmp / manifest_path.name
        manifest_tmp.write_bytes(json.dumps(manifest, indent=2).encode() + b"\n")
        archive.replace(target)
        manifest_tmp.replace(manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BENCH / "corpus")
    generate(parser.parse_args().directory)
