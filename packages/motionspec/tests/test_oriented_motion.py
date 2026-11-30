"""Independent pixel fixtures for non-axis-aligned motion and conservative fallback."""

import json

import cv2
import numpy as np
import pytest
from motionspec import analyze
from motionspec.oriented import measure_oriented_surfaces
from motionspec.spec import validate
from motionspec.synth import card, compose, write_video


def rectangle(frame, center, size, angle, color=(90, 145, 190)):
    points = cv2.boxPoints((tuple(map(float, center)), tuple(map(float, size)), float(angle)))
    cv2.fillConvexPoly(frame, points.round().astype(np.int32), color, cv2.LINE_AA)


def rotation_frames(degrees=65, initial=0, *, size=(96, 44), move=(0, 0), gain=0):
    frames = []
    for tick in range(81):
        p = float(np.clip((tick - 8) / 60, 0, 1))
        frame = np.full((260, 420, 3), 28, np.uint8)
        center = np.array([170, 130]) + np.array(move) * p
        rectangle(frame, center, np.array(size) * (1 + gain * p), initial + degrees * p)
        frames.append(frame)
    return frames


def measure(frames):
    h, w = frames[0].shape[:2]
    return measure_oriented_surfaces(frames, np.arange(len(frames)) * 1000 / 60,
                                     (0, 0), 1.0, (0, 0, w, h), 12)


@pytest.mark.parametrize("degrees,initial", [(130, 70), (-130, 20), (360, 20)])
def test_rotation_unwraps_box_symmetry_without_fake_translation_or_scale(degrees, initial):
    spec = analyze(rotation_frames(degrees, initial), fps=60, sheets=False, raw_frames=False)
    assert validate(spec) == []
    (segment,) = spec["segments"]
    assert segment["model"] == "oriented-box"
    assert set(segment["channels"]) == {"rotate"}
    assert segment["channels"]["rotate"]["to_deg"] == pytest.approx(degrees, abs=1.5)
    assert segment["channels"]["rotate"]["duration_ms"] == pytest.approx(1000, abs=34)
    angle = np.array([sample["rot_deg"] for sample in segment["samples"]])
    assert np.max(np.abs(np.diff(angle))) < 20
    assert max(sample["width"] for sample in segment["samples"]) - min(
        sample["width"] for sample in segment["samples"]
    ) < 3
    assert segment["transform_reference"]["size_axes"] == "oriented_long_short"


def test_staggered_rotation_keeps_three_independent_onsets_and_directions():
    frames = []
    for tick in range(63):
        frame = np.full((180, 420, 3), 28, np.uint8)
        for index, x in enumerate((80, 210, 340)):
            p = float(np.clip((tick - 8 - index * 5) / 30, 0, 1))
            rectangle(frame, (x, 90), (76, 38), 60 * (-1) ** index * p)
        frames.append(frame)
    spec = analyze(frames, fps=60, sheets=False, raw_frames=False)
    assert validate(spec) == []
    assert len(spec["segments"]) == 3
    for index, segment in enumerate(spec["segments"]):
        assert segment["model"] == "oriented-box"
        assert set(segment["channels"]) == {"rotate"}
        rotate = segment["channels"]["rotate"]
        assert rotate["to_deg"] == pytest.approx(60 * (-1) ** index, abs=1.5)
        assert rotate["t_start_ms"] == pytest.approx((8 + index * 5) * 1000 / 60, abs=17)
        assert rotate["duration_ms"] == pytest.approx(500, abs=34)
    legacy = analyze(frames, fps=60, oriented_boxes=False, sheets=False, raw_frames=False)
    assert all(segment.get("model") != "oriented-box" for segment in legacy["segments"])


def test_encoded_textured_staggered_surfaces_keep_all_rotations(tmp_path):
    sprites = []
    for index in range(3):
        body = np.full((44, 80, 3), (95 + 40 * index, 110 + 25 * index, 180 - 25 * index), np.uint8)
        for y, right in ((10, 36), (20, 62), (31, 27)):
            cv2.line(body, (9, y), (right, y), (225, 235, 245), 2, cv2.LINE_AA)
        mask = np.zeros((44, 80), np.float32)
        cv2.rectangle(mask, (2, 2), (77, 41), 1.0, -1)
        sprites.append((body, cv2.GaussianBlur(mask, (3, 3), 0)))
    frames = []
    for tick in range(68):
        frame = np.full((180, 420, 3), (43, 32, 27), np.uint8)
        for index, x in enumerate((80, 210, 340)):
            p = float(np.clip((tick - 6 - index * 5) / (24 + index * 3), 0, 1))
            frame = compose(frame, sprites[index], x, 90, rot_deg=(61 + index * 8) * (-1) ** index * p)
        frames.append(frame)
    path = tmp_path / "staggered.mp4"
    write_video(path, frames)
    spec = analyze(path, sheets=False, raw_frames=False)
    assert validate(spec) == []
    assert len(spec["segments"]) == 3
    for index, segment in enumerate(spec["segments"]):
        assert segment["model"] == "oriented-box"
        assert set(segment["channels"]) == {"rotate"}
        rotate = segment["channels"]["rotate"]
        assert rotate["to_deg"] == pytest.approx((61 + index * 8) * (-1) ** index, abs=2)
        assert rotate["t_start_ms"] == pytest.approx((6 + index * 5) * 1000 / 60, abs=35)
        assert rotate["duration_ms"] == pytest.approx((24 + index * 3) * 1000 / 60, abs=50)


def test_translation_rotation_scale_and_function_export_keep_source_units(tmp_path):
    pytest.importorskip("svsg.video_functions")
    from motionspec.functions import catalogue, run_queries

    spec = analyze(rotation_frames(65, 12, move=(48, -24), gain=0.3), tmp_path,
                   fps=60, functions=True, max_dim=300)
    assert validate(spec) == []
    assert json.loads((tmp_path / "spec.json").read_text(encoding="utf8")) == spec
    (segment,) = spec["segments"]
    assert segment["model"] == "oriented-box"
    assert segment["channels"]["translate"]["delta"] == pytest.approx([48, -24], abs=2)
    assert segment["channels"]["scale"]["to"] == pytest.approx(1.3, abs=0.04)
    assert segment["channels"]["rotate"]["to_deg"] == pytest.approx(65, abs=2)
    assert (tmp_path / segment["sheet"]).is_file()
    entry = catalogue(tmp_path / "functions.json")["segments"][0]
    assert entry["sampled"]["rot_deg"]["unit"] == "degrees"
    assert "rotate.progress" in entry["fitted"]
    results = run_queries(tmp_path / "functions.json", [
        {"id": str(index), "op": "motion_value", "segment_id": segment["id"],
         "name": "rot_deg", "t_ms": sample["t_ms"]}
        for index, sample in enumerate((segment["samples"][0], segment["samples"][-1]))
    ])
    assert [result["value"] for result in results] == pytest.approx([0, 65], abs=2)
    assert all(result["provenance"] == "motion_estimate" for result in results)


def test_out_and_back_preserves_return_samples_and_peak():
    frames = []
    for tick in range(63):
        p = float(np.clip((tick - 6) / 24, 0, 2))
        angle = 55 * min(p, 2 - p)
        frame = np.full((180, 240, 3), 28, np.uint8)
        rectangle(frame, (120, 90), (96, 44), angle)
        frames.append(frame)
    (segment,) = measure(frames)
    assert segment["pattern"] == "out-and-back"
    assert segment["channels"]["rotate"]["to_deg"] == pytest.approx(55, abs=1.5)
    assert segment["samples"][-1]["rot_deg"] == pytest.approx(0, abs=1)


def test_each_transform_channel_keeps_its_own_timing():
    frames = []
    for tick in range(76):
        move = float(np.clip((tick - 8) / 24, 0, 1))
        turn = float(np.clip((tick - 16) / 30, 0, 1))
        grow = float(np.clip((tick - 24) / 36, 0, 1))
        frame = np.full((240, 360, 3), 28, np.uint8)
        rectangle(frame, (140 + 48 * move, 120), np.array([100, 48]) * (1 + 0.3 * grow), 55 * turn)
        frames.append(frame)
    (segment,) = measure(frames)
    for name, first, last in (("translate", 8, 32), ("rotate", 16, 46), ("scale", 24, 60)):
        channel = segment["channels"][name]
        assert channel["t_start_ms"] == pytest.approx(first * 1000 / 60, abs=35)
        assert channel["t_end_ms"] == pytest.approx(last * 1000 / 60, abs=35)
    assert segment["samples"][0]["rot_deg"] == 0
    assert segment["samples"][-1]["rot_deg"] == pytest.approx(55, abs=1)


@pytest.mark.parametrize("isolated", [False, True])
def test_shear_is_not_misreported_as_rotation(isolated):
    frames = []
    corners = np.array([[-70, -30], [70, -30], [70, 30], [-70, 30]], dtype=float)
    shears = np.r_[np.zeros(5), np.linspace(0, 0.1, 36), np.full(10, 0.1)]
    if isolated:
        shears[:] = 0
        shears[25] = 0.1
    for shear in shears:
        frame = np.full((240, 360, 3), 35, np.uint8)
        points = corners.copy()
        points[:, 1] += shear * points[:, 0]
        cv2.fillConvexPoly(frame, (points + [180, 120]).round().astype(np.int32),
                          (90, 145, 190), cv2.LINE_AA)
        frames.append(frame)
    assert measure(frames) is None


def test_slow_fade_after_rotation_is_not_consumed_by_geometry():
    bg = np.full((240, 360, 3), 28, np.uint8)
    sprite = card(150, 66)
    angles = np.r_[np.zeros(5), np.linspace(0, 35, 20), np.full(26, 35)]
    alpha = np.r_[np.ones(26), np.linspace(1, 0.3, 20), np.full(5, 0.3)]
    frames = [compose(bg, sprite, 180, 120, rot_deg=float(angle), alpha=float(a))
              for angle, a in zip(angles, alpha, strict=True)]
    assert measure(frames) is None


def test_interior_colour_change_after_rotation_is_not_hidden():
    bg = np.full((240, 360, 3), 28, np.uint8)
    image, mask = card(150, 66)
    angles = np.r_[np.zeros(5), np.linspace(0, 35, 20), np.full(26, 35)]
    frames = []
    for tick, angle in enumerate(angles):
        sprite = image.copy()
        p = float(np.clip((tick - 26) / 10, 0, 1))
        cv2.rectangle(sprite, (95, 45), (130, 58),
                      (int(210 * (1 - p)), int(140 * (1 - p)), int(60 + 190 * p)), -1)
        frames.append(compose(bg, (sprite, mask), 180, 120, rot_deg=float(angle)))
    assert measure(frames) is None


@pytest.mark.parametrize("mode", ["square", "clipped", "occluded", "ellipse", "translation"])
def test_ambiguous_geometry_falls_back(mode):
    frames = rotation_frames(50, size=(70, 70) if mode == "square" else (96, 44))
    if mode == "translation":
        frames = rotation_frames(0, move=(50, 0))
    elif mode == "clipped":
        frames = [frame[:, :185] for frame in frames]
    elif mode == "occluded":
        for frame in frames[25:35]:
            frame[100:160, 180:250] = (90, 145, 190)
    elif mode == "ellipse":
        frames = []
        for angle in np.linspace(0, 50, 40):
            frame = np.full((240, 360, 3), 28, np.uint8)
            cv2.ellipse(frame, (180, 120), (55, 25), angle, 0, 360, (90, 145, 190), -1)
            frames.append(frame)
    assert measure(frames) is None
