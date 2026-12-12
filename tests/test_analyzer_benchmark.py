"""Guard the independent motion benchmark's holdout and scoring contract."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))
from analyzer_eval import match, score, summarize  # noqa: E402
from motion_corpus import cases  # noqa: E402


@pytest.mark.parametrize("source", ["qt", "browser"])
def test_frozen_corpus_has_disjoint_scenes_and_media(source):
    dev, test = (cases(source, split) for split in ("dev", "test"))
    assert not {c["id"] for c in dev} & {c["id"] for c in test}
    if source == "qt":
        assert sum("legacy" in c for c in dev) == 15
        assert len(dev) - 15 == len(test) == 30
        assert all("legacy" not in c for c in test)
    with ZipFile(BENCH / "corpus" / f"{source}.zip") as archive:
        seen = set()
        for case in dev + test:
            base = case["id"] + "/"
            digest = hashlib.sha256(archive.read(base + "video.mp4")).digest()
            assert digest not in seen
            seen.add(digest)
            assert json.loads(archive.read(base + "truth.json"))["segments"]
            if source == "browser":
                trace = json.loads(archive.read(base + "trace.json"))
                pts = trace["encoded_pts_ms"]
                assert pts == [
                    round(1000 * (t - trace["capture_epoch_s"][0]))
                    for t in trace["capture_epoch_s"]
                ]
                assert pts == sorted(set(pts))
                assert trace["cdp_animations"] and trace["states"] and trace["animations"]


def test_matching_keeps_two_objects_even_when_one_region_covers_both():
    boxes = [[0, 0, 20, 20], [15, 0, 30, 20]]
    preds = [{"region": [0, 0, 30, 20]}, {"region": [0, 0, 12, 20]}]
    assert match([{"rect": b} for b in boxes], preds) == [1, 0]


def test_missing_and_invalid_outputs_both_stay_in_denominator():
    want = {
        "rect": [0, 0, 10, 10],
        "element": "panel",
        "start_ms": 100,
        "duration_ms": 200,
        "delta": [0, 0],
        "resize": [0, 30],
        "easing": "linear",
    }
    case = {"id": "fixture", "family": "panel"}
    missing = score(case, [want], [])
    invalid = score(case, [want], [], "format_fail")
    summary = summarize([missing, invalid])
    assert summary["missed_objects"] == 1 and summary["format_fail"] == 1
    assert summary["scene_macro"]["mean"] == 0
    assert summary["fields"]["height_px"]["missing"] == 1
    assert summary["fields"]["height_px"]["format_fail"] == 1


def test_swap_tie_uses_initial_position_even_if_scored_directions_are_wrong():
    rect = [0, 0, 100, 80]
    truth = [{"rect": rect, "start_center": [50, y]} for y in (20, 60)]
    preds = [{"region": rect, "start_center": [50, y], "delta": [0, dy]}
             for y, dy in ((60, 40), (20, -40))]
    assert match(truth, preds) == [1, 0]


@pytest.mark.parametrize("name", ["q010", "button-color", "q004", "reorder-swap"])
def test_v3_development_regressions_at_analyzer_entry_point(name, tmp_path):
    from motionspec import analyze
    from motionspec.spec import summarize, validate

    from svsg.video_functions.temporal import compile_motion

    assert name in {case["id"] for case in cases("qt", "dev")}
    with ZipFile(BENCH / "corpus/qt.zip") as archive:
        video = tmp_path / "clip.mp4"
        video.write_bytes(archive.read(f"{name}/video.mp4"))
    spec = analyze(video)
    assert not validate(spec)
    segments = spec["segments"]
    if name == "button-color":
        assert len(segments) == 1 and "opacity" not in segments[0]["channels"]
    elif name == "q010":
        motion = compile_motion(segments[0])
        assert motion.reference["opacity_reference"] == "visible_endpoint_contrast"
        assert "opacity" in motion.inferred_channels
        assert "relative to the visible endpoint" in summarize(spec)
        old = analyze(video, element_evidence=False)
        assert "opacity" not in old["segments"][0]["channels"]
    else:
        deltas = sorted(tuple(seg["channels"]["translate"]["delta"]) for seg in segments)
        if name == "q004":
            assert deltas == [(-58, 0), (58, 0)]
        else:
            assert deltas == [(0, -50), (0, 50)]
            assert all(compile_motion(s).reference["track_identity"] == "inferred_at_occlusion"
                       for s in segments)
        assert len(analyze(video, element_evidence=False)["segments"]) == 1
