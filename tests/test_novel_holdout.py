"""The novel-family benchmark must not award absent mechanisms or count a prediction twice."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from novel_eval import extra_measurements, score_scene


def test_missing_clip_is_scored_and_no_credit_for_stationary_center():
    truth = dict(
        element="a",
        rect=[10, 12, 90, 55],
        start_ms=100,
        duration_ms=300,
        delta=[0, 0],
        resize=[0, 0],
        easing="linear",
        clip_coverage_delta=1,
    )
    pred = dict(
        region=truth["rect"],
        start_ms=100,
        duration_ms=300,
        delta=None,
        resize=None,
        easing="linear",
    )
    row = score_scene({"id": "example", "family": "example"}, [truth], [pred], None)
    assert row["score"] == pytest.approx(4 / 5)
    assert row["objects"][0]["fields"]["clip_coverage_delta"]["state"] == "missing"
    assert not row["all_correct"]
    twice = score_scene({"id": "example", "family": "example"}, [truth, truth], [pred], None)
    assert twice["missed"] == 1 and not twice["count_correct"]


def test_scale_ratios_and_rotation_use_declared_reference():
    got = extra_measurements(
        {
            "channels": {
                "scale": {"from": 0.8, "to": 1.0, "peak": 1.1},
                "rotate": {"from_deg": 15, "to_deg": -25},
                "blend": {"mean_abs_delta": 23},
            }
        }
    )
    assert got == pytest.approx({"scale_ratio": 1.25, "peak_ratio": 1.375, "rotation_deg": -40})
