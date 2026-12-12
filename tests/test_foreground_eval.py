import sys
from types import SimpleNamespace

import pytest

from bench import pure_parts_eval as base
from bench.identity_occlusion_eval import FOREGROUND_FIELDS, foreground_wire
from bench.reappearance_eval import (
    action_subsets,
    check_foreground_lock,
    check_paired_packet,
    matches_frozen_digest,
    recovered_localization,
)


def test_detector_boxes_cannot_be_added_as_shared_context():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "bench/results/20261129-foreground-retention"
    packet = base.read(example / "packets/v1-after.json")
    check_paired_packet(packet)
    with pytest.raises(ValueError, match="packet fields"):
        check_paired_packet({**packet, "target_boxes": []})
    with pytest.raises(ValueError, match="geometry fields"):
        check_paired_packet({**packet, "geometry": {**packet["geometry"], "detector_boxes": []}})


@pytest.mark.parametrize(("left", "right"), [(5, 6), (6, 7)])
def test_paired_arms_send_the_same_wire_layout_and_hide_native_revision(left, right):
    fields = {key: [index] for index, key in enumerate(FOREGROUND_FIELDS) if key != "version"}
    before = {"version": f"svsg.contour-texture-motion/{left}", **fields}
    after = {
        **dict(reversed(list(fields.items()))),
        "version": f"svsg.contour-texture-motion/{right}",
    }
    old, new = foreground_wire(before, left), foreground_wire(after, right)
    assert tuple(old) == tuple(new) == FOREGROUND_FIELDS
    assert old == new
    assert before["version"] != after["version"]
    assert all(old[key] == value for key, value in fields.items())
    with pytest.raises(ValueError, match="native measurement version"):
        foreground_wire(before, right)
    with pytest.raises(ValueError, match="measurement fields"):
        foreground_wire({**before, "candidate_boxes": []}, left)


def test_lf_study_digest_remains_verifiable_on_windows_checkout():
    raw = b'{\n "frames": 8\n}\n'
    crlf = raw.replace(b"\n", b"\r\n")
    digest = base.sha(raw)
    assert matches_frozen_digest(crlf, digest)
    assert not matches_frozen_digest(crlf.replace(b"8", b"9"), digest)


def test_model_prompt_and_independent_source_review_are_frozen_before_delivery(tmp_path):
    for field in ("design", "study", "sources"):
        base.save(tmp_path / f"{field}.json", {})
    plan_file = tmp_path / "plan.json"
    base.save(plan_file, {"cases": {}, "prompt": "old"})
    base.save(tmp_path / "source-validation.json", {"events": [], "negative_sequences": []})
    check_foreground_lock(tmp_path, before_calls=True)
    check_foreground_lock(tmp_path)
    base.save(plan_file, {"cases": {}, "prompt": "changed"})
    with pytest.raises(ValueError, match="locked input"):
        check_foreground_lock(tmp_path, before_calls=True)


def test_provider_budget_mismatch_stops_after_one_archived_probe(tmp_path, monkeypatch):
    base.save(
        tmp_path / "plan.json",
        {"model": base.MODEL, "input_tokens": 5500, "cases": {"v1": {}}, "repeats": 3},
    )
    base.save(tmp_path / "providers-hard.json", {base.MODEL: {}})
    monkeypatch.setattr(base, "MOTION_BENCH", tmp_path)
    monkeypatch.setattr(base, "request_parts", lambda *args: [{"type": "text", "text": "fixture"}])
    slot = SimpleNamespace(
        model=base.MODEL, key="", base_url="https://token-plan-cn.xiaomimimo.com"
    )
    monkeypatch.setitem(sys.modules, "providers", SimpleNamespace(find=lambda *args: slot))
    response = {
        "ok": True,
        "status": 200,
        "served_model": base.MODEL,
        "usage": {"prompt_tokens": 5499},
    }
    monkeypatch.setitem(sys.modules, "client", SimpleNamespace(chat=lambda *a, **k: response))
    with pytest.raises(ValueError, match="budget"):
        base.run(tmp_path)
    assert len(list((tmp_path / "calls").glob("*.json"))) == 1


def test_envelope_sensitivity_scores_bare_boxes_without_changing_strict_counts(tmp_path):
    goal = {"label": "person", "id": 2000, "bbox_px": [100, 100, 150, 220]}
    plan = {"cases": {"v1": {"targets": [goal]}}, "iou": 0.5}
    rows = []
    for rep, box in enumerate((goal["bbox_px"], [0, 0, 1000, 1000], [0, 0, 0, 0])):
        answer = base.packed({"label": "person", "box": box})
        base.save(tmp_path / "calls" / f"v1-after-{rep}.json", {"text": answer})
        rows.append(
            dict(
                case="v1",
                mode="after",
                repeat=rep,
                status="format_fail",
                objects={"tp": 0, "fp": 0, "fn": 1},
            )
        )
    totals = recovered_localization(tmp_path, plan, rows)["totals"]["after"]
    assert (totals["tp"], totals["fp"], totals["fn"]) == (1, 1, 2)
    assert totals["format_fail"] == 3 and totals["unrecoverable_answers"] == 1
    assert all(row["objects"]["tp"] == 0 for row in rows)


def test_action_sensitivity_keeps_control_false_positives_in_both_subsets():
    events = []
    cases = {"v0": {"source": "control", "disappearances": []}}
    for index, (attribution, strict) in enumerate(
        (("clear", True), ("clear", False), ("mixed", False)), 1
    ):
        key = f"v{index}"
        cases[key] = {"source": key, "disappearances": [[2000, 2001, 10, 12]]}
        events.append(
            dict(
                sequence=key,
                occluder_id=2000,
                target_id=2001,
                last_seen=10,
                first_return=12,
                actor_attribution=attribution,
                strict_action=strict,
            )
        )
    rows = [
        {
            "case": key,
            "mode": mode,
            "status": "valid",
            "grounded": {"tp": int(key != "v0"), "fp": int(key == "v0"), "fn": 0},
        }
        for key in cases
        for mode in ("before", "after")
    ]
    report = action_subsets(
        {"cases": cases}, rows, {"events": events, "negative_sequences": ["control"]}
    )
    assert report["clear_actor"]["cases"] == ["v0", "v1", "v2"]
    assert report["clear_actor_and_full_hide"]["cases"] == ["v0", "v1"]
    assert report["clear_actor_and_full_hide"]["grounded_actions"]["after"]["fp"] == 1
