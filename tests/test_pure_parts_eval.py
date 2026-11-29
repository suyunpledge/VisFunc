"""Frozen blind evaluation keeps repeated labels and actor identities distinct."""

from bench import pure_parts_eval as bench


def test_actor_binding_duplicate_claims_and_invalid_delivery(tmp_path):
    boxes = [[0, 0, 100, 100], [500, 0, 600, 100], [0, 200, 100, 300]]
    labels = ["person", "person", "bicycle"]
    targets = [
        {"id": i + 1, "label": label, "bbox_px": box}
        for i, (label, box) in enumerate(zip(labels, boxes, strict=True))
    ]
    packet = {"parts": []}
    digest = bench.sha(bench.packed(packet).encode())
    case = {
        "targets": targets,
        "actions": [[1, "ride", 3]],
        "packets": dict.fromkeys(("before", "after"), digest),
    }
    plan = {"model": "test", "prompt": "read", "repeats": 1, "iou": 0.5, "cases": {"one": case}}
    bench.save(tmp_path / "plan.json", plan)
    objects = [{"label": x["label"], "box": x["bbox_px"]} for x in targets]
    # Person 2 rides in the prediction, while person 1 rides in the annotation.
    action = {"subject": 1, "verb": "ride", "target": 2}
    for mode in ("before", "after"):
        bench.save(tmp_path / "packets" / f"one-{mode}.json", packet)
        blocks = bench.request_parts(tmp_path, plan, "one", mode)
        answer = {"objects": objects, "actions": [action, action]}
        if mode == "after":
            answer["actions"] = [{**action, "target": None}]
        bench.save(
            tmp_path / "calls" / f"one-{mode}-0.json",
            {
                "case": "one",
                "mode": mode,
                "repeat": 0,
                "model": "test",
                "request_sha256": bench.sha(bench.packed(blocks).encode()),
                "media_parts": 0,
                "message_count": 1,
                "ok": True,
                "response_id": mode,
                "text": bench.packed(answer),
            },
        )
    bench.score(tmp_path)
    before, after = bench.read(tmp_path / "scores.json")
    assert before["objects"]["tp"] == 3
    assert before["semantic"] == {"tp": 1, "fn": 0, "fp": 1}
    assert before["grounded"] == {"tp": 0, "fn": 1, "fp": 2}
    assert after["status"] == "format_fail"
    assert after["objects"]["fn"] == 3 and after["grounded"]["fn"] == 1
