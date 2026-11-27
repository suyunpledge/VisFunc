"""MCP trust boundary, explicit confirmation and regional post-dispatch evidence."""

import json

import numpy as np
import pytest
from motionspec.action_safety import UNTRUSTED, ClickPolicy, ConfirmationRequired
from motionspec.agent import McpServer, ScreenAgent
from motionspec.screen_history import WindowHistory

from svsg.recognition import ui_elements


def body(server, name, args):
    response = server.handle(
        {"method": "tools/call", "id": 1, "params": {"name": name, "arguments": args}}
    )
    return json.loads(response["result"]["content"][0]["text"])


@pytest.mark.parametrize(
    "label",
    [
        "Delete draft",
        "全部移除",
        "S&end",
        "btnSubmitOrder",
        "Ｐａｙ now",
        "确认付款",
        "删除",
        "发送",
        "提交",
    ],
)
def test_default_sensitive_labels(label):
    with pytest.raises(ConfirmationRequired):
        ClickPolicy().check(False, label)


def test_configured_labels_and_opt_out():
    ClickPolicy().check(False, "Display settings", "Paused", "Sender profile")
    ClickPolicy(labels=["归档"]).check(False, "Delete")
    with pytest.raises(ConfirmationRequired):
        ClickPolicy(labels=["归档"]).check(False, "归档本页")
    ClickPolicy(enabled=False).check(False, "Pay", unidentified=True)


@pytest.mark.parametrize(
    ("tool", "fields"),
    [
        ("read_screen_text", {"lines": [{"text": "PAYLOAD"}]}),
        ("list_ui_elements", {"window": {"title": "PAYLOAD"}, "elements": [{"value": "PAYLOAD"}]}),
        ("find_on_screen", {"targets": [{"text": "PAYLOAD"}], "notes": ["PAYLOAD"]}),
        (
            "read_screen_history",
            {"events": [{"changes": [{"name": "PAYLOAD"}], "text": ["PAYLOAD"]}]},
        ),
        (
            "wait_for_settle",
            {"text": [{"text": "PAYLOAD"}], "controls_changed": [{"was": "PAYLOAD"}]},
        ),
        (
            "click_element",
            {
                "done": "invoked PAYLOAD",
                "element_after": {"name": "PAYLOAD"},
                "new_top_window": {"title": "PAYLOAD"},
                "screen": {"state": "settled", "text_in_changed_regions": ["PAYLOAD"]},
                "screen_history": {"detail": "PAYLOAD"},
                "observation_error": "PAYLOAD",
            },
        ),
    ],
)
def test_only_marked_field_contains_screen_text(monkeypatch, tool, fields):
    agent = ScreenAgent(desktop=lambda: "interactive")
    monkeypatch.setattr(agent, tool, lambda **kw: fields)
    reply = json.loads(McpServer(agent).call(tool, {})[0]["text"])
    evidence = reply.pop("screen_content")
    assert evidence.pop("_meta") == UNTRUSTED
    assert "PAYLOAD" not in json.dumps(reply)
    assert json.dumps(evidence).count("PAYLOAD") == json.dumps(fields).count("PAYLOAD")
    assert all("untrusted" in spec["description"] for spec in agent.tool_specs())


def fixture(click=None):
    frame = np.zeros((60, 80, 3), np.uint8)
    target = {
        "name": "Send preview",
        "control_type": "button",
        "bbox_px": [20, 10, 55, 40],
        "center_px": [37, 25],
    }
    top = {"window_id": 8, "title": "App", "controls": [target]}

    def capture(*args, **kw):
        t = 0
        while True:
            yield t, frame.copy()
            t += 40

    class Reader:
        def read(self, *args):
            return {"lines": [], "elapsed_ms": 1}

    agent = ScreenAgent(
        capture=capture,
        locate_window=lambda title: (0, 0, 80, 60),
        reader_factory=Reader,
        windows=lambda _: dict(top),
        allowed_windows=["App"],
        click=click,
        desktop=lambda: "interactive",
        history_seconds=0,
    )
    return agent, frame, target, top


def test_confirmation_reuses_id_for_same_target_and_replays_only_once():
    dispatches = []

    def click(*args):
        dispatches.append(args)
        return {"performed": "click", "element": {"name": "Send preview"}, "window": "App"}

    agent, _, _, _ = fixture(click)
    server = McpServer(agent)
    args = {"window_title": "App", "x": 30, "y": 25}
    denied = body(server, "click_point", args)
    assert (
        denied["execution_state"] == "not_started"
        and denied["confirmation_required"]
        and not dispatches
    )
    assert (
        body(server, "click_point", {**args, "x": 31, "confirm_destructive": True})["error_type"]
        == "ValueError"
    )
    assert (
        body(server, "click_point", {**args, "confirm_destructive": "true"})["error_type"]
        == "ValueError"
    )
    accepted = {**args, "confirm_destructive": True}
    first = body(server, "click_point", accepted)
    replay = body(server, "click_point", accepted)
    assert first["execution_state"] == "completed" and first["post_check"] == "unchanged"
    assert replay["replayed"] and replay["post_check"] == first["post_check"]
    assert len(dispatches) == 1


def test_real_dispatch_checks_resolved_control_before_invoking(monkeypatch):
    agent, _, target, _ = fixture(lambda *a: None)
    monkeypatch.setattr(ui_elements, "find_window", lambda title: 8)
    monkeypatch.setattr(ui_elements, "window_title", lambda hwnd: "App")

    def perform(query, action, *, before_click, **kwargs):
        before_click(target)
        pytest.fail("sensitive resolved control received input")

    monkeypatch.setattr(ui_elements, "perform", perform)
    report = agent.click_element(window_title="App", target="preview", element_ref="uia:1")
    assert report["execution_state"] == "not_started" and report["confirmation_required"]
    assert agent.click_text(window_title="App", text="删除")["confirmation_required"]
    assert agent.click_point(window_title="App", x=4, y=4)["confirmation_required"]


@pytest.mark.parametrize(
    ("where", "expected"),
    [("inside", "changed"), ("outside", "unchanged"), ("vanished", "unknown")],
)
def test_post_check_uses_only_original_target(where, expected):
    def click(*args):
        if where == "inside":
            frame[18:24, 25:31] = 255
        elif where == "outside":
            frame[48:58, 60:70] = 255
        else:
            top["window_id"] = 9
        return {"performed": "click", "element": {"name": "Send preview"}, "window": "App"}

    agent, frame, _, top = fixture(click)
    result = agent.click_point(window_title="App", x=30, y=25, confirm_destructive=True)
    assert result["execution_state"] == "completed" and result["post_check"] == expected
    assert result["post_check_region_px"] == [20, 10, 55, 40]


def test_transient_region_evidence_survives_reverted_pixels():
    agent, frame, _, _ = fixture()
    watch = WindowHistory("App", (0, 0, 80, 60), frame, 8, 8, target_region=(20, 10, 55, 40))
    agent.history.watches[watch.id] = watch
    changed = frame.copy()
    changed[15:32, 28:48] = 255
    watch.sample(changed, 50)
    watch.sample(frame, 100)
    assert agent.history.region_changed(watch.id, [20, 10, 55, 40])
    assert not agent.history.region_changed(watch.id, [63, 43, 78, 58])
    assert agent.history.stats()["reads"] == 0


def test_history_rejects_a_large_ocr_box_enclosing_a_still_button():
    agent, frame, _, _ = fixture()
    region = (20, 10, 55, 40)
    watch = WindowHistory("App", (0, 0, 80, 60), frame, 8, 8, target_region=region)
    agent.history.watches[watch.id] = watch
    changed = frame.copy()
    changed[4:9, 10:65] = 255
    changed[40:45, 10:65] = 255
    changed[4:45, 10:15] = 255
    watch.sample(changed, 50)
    assert watch.snapshot(0, None, region)[1]
    assert not agent.history.region_changed(watch.id, region)


def test_post_check_survives_ocr_failure_when_target_control_changed():
    def click(*args):
        top["controls"] = [{**target, "enabled": False}]
        frame[14:32, 24:44] = 255
        return {"performed": "click", "element": target, "window": "App"}

    agent, frame, target, top = fixture(click)
    agent.reader.read = lambda *args: (_ for _ in ()).throw(RuntimeError("OCR failed"))
    report = agent.click_point(window_title="App", x=30, y=25, confirm_destructive=True)
    assert report["execution_state"] == "completed" and report["observation_state"] == "failed"
    assert report["post_check"] == "changed"


def test_ocr_diagnostic_is_marked():
    agent, _, _, _ = fixture()

    def failed(*args):
        raise ValueError("external diagnostic PAYLOAD")

    agent.reader.read = failed
    report = body(McpServer(agent), "read_screen_text", {"window_title": "App"})
    assert report.pop("screen_content") == {
        "_meta": UNTRUSTED,
        "detail": "external diagnostic PAYLOAD",
    }
    assert report == {"error_type": "ValueError"}


def test_driver_disconnect_preserves_trusted_no_retry_guidance():
    calls = []

    def click(*args):
        calls.append(args)
        raise OSError("driver disconnected PAYLOAD")

    agent, _, _, _ = fixture(click)
    server = McpServer(agent)
    args = {"window_title": "App", "x": 30, "y": 25, "confirm_destructive": True}
    failure = body(server, "click_point", args)
    assert failure["post_check"] == failure["execution_state"] == "unknown"
    assert "PAYLOAD" in failure.pop("screen_content")["detail"] and "PAYLOAD" not in str(failure)
    assert "Do not repeat" in failure["next_step"]
    assert body(server, "click_point", args)["replayed"] and len(calls) == 1


@pytest.mark.parametrize(
    ("label", "method", "expected"),
    [
        ("Send preview", "click_text", "not_started"),
        ("Send preview", "click_point", "not_started"),
        ("Open preview", "click_point", "completed"),
    ],
)
def test_custom_canvas_uses_full_ocr_label_at_point(label, method, expected):
    clicks = []

    def click(*args):
        clicks.append(args)
        return {"performed": "click", "element": {"name": ""}, "window": "App"}

    agent, _, _, top = fixture(click)
    top["controls"] = []
    line = {
        "text": label,
        "bbox_px": [10, 10, 60, 26],
        "center_px": [35, 18],
        "score": 1,
        "low_confidence": False,
        "words": [
            {"text": label.split()[0], "bbox_px": [10, 10, 29, 26]},
            {"text": "preview", "bbox_px": [30, 10, 60, 26]},
        ],
    }
    agent.reader.read = lambda *args: {"lines": [line]}
    args = {"text": "preview"} if method == "click_text" else {"x": 40, "y": 18}
    report = getattr(agent, method)(window_title="App", **args)
    assert report["execution_state"] == expected
    assert len(clicks) == int(expected == "completed")
