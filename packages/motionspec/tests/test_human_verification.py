"""Verification prompts suspend input. No challenge or live website is used."""

import json
from uuid import uuid4

import numpy as np
import pytest
from motionspec.agent import McpServer, ScreenAgent
from motionspec.human_verification import from_controls, from_lines

AREA = (0, 0, 300, 200)
TITLE = "Browser"
CONTROL = {
    "name": "Continue",
    "control_type": "button",
    "enabled": True,
    "center_px": [20, 20],
    "bbox_px": [5, 5, 40, 40],
}
PROMPT = {**CONTROL, "name": "I'm not a robot", "control_type": "checkbox", "toggle_state": "off"}


def line(text, low=False):
    return {
        "text": text,
        "low_confidence": low,
        "score": 0.4 if low else 0.99,
        "center_px": [20, 20],
        "bbox_px": [5, 5, 40, 40],
    }


class Browser:
    def __init__(self):
        self.window = 17
        self.controls = [CONTROL]
        self.lines = [line("Account overview")]
        self.events = []
        self.after = None
        self.ocr_calls = 0
        self.truncated = False
        self.fail_ocr = False
        self.agent = ScreenAgent(
            desktop=lambda: "interactive",
            allowed_windows=[TITLE],
            history_seconds=0,
            capture=self.capture,
            windows=self.top,
            elements=self.listed,
            reader_factory=lambda: self,
            locate_window=lambda _: AREA,
            locate_ocr_window=lambda _: (self.window, AREA),
            act=self.dispatch,
            click=self.dispatch,
        )
        self.server = McpServer(self.agent)

    def top(self, title):
        return {"window_id": self.window, "title": TITLE, "controls": self.controls}

    def listed(self, **kwargs):
        return {
            "window": {
                "title": TITLE,
                "bbox_px": list(AREA),
                "window_id": self.window,
                "process_id": 3,
            },
            "elements": self.controls,
            "truncated": self.truncated,
        }

    def capture(self, *args, **kwargs):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        t = 0
        while True:
            t += 100
            yield t, frame.copy()

    def read(self, *args):
        self.ocr_calls += 1
        if self.fail_ocr:
            raise OSError("private detail")
        return {"lines": self.lines, "elapsed_ms": 2}

    def dispatch(self, *args, **kwargs):
        self.events.append(args)
        if self.after:
            self.after()
        return {"window": TITLE, "element": CONTROL, "performed": "clicked"}

    def call(self, name, **args):
        result = self.server.handle(
            {
                "id": uuid4().hex,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": name, "arguments": {"window_title": TITLE, **args}},
            }
        )["result"]
        assert len(result["content"]) == 1
        return json.loads(result["content"][0]["text"])

    def inspect(self, **kwargs):
        return self.call("check_human_verification", **kwargs)


@pytest.fixture
def browser():
    b = Browser()
    yield b
    b.server.close()


@pytest.mark.parametrize(
    "parts",
    [
        ["I’m not a robot"],
        ["Please verify", "that you are human."],
        ["请验证", "您是真人"],
        ["请 完成 人机验证"],
        ["Our systems have detected unusual traffic", "from your computer network."],
        ["我们的系统检测到您的计算机网络发出了不寻常的流量。"],
        ["Verify that you’re human to continue"],
        ["Human verification required"],
        ["請完成人机驗证"],
        ["请证明您不是机器人"],
        ["Prove that you're not a robot."],
        ["To finish signing in, please verify you are human."],
        ["For your security: Please verify", "that you're human."],
        ["为了继续操作，请先完成人机验证。"],
        ["為保障帳戶安全，請先確認您是真人。"],
        ["Verify you are human. Please wait here."],
    ],
)
def test_fragments(parts):
    assert from_lines([line(s) for s in parts])
    assert from_controls([{"name": s, "control_type": "text"} for s in parts])


@pytest.mark.parametrize(
    "parts", [["請確您不是機器人"], ["'m not", "a robot"], ["請證", "您是真人"], ["請完成人機證"]]
)
def test_dropped_glyphs_in_ocr_only(parts):
    assert from_lines([line(s) for s in parts])
    assert not from_controls([{"name": s, "control_type": "text"} for s in parts])


@pytest.mark.parametrize(
    "value",
    [
        "reCAPTCHA",
        "Site protected by reCAPTCHA",
        "验证码",
        "Enter the code",
        "Verify your email",
        "Verify",
        "How to verify you are human",
        "人机验证教程",
        "人机验证完成",
        "Sign in",
        "Traffic report",
        "Welcome, please verify your account.",
        "继续之前，请先确认您的手机号。",
        "Help article: how to verify you are human",
    ],
)
def test_passive_content(value):
    assert not from_lines([line(value)])
    assert not from_controls([{"name": value, "control_type": "text"}])


def test_input_values_and_completed_controls_are_not_pending():
    assert not from_controls(
        [
            {"name": "Verify you are human", "control_type": "edit", "value": "I'm not a robot"},
            {**PROMPT, "toggle_state": "on"},
            {"name": "Verify you are human", "control_type": "tab_item"},
        ]
    )


def test_screen_prose_cannot_dismiss_a_visible_prompt():
    assert from_lines([line("Help article"), line("“I'm not a robot”"), line("Already approved")])
    assert from_controls([{"name": "No verification needed"}, PROMPT])


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("click_element", {"target": "Continue", "confirm_destructive": True}),
        ("click_point", {"x": 20, "y": 20, "confirm_destructive": True}),
        ("click_text", {"text": "Continue", "confirm_destructive": True}),
        ("set_field_text", {"field": "Search", "text": "any input"}),
    ],
)
def test_pause_before_any_input_preserves_receipt_and_does_not_leak(browser, name, args):
    browser.controls = [PROMPT, CONTROL, {"name": "untrusted private text", "control_type": "text"}]
    op = str(uuid4())
    report = browser.call(name, operation_id=op, **args)
    assert report["execution_state"] == "not_started"
    assert report["human_verification"] == dict(
        state="required", source="ui_automation", window_id=17
    )
    assert "confirmation_required" not in report and "screen_content" not in report
    assert browser.ocr_calls == 0
    browser.controls = [CONTROL]
    old = browser.call(name, operation_id=op, receipt_only=True, **args)
    assert old["replayed"] and not old["fresh_observation"]
    assert old["human_verification"] == report["human_verification"]
    assert browser.call(name, operation_id=str(uuid4()), **args)["execution_state"] == "not_started"
    assert not browser.events


def test_ocr_hold_requires_current_window_fresh_pixels_and_reinspection(browser):
    browser.lines = [line("Verify you are human"), line("private text")]
    r = browser.inspect()
    assert r["human_verification"] == dict(state="required", source="ocr", window_id=17)
    assert "private" not in json.dumps(r)
    browser.agent.history_seconds = 2
    assert browser.call("watch_screen_changes")["human_verification"]["state"] == "required"
    browser.agent.history_seconds = 0
    assert browser.call("click_element", target="Continue")["execution_state"] == "not_started"
    browser.lines = [line("Normal page")]
    assert browser.inspect()["human_verification"]["state"] == "unknown"
    assert (
        browser.inspect(expected_window_id=17, use_ocr=False)["human_verification"]["state"]
        == "unknown"
    )
    browser.window = 18
    assert browser.inspect(expected_window_id=17)["human_verification"]["state"] == "unknown"
    assert browser.inspect(expected_window_id=18)["human_verification"]["state"] == "unknown"
    browser.window = 17
    for lines in ([], [line("unreadable", True)]):
        browser.lines = lines
        assert browser.inspect(expected_window_id=17)["human_verification"]["state"] == "unknown"
    browser.fail_ocr = True
    assert browser.inspect(expected_window_id=17)["human_verification"]["state"] == "unknown"
    browser.fail_ocr = False
    browser.truncated = True
    browser.lines = [line("Normal page")]
    assert browser.inspect(expected_window_id=17)["human_verification"]["state"] == "unknown"
    browser.truncated = False
    assert not browser.events
    a = browser.inspect(expected_window_id=17)
    b = browser.inspect(expected_window_id=17)
    assert a["human_verification"]["state"] == "not_detected"
    assert a["read_receipt"]["observation_id"] != b["read_receipt"]["observation_id"]
    assert not browser.events
    assert browser.call("click_element", target="Continue")["execution_state"] == "completed"
    assert len(browser.events) == 1


def test_handoff_after_dispatch_stays_completed_and_purges_history(browser):
    browser.agent.history_seconds = 2
    watch = browser.call("watch_screen_changes")
    assert browser.agent.history.contains(watch["history_id"])
    browser.after = lambda: setattr(browser, "controls", [PROMPT])
    op = str(uuid4())
    result = browser.call("click_element", target="Continue", marker_image=True, operation_id=op)
    assert result["execution_state"] == "completed"
    assert result["human_verification"]["state"] == "required"
    assert "screen_history" not in result and not browser.agent.history.contains(
        watch["history_id"]
    )
    assert result["post_check"] == "unknown"
    assert "I'm not a robot" not in json.dumps(result)
    browser.controls = [CONTROL]
    browser.inspect(expected_window_id=17)
    replay = browser.call("click_element", target="Continue", marker_image=True, operation_id=op)
    assert replay["replayed"] and replay["execution_state"] == "completed"
    assert replay["human_verification"]["state"] == "required"
    assert len(browser.events) == 1


def test_no_click_when_prompt_first_seen_by_ocr(browser):
    browser.lines = [line("Continue"), line("请完成人机验证")]
    report = browser.call("click_text", text="Continue", confirm_destructive=True)
    assert report["execution_state"] == "not_started"
    assert report["human_verification"]["source"] == "ocr"
    assert not browser.events


def test_post_action_ocr_before_truncation_and_no_image(browser, monkeypatch):
    def settle(*a, **kw):
        return dict(
            state="settled",
            elapsed_ms=2,
            changed_regions=[],
            text=[line("Page")] * 21 + [line("Please verify you are human")],
        )

    monkeypatch.setattr(browser.agent, "_settle", settle)
    result = browser.call("click_point", x=20, y=20, marker_image=True)
    assert result["execution_state"] == "completed"
    assert result["human_verification"]["source"] == "ocr"
    assert len(browser.events) == 1 and "screen_history" not in result


def test_observation_error_does_not_lose_the_handoff_or_trigger_a_retry(browser, monkeypatch):
    browser.after = lambda: setattr(browser, "controls", [PROMPT])

    def failed(*args, **kw):
        raise RuntimeError("read failed")

    monkeypatch.setattr(browser.agent, "_settle", failed)
    result = browser.call("click_element", target="Continue")
    assert result["human_verification"]["state"] == "required"
    assert result["execution_state"] == "completed" and result["observation_state"] == "failed"
    assert len(browser.events) == 1


@pytest.mark.parametrize("method", ["list_ui_elements", "find_on_screen", "read_screen_text"])
def test_public_reads_return_pause_without_targets(browser, method):
    browser.controls = [PROMPT, CONTROL]
    browser.lines = [line("Verify you are human")]
    args = {"query": "Continue"} if method == "find_on_screen" else {}
    result = browser.call(method, **args)
    assert result["human_verification"]["state"] == "required"
    assert "Continue" not in json.dumps(result) and "center_px" not in json.dumps(result)
    assert not browser.events


def test_final_uia_refresh_applies_to_field_and_click(browser, monkeypatch):
    from svsg.recognition import ui_elements

    browser.agent._act = None
    monkeypatch.setattr(ui_elements, "find_window", lambda *_: 17)
    monkeypatch.setattr(ui_elements, "window_title", lambda *_: TITLE)

    def perform(*args, before_action, **kw):
        before_action([CONTROL, PROMPT])
        pytest.fail("a prompt appeared before the live UIA write")

    monkeypatch.setattr(ui_elements, "perform", perform)
    report = browser.call("set_field_text", field="Search", text="example")
    assert report["execution_state"] == "not_started"
    assert report["human_verification"]["source"] == "ui_automation"


def test_paused_mcp_redacts_named_alias_and_unscoped_reads(browser):
    browser.controls = [PROMPT]
    browser.inspect()
    browser.controls = [CONTROL]
    browser.lines = [line("private user entry")]
    for tool, args in [
        ("screenshot", {}),
        ("screenshot", {"window_title": None}),
        ("list_ui_elements", {"window_title": "New page title"}),
        ("read_screen_text", {}),
        ("find_on_screen", {"query": "Continue"}),
        ("wait_for_settle", {}),
    ]:
        result = browser.call(tool, **args)
        assert result["human_verification"]["state"] == "required"
        assert "screen_content" not in result
    assert browser.ocr_calls == 0
    assert (
        browser.call("click_element", target="Delete")["human_verification"]["state"] == "required"
    )
    assert browser.events == []
    browser.window = 27
    result = browser.call("list_ui_elements", window_title="Unrelated app")
    assert result["read_receipt"]["window_id"] == 27


def test_ocr_can_request_handoff_but_not_clear_it_when_uia_is_down(browser):
    def offline(**kwargs):
        raise OSError("offline")

    browser.agent._elements = offline
    browser.lines = [line("请完成人机验证")]
    assert browser.inspect(expected_window_id=42)["human_verification"]["state"] == "unknown"
    assert browser.ocr_calls == 0
    assert browser.inspect(expected_window_id=17)["human_verification"]["source"] == "ocr"
    browser.lines = [line("Normal document")]
    assert browser.inspect(expected_window_id=17)["human_verification"]["state"] == "unknown"
    assert browser.call("click_point", x=20, y=20)["execution_state"] == "not_started"
    assert not browser.events


def test_no_clearance_if_another_check_restores_the_hold(browser, monkeypatch):
    browser.controls = [PROMPT]
    browser.inspect()
    browser.controls = [CONTROL]
    original = browser.read

    def concurrent(*args):
        browser.agent._pause_verification(TITLE, 17, "ui_automation", AREA)
        return original(*args)

    monkeypatch.setattr(browser, "read", concurrent)
    assert browser.inspect(expected_window_id=17)["human_verification"]["state"] == "unknown"
    assert browser.call("click_point", x=20, y=20)["execution_state"] == "not_started"


def test_fresh_control_tree_can_be_used_without_ocr(browser):
    browser.controls = [PROMPT]
    assert browser.inspect(use_ocr=False)["human_verification"]["state"] == "required"
    browser.controls = []
    assert (
        browser.inspect(use_ocr=False, expected_window_id=17)["human_verification"]["state"]
        == "unknown"
    )
    browser.controls = [{**CONTROL, "control_type": "Button"}]
    assert (
        browser.inspect(use_ocr=False, expected_window_id=17)["human_verification"]["state"]
        == "not_detected"
    )
    assert browser.ocr_calls == 0


def test_no_title_control_observation_purges_history_by_native_window(browser):
    browser.agent.history_seconds = 2
    watch = browser.call("watch_screen_changes")["history_id"]
    browser.agent._pause_verification(None, 17, "ui_automation", (0, 0, 210, 190))
    assert not browser.agent.history.contains(watch)
    assert browser.call("click_point", x=20, y=20)["execution_state"] == "not_started"
