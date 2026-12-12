"""Shared MCP capability declarations and screen tool input schemas."""

from .action_safety import CONFIRM_NOTICE, TRUST_NOTICE
from .human_verification import HANDOFF_NOTICE

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_VERSION = "0.1.0"

INSTRUCTIONS = (
    "`ScreenAgent` is the Python API; `serve_mcp()` exposes it as a Model Context Protocol "
    """server over
stdio (``motionspec agent-mcp``), so agent frameworks can call it as tools. All coordinates are
physical screen pixels [left, top, right, bottom], the space a click is sent in.

Each step of an agent is one call: ``click_element`` or ``set_field_text`` takes a baseline
frame, acts through UI Automation, waits until the window is still and returns what changed, the
text there and any dialog that opened. ``wait_for_settle`` is for longer processes (a sync, a
page load) and for changes made by the agent's own input tools; ``find_on_screen`` and
``list_ui_elements`` locate targets.

Areas that keep changing (video, animated backgrounds) are learned once per region and then
ignored, because one `SettleWatcher` per region lives as long as the server."""
    + "\n"
    + TRUST_NOTICE
    + " "
    + CONFIRM_NOTICE
    + " "
    + HANDOFF_NOTICE
)

_REGION = {
    "type": "array",
    "items": {"type": "integer"},
    "minItems": 4,
    "maxItems": 4,
    "description": "physical screen pixels [left,top,right,bottom]",
}
_WINDOW = {"type": "string", "description": "visible window title substring"}
TOOLS = [
    {
        "name": "check_human_verification",
        "description": "Read one window for an active human verification prompt. "
        "Pause for the user on required or unknown. After manual handback, recheck with "
        "expected_window_id. A missing prompt is not proof of success. No input is sent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_title": _WINDOW,
                "expected_window_id": {"type": "integer", "minimum": 1},
                "use_ocr": {"type": "boolean", "default": True},
            },
            "required": ["window_title"],
            "additionalProperties": False,
        },
    },
    {
        "name": "wait_for_settle",
        "description": (
            "Wait for stillness after external input or a longer operation. Actions already wait. "
            "For periodic updates set quiet_ms above their interval."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "region": _REGION,
                "window_title": _WINDOW,
                "quiet_ms": {"type": "number", "exclusiveMinimum": 0, "default": 200},
                "expect_change_ms": {"type": "number", "minimum": 0, "default": 1000},
                "timeout_ms": {"type": "number", "exclusiveMinimum": 0, "default": 10000},
                "ambient_ms": {
                    "type": "number",
                    "minimum": 0,
                    "default": 3000,
                    "description": "0 waits for everything, including loading spinners",
                },
                "read_text": {
                    "type": "boolean",
                    "default": False,
                    "description": "also read the text inside the changed regions",
                },
            },
        },
    },
    {
        "name": "find_on_screen",
        "description": (
            "Find click targets by UI Automation name, then OCR. Best center_px first."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "window_title": _WINDOW,
                "exact": {"type": "boolean", "default": False},
                "use_ocr": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_screen_text",
        "description": "Read text with line boxes and click points. With window_title, region is "
        "optional and must be wholly inside that window in absolute screen pixels. A successful "
        "window read returns a new read_receipt. Read again after a window switch.",
        "inputSchema": {
            "type": "object",
            "properties": {"region": _REGION, "window_title": _WINDOW},
        },
    },
    {
        "name": "list_ui_elements",
        "description": (
            "List controls, coordinates, values and states with a fresh window read_receipt. "
            "Read again after a window switch. Defaults to foreground window."
        ),
        "inputSchema": {"type": "object", "properties": {"window_title": _WINDOW}},
    },
    {
        "name": "screenshot",
        "description": "Capture a region or window as PNG, scaled so the longest side is at most "
        "max_side.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "region": _REGION,
                "window_title": _WINDOW,
                "max_side": {"type": "integer", "default": 1568},
            },
        },
    },
]


ACTION_TOOLS = ("click_element", "set_field_text", "click_point", "click_text")
TOOLS += [
    {
        "name": "watch_screen_changes",
        "description": "Start sampling one visible window between calls. Actions already return a "
        "screen_history.history_id. Use read_screen_history to inspect transient changes.",
        "inputSchema": {
            "type": "object",
            "properties": {"window_title": _WINDOW},
            "required": ["window_title"],
        },
    },
    {
        "name": "read_screen_history",
        "description": "Read transient UI changes by history_id. Prefer compact=true. "
        "Controls include text; "
        "read_text also OCRs two pixel crops. Page using after=next_after.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "history_id": {"type": "string"},
                "compact": {"type": "boolean"},
                "after": {"type": "integer", "minimum": 0},
                "event_id": {"type": "integer", "minimum": 1},
                "region": _REGION,
                "read_text": {"type": "boolean"},
                "stop": {"type": "boolean"},
                "include_image": {
                    "type": "boolean",
                    "description": "Return the historical crop for one event_id as an image.",
                },
            },
            "required": ["history_id"],
        },
    },
]
_MARKER_IMAGE = {
    "type": "boolean",
    "description": "Include a marked pre-action crop on image-capable servers.",
}
_ELEMENT_REF = {
    "type": "string",
    "description": "Use the current element_ref for same-name controls.",
}
TOOLS += [
    {
        "name": "click_text",
        "description": (
            "Click a unique visible text label on a custom-drawn control. "
            "Finds it on the current frame, clicks and returns the effect in one call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_title": _WINDOW,
                "text": {"type": "string"},
                "marker_image": _MARKER_IMAGE,
            },
            "required": ["window_title", "text"],
        },
    },
    {
        "name": "click_element",
        "description": (
            "Activate a named control in an allowed window via UI Automation. "
            "Returns effect and history_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_title": _WINDOW,
                "target": {
                    "type": "string",
                    "description": "control name",
                },
                "control_type": {"type": "string", "description": "optional, e.g. button"},
                "marker_image": _MARKER_IMAGE,
                "element_ref": _ELEMENT_REF,
            },
            "required": ["window_title", "target"],
        },
    },
    {
        "name": "set_field_text",
        "description": (
            "Replace a field's text by name or current value in an allowed window. Returns effect."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_title": _WINDOW,
                "field": {"type": "string"},
                "element_ref": _ELEMENT_REF,
                "text": {"type": "string"},
            },
            "required": ["window_title", "field", "text"],
        },
    },
]


TOOLS.append(
    {
        "name": "click_point",
        "description": (
            "Click center_px from find_on_screen or read_screen_text in an allowed window. "
            "Prefer click_element for named controls. Returns effect and history_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_title": _WINDOW,
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "marker_image": _MARKER_IMAGE,
            },
            "required": ["window_title", "x", "y"],
        },
    }
)


NO_DESKTOP_TOOLS = {"read_screen_history"}  # reads what was recorded; needs no live desktop

for _tool in TOOLS:
    if _tool["name"] in ACTION_TOOLS:
        _tool["inputSchema"]["properties"]["operation_id"] = {
            "type": "string",
            "format": "uuid",
            "description": "Optional UUID for one action. Keep it and the target arguments "
            "identical when retrying a lost reply or reconnecting. A replay is the old receipt. "
            "Use a new UUID for a new action.",
        }
        _tool["inputSchema"]["properties"]["receipt_only"] = {
            "type": "boolean",
            "default": False,
            "description": "True only looks up an earlier outcome using its operation UUID and "
            "original arguments. It cannot dispatch, even when the record is missing.",
        }
    if _tool["name"] in ("click_element", "click_text", "click_point"):
        _tool["inputSchema"]["properties"]["confirm_destructive"] = {
            "type": "boolean",
            "default": False,
            "description": CONFIRM_NOTICE,
        }


TOOL_NAMES = frozenset(tool["name"] for tool in TOOLS)


def enabled_tools(*, images: bool, actions: bool, history: bool):
    """Yield built-in tools in the order expected by existing MCP clients."""
    for tool in TOOLS:
        name = tool["name"]
        if name in ACTION_TOOLS or name == "screenshot":
            continue
        if not history and name in ("watch_screen_changes", "read_screen_history"):
            continue
        yield tool
    if images:
        yield from (tool for tool in TOOLS if tool["name"] == "screenshot")
    if actions:
        yield from (tool for tool in TOOLS if tool["name"] in ACTION_TOOLS)
