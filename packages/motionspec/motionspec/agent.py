"""Resident screen capture, observation and desktop actions.

The Python API also re-exports the MCP facade for existing callers. Protocol
dispatch, schemas and transports do not import the concrete desktop engine.
"""

from __future__ import annotations

import base64
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from copy import deepcopy
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from .action_safety import (
    CONFIRM_NOTICE,
    TRUST_NOTICE,
    ClickPolicy,
    ConfirmationRequired,
)
from .human_verification import (
    HumanVerificationRequired,
    VerificationHold,
    from_controls,
    from_lines,
)
from .human_verification import (
    status as verification_status,
)
from .mcp_server import DispatchUnconfirmed, McpServer
from .mcp_tools import (
    ACTION_TOOLS,
    NO_DESKTOP_TOOLS,
    PROTOCOL_VERSIONS,
    SERVER_VERSION,
    TOOLS,
    enabled_tools,
)
from .mcp_transport import MAX_REQUEST_BYTES, json_log, run_http, run_stdio
from .screen_history import ScreenHistory
from .settle import SettleWatcher, _finite, capture_screen

__all__ = [
    "ACTION_TOOLS",
    "MAX_REQUEST_BYTES",
    "NO_DESKTOP_TOOLS",
    "PROTOCOL_VERSIONS",
    "SERVER_VERSION",
    "TOOLS",
    "Box",
    "DesktopUnavailable",
    "DispatchUnconfirmed",
    "McpServer",
    "ScreenAgent",
    "json_log",
    "parse_allow_rule",
    "serve_http",
    "serve_mcp",
    "window_rect",
]

Box = tuple[int, int, int, int]


def _visible_bounds(hwnd: int) -> Box:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(
        hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)
    ) and not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise ValueError("cannot read window bounds")
    if rect.left >= rect.right or rect.top >= rect.bottom:
        raise ValueError("empty window bounds")
    return rect.left, rect.top, rect.right, rect.bottom


def _ocr_window(title: str) -> tuple[int, Box]:
    from svsg.recognition.ui_elements import find_window

    hwnd = find_window(title)
    return hwnd, _visible_bounds(hwnd)


def window_rect(title: str) -> Box:
    """Screen rectangle covering every visible window whose title contains `title`.

    Covering all of them keeps the capture area stable when the application opens a dialog with
    a related title, so the dialog shows up as a change instead of starting a new baseline.
    """
    from svsg.recognition.ui_elements import find_windows

    handles = find_windows(title)
    if not handles:
        raise ValueError(f"no visible window title contains {title!r}")
    boxes = [_visible_bounds(hwnd) for hwnd in handles]
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _offset(item: dict, dx: int, dy: int) -> dict:
    out = dict(item)
    for key in ("bbox_px", "center_px"):
        if key in out:
            v = out[key]
            out[key] = (
                [v[0] + dx, v[1] + dy, v[2] + dx, v[3] + dy]
                if len(v) == 4
                else [v[0] + dx, v[1] + dy]
            )
    if "words" in out:
        out["words"] = [_offset(w, dx, dy) for w in out["words"]]
    return out


def _text_frame_border(hwnd: int | None, area: Box) -> int:
    """Exclude Windows' composited resize border only on an exact single-window capture."""
    if hwnd is None or sys.platform != "win32":
        return 0
    import ctypes
    from ctypes import wintypes

    get = ctypes.windll.dwmapi.DwmGetWindowAttribute
    bounds, thickness = wintypes.RECT(), wintypes.UINT()
    handle = wintypes.HWND(hwnd)
    if get(handle, 9, ctypes.byref(bounds), ctypes.sizeof(bounds)):
        return 0
    if area != (bounds.left, bounds.top, bounds.right, bounds.bottom):
        return 0
    # DWMWA_VISIBLE_FRAME_BORDER_THICKNESS is in physical pixels and follows window DPI.
    if get(handle, 37, ctypes.byref(thickness), ctypes.sizeof(thickness)):
        return 0
    return thickness.value


def _draw_marker(frame, area, marker):
    x, y = marker["window_px"]
    h, w = frame.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return
    left, top = max(0, x - 88), max(0, y - 60)
    crop = frame[top : min(h, y + 61), left : min(w, x + 89)].copy()
    center = (x - left, y - top)
    for color, width in [((0, 0, 0), 4), ((20, 220, 255), 2)]:
        cv2.circle(crop, center, 9, color, width, cv2.LINE_AA)
        cv2.drawMarker(crop, center, color, cv2.MARKER_CROSS, 9, width)
    ok, image = cv2.imencode(".png", crop)
    if ok:
        marker.update(
            crop_origin_px=[area[0] + left, area[1] + top],
            image_point_px=list(center),
            pre_action_png=base64.b64encode(image).decode("ascii"),
        )


def _compact_element(element: dict | None) -> dict | None:
    if not element:
        return None
    keep = (
        "name",
        "control_type",
        "enabled",
        "value",
        "toggle_state",
        "center_px",
        "bbox_px",
        "element_ref",
    )
    return {k: element[k] for k in keep if k in element}


def _control_changes(before: list[dict], after: list[dict], *, locations=False) -> list[dict]:
    """What an action changed in a window's controls: states, values, controls added or removed."""

    def group(c):
        return (c.get("name", ""), c.get("control_type", ""))

    counts = Counter(map(group, before)) | Counter(map(group, after))

    def key(c):
        name, kind = group(c)
        identity = c.get("element_ref") or tuple(c.get("center_px", []))
        return name, kind, identity if counts[name, kind] > 1 else None

    def identity(k, c):
        result = {"name": k[0], "control_type": k[1]}
        if k[2] is not None:
            result.update({f: c[f] for f in ("element_ref", "center_px") if f in c})
        elif locations and "center_px" in c:
            result["center_px"] = c["center_px"]
        return result

    old = {key(c): c for c in before}
    new = {key(c): c for c in after}
    changes = []
    for k, c in new.items():
        if k not in old:
            changes.append({**identity(k, c), "appeared": True})
            continue
        for field in ("enabled", "value", "toggle_state"):
            if old[k].get(field) != c.get(field):
                changes.append(
                    {
                        **identity(k, c),
                        field: c.get(field),
                        "was": old[k].get(field),
                    }
                )
    changes += [{**identity(k, old[k]), "gone": True} for k in old if k not in new]
    return changes[:20]


def _ui_delta(before, after):
    changed_window = before["title"] != after["title"] or before.get("window_id") != after.get(
        "window_id"
    )
    changes = _control_changes(
        [] if changed_window else before["controls"], after["controls"], locations=True
    )
    if not changes and not changed_window:
        return None
    event = {"kind": "window" if changed_window else "controls", "changes": []}
    if changed_window:
        event["window_title"] = after["title"][:160]
        if len(after["title"]) > 160:
            event["truncated"] = True
    for change in changes[:12]:
        bounded = {
            key: value[:160] if isinstance(value, str) else value for key, value in change.items()
        }
        if bounded != change:
            event["truncated"] = True
        event["changes"].append(bounded)
    if len(changes) > 12:
        event["truncated"] = True
    return event


def _window_summary(window: dict) -> dict:
    if len(window["controls"]) <= 30:
        return window
    return {**window, "controls": window["controls"][:30], "truncated": True}


CAPTION_NAMES = {
    "最小化",
    "最大化",
    "还原",
    "关闭",
    "系统",
    "Minimize",
    "Maximize",
    "Restore",
    "Close",
    "System",
}
BLOCKED_NOTE = (
    "Screen capture of this window does not show changes (for example a browser screen "
    "protection feature of security software), so screenshots and OCR of it are "
    "unreliable; effects are read from UI Automation instead."
)


def _without_caption(elements: list[dict], window_box: Sequence[int] | None) -> list[dict]:
    """Drop the title bar's system buttons and menu: always present, rarely what a task needs."""
    if not window_box:
        return elements
    top = window_box[1]
    return [
        e
        for e in elements
        if not (
            e.get("name") in CAPTION_NAMES
            and e.get("bbox_px")
            and e["bbox_px"][1] - top < 64
            and e.get("control_type") in ("button", "menu_bar", "menu_item")
        )
    ]


class DesktopUnavailable(RuntimeError):
    """The user's desktop cannot be seen or driven right now; nothing was done."""


def parse_allow_rule(entry: str) -> tuple[str, str | None]:
    """``title`` or ``title | program.exe`` -> (title part, program name or None), case-folded.

    A rule with a program only matches windows of that executable, so another application
    cannot borrow an allowed title. An empty title part allows every window of the program.
    """
    title, sep, program = entry.rpartition("|")
    if sep and program.strip().casefold().endswith(".exe"):
        return title.strip().casefold(), program.strip().casefold()
    return entry.strip().casefold(), None


class _AreaUse:
    """Count queued users as well as active users of one physical capture area."""

    def __init__(self):
        self.lock = threading.RLock()
        self.users = 0


class _Stream:
    """A capture generator shared by calls on one area; one caller at a time pulls frames."""

    def __init__(self, generator):
        self.generator = generator
        self.failed = False
        self.lock = threading.Lock()
        self.last_used = time.monotonic()

    def __iter__(self):
        return self

    def __next__(self):
        with self.lock:
            self.last_used = time.monotonic()
            try:
                return next(self.generator)
            except Exception:
                self.failed = True
                raise

    def close(self):
        with self.lock:
            if hasattr(self.generator, "close"):
                self.generator.close()


class ScreenAgent:
    """Resident screen tools. Dependencies are injectable for tests."""

    def __init__(
        self,
        *,
        capture: Callable[..., Iterator[tuple[float, np.ndarray]]] = capture_screen,
        reader_factory: Callable[[], Any] | None = None,
        elements: Callable[..., dict] | None = None,
        locate_window: Callable[[str], Box] = window_rect,
        locate_ocr_window: Callable[[str], tuple[int | None, Box]] | None = None,
        act: Callable[..., dict] | None = None,
        windows: Callable[[str], list[dict]] | None = None,
        click: Callable[..., dict] | None = None,
        max_fps: float = 60.0,
        allowed_windows: Sequence[str] = (),
        max_wait_ms: float | None = None,
        images: bool = True,
        history_seconds: float = 20.0,
        process_name: Callable[[int], str] | None = None,
        desktop: Callable[[], str] | None = None,
        confirm_sensitive_clicks: bool = True,
        post_check: bool = True,
        destructive_labels: Sequence[str] | None = None,
    ) -> None:
        self.capture = capture
        self.max_fps = max_fps
        self._act = act
        self._windows = windows
        self._click = click
        self.click_policy = ClickPolicy(confirm_sensitive_clicks, destructive_labels)
        self.post_check = post_check
        # With the real dispatchers the target window can be checked before anything is
        # reserved or sent; injected dispatchers (tests) do their own checks.
        self._real_dispatch = act is None and click is None
        self.blocked: set[str] = set()  # window titles whose capture never shows changes
        self.last_controls: dict[str, dict] = {}
        self.allow_rules = [parse_allow_rule(w) for w in allowed_windows if w.strip()]
        self.allowed_windows = [title for title, _ in self.allow_rules]  # truthy = actions on
        self._process_name = process_name
        self._desktop = desktop
        self._state_lock = threading.RLock()  # streams, watchers and armed baselines
        self._verification_holds: dict[int | str, VerificationHold] = {}
        self._armed_areas: set = set()
        self.max_wait_ms = max_wait_ms
        self.images = images
        self.history_seconds = min(60.0, _finite("history_seconds", history_seconds))
        self.history = ScreenHistory()
        self._reader_factory = reader_factory
        self._reader = None
        self._reader_lock = threading.Lock()
        self._elements = elements
        self.locate_window = locate_window
        self.locate_ocr_window = locate_ocr_window or (
            _ocr_window
            if locate_window is window_rect
            else lambda title: (None, locate_window(title))
        )
        self.watchers: dict[Box | None, SettleWatcher] = {}
        self.streams: dict[Box | None, _Stream] = {}
        self._in_use: dict[Box | None, _AreaUse] = {}

    # -- helpers ------------------------------------------------------------------------------
    @property
    def reader(self) -> Any:
        with self._reader_lock:
            if self._reader is None:
                if self._reader_factory is None:
                    from svsg.recognition.screen_text import ScreenTextReader

                    self._reader_factory = ScreenTextReader
                self._reader = self._reader_factory()
            return self._reader

    def _list_elements(self, **kw) -> dict:
        if self._elements is None:
            from svsg.recognition.ui_elements import list_elements

            self._elements = list_elements
        return self._elements(**kw)

    def resolve_region(self, region: Sequence[int] | None, window_title: str | None) -> Box | None:
        if region is not None and window_title is not None:
            raise ValueError("give either region or window_title")
        if window_title is not None:
            return tuple(self.locate_window(window_title))
        if region is not None:
            if len(region) != 4 or region[0] >= region[2] or region[1] >= region[3]:
                raise ValueError("region must be [left, top, right, bottom] with positive size")
            return tuple(int(v) for v in region)
        return None

    @contextmanager
    def _use_area(self, area: Box | None, *, action: bool = False):
        """Keep the stream and its baseline together until the last reader finishes."""
        with self._state_lock:
            lease = self._in_use.get(area)
            if lease is None:
                lease = self._in_use[area] = _AreaUse()
            lease.users += 1
        try:
            # Different window aliases can resolve to the same pixels. Reentrant
            # acquisition permits a pre-dispatch grab inside an action.
            with lease.lock:
                try:
                    yield
                finally:
                    if action:
                        with self._state_lock:
                            self._armed_areas.discard(area)
        finally:
            retired = []
            with self._state_lock:
                lease.users -= 1
                if not lease.users:
                    del self._in_use[area]
                    self._armed_areas.discard(area)
                    if area not in self.streams:
                        self.watchers.pop(area, None)
                    # Active operations can temporarily exceed the residency budget.
                    # Trim on release, never evict a paused iterator between frames.
                    idle = sorted(
                        (key for key in self.streams if key not in self._in_use),
                        key=lambda key: (not self.streams[key].failed, self.streams[key].last_used),
                    )
                    for key in idle:
                        if self.streams[key].failed or len(self.streams) > 8:
                            retired.append(self.streams.pop(key))
                            self.watchers.pop(key, None)
            for stream in retired:
                # Cleanup must never change a completed action into a failed dispatch.
                with suppress(Exception):
                    stream.close()

    def _frames(self, area: Box | None) -> Iterator[tuple[float, np.ndarray]]:
        with self._state_lock:
            stream = self.streams.get(area)
            if stream is None:
                stream = self.streams[area] = _Stream(self.capture(area, max_fps=self.max_fps))
            return stream

    def close(self):
        self.history.close()
        with self._state_lock:
            for stream in self.streams.values():
                stream.close()
            self.streams.clear()
            self._armed_areas.clear()
            self.watchers.clear()
            self._verification_holds.clear()

    # -- production guards --------------------------------------------------------------------
    def desktop_state(self) -> str:
        if self._desktop is None:
            try:
                from svsg.recognition.ui_elements import desktop_state
            except ImportError:  # pragma: no cover - svsg is installed alongside
                return "interactive"
            self._desktop = desktop_state
        return self._desktop()

    def precheck_action(self, window_title: str | None) -> None:
        """Refuse an action that cannot run, before its receipt is reserved.

        A refusal here means nothing was sent, so the client may fix the cause and retry with
        the same operation ID instead of being told the outcome is unknown.
        """
        if not self.allowed_windows:
            raise PermissionError("actions are disabled; start the server with --allow-window")
        self.require_desktop()
        if self._real_dispatch and window_title:
            from svsg.recognition import ui_elements

            hwnd = ui_elements.find_window(window_title)
            self._permit(hwnd, ui_elements.window_title(hwnd))

    def require_desktop(self) -> None:
        state = self.desktop_state()
        if state == "interactive":
            return
        reason = {
            "locked": "the Windows session is locked or a secure desktop (UAC, sign-in) is in "
            "front; unlock it and retry",
            "service": "the server runs as a service in session 0, which has no user desktop; "
            "start it from the signed-in user's session",
        }.get(state, f"the desktop is not available ({state})")
        raise DesktopUnavailable(f"{reason}. Nothing was captured or clicked.")

    def _permit(self, hwnd: int, actual: str) -> None:
        """Raise unless the window matches an allowed title (and program, when one is given)."""
        title = actual.casefold()
        program = None
        for allowed, exe in self.allow_rules:
            if allowed not in title:
                continue
            if exe is None:
                return
            if program is None:
                if self._process_name is None:
                    from svsg.recognition.ui_elements import window_process_name

                    self._process_name = window_process_name
                program = self._process_name(hwnd)
            if program == exe:
                return
        shown = f" ({program})" if program else ""
        raise PermissionError(f"window {actual!r}{shown} is not in the allowed list")

    def _pending_verification(self, title, hwnd):
        with self._state_lock:
            held = self._verification_holds.get(hwnd)
            if held is not None:
                return held
            key = (title or "").casefold()
            return next(
                (h for h in self._verification_holds.values() if key and h.title == key), None
            )

    def _held_read(self, title):
        """Do not publish desktop observations during manual interaction."""
        with self._state_lock:
            if not self._verification_holds:
                return None
            if not title:
                # A desktop or region capture may include any held window.
                return next(iter(self._verification_holds.values()))
            held = self._pending_verification(title, None)
            if held:
                return held
        try:
            # A page title can change without changing the native window.
            hwnd, _ = self.locate_ocr_window(title)
        except (ValueError, OSError, ImportError):
            return None
        return self._pending_verification(title, hwnd)

    def _pause_verification(self, title, hwnd, source, area=None):
        # Keys are local HWNDs. Retain the title filter for a missing or replaced
        # window, never any observed challenge text or answer.
        key = (title or "").casefold()
        with self._state_lock:
            old = self._verification_holds.get(hwnd or key)
            if hwnd and key:
                unbound = self._verification_holds.pop(key, None)
                if unbound and unbound.source == "ocr":
                    source = "ocr"
            if old and old.source == "ocr":
                source = "ocr"  # an accessibility-only read cannot clear an OCR hold
            if hwnd or key:
                self._verification_holds[hwnd or key] = VerificationHold(key, source, hwnd)
            self.last_controls.pop(key, None)
            if area:
                self._armed_areas.discard(area)
                self.watchers.pop(area, None)
        self.history.discard_window(title or "", area, hwnd)
        return verification_status("required", source, hwnd)

    def _guard_input(self, title, hwnd, controls, area=None):
        if from_controls(controls):
            raise HumanVerificationRequired(
                self._pause_verification(title, hwnd, "ui_automation", area)
            )
        held = self._pending_verification(title, hwnd)
        if held:
            raise HumanVerificationRequired(held.report())

    def check_human_verification(
        self, *, window_title: str, expected_window_id: int | None = None, use_ocr: bool = True
    ) -> dict:
        """Return a prompt observation only. Never click, answer, or assert site acceptance."""
        self.require_desktop()
        if not window_title.strip() or type(use_ocr) is not bool:
            raise ValueError("a named window and boolean use_ocr are required")
        if expected_window_id is not None and (
            type(expected_window_id) is not int or expected_window_id <= 0
        ):
            raise ValueError("expected_window_id must be a positive integer")
        unknown = verification_status("unknown", "unavailable")
        try:
            try:
                listed = self._list_elements(title=window_title)
            except (OSError, ImportError, ValueError):
                # OCR can still request a handoff when UIA is unavailable.
                # It cannot establish clearance without an independent window check.
                if use_ocr and window_title.casefold() not in self.blocked:
                    observed, _ = self.locate_ocr_window(window_title)
                    if observed and expected_window_id in (None, observed):
                        text = self.read_screen_text(window_title=window_title)
                        if text.get("human_verification", {}).get("window_id") == observed:
                            return text
                return unknown
            window = listed.get("window") or {}
            hwnd = window.get("window_id")
            if not hwnd or (expected_window_id is not None and expected_window_id != hwnd):
                return unknown
            area = tuple(window.get("bbox_px") or ())
            held = self._pending_verification(window_title, hwnd)
            if held and held.window_id not in (None, hwnd):
                return unknown
            controls = listed["elements"]
            if from_controls(controls):
                return self._pause_verification(window_title, hwnd, "ui_automation", area)
            if held and (expected_window_id != hwnd or (held.source == "ocr" and not use_ocr)):
                return unknown
            source = "ui_automation"
            if use_ocr:
                if window_title.casefold() in self.blocked:
                    return unknown
                text = self.read_screen_text(window_title=window_title)
                if "human_verification" in text:
                    return text if text["human_verification"].get("window_id") == hwnd else unknown
                if text.get("read_receipt", {}).get("window_id") != hwnd:
                    return unknown
                if not any(
                    line.get("text", "").strip() and not line.get("low_confidence")
                    for line in text["lines"]
                ):
                    return unknown
                source = "ui_automation_and_ocr"
            # A title is not a stable identity. Re-read after slow OCR and never
            # treat an empty, inaccessible or truncated control tree as clearance.
            final = self._list_elements(title=window_title)
            current = final.get("window") or {}
            if any(current.get(k) != window.get(k) for k in ("window_id", "process_id", "bbox_px")):
                return unknown
            if from_controls(final["elements"]):
                return self._pause_verification(window_title, hwnd, "ui_automation", area)
            if final.get("truncated") or listed.get("truncated"):
                return unknown
            if not use_ocr and not any(
                e.get("name")
                and (e.get("control_type") or "").casefold()
                in ("text", "button", "checkbox", "hyperlink")
                for e in final["elements"]
            ):
                return unknown
        except Exception:  # A failed sensor cannot authorize continued input.
            return unknown
        with self._state_lock:
            if self._pending_verification(window_title, hwnd) is not held:
                return unknown
            if held:
                self._verification_holds.pop(held.window_id or held.title, None)
        return {
            **verification_status("not_detected", source, hwnd),
            "read_receipt": {"window_id": hwnd, "observation_id": uuid4().hex},
        }

    def watch_screen_changes(self, *, window_title: str) -> dict:
        if not self.history_seconds or not window_title.strip():
            raise ValueError("screen history requires an enabled recorder and a window title")
        area = self.resolve_region(None, window_title)
        before = self._top_window(window_title)
        try:
            self._guard_input(
                window_title,
                (before or {}).get("window_id"),
                (before or {}).get("controls", []),
                area,
            )
        except HumanVerificationRequired as exc:
            return exc.report
        try:
            frame = None if window_title.casefold() in self.blocked else self.grab(area)
        except Exception:
            if before is None:
                raise
            frame = None
        return self._start_history(window_title, area, frame, before)

    def _start_history(self, window_title, area, frame, before, target_region=None):
        from svsg.recognition.ui_elements import release_thread_client

        def observe():
            current = self._top_window(window_title)
            if current and from_controls(current.get("controls", [])):
                self._pause_verification(
                    window_title, current.get("window_id"), "ui_automation", area
                )
                return None
            return current

        return self.history.start(
            window_title,
            area,
            frame,
            self.history_seconds,
            min(8.0, self.max_fps),
            self.capture,
            self.locate_window,
            observe=observe,
            before=before,
            delta=_ui_delta,
            cleanup=release_thread_client,
            target_region=target_region,
        )

    def read_screen_history(
        self,
        *,
        history_id: str,
        after: int = 0,
        event_id: int | None = None,
        read_text: bool = False,
        stop: bool = False,
        include_image: bool = False,
        region: Sequence[int] | None = None,
        compact: bool = False,
    ) -> dict:
        read = (lambda image: self.reader.read(image)) if read_text else None
        return self.history.read(
            history_id, after, event_id, read, stop, include_image and self.images, region, compact
        )

    def grab(self, area: Box | None) -> np.ndarray:
        with self._use_area(area):
            return next(self._frames(area))[1]

    # -- tools --------------------------------------------------------------------------------
    def wait_for_settle(
        self,
        *,
        region: Sequence[int] | None = None,
        window_title: str | None = None,
        quiet_ms: float = 200.0,
        expect_change_ms: float = 1000.0,
        timeout_ms: float = 10_000.0,
        ambient_ms: float = 3000.0,
        read_text: bool = False,
    ) -> dict:
        if region is None and window_title and window_title.casefold() in self.blocked:
            key = window_title.casefold()
            before = self.last_controls.get(key)
            baseline = "last_observation" if before else "first_observation_of_this_call"
            if before is None:
                before = self._top_window(window_title)
            settle, top = self._settle_by_elements(
                window_title,
                before,
                quiet_ms=quiet_ms,
                expect_change_ms=expect_change_ms,
                timeout_ms=timeout_ms,
            )
            settle.update(baseline=baseline, source="ui_automation", note=BLOCKED_NOTE)
            if top:
                if from_controls(top["controls"]):
                    return self._pause_verification(
                        window_title, top.get("window_id"), "ui_automation"
                    )
                self.last_controls[key] = top
                settle["controls_changed"] = _control_changes(
                    before["controls"] if before else [], top["controls"]
                )
                if read_text:
                    settle["window"] = _window_summary(top)
            return settle
        area = self.resolve_region(region, window_title)
        with self._use_area(area):
            settled = self._settle(
                area,
                quiet_ms=quiet_ms,
                expect_change_ms=expect_change_ms,
                timeout_ms=timeout_ms,
                ambient_ms=ambient_ms,
                read_text=read_text,
            )
        if from_lines(settled.get("text")):
            top = self._top_window(window_title) if window_title else None
            return self._pause_verification(window_title, (top or {}).get("window_id"), "ocr", area)
        return settled

    def _watcher(self, area: Box | None, ambient_ms: float, waits: dict) -> tuple[Any, bool]:
        with self._state_lock:
            watcher = self.watchers.get(area)
            # Only ambient_ms changes what has been learned; the waits can change between calls.
            fresh = watcher is None or watcher.ambient_ms != float(ambient_ms)
            if fresh:
                watcher = self.watchers[area] = SettleWatcher(ambient_ms=ambient_ms, **waits)
            else:
                watcher.update(**waits)
            return watcher, fresh

    def _mark_baseline(
        self, area: Box | None, sample: tuple[float, np.ndarray] | None = None
    ) -> np.ndarray:
        """Make the current screen the baseline the next settle compares against."""
        watcher, _ = self._watcher(area, 3000.0, {})
        t_ms, frame = sample if sample is not None else next(self._frames(area))
        watcher.push(frame, t_ms)
        watcher.rearm()
        with self._state_lock:
            self._armed_areas.add(area)
        return frame

    def _settle(
        self,
        area: Box | None,
        *,
        quiet_ms: float,
        expect_change_ms: float,
        timeout_ms: float,
        ambient_ms: float,
        read_text: bool,
    ) -> dict:
        if self.max_wait_ms is not None:  # e.g. the client gives up on a request after 10 s
            timeout_ms = min(timeout_ms, self.max_wait_ms)
            expect_change_ms = min(expect_change_ms, self.max_wait_ms)
        waits = {
            "quiet_ms": quiet_ms,
            "expect_change_ms": expect_change_ms,
            "timeout_ms": timeout_ms,
        }
        watcher, fresh = self._watcher(area, ambient_ms, waits)
        with self._state_lock:
            armed = area in self._armed_areas
            self._armed_areas.discard(area)
        if not fresh and not armed:
            watcher.rearm()  # otherwise _mark_baseline already set the baseline
        for t_ms, frame in self._frames(area):
            if watcher.push(frame, t_ms):
                break
        result = watcher.result()
        dx, dy = (area[0], area[1]) if area else (0, 0)
        for key in ("changed_regions", "ambient_regions"):
            result[key] = [_offset(r, dx, dy) for r in result[key]]
        result["area_px"] = list(area) if area else None
        result["baseline"] = "first_frame_of_this_call" if fresh else "last_frame_of_previous_call"
        if read_text:
            from svsg.recognition.screen_text import lines_touching, widen_regions

            boxes = [
                [
                    r["bbox_px"][0] - dx,
                    r["bbox_px"][1] - dy,
                    r["bbox_px"][2] - dx,
                    r["bbox_px"][3] - dy,
                ]
                for r in result["changed_regions"]
            ]
            result["text"] = None
            if boxes:
                frame = watcher.last_frame
                text = self.reader.read(frame, widen_regions(boxes, frame.shape[1]))
                result["text"] = [_offset(line, dx, dy) for line in lines_touching(text, boxes)]
        return result

    def read_screen_text(
        self, *, region: Sequence[int] | None = None, window_title: str | None = None
    ) -> dict:
        window = self.locate_ocr_window(window_title) if window_title is not None else None
        if region is not None and any(type(v) is not int for v in region):
            raise ValueError("OCR region requires integer screen coordinates")
        area = self.resolve_region(region, None)
        if window:
            left, top, right, bottom = window[1]
            area = area or window[1]
            if not (left <= area[0] < area[2] <= right and top <= area[1] < area[3] <= bottom):
                raise ValueError("OCR region must lie inside the selected window in screen pixels")
        frame = self.grab(area)
        if window and self.locate_ocr_window(window_title) != window:
            raise ValueError("window changed during OCR capture; request a fresh read")
        result = self.reader.read(frame)
        if from_lines(result["lines"]):
            return self._pause_verification(
                window_title, window[0] if window else None, "ocr", window[1] if window else area
            )
        dx, dy = (area[0], area[1]) if area else (0, 0)
        out = {
            "area_px": list(area) if area else None,
            "lines": [_offset(line, dx, dy) for line in result["lines"]],
            "elapsed_ms": result["elapsed_ms"],
        }
        if window and window[0]:
            out["read_receipt"] = {"window_id": window[0], "observation_id": uuid4().hex}
        if window_title and window_title.casefold() in self.blocked:
            out["note"] = BLOCKED_NOTE
        return out

    def list_ui_elements(self, *, window_title: str | None = None) -> dict:
        result = self._list_elements(title=window_title)
        window = result.get("window") or {}
        if from_controls(result["elements"]):
            return self._pause_verification(
                window_title,
                window.get("window_id"),
                "ui_automation",
                tuple(window.get("bbox_px") or ()),
            )
        elements = _without_caption(result["elements"], window.get("bbox_px"))
        out = {
            "window": window,
            "elements": [_compact_element(e) for e in elements],
            "truncated": result.get("truncated", False),
        }
        if window.get("window_id"):
            out["read_receipt"] = {"window_id": window["window_id"], "observation_id": uuid4().hex}
        if window_title and window_title.casefold() in self.blocked:
            out["note"] = BLOCKED_NOTE
        return out

    def find_on_screen(
        self,
        *,
        query: str,
        window_title: str | None = None,
        exact: bool = False,
        use_ocr: bool = True,
    ) -> dict:
        """Click targets for `query`: UI Automation names first, then visible text."""
        from svsg.recognition.screen_text import find_text
        from svsg.recognition.ui_elements import find_element

        targets: list[dict] = []
        notes: list[str] = []
        window = {}
        try:
            elements = self._list_elements(title=window_title)
            window = elements.get("window") or {}
            self._guard_input(
                window_title,
                window.get("window_id"),
                elements["elements"],
                tuple(window.get("bbox_px") or ()),
            )
            for e in find_element(elements, query, exact=exact)[:5]:
                targets.append(
                    {
                        "source": "ui_automation",
                        **({"element_ref": e["element_ref"]} if "element_ref" in e else {}),
                        "text": e["name"],
                        "control_type": e["control_type"],
                        "enabled": e["enabled"],
                        "bbox_px": e["bbox_px"],
                        "center_px": e["center_px"],
                    }
                )
        except HumanVerificationRequired as exc:
            return {**exc.report, "targets": []}
        except (OSError, ValueError, ImportError) as exc:
            notes.append(f"ui_automation unavailable: {exc}")
        if use_ocr and not any(t["source"] == "ui_automation" and t["enabled"] for t in targets):
            area = self.resolve_region(None, window_title) if window_title else None
            text = self.reader.read(self.grab(area))
            if from_lines(text["lines"]):
                return {
                    **self._pause_verification(window_title, window.get("window_id"), "ocr", area),
                    "targets": [],
                }
            dx, dy = (area[0], area[1]) if area else (0, 0)
            for hit in find_text(text, query, exact=exact)[:5]:
                hit = _offset(hit, dx, dy)
                targets.append(
                    {
                        "source": "ocr",
                        "text": hit["text"],
                        "bbox_px": hit["bbox_px"],
                        "center_px": hit["center_px"],
                        "score": hit["score"],
                        "low_confidence": hit["low_confidence"],
                    }
                )
        if window_title and window_title.casefold() in self.blocked and use_ocr:
            notes.append(BLOCKED_NOTE)
        return {"query": query, "targets": targets, "ambiguous": len(targets) > 1, "notes": notes}

    def _act_on(
        self,
        window_title: str,
        query: str,
        action: str,
        *,
        marker_image=False,
        confirm_destructive=False,
        **kw,
    ) -> dict:
        """Act inside an allowed window, then wait and report the effect in the same call."""
        if not self.allowed_windows:
            raise PermissionError("actions are disabled; start the server with --allow-window")
        self.require_desktop()
        if not window_title or not query:
            raise ValueError("window_title and target are required")

        def dispatch(expected_hwnd):
            if self._act is not None:
                return self._act(query, action, title=window_title, **kw)
            from svsg.recognition import ui_elements

            hwnd = ui_elements.find_window(window_title)
            if expected_hwnd is not None and expected_hwnd != hwnd:
                raise ui_elements.ClickTargetChanged("A different window now matches the title.")
            self._permit(hwnd, ui_elements.window_title(hwnd))

            def check(target):
                self.click_policy.check(
                    confirm_destructive,
                    target.get("name"),
                    target.get("help_text"),
                    target.get("automation_id"),
                    unidentified=not target.get("name"),
                )

            return ui_elements.perform(
                query,
                action,
                hwnd=hwnd,
                before_click=check,
                before_action=lambda items: self._guard_input(window_title, hwnd, items),
                **kw,
            )

        return self._with_effect(
            window_title,
            dispatch,
            query,
            marker_image=marker_image,
            confirm_destructive=confirm_destructive,
            activating=action == "click",
        )

    def _dispatch_point(self, title, x, y, *, expected_hwnd=None):
        if self._click is not None:
            return self._click(title, x, y)
        from svsg.recognition import ui_elements

        hwnd = ui_elements.find_window(title)
        actual = ui_elements.window_title(hwnd)
        self._permit(hwnd, actual)
        if expected_hwnd is not None and hwnd != expected_hwnd:
            raise ui_elements.ClickTargetChanged("A different window now matches the title.")
        done = ui_elements.post_click(hwnd, x, y)
        return {
            "performed": "mouse_down_at" if done["dispatch_state"] == "partial" else "click_at",
            "dispatch_state": done["dispatch_state"],
            "window": actual,
            "element": {"name": f"({x}, {y})"},
            "after": None,
            "target_window": done["target_window"],
            "client_point": done["client_point"],
        }

    def click_point(
        self,
        *,
        window_title: str,
        x: int,
        y: int,
        marker_image: bool = False,
        confirm_destructive: bool = False,
    ) -> dict:
        """Click at a screen point inside an allowed window, for controls without names."""
        if not self.allowed_windows:
            raise PermissionError("actions are disabled; start the server with --allow-window")
        self.require_desktop()
        if not window_title:
            raise ValueError("window_title is required")
        x, y = int(x), int(y)
        return self._with_effect(
            window_title,
            None,
            f"({x}, {y})",
            point=(x, y),
            marker_image=marker_image,
            confirm_destructive=confirm_destructive,
        )

    def click_text(
        self,
        *,
        window_title: str,
        text: str,
        marker_image: bool = False,
        confirm_destructive: bool = False,
    ) -> dict:
        """Resolve a unique, visible label on the live window immediately before clicking."""
        if not window_title.strip() or not text.strip():
            raise ValueError("window_title and text are required")
        self.precheck_action(window_title)
        return self._with_effect(
            window_title,
            None,
            text,
            visible_text=True,
            marker_image=marker_image,
            confirm_destructive=confirm_destructive,
        )

    def _text_point(self, title, label, area, hwnd, *, point=None):
        from svsg.recognition.screen_text import find_text
        from svsg.recognition.ui_elements import ClickTargetChanged

        frames = self._frames(area)
        _, frame = next(frames)
        border = _text_frame_border(hwnd, area)
        interior = slice(border, -border) if 0 < 2 * border < min(frame.shape[:2]) else slice(None)
        offset = interior.start or 0
        for _ in range(2):
            view = frame[interior, interior]
            reading = self.reader.read(view)
            if from_lines(reading["lines"]):
                raise HumanVerificationRequired(self._pause_verification(title, hwnd, "ocr", area))
            if point is None:
                hits = find_text(reading, label, exact=True)
            else:
                x = point[0] - area[0] - offset
                y = point[1] - area[1] - offset
                hits = [
                    line
                    for line in reading["lines"]
                    if line.get("text", "").strip()
                    and line["bbox_px"][0] <= x < line["bbox_px"][2]
                    and line["bbox_px"][1] <= y < line["bbox_px"][3]
                ]
            sample = next(frames)
            fresh = sample[1]
            if fresh.shape != frame.shape or self.resolve_region(None, title) != area:
                raise ClickTargetChanged("The window moved during recognition. Inspect it again.")
            # A duplicate can appear outside the original label's box during OCR.
            if np.array_equal(view, fresh[interior, interior]):
                if not hits:
                    raise ClickTargetChanged("No exact text match. Inspect the visible labels.")
                if len(hits) > 1:
                    raise ClickTargetChanged("Multiple text matches. Inspect the visible targets.")
                if hits[0]["low_confidence"]:
                    raise ClickTargetChanged("Low-confidence text match. Inspect the target.")
                hit = hits[0]
                cx, cy = hit["center_px"]
                context = [
                    line["text"]
                    for line in reading["lines"]
                    if line["bbox_px"][0] <= cx < line["bbox_px"][2]
                    and line["bbox_px"][1] <= cy < line["bbox_px"][3]
                ]
                return _offset(
                    {**hit, "labels": context}, area[0] + offset, area[1] + offset
                ), sample
            frame = fresh
        raise ClickTargetChanged("The window kept changing during recognition. Inspect it again.")

    def _controls_at(self, window_title, point):
        from svsg.recognition.ui_elements import INTERACTIVE

        window = self._top_window(window_title) or {}
        controls = window.get("controls", [])
        self._guard_input(window_title, window.get("window_id"), controls)
        x, y = point
        return [
            c
            for c in controls
            if c.get("control_type") in INTERACTIVE
            and c["control_type"] != "document"
            and c.get("bbox_px")
            and c["bbox_px"][0] <= x < c["bbox_px"][2]
            and c["bbox_px"][1] <= y < c["bbox_px"][3]
        ]

    def _with_effect(
        self,
        window_title: str,
        do,
        label: str,
        *,
        point=None,
        visible_text=False,
        marker_image=False,
        confirm_destructive=False,
        activating=True,
    ) -> dict:
        """Baseline, act, wait until the window is still, and report what the action did."""
        held = self._held_read(window_title)
        if held:
            return {"execution_state": "not_started", **held.report()}
        try:
            if activating:
                self.click_policy.check(confirm_destructive, label)
        except ConfirmationRequired:
            return self._confirmation_refusal()
        area = self.resolve_region(None, window_title)
        with self._use_area(area, action=True):
            return self._perform_effect(
                window_title,
                do,
                label,
                area,
                point=point,
                visible_text=visible_text,
                marker_image=marker_image,
                confirm_destructive=confirm_destructive,
                activating=activating,
            )

    def _perform_effect(
        self,
        window_title,
        do,
        label,
        area,
        *,
        point,
        visible_text,
        marker_image,
        confirm_destructive,
        activating,
    ) -> dict:
        from svsg.recognition import ui_elements

        try:
            before = self._top_window(window_title)
            expected_hwnd = (before or {}).get("window_id")
            self._guard_input(window_title, expected_hwnd, (before or {}).get("controls", []), area)
            if (visible_text or point) and expected_hwnd is None and self._click is None:
                expected_hwnd = ui_elements.find_window(window_title)
            blocked = window_title.casefold() in self.blocked
            match = None
            if visible_text:
                if blocked:
                    raise ui_elements.ClickTargetChanged(
                        "Screen capture is unavailable. Inspect the current controls."
                    )
                match, sample = self._text_point(window_title, label, area, expected_hwnd)
                baseline = self._mark_baseline(area, sample)
            else:
                baseline = None if blocked else self._mark_baseline(area)
        except HumanVerificationRequired as exc:
            return {"execution_state": "not_started", **exc.report}
        except Exception as exc:
            if not visible_text:
                raise
            reason = (
                str(exc)
                if isinstance(exc, ui_elements.ClickTargetChanged)
                else "Screen observation failed. Inspect the window again."
            )
            return {"execution_state": "not_started", "next_step": reason}

        try:
            if match is not None:
                point = tuple(match["center_px"])
            point_box = None
            if point is not None:
                # Refresh the control under the cursor after any slow OCR. Check all
                # overlapping actionable labels, including a control surrounding a text hit.
                hits = self._controls_at(window_title, point)
                if (
                    self.click_policy.enabled
                    and not confirm_destructive
                    and not blocked
                    and not match
                    and not any(c.get("name") for c in hits)
                ):
                    try:
                        match, sample = self._text_point(
                            window_title, None, area, expected_hwnd, point=point
                        )
                    except HumanVerificationRequired:
                        raise
                    except Exception as exc:  # The point has no independently identified label.
                        raise ConfirmationRequired from exc
                    baseline = self._mark_baseline(area, sample)
                    hits = self._controls_at(window_title, point)
                labels = [
                    c.get(key) for c in hits for key in ("name", "automation_id", "help_text")
                ]
                self.click_policy.check(
                    confirm_destructive,
                    *labels,
                    *((match or {}).get("labels", [])),
                    unidentified=not match and (not hits or any(not c.get("name") for c in hits)),
                )
                boxes = [c["bbox_px"] for c in hits]
                if boxes:
                    point_box = min(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            self.history.finish_window(window_title, area)
            if point is not None:
                if match is not None:
                    border = _text_frame_border(expected_hwnd, area)
                    interior = (
                        slice(border, -border)
                        if 0 < 2 * border < min(baseline.shape[:2])
                        else slice(None)
                    )
                    if self.resolve_region(None, window_title) != area or not np.array_equal(
                        baseline[interior, interior], self.grab(area)[interior, interior]
                    ):
                        raise ui_elements.ClickTargetChanged(
                            "The window changed before dispatch. Inspect it again."
                        )
                outcome = self._dispatch_point(window_title, *point, expected_hwnd=expected_hwnd)
            else:
                outcome = do(expected_hwnd)
        except HumanVerificationRequired as exc:
            with self._state_lock:
                self._armed_areas.discard(area)
            return {"execution_state": "not_started", **exc.report}
        except ConfirmationRequired:
            with self._state_lock:
                self._armed_areas.discard(area)
            return self._confirmation_refusal()
        except ui_elements.ClickTargetChanged as exc:
            with self._state_lock:
                self._armed_areas.discard(area)
            return {"execution_state": "not_started", "next_step": str(exc)}
        report = {
            "execution_state": outcome.get("dispatch_state", "completed"),
            "done": f"{outcome['performed']} {outcome['element']['name'] or label!r}",
            "element_after": _compact_element(outcome.get("after")),
        }
        if expected_hwnd:
            report["action_window_id"] = expected_hwnd
        pos = point or outcome["element"].get("center_px")
        region = (match or {}).get("bbox_px") or point_box or outcome["element"].get("bbox_px")
        if region is None and pos is not None:
            x, y = pos
            region = [x - 8, y - 8, x + 9, y + 9]
        if match:
            report["text_match"] = {k: match[k] for k in ("text", "bbox_px", "score")}
        if pos is not None:
            marker = {
                "kind": "posted_click" if point else "uia_target_center",
                "screen_px": list(pos),
                "window_px": [pos[0] - area[0], pos[1] - area[1]],
            }
            if "client_point" in outcome:
                marker["target_client_px"] = outcome["client_point"]
            report["operation_marker"] = marker
            if marker_image and self.images and baseline is not None:
                try:
                    _draw_marker(baseline, area, marker)
                except (ValueError, cv2.error) as exc:
                    marker["image_error"] = str(exc)
        if self.history_seconds:
            try:
                report["screen_history"] = self._start_history(
                    window_title,
                    area,
                    baseline,
                    before,
                    region if activating and self.post_check else None,
                )
            except Exception as exc:
                report["screen_history"] = {"state": "capture_unavailable", "detail": str(exc)}
        top = None
        try:
            top = self._observe_effect(report, window_title, area, before, outcome, blocked)
        except Exception as exc:  # The side effect already happened, even if its window is gone.
            with self._state_lock:
                self._armed_areas.discard(area)
            report.update(
                observation_state="failed",
                screen={"state": "unavailable"},
                observation_error=f"{type(exc).__name__}: {exc}",
                next_step="Inspect current controls or wait for a fresh observation. "
                "Do not repeat this action based on this observation error.",
            )
        if report["execution_state"] == "partial":
            report["operation_marker"]["kind"] = "posted_mouse_down"
            report["next_step"] = (
                "Button down was posted but release failed. Inspect the window before acting again."
            )
        if activating and self.post_check:
            report["post_check"] = "unknown"
            if region and report["execution_state"] == "completed":
                try:
                    if top is None and report["observation_state"] == "failed":
                        top = self._top_window(window_title)
                    validated = (
                        before
                        and top
                        and before.get("window_id") is not None
                        and before["window_id"] == top.get("window_id")
                        and self.resolve_region(None, window_title) == area
                    )
                    if validated:
                        report["post_check"] = self._post_check(
                            report, before, top, region, area, baseline, outcome["element"]
                        )
                except Exception:  # Verification failure must preserve the completed dispatch.
                    pass  # A window may close during verification.
            if region:
                report["post_check_region_px"] = list(region)
            if report["post_check"] != "changed":
                report.setdefault(
                    "next_step",
                    "Inspect the current state. Do not repeat this click based on the post-check.",
                )
        # The action may have opened a verification page. Its dispatch state remains
        # authoritative even if the screenshot or OCR failed. Drop all captured evidence.
        if top is None and report["observation_state"] == "failed":
            try:
                top = self._top_window(window_title)
            except Exception:
                pass
        hwnd = (top or {}).get("window_id") or expected_hwnd
        if from_controls((top or {}).get("controls", [])):
            report.update(self._pause_verification(window_title, hwnd, "ui_automation", area))
        held = self._pending_verification(window_title, hwnd)
        if held:
            report.update(held.report())
        if "human_verification" in report:
            for key in (
                "screen_history",
                "controls_changed",
                "new_top_window",
                "element_after",
                "observation_error",
            ):
                report.pop(key, None)
            report.get("operation_marker", {}).pop("pre_action_png", None)
            report["screen"] = {"state": "human_verification"}
            if "post_check" in report:
                report["post_check"] = "unknown"
        return report

    @staticmethod
    def _confirmation_refusal():
        return {
            "execution_state": "not_started",
            "confirmation_required": True,
            "next_step": CONFIRM_NOTICE,
        }

    def _post_check(self, report, before, top, region, area, baseline, target):
        changes = _control_changes(before["controls"], top["controls"], locations=True)
        if any(
            region[0] <= change["center_px"][0] < region[2]
            and region[1] <= change["center_px"][1] < region[3]
            for change in changes
            if "center_px" in change
        ):
            return "changed"
        # For a named UIA button, compare the same provider object at dispatch and after
        # settling. Press animation and focus decoration are pixel events, not button state.
        ref = target.get("element_ref", "")
        if target.get("control_type", "").casefold() == "button" and ref.startswith("uia:"):
            matches = [c for c in top["controls"] if c.get("element_ref") == ref]
            if len(matches) == 1:
                report["post_check_basis"] = "uia_button_state"
                final = matches[0]
                if any(
                    target.get(k) != final.get(k)
                    for k in ("name", "enabled", "toggle_state", "value", "control_type", "bbox_px")
                ):
                    return "changed"
                if report["observation_state"] == "observed" and report["screen"]["state"] in (
                    "settled",
                    "unchanged",
                ):
                    return "unchanged"
                return "unknown"
        history_id = report.get("screen_history", {}).get("history_id")
        if history_id and self.history.region_changed(history_id, region):
            return "changed"
        if (
            baseline is None
            or report["observation_state"] != "observed"
            or report["screen"].get("source") == "ui_automation"
        ):
            return "unknown"
        current = self.watchers[area].last_frame
        x, y, r, b = region
        if (
            current is None
            or baseline.shape != current.shape
            or not (area[0] <= x < r <= area[2] and area[1] <= y < b <= area[3])
        ):
            return "unknown"
        roi = np.s_[y - area[1] : b - area[1], x - area[0] : r - area[0]]
        diff = cv2.absdiff(baseline[roi], current[roi])
        if np.count_nonzero(np.max(diff, axis=2) > 14) >= 4:
            return "changed"
        return "unchanged" if report["screen"]["state"] in ("settled", "unchanged") else "unknown"

    def _observe_effect(self, report, window_title, area, before, outcome, blocked):
        if blocked:
            settle, top = self._settle_by_elements(window_title, before)
        else:
            settle = self._settle(
                area,
                quiet_ms=250.0,
                expect_change_ms=1500.0,
                timeout_ms=5000.0,
                ambient_ms=3000.0,
                read_text=True,
            )
            top = self._top_window(window_title)
        if from_lines(settle.get("text")):
            hwnd = (top or before or {}).get("window_id")
            report.update(self._pause_verification(window_title, hwnd, "ocr", area))
            report["observation_state"] = "observed"
            report["screen"] = {"state": "human_verification"}
            return top
        report["screen"] = {
            "state": settle["state"],
            "settled_after_ms": settle["elapsed_ms"],
            "changed_regions": [r["bbox_px"] for r in settle["changed_regions"][:6]],
            "text_in_changed_regions": [
                {"text": line["text"], "center_px": line["center_px"]}
                for line in (settle.get("text") or [])[:20]
            ],
        }
        report["observation_state"] = "failed" if settle["state"] == "unavailable" else "observed"
        if top and top["title"] != outcome.get("window"):
            report["new_top_window"] = _window_summary(top)
        elif top and before and top["title"] == before["title"]:
            report["controls_changed"] = _control_changes(before["controls"], top["controls"])
        saw_change = bool(report.get("new_top_window") or report.get("controls_changed"))
        if not blocked and settle["state"] == "unchanged" and saw_change:
            # The application changed but the screen did not: capture is being blocked.
            self.blocked.add(window_title.casefold())
            blocked = True
        if blocked:
            if top:
                self.last_controls[window_title.casefold()] = top
            report["screen"]["source"] = "ui_automation"
            report["screen"]["note"] = BLOCKED_NOTE
        return top

    def _settle_by_elements(
        self,
        window_title: str,
        before: dict | None,
        *,
        quiet_ms: float = 250.0,
        expect_change_ms: float = 1000.0,
        timeout_ms: float = 3000.0,
    ) -> tuple[dict, dict | None]:
        """Wait until a window's controls stop changing, when its pixels can't be read."""
        import time as _time

        quiet_ms = _finite("quiet_ms", quiet_ms, positive=True)
        timeout_ms = _finite("timeout_ms", timeout_ms, positive=True)
        expect_change_ms = _finite("expect_change_ms", expect_change_ms)
        if self.max_wait_ms is not None:
            timeout_ms = min(timeout_ms, self.max_wait_ms)
        start = _time.perf_counter()
        last, stable_since, changed = before, start, False
        while True:
            snapshot = self._top_window(window_title)
            now = _time.perf_counter()
            if snapshot is None:
                state, last = "unavailable", None
                break
            if snapshot != last:
                last, stable_since, changed = snapshot, now, True
            elif changed and (now - stable_since) * 1000 >= quiet_ms:
                state = "settled"
                break
            elif not changed and (now - start) * 1000 >= expect_change_ms:
                state = "unchanged"
                break
            if (now - start) * 1000 >= timeout_ms:
                state = "timeout"
                break
            _time.sleep(min(0.12, max(0, timeout_ms / 1000 - (now - start))))
        elapsed = round((_time.perf_counter() - start) * 1000, 1)
        return {"state": state, "elapsed_ms": elapsed, "changed_regions": [], "text": []}, last

    def _top_window(self, window_title: str) -> dict | None:
        """The topmost window matching the title with its controls, e.g. a dialog that opened."""
        if self._windows is None:
            from svsg.recognition import ui_elements

            def windows(title):
                hwnd = ui_elements.find_window(title)
                listed = ui_elements.list_elements(hwnd=hwnd)
                controls = [
                    {
                        **_compact_element(e),
                        **{k: e[k] for k in ("automation_id", "help_text") if k in e},
                    }
                    for e in _without_caption(listed["elements"], listed["window"]["bbox_px"])
                    if e["control_type"] in ui_elements.INTERACTIVE or e["control_type"] == "text"
                ]
                return {"title": listed["window"]["title"], "window_id": hwnd, "controls": controls}

            self._windows = windows
        try:
            return self._windows(window_title)
        except (OSError, ValueError):
            return None

    def click_element(
        self,
        *,
        window_title: str,
        target: str,
        control_type: str | None = None,
        element_ref: str | None = None,
        marker_image: bool = False,
        confirm_destructive: bool = False,
    ) -> dict:
        selector = {"element_ref": element_ref} if element_ref is not None else {}
        return self._act_on(
            window_title,
            target,
            "click",
            control_type=control_type,
            marker_image=marker_image,
            confirm_destructive=confirm_destructive,
            **selector,
        )

    def set_field_text(
        self, *, window_title: str, field: str, text: str, element_ref: str | None = None
    ) -> dict:
        selector = {"element_ref": element_ref} if element_ref is not None else {}
        return self._act_on(window_title, field, "set_text", text=text, **selector)

    def _enabled_tools(self):
        return enabled_tools(
            images=self.images,
            actions=bool(self.allowed_windows),
            history=bool(self.history_seconds),
        )

    def tool_specs(self) -> list[dict]:
        # A caller editing one schema must not mutate another tool or future sessions.
        return [
            {**deepcopy(t), "description": t["description"] + " " + TRUST_NOTICE}
            for t in self._enabled_tools()
        ]

    def screenshot(
        self,
        *,
        region: Sequence[int] | None = None,
        window_title: str | None = None,
        max_side: int = 1568,
    ) -> tuple[dict, bytes]:
        area = self.resolve_region(region, window_title)
        frame = self.grab(area)
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            frame = cv2.resize(
                frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError("could not encode the screenshot")
        info = {
            "area_px": list(area) if area else [0, 0, w, h],
            "size_px": [w, h],
            "image_scale": round(scale, 6),
            "note": "image pixel / image_scale + area origin = screen pixel",
        }
        return info, png.tobytes()


def serve_mcp(
    agent: ScreenAgent | None = None, stdin=None, stdout=None, *, log_file: str | None = None
) -> None:
    """Serve MCP over newline-delimited JSON-RPC on stdin/stdout until stdin closes."""
    run_stdio(agent if agent is not None else ScreenAgent(), stdin, stdout, log_file=log_file)


def serve_http(
    agent: ScreenAgent | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    token: str = "",
    ready=None,
    workers: int = 4,
    log_file: str | None = None,
) -> None:
    """Serve MCP over Streamable HTTP (JSON responses, no server-sent events) at /mcp.

    A small pool of worker threads serves requests. Calls on the same window run one at a
    time, so they never race over its frames or watcher; calls on different windows proceed
    side by side. Only loopback browsers may call it (Origin check), and a bearer token can be
    required.
    """
    run_http(
        agent if agent is not None else ScreenAgent(),
        host,
        port,
        token=token,
        ready=ready,
        workers=workers,
        log_file=log_file,
    )
