"""MCP dispatch, typed action receipts and per-window concurrency."""

from __future__ import annotations

import base64
import inspect
import json
import threading
import time
from uuid import uuid4
from weakref import WeakValueDictionary

from .action_receipts import ActionReceipts, operation_key
from .action_safety import UNTRUSTED, mcp_report
from .mcp_tools import (
    ACTION_TOOLS,
    INSTRUCTIONS,
    NO_DESKTOP_TOOLS,
    PROTOCOL_VERSIONS,
    SERVER_VERSION,
    TOOL_NAMES,
)


class DispatchUnconfirmed(RuntimeError):
    """The operation was reserved and dispatch could not be ruled out."""


def rpc_error(mid, code: int, message: str):
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


class McpServer:
    def __init__(self, agent, *, receipts=None, log=None) -> None:
        self.agent = agent
        self.receipts = receipts if receipts is not None else ActionReceipts()
        self.scope = uuid4().hex
        self.log = log
        self._locks = WeakValueDictionary()
        self._locks_guard = threading.Lock()

    def _lock_for(self, args: dict) -> threading.Lock:
        """Calls on one window run one at a time; different windows run side by side."""
        title = args.get("window_title") if isinstance(args, dict) else None
        key = ("window", str(title).casefold()) if title else ("screen",)
        with self._locks_guard:
            # Keep the entry while any caller holds or is waiting to enter the lock.
            # Pruning by locked() can discard a borrowed lock before __enter__.
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    def _record(self, **event) -> None:
        if self.log is not None:
            try:
                self.log(event)
            except Exception:  # noqa: BLE001 - logging must never break a tool call
                pass

    def close(self):
        try:
            self.agent.close()
        finally:
            self.receipts.close()

    def call(self, name: str, args: dict) -> list[dict]:
        if name in (
            "screenshot",
            "watch_screen_changes",
            "list_ui_elements",
            "read_screen_text",
            "find_on_screen",
            "wait_for_settle",
        ) and hasattr(type(self.agent), "_held_read"):
            held = self.agent._held_read(args.get("window_title"))
            if held:
                return [{"type": "text", "text": json.dumps(mcp_report(held.report()))}]
        if name not in TOOL_NAMES:
            raise KeyError(name)
        if name not in NO_DESKTOP_TOOLS:
            self.agent.require_desktop()
        if name == "screenshot":
            info, png = self.agent.screenshot(**args)
            return [
                {"type": "text", "text": json.dumps(mcp_report(info))},
                {
                    "type": "image",
                    "_meta": UNTRUSTED,
                    "data": base64.b64encode(png).decode(),
                    "mimeType": "image/png",
                },
            ]
        method = getattr(self.agent, name)
        report = method(**args)
        image = report.get("operation_marker", {}).pop("pre_action_png", None)
        event_image = report.pop("event_jpeg", None)
        content = [
            {
                "type": "text",
                "text": json.dumps(mcp_report(report), ensure_ascii=False, separators=(",", ":")),
            }
        ]
        if image:
            content.append(
                {"type": "image", "_meta": UNTRUSTED, "mimeType": "image/png", "data": image}
            )
        if event_image:
            content.append(
                {"type": "image", "_meta": UNTRUSTED, "mimeType": "image/jpeg", "data": event_image}
            )
        return content

    def _action(self, key, name, args, *, receipt_only=False):
        if "confirm_destructive" in args and type(args["confirm_destructive"]) is not bool:
            raise ValueError("confirm_destructive must be a JSON boolean")

        def precheck():
            # Binding errors are known before dispatch. A bad call must not consume its UUID.
            inspect.signature(getattr(self.agent, name)).bind(**args)
            check = getattr(self.agent, "precheck_action", None)
            if check is not None:
                check(args.get("window_title"))
            else:
                self.agent.require_desktop()

        replay = self.receipts.reserve(
            key,
            name,
            args,
            precheck=precheck,
            window_policy=self.agent.allow_rules,
            receipt_only=receipt_only,
        )
        if replay is not None:
            history_id = replay.get("screen_history", {}).get("history_id")
            if history_id and not self.agent.history.contains(history_id):
                replay.pop("screen_history")
            # The fingerprint already matched. Echo the requested scope without storing its
            # text on disk or reading the current window, which may now belong to another app.
            replay.update(
                tool=name, fresh_observation=False, requested_window=args.get("window_title")
            )
            return [{"type": "text", "text": json.dumps(mcp_report(replay))}]
        # A crash from here onwards leaves a reservation. The next caller must inspect the UI.
        try:
            content = self.call(name, args)
        except Exception as exc:
            raise DispatchUnconfirmed(
                f"{exc}. Dispatch unconfirmed; inspect the window before acting again."
            ) from exc
        report = json.loads(content[0]["text"])
        receipt = {
            k: report[k]
            for k in (
                "execution_state",
                "action_window_id",
                "observation_state",
                "human_verification",
                "confirmation_required",
                "post_check",
                "post_check_region_px",
            )
            if k in report
        }
        if "history_id" in report.get("screen_history", {}):
            receipt["screen_history"] = {"history_id": report["screen_history"]["history_id"]}
        if report.get("next_step"):
            receipt["next_step"] = report["next_step"]
        try:
            self.receipts.finish(key, receipt)
        except Exception:
            # Reservation already committed. Preserve the original dispatch result.
            report["receipt_warning"] = "Final status unavailable on replay; inspect current state."
            content[0]["text"] = json.dumps(report, ensure_ascii=False)
        return content

    def handle(self, message: dict, *, session=True, operation_id=None) -> dict | None:
        """Answer one JSON-RPC message; notifications get no reply."""
        if not isinstance(message, dict):
            return rpc_error(None, -32600, "invalid request")
        method, mid = message.get("method"), message.get("id")
        if (
            not isinstance(method, str)
            or not method
            or message.get("jsonrpc", "2.0") != "2.0"
            or (mid is not None and type(mid) not in (str, int))
        ):
            return rpc_error(None, -32600, "invalid request")
        if mid is None:
            return None
        params = message.get("params", {})
        if not isinstance(params, dict) or not isinstance(params.get("_meta", {}), dict):
            return rpc_error(mid, -32602, "params and _meta must be objects")
        meta = params.get("_meta", {})
        if method == "initialize":
            asked = params.get("protocolVersion")
            result = {
                "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "visfunc-screen", "version": SERVER_VERSION},
                "instructions": INSTRUCTIONS,
            }
        elif method == "ping":
            result = {}
            if meta.get("visfunc/cacheStats") is True:
                result["_meta"] = {
                    "visfunc/cacheStats": {
                        "actions": self.receipts.stats(),
                        "history": self.agent.history.stats(),
                    }
                }
        elif method == "tools/list":
            result = {"tools": self.agent.tool_specs()}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or not isinstance(args, dict):
                return rpc_error(mid, -32602, "tool name must be a string and arguments an object")
            title = args.get("window_title")
            if title is not None and not isinstance(title, str):
                return rpc_error(mid, -32602, "window_title must be a string")
            if not self._enabled(name):
                return rpc_error(mid, -32602, f"unknown tool {name!r}")
            result = self._run_tool(
                name, args, session, mid, operation_id, meta.get("visfunc/operationId")
            )
        else:
            return rpc_error(mid, -32601, f"method not found: {method}")
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _enabled(self, name):
        if name not in TOOL_NAMES:
            return False
        # Respect wrappers that further restrict what the desktop engine offers.
        return any(t["name"] == name for t in self.agent.tool_specs())

    def _invoke(self, name, args, session, mid, operation_id, meta_id):
        if name in ACTION_TOOLS:
            args = dict(args)
            scope = self.scope if session is True else session
            keys = {
                operation_key(None, None, explicit)
                for explicit in (operation_id, meta_id)
                if explicit is not None
            }
            if "operation_id" in args:
                keys.add(operation_key(None, None, args.pop("operation_id")))
            if len(keys) > 1:
                raise ValueError("conflicting operation IDs")
            receipt_only = args.pop("receipt_only", False)
            if type(receipt_only) is not bool:
                raise ValueError("receipt_only must be a JSON boolean")
            if receipt_only and not keys:
                raise ValueError("a receipt-only lookup requires an explicit operation UUID")
            key = keys.pop() if keys else operation_key(scope, mid, None)
            with self._lock_for(args):
                return self._action(key, name, args, receipt_only=receipt_only)
        with self._lock_for(args):
            return self.call(name, args)

    def _run_tool(self, name, args, session, mid, operation_id, meta_id):
        started = time.perf_counter()
        window = args.get("window_title")
        try:
            content = self._invoke(name, args, session, mid, operation_id, meta_id)
            outcome = {}
            try:
                report = json.loads(content[0]["text"])
                outcome = {
                    k: report[k]
                    for k in ("execution_state", "observation_state", "replayed")
                    if isinstance(report, dict) and k in report
                }
            except (ValueError, KeyError, IndexError, TypeError):
                pass
            refused = outcome.get("execution_state") == "not_started"
            result = {"content": content, "isError": refused}
            self._record(
                tool=name,
                window=window,
                ok=not refused,
                ms=round((time.perf_counter() - started) * 1000),
                **outcome,
            )
        except Exception as exc:  # noqa: BLE001 - a failing tool must not end the server
            failure = {"error_type": type(exc).__name__, "detail": str(exc)}
            if isinstance(exc, DispatchUnconfirmed):
                failure.update(
                    execution_state="unknown",
                    next_step="Inspect current state. Do not repeat the action.",
                )
                if name != "set_field_text":
                    failure["post_check"] = "unknown"
            result = {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            mcp_report(failure),
                            ensure_ascii=False,
                        ),
                    }
                ],
                "isError": True,
            }
            self._record(
                tool=name,
                window=window,
                ok=False,
                ms=round((time.perf_counter() - started) * 1000),
                error=type(exc).__name__,
            )
        return result
