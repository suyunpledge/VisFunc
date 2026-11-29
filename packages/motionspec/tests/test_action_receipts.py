import json
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from motionspec import action_receipts
from motionspec.action_receipts import ActionReceipts
from motionspec.agent import McpServer, ScreenAgent


def request(server, args=None, mid=1, **kw):
    params = {
        "name": "click_point",
        "arguments": {"window_title": "Sample", "x": 1, "y": 2} if args is None else args,
    }
    response = server.handle(
        {"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": params}, **kw
    )
    body = response["result"]["content"][0]["text"]
    return body if response["result"]["isError"] else json.loads(body)


def server_at(path, dispatch):
    agent = ScreenAgent(allowed_windows=["Sample"])
    agent.click_point = dispatch
    agent.precheck_action = lambda title: None  # no real "Sample" window; receipts are under test
    return McpServer(agent, receipts=ActionReceipts(path))


def test_replay_after_lost_reply_and_restart(tmp_path):
    calls = []
    path = tmp_path / "actions.sqlite3"

    def dispatch(**args):
        calls.append(args)
        return {
            "execution_state": "completed",
            "observation_state": "failed",
            "done": "private label",
            "screen_history": {"history_id": "expired"},
        }

    key = str(uuid4())
    first = server_at(path, dispatch)
    assert request(first, operation_id=key)["execution_state"] == "completed"
    first.close()  # Discard the original reply.
    second = server_at(path, dispatch)
    replay = request(second, mid=20, operation_id=key)
    assert replay == {
        "execution_state": "completed",
        "observation_state": "failed",
        "replayed": True,
        "tool": "click_point",
        "fresh_observation": False,
        "screen_content": {
            "requested_window": "Sample",
            "_meta": {"visfunc/untrusted_content": True},
        },
    }
    assert "different arguments" in request(second, {"x": 3}, operation_id=key)
    assert len(calls) == 1
    assert request(second, mid=20, operation_id=str(uuid4()))["execution_state"] == "completed"
    assert len(calls) == 2
    assert b"private label" not in path.read_bytes() and b"Sample" not in path.read_bytes()
    second.close()


def test_tool_argument_replay_after_closed_window_keeps_original_scope(tmp_path):
    calls = []
    key = str(uuid4())
    args = {"window_title": "Sample", "x": 1, "y": 2, "operation_id": key}

    def click(**kw):
        calls.append(kw)
        return {"execution_state": "completed", "action_window_id": 301}

    db = tmp_path / "receipts.db"
    first = server_at(db, click)
    assert request(first, args)["action_window_id"] == 301
    first.close()
    second = server_at(db, click)
    prechecks = []

    def gone(title):
        prechecks.append(title)
        raise ValueError("test window is closed")

    second.agent.precheck_action = gone
    replay = request(second, args, mid=88, session=None)
    assert replay["replayed"] and replay["fresh_observation"] is False
    assert replay["action_window_id"] == 301
    assert replay["screen_content"]["requested_window"] == "Sample"
    assert "different arguments" in request(second, {**args, "x": 7})
    assert "conflicting operation IDs" in request(second, args, operation_id=str(uuid4()))
    assert "operation_id" not in calls[0]
    assert not prechecks and len(calls) == 1
    assert "test window is closed" in request(second, {**args, "operation_id": str(uuid4())})
    assert prechecks == ["Sample"] and second.receipts.stats()["reserved"] == 0
    second.close()


def test_confirmation_promotion_rechecks_before_changing_refusal(tmp_path):
    calls = []

    def click(**args):
        calls.append(args)
        if not args.get("confirm_destructive"):
            return {"execution_state": "not_started", "confirmation_required": True}
        return {"execution_state": "completed"}

    server = server_at(tmp_path / "actions.db", click)
    args = {"window_title": "Sample", "x": 1, "y": 2, "operation_id": str(uuid4())}
    assert json.loads(request(server, args))["confirmation_required"]
    confirmed = {**args, "confirm_destructive": True}

    def gone(_):
        raise ValueError("gone")

    server.agent.precheck_action = gone
    assert "gone" in request(server, confirmed)
    assert json.loads(request(server, args))["confirmation_required"]
    server.agent.precheck_action = lambda _: None
    assert request(server, confirmed)["execution_state"] == "completed"
    assert request(server, confirmed)["replayed"] and len(calls) == 2
    server.close()


def test_shared_database_scopes_replays_to_original_allow_rules(tmp_path):
    path = tmp_path / "actions.db"
    key = str(uuid4())

    def click(**args):
        return {"execution_state": "completed"}

    def server_for(rules):
        agent = ScreenAgent(allowed_windows=rules)
        agent.click_point = click
        agent.precheck_action = lambda _: None
        return McpServer(agent, receipts=ActionReceipts(path))

    rules = ["Sample | editor.exe", "Area"]
    first = server_for(rules)
    assert request(first, operation_id=key)["execution_state"] == "completed"
    first.close()
    other = server_for(["Sample | other.exe", "Area"])
    assert "window policy" in request(other, operation_id=key)
    assert other.receipts.stats()["reserved"] == 0
    other.close()
    same = server_for(["AREA", "sample | EDITOR.EXE"])
    same.agent.precheck_action = lambda _: pytest.fail("replay should not touch the desktop")
    assert request(same, operation_id=key)["replayed"]
    same.close()
    read_only = server_for([])
    result = read_only.handle(
        {
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "click_point",
                "arguments": {"window_title": "Sample", "operation_id": key, "x": 1, "y": 2},
            },
        }
    )
    assert result["error"]["code"] == -32602
    read_only.close()


def test_legacy_receipt_requires_live_authorization_once_before_offline_replay(tmp_path):
    db = tmp_path / "actions.db"
    key = str(uuid4())
    args = {"window_title": "Sample", "x": 1, "y": 2}
    old = ActionReceipts(db)
    legacy_key = action_receipts.operation_key(None, None, key)
    old.reserve(legacy_key, "click_point", args)
    old.finish(legacy_key, {"execution_state": "completed"})
    old.close()

    upgraded = server_at(db, lambda **kw: pytest.fail("legacy action must not execute again"))

    def unavailable(_):
        raise ValueError("target unavailable")

    upgraded.agent.precheck_action = unavailable
    assert "target unavailable" in request(upgraded, args, operation_id=key)
    upgraded.agent.precheck_action = lambda _: None
    assert request(upgraded, args, operation_id=key)["replayed"]
    upgraded.agent.precheck_action = unavailable
    assert request(upgraded, args, operation_id=key)["replayed"]
    upgraded.close()


def test_window_closes_on_another_worker_during_precheck(tmp_path):
    path = tmp_path / "actions.db"
    key = str(uuid4())
    first = server_at(path, lambda **kw: {"execution_state": "completed"})
    second = server_at(path, lambda **kw: pytest.fail("duplicate action"))

    def disappears(_):
        assert request(first, operation_id=key)["execution_state"] == "completed"
        raise ValueError("target just closed")

    second.agent.precheck_action = disappears
    result = request(second, operation_id=key)
    assert result["execution_state"] == "completed" and result["replayed"]
    assert second.receipts.stats() == {"reserved": 0, "replays": 1, "conflicts": 0}
    first.close()
    second.close()


def test_receipt_only_can_neither_create_a_reservation_nor_promote_a_confirmation(tmp_path):
    calls = []

    def refuse(**args):
        calls.append(args)
        return {"execution_state": "not_started", "confirmation_required": True}

    server = server_at(tmp_path / "receipts.db", refuse)
    args = {"window_title": "Sample", "x": 1, "y": 2, "operation_id": str(uuid4())}
    server.agent.precheck_action = lambda _: pytest.fail("lookup accessed a live window")
    result = request(server, {**args, "receipt_only": True})
    assert result["execution_state"] == "unknown" and result["receipt_state"] == "unavailable"
    assert not calls and server.receipts.stats()["reserved"] == 0
    assert "UUID" in request(server, {"receipt_only": True})
    assert "JSON boolean" in request(server, {**args, "receipt_only": "false"})
    server.agent.precheck_action = lambda _: None
    assert json.loads(request(server, args))["confirmation_required"]
    server.agent.precheck_action = lambda _: pytest.fail("receipt promoted a refused click")
    result = request(server, {**args, "receipt_only": True, "confirm_destructive": True})
    assert json.loads(result)["confirmation_required"] and json.loads(result)["replayed"]
    assert len(calls) == 1
    server.close()


def test_session_fallback_and_stateless_actions(tmp_path):
    calls = []

    def click(**args):
        calls.append(args)
        return {"execution_state": "completed"}

    server = server_at(tmp_path / "actions.db", click)
    assert "initialize" in request(server, session=None)
    assert "UUID" in request(server, session=None, operation_id="click1")
    request(server, session="a")
    assert request(server, session="a")["replayed"]
    request(server, session="b")
    request(server, session="a", mid="1")
    request(server, session="a", mid=2)
    assert len(calls) == 4
    stats = server.handle(
        {"id": 3, "method": "ping", "params": {"_meta": {"visfunc/cacheStats": True}}}
    )
    assert stats["result"]["_meta"]["visfunc/cacheStats"]["actions"] == {
        "reserved": 4,
        "replays": 1,
        "conflicts": 0,
    }
    server.close()


def test_concurrent_reservation_and_uncertain_dispatch(tmp_path):
    path = tmp_path / "actions.sqlite3"
    started, release = threading.Event(), threading.Event()
    calls = []

    def dispatch(**args):
        calls.append(args)
        started.set()
        assert release.wait(3)
        raise OSError("lost window")

    a, b = server_at(path, dispatch), server_at(path, dispatch)
    key = str(uuid4())
    with ThreadPoolExecutor(max_workers=2) as pool:
        original = pool.submit(request, a, operation_id=key)
        assert started.wait(3)
        try:
            concurrent = request(b, operation_id=key)
            assert concurrent["execution_state"] == "unknown" and concurrent["replayed"]
        finally:
            release.set()
        assert "Dispatch unconfirmed" in original.result()
    assert request(b, operation_id=key) == concurrent
    assert len(calls) == 1
    a.close()
    b.close()


def test_unexpired_protection_survives_capacity_and_expired_key_is_reusable(monkeypatch):
    clock = [100]
    monkeypatch.setattr(action_receipts.time, "time", lambda: clock[0])
    monkeypatch.setattr(action_receipts, "MAX_RECEIPTS", 1)
    receipts = ActionReceipts()
    assert receipts.reserve("a", "click", {}) is None
    with pytest.raises(ValueError, match="not dispatched"):
        receipts.reserve("b", "click", {})
    assert receipts.reserve("a", "click", {})["replayed"]
    clock[0] += action_receipts.RETENTION_SECONDS
    assert receipts.reserve("a", "click", {"other": True}) is None
    receipts.close()


def test_storage_failure_prevents_dispatch(tmp_path):
    calls = []
    server = server_at(tmp_path, lambda **kw: calls.append(kw))
    assert isinstance(request(server), str)
    assert not calls
    server.close()


def test_http_reconnect_and_process_restart_do_not_redispatch(tmp_path, monkeypatch):
    from queue import Queue
    from urllib.request import Request, urlopen

    from motionspec.agent import serve_http

    calls = []
    monkeypatch.setenv("VISFUNC_ACTION_DB", str(tmp_path / "receipts.db"))

    def click(**args):
        calls.append(args)
        return {"execution_state": "completed"}

    def start():
        agent = ScreenAgent(allowed_windows=["Sample"])
        agent.click_point = click
        agent.precheck_action = lambda title: None  # no real "Sample" window
        ready = Queue()
        worker = threading.Thread(
            target=serve_http, kwargs={"agent": agent, "port": 0, "ready": ready.put}, daemon=True
        )
        worker.start()
        return ready.get(timeout=5), worker

    def post(server, method, mid, headers):
        args = {"window_title": "Sample", "x": 1, "y": 2}
        params = {"name": "click_point", "arguments": args} if method == "tools/call" else {}
        req = Request(
            f"http://127.0.0.1:{server.server_port}/mcp",
            json.dumps({"method": method, "id": mid, "params": params}).encode(),
            headers,
        )
        with urlopen(req, timeout=3) as response:
            return response.headers, json.load(response)["result"]

    server, worker = start()
    try:
        headers, _ = post(server, "initialize", 1, {})
        session = {"Mcp-Session-Id": headers["Mcp-Session-Id"]}
        post(server, "tools/call", 2, session)  # Caller discards the reply.
        key = {"Idempotency-Key": str(uuid4())}
        post(server, "tools/call", 3, key)
    finally:
        server.shutdown()
        worker.join(4)
    restarted, worker = start()
    try:
        for mid, retry_headers in [(2, session), (99, key)]:
            _, reply = post(restarted, "tools/call", mid, retry_headers)
            assert json.loads(reply["content"][0]["text"])["replayed"]
        assert post(restarted, "tools/call", 2, {})[1]["isError"]
        assert len(calls) == 2
    finally:
        restarted.shutdown()
        worker.join(4)
