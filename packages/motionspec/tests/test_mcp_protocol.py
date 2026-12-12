"""Protocol stability and concurrency tests without a physical desktop."""

import io
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from uuid import uuid4

import pytest
from motionspec.agent import McpServer, ScreenAgent, serve_http, serve_mcp
from motionspec.mcp_tools import ACTION_TOOLS, TOOL_NAMES
from motionspec.tianshu_connect import ACTION_POLICY, READ_TOOLS


def request(name, args, mid=1):
    return {"method": "tools/call", "id": mid, "params": {"name": name, "arguments": args}}


def test_stdio_survives_bad_messages_and_restores_stdout():
    raw = [
        b"\xff",
        b"not-json",
        b"[" * 5000 + b"]" * 5000,
        b'{"id":2,"method":"initialize","params":NaN}',
        b"[]",
        b'{"id":{},"method":"ping"}',
        b'{"id":3,"method":"ping","params":{"_meta":[]}}',
        b'{"id":4,"method":"initialize","params":"string"}',
        b'{"id":5,"method":"tools/call","params":{"name":[]}}',
        b'{"id":6,"method":"tools/call","params":{"name":"screenshot","arguments":[]}}',
        b'{"method":"notifications/initialized"}',
        b'{"id":7,"method":"ping"}',
    ]
    stdout = sys.stdout
    out = io.BytesIO()
    serve_mcp(ScreenAgent(), io.BytesIO(b"\n".join(raw)), out)
    assert sys.stdout is stdout
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [item["error"]["code"] for item in replies[:-1]] == (
        [-32700] * 4 + [-32600] * 2 + [-32602] * 4
    )
    assert replies[-1] == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_bad_arguments_do_not_reserve_action_or_prevent_correction():
    calls = []
    agent = ScreenAgent(
        allowed_windows=["App"], click=lambda *a: None, desktop=lambda: "interactive"
    )
    server = McpServer(agent)

    def click(*, window_title, x, y):
        calls.append((window_title, x, y))
        return {"execution_state": "completed"}

    agent.click_point = click
    args = {"window_title": "App", "x": 10, "operation_id": str(uuid4())}
    try:
        for bad in ([], False, 0, "x", {"window_title": {}}, None):
            reply = server.handle(request("click_point", bad))
            assert reply["error"]["code"] == -32602
        assert server.handle(request("click_point", args))["result"]["isError"]
        assert server.receipts.stats()["reserved"] == 0 and not calls
        args["y"] = 4
        for mid in (2, 3):
            assert not server.handle(request("click_point", args, mid))["result"]["isError"]
        assert calls == [("App", 10, 4)]
        assert server.receipts.stats()["replays"] == 1
    finally:
        server.close()


def test_borrowed_window_lock_survives_many_other_titles():
    server = McpServer(ScreenAgent())
    try:
        borrowed = server._lock_for({"window_title": "App"})
        for i in range(600):
            with server._lock_for({"window_title": str(i)}):
                pass
        assert borrowed is server._lock_for({"window_title": "APP"})
        assert len(server._locks) == 1
    finally:
        server.close()


def test_concurrent_windows_load_the_reader_once():
    barrier = threading.Barrier(6)
    factories = []

    def load():
        factories.append(object())
        time.sleep(0.02)
        return factories[-1]

    agent = ScreenAgent(reader_factory=load)

    def read():
        barrier.wait(timeout=5)
        return agent.reader

    with ThreadPoolExecutor(6) as pool:
        tasks = [pool.submit(read) for _ in range(6)]
        readers = [task.result(timeout=8) for task in tasks]
    assert len(factories) == 1
    assert all(reader is factories[0] for reader in readers)


def test_client_schema_mutation_cannot_change_other_tools_or_sessions():
    agent = ScreenAgent(allowed_windows=["App"])
    specs = {t["name"]: t["inputSchema"]["properties"] for t in agent.tool_specs()}
    specs["read_screen_text"]["region"]["items"]["type"] = "string"
    assert specs["screenshot"]["region"]["items"]["type"] == "integer"
    other = {t["name"]: t["inputSchema"]["properties"] for t in agent.tool_specs()}
    assert other["read_screen_text"]["region"]["items"]["type"] == "integer"
    assert TOOL_NAMES == set(other) == set(READ_TOOLS) | set(ACTION_POLICY)
    assert set(ACTION_POLICY) == set(ACTION_TOOLS)
    assert not set(READ_TOOLS).intersection(ACTION_TOOLS)


def test_locked_desktop_refuses_screenshot_without_opening_capture():
    agent = ScreenAgent(desktop=lambda: "locked", capture=lambda *_a, **_kw: pytest.fail("capture"))
    server = McpServer(agent)
    try:
        reply = server.handle(request("screenshot", {}))
        assert "DesktopUnavailable" in reply["result"]["content"][0]["text"]
        assert reply["result"]["isError"]
    finally:
        server.close()


def test_log_does_not_copy_arguments_from_exception_text():
    events = []
    agent = ScreenAgent(desktop=lambda: "interactive")

    def read(**args):
        raise ValueError(f"bad search query {args['query']}")

    agent.find_on_screen = read
    server = McpServer(agent, log=events.append)
    try:
        result = server.handle(request("find_on_screen", {"query": "private text"}))
        assert result["result"]["isError"] and events[0]["error"] == "ValueError"
        assert "private text" not in json.dumps(events)
    finally:
        server.close()


def test_http_rejects_malformed_requests_then_replies_normally():
    ready = threading.Event()
    servers = []

    def listening(httpd):
        servers.append(httpd)
        ready.set()

    thread = threading.Thread(
        target=serve_http, kwargs={"port": 0, "ready": listening}, daemon=True
    )
    thread.start()
    assert ready.wait(10)
    httpd = servers[0]

    def post(body, headers=None):
        conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
        try:
            conn.request("POST", "/mcp", body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    try:
        assert post(b"", {"Content-Length": "Oops"})[0] == 400
        assert post(b"{}", {"Origin": "http://["})[0] == 400
        assert post(b"\xff")[1]["error"]["code"] == -32700
        assert post(b'{"method":"ping","id":1,"params":"bad"}')[1]["error"]["code"] == -32602
        assert post(b'{"method":"ping","id":2}')[1]["result"] == {}
    finally:
        httpd.shutdown()
        thread.join(5)
    assert not thread.is_alive()


def test_capture_cache_evicts_idle_regions_and_protects_a_borrowed_stream():
    closed = []
    frame = object()

    def capture(area, **_options):
        try:
            while True:
                yield 0, frame
        finally:
            closed.append(area)

    agent = ScreenAgent(capture=capture)
    first = (0, 0, 9, 9)
    pending = threading.Event()
    done = threading.Event()

    def inspect():
        with agent._use_area(first):
            assert agent.grab(first) is frame
            stream = agent.streams[first]
            pending.set()
            assert done.wait(timeout=5)
            assert agent.streams[first] is stream
            assert agent.grab(first) is frame

    with ThreadPoolExecutor(1) as pool:
        inspecting = pool.submit(inspect)
        assert pending.wait(timeout=5)
        try:
            for i in range(1, 33):
                assert agent.grab((i, i, i + 9, i + 9)) is frame
                assert len(agent.streams) <= 8
            assert first not in closed
        finally:
            done.set()
        inspecting.result(timeout=5)
    assert len(closed) == 25
    assert not agent._in_use
    agent.close()
    assert len(set(closed)) == 33


def test_capture_exception_releases_stale_watcher_and_next_read_can_recover():
    opened = []
    frame = object()

    def capture(area, **_options):
        opened.append(area)
        if len(opened) == 1:
            raise OSError("temporary capture error")
        yield 0, frame

    agent = ScreenAgent(capture=capture)
    try:
        with pytest.raises(OSError, match="temporary"):
            agent.wait_for_settle()
        assert not agent.streams and not agent.watchers and not agent._in_use
        assert agent.grab(None) is frame
        assert len(opened) == 2
    finally:
        agent.close()


def test_same_region_has_one_owner_even_with_distinct_window_aliases():
    agent = ScreenAgent()
    gate = threading.Barrier(4)
    counter = 0
    peak = 0
    guard = threading.Lock()

    def use():
        nonlocal counter, peak
        gate.wait(timeout=5)
        with agent._use_area((0, 0, 10, 10)):
            with guard:
                counter += 1
                peak = max(peak, counter)
            time.sleep(0.015)
            with guard:
                counter -= 1

    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(use) for _ in range(4)]
        for task in futures:
            task.result(timeout=5)
    assert peak == 1 and not agent._in_use


def test_http_shutdown_releases_persistent_readers_without_waiting_for_client_close():
    ready = threading.Event()
    servers = []

    def listening(httpd):
        servers.append(httpd)
        ready.set()

    thread = threading.Thread(
        target=serve_http, kwargs={"port": 0, "ready": listening, "workers": 1}, daemon=True
    )
    thread.start()
    assert ready.wait(10)
    httpd = servers[0]
    conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
    try:
        conn.request("POST", "/mcp", body=b'{"method":"ping","id":1}')
        response = conn.getresponse()
        assert json.loads(response.read())["result"] == {}
        assert not response.will_close
        httpd.shutdown()
        thread.join(timeout=3)
        assert not thread.is_alive()
    finally:
        conn.close()
        httpd.shutdown()
        thread.join(timeout=3)


def test_shutdown_allows_in_flight_action_to_finish_and_reply(tmp_path, monkeypatch):
    """A stopped listener may still have to acknowledge an action exactly once."""
    monkeypatch.setenv("VISFUNC_ACTION_DB", str(tmp_path / "receipts.sqlite"))
    ready, dispatched, release = threading.Event(), threading.Event(), threading.Event()
    servers, calls = [], []
    agent = ScreenAgent(
        allowed_windows=["Demo"], click=lambda *a: None, desktop=lambda: "interactive"
    )

    def click(**args):
        calls.append(args)
        dispatched.set()
        assert release.wait(timeout=8)
        return {"execution_state": "completed"}

    agent.click_point = click

    def listening(httpd):
        servers.append(httpd)
        ready.set()

    thread = threading.Thread(
        target=serve_http, args=(agent,), kwargs={"port": 0, "ready": listening}, daemon=True
    )
    thread.start()
    assert ready.wait(10)
    server = servers[0]
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
    try:
        args = {"window_title": "Demo", "x": 10, "y": 20, "operation_id": str(uuid4())}
        conn.request("POST", "/mcp", body=json.dumps(request("click_point", args)))
        assert dispatched.wait(timeout=4)
        server.shutdown()
        assert thread.is_alive()
        release.set()
        response = json.loads(conn.getresponse().read())
        assert not response["result"]["isError"]
        report = json.loads(response["result"]["content"][0]["text"])
        assert report["execution_state"] == "completed"
        assert len(calls) == 1
    finally:
        release.set()
        conn.close()
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_agent_subclass_can_narrow_the_offered_tools():
    class NoScreenshot(ScreenAgent):
        def tool_specs(self):
            return [t for t in super().tool_specs() if t["name"] != "screenshot"]

    server = McpServer(NoScreenshot(capture=lambda *_a, **_kw: pytest.fail("capture")))
    try:
        assert server.handle(request("screenshot", {}))["error"]["code"] == -32602
    finally:
        server.close()
