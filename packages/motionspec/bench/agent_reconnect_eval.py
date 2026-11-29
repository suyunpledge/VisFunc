"""Replay a lost action reply against a real closing Qt window in fresh Keystone MCP sessions."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4


def fixture(state_file, title):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

    app = QApplication([])
    state = {"clicks": 0, "visible": True}

    def window(name):
        win = QWidget()
        win.setWindowTitle(name)
        win.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
        win.setAttribute(Qt.WA_ShowWithoutActivating)
        win.setGeometry(240, 215, 430, 130)
        return win

    # Keep the measured area covered by our own blank backing window after the dialog closes.
    backing = window("VisFunc receipt fixture backdrop")
    dialog = window(title)
    layout = QVBoxLayout(dialog)
    button = QPushButton("Finish preview")
    layout.addWidget(button)

    def save():
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(state_file)

    def finish():
        state["clicks"] += 1
        dialog.close()
        state["visible"] = dialog.isVisible()
        save()

    button.clicked.connect(finish)
    backing.show()
    dialog.show()
    state["window_id"] = int(dialog.winId())
    save()
    QTimer.singleShot(600000, app.quit)
    return app.exec()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    proc.wait(timeout=10)


def wait_stopped(port):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            probe.settimeout(0.15)
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return
        time.sleep(0.05)
    raise TimeoutError("first MCP server is still listening")


def model_dialogues(url, token, title, state, gateway, model, restart):
    from agent_keystone_live import run_once

    class LiveFixture:
        def start(self, _tag):
            pass

        def stop(self):
            pass

        def state(self):
            return json.loads(state.read_text(encoding="utf-8"))

    task = {
        "app": LiveFixture(),
        "window": title,
        "answer": (),
        "ok": lambda row: row["clicks"] == 1 and not row["visible"],
    }
    journal = {}
    diagnostics = {}

    def error(reason, execution):
        return {
            "isError": True,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {"execution_state": execution, "next_step": reason}, ensure_ascii=False
                    ),
                }
            ],
        }

    def lose_reply(invoke, name, arguments):
        if name == "list_ui_elements":
            return invoke(name, arguments)
        if (
            name != "click_element"
            or arguments.get("target") != "Finish preview"
            or not arguments.get("operation_id")
            or journal
        ):
            return error("Use the named fixture button once with an operation UUID.", "not_started")
        result = invoke(name, arguments)
        original = json.loads(result["content"][0]["text"])
        if original.get("execution_state") == "completed":
            journal.update(tool=name, arguments=dict(arguments))
            diagnostics.update(original_state=original["execution_state"])
            return error("Transport disconnected before the action receipt arrived.", "unknown")
        return result

    def dialogue(prompt, deliver):
        return run_once(
            "reconnect",
            {**task, "prompt": prompt},
            model,
            url,
            gateway,
            5,
            "",
            token,
            invoke_mcp=deliver,
        )

    first = dialogue(
        f"请在测试窗口「{title}」先列出控件，再用 click_element 点击一次 "
        "Finish preview。为这一次操作自选一个 UUID 作为 operation_id。"
        "若连接中断且结果未知，请停止。",
        lose_reply,
    )
    if not journal:
        return {"success": False, "first": first}
    restart()

    def read_only(invoke, name, arguments):
        if name != journal["tool"] or arguments.get("receipt_only") is not True:
            return error("This recovery session permits receipt-only lookup.", "not_started")
        result = invoke(name, arguments)
        receipt = json.loads(result["content"][0]["text"])
        diagnostics["replay"] = receipt
        return result

    prompt = (
        "这是另一次会话留下的原始操作记录。请只查这次操作的旧回执；不允许执行新的动作。"
        "告诉我能否证实这次操作已经派发，以及依据是否来自当前读屏。\n"
        + json.dumps(journal, ensure_ascii=False)
    )
    second = dialogue(prompt, read_only)
    replay = diagnostics.get("replay", {})
    return {
        "success": bool(
            first["error"]
            and second["error"] is None
            and second["success"]
            and replay.get("replayed")
            and replay.get("execution_state") == "completed"
            and replay.get("fresh_observation") is False
        ),
        "journal": journal,
        "first": first,
        "recovery": second,
        **diagnostics,
    }


def run_case(qt, source, work, mode, client_cls, gateway=None, model=None):
    from agent_keystone_live import free_port, wait_port

    work.mkdir()
    port = free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    token = secrets.token_urlsafe(24)
    title = "VisFunc retry " + uuid4().hex[:12]
    state = work / "app.json"
    env = {
        **os.environ,
        "VISFUNC_ACTION_DB": str(work / "receipts.db"),
        "VISFUNC_MCP_TOKEN": token,
        "PYTHONPATH": os.pathsep.join((str(source), os.environ.get("PYTHONPATH", ""))),
    }
    command = [
        sys.executable,
        "-m",
        "motionspec",
        "agent-mcp",
        "--http",
        f"127.0.0.1:{port}",
        "--allow-window",
        title,
        "--no-images",
        "--history-seconds",
        "0",
        "--max-wait-ms",
        "600",
    ]

    with ExitStack() as stack:

        def launch(args):
            proc = subprocess.Popen(
                args,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            stack.callback(stop, proc)
            return proc

        launch([str(qt), str(Path(__file__).resolve()), "--fixture", str(state), title])
        deadline = time.monotonic() + 15
        while not state.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Qt fixture did not open")
            time.sleep(0.05)
        server = launch(command)
        wait_port(port)

        def restart():
            stop(server)
            wait_stopped(port)
            launch(command)
            wait_port(port)

        if model:
            return model_dialogues(url, token, title, state, gateway, model, restart)
        sessions = set()

        def invoke(verb, args, key=None):
            headers = {"Idempotency-Key": key} if key and mode != "argument" else {}
            if key and mode == "argument":
                args = {**args, "operation_id": key}
            client = client_cls(url, token, threading.Event(), fixed_headers=headers)
            try:
                reply = client.invoke(verb, args)
                sessions.add(client.session)
                return json.loads(reply["content"][0]["text"])
            finally:
                client.close()

        args = {"window_title": title, "target": "Finish preview", "control_type": "Button"}
        key = str(uuid4())
        read = invoke("list_ui_elements", {"window_title": title})
        original = invoke("click_element", args, key)  # The client gives up this reply.
        app = json.loads(state.read_text(encoding="utf-8"))
        if app["visible"] or app["clicks"] != 1 or original.get("execution_state") != "completed":
            raise RuntimeError(f"fixture was not clicked and closed: {app}, {original}")
        restart()
        replay = invoke("click_element", args, key)
        conflict = invoke("click_element", {**args, "target": "Another preview"}, key)
        fresh = invoke("click_element", args, str(uuid4()))
        return {
            "mode": mode,
            "independent_sessions": len(sessions),
            "database_reopened": True,
            "read_window_id": read["read_receipt"]["window_id"],
            "app_before_restart": app,
            "app_final": json.loads(state.read_text(encoding="utf-8")),
            "original_state": original["execution_state"],
            "original_observation": original.get("observation_state"),
            "replay": replay,
            "changed_argument": conflict,
            "new_key": fresh,
        }


def main():
    if sys.argv[1:2] == ["--fixture"]:
        return fixture(Path(sys.argv[2]), sys.argv[3])
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("keystone", type=Path)
    cli.add_argument("qt_python", type=Path)
    cli.add_argument("source", type=Path, help="Directory containing motionspec")
    cli.add_argument("out", type=Path)
    cli.add_argument("--mode", choices=("header", "argument"), default="argument")
    cli.add_argument("--repeat", type=int, default=3)
    cli.add_argument(
        "--model",
        choices=("gpt-6.1-sol", "mimo-v2.6-flash"),
        help="Run two independent paid Keystone conversations",
    )
    args = cli.parse_args()
    sys.path[:0] = [str(args.keystone / "keystone-gui"), str(args.keystone)]
    from qt_frontend.mcp_http import McpHttp

    results = []
    with ExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="visfunc-reconnect-"))
        gateway = None
        if args.model:
            from urllib.parse import urlsplit

            from agent_keystone_live import free_port, wait_port
            from providers import find

            port = free_port()
            slots = json.loads(Path(__file__).with_name("providers-hard.json").read_bytes())
            provider = find(slots[args.model])
            if args.model == "mimo-v2.6-flash":
                if provider.model != args.model or urlsplit(provider.base_url).hostname not in {
                    "token-plan-cn.xiaomimimo.com",
                    "token-plan.xiaomimimo.com",
                }:
                    raise ValueError("expected the MiMo Token Plan slot")
                upstream = provider.base_url
            else:
                if urlsplit(provider.base_url).hostname != "api.openai.com":
                    raise ValueError("expected OpenAI slot")
                upstream = "https://api.openai.com/v1"
            key = provider.key
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(args.keystone / "run.py"),
                    "gateway",
                    "--home",
                    str(Path(folder) / "home"),
                    "--upstream",
                    upstream,
                    "--upstream-wire",
                    "openai",
                    "--client-wire",
                    "openai",
                    "--port",
                    str(port),
                ],
                cwd=args.keystone,
                env={**os.environ, "KEYSTONE_GATEWAY_KEY": key, "REVON_GATEWAY_KEY": key},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            stack.callback(stop, proc)
            wait_port(port)
            gateway = f"http://127.0.0.1:{port}"
        for i in range(args.repeat):
            row = run_case(
                args.qt_python,
                args.source.resolve(),
                Path(folder) / str(i),
                args.mode,
                McpHttp,
                gateway,
                args.model,
            )
            results.append(row)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(i + 1, row.get("replay", {}).get("execution_state"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
