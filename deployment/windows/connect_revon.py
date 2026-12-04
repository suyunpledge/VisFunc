"""Connect VisFunc to the installed Revon/Keystone Qt desktop over loopback HTTP."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from motionspec import tianshu_connect as server


def connect(app: Path, state: Path) -> dict:
    gui = app / "revon-gui"
    if not (gui / "qt_frontend/mcp_http.py").is_file() or not (app / "revon").is_dir():
        raise ValueError("expected the installed app directory containing revon and revon-gui")
    sys.path[:0] = [str(gui), str(app)]
    import secret_store
    from qt_frontend.mcp_http import McpHttp
    from qt_frontend.store import SessionStore
    from revon.compat import default_home

    url = "http://127.0.0.1:18765/mcp"
    catalog = Path(default_home()) / "gui/qt/mcp-servers.json"
    before = catalog.read_bytes() if catalog.exists() else None
    rows = json.loads(before) if before is not None else []
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("unexpected Revon connector catalogue")
    matches = [r for r in rows if str(r.get("name")).lower() == "visfunc" or r.get("url") == url]
    if matches and (len(matches) != 1 or matches[0].get("url") != url or
                    str(matches[0].get("name")).lower() != "visfunc" or
                    not re.fullmatch("[a-f0-9]{32}", str(matches[0].get("id")))):
        raise ValueError("existing connector conflicts with this VisFunc endpoint")
    identifier = matches[0]["id"] if matches else uuid.uuid4().hex
    key = "connector.mcp." + identifier
    state.mkdir(parents=True, exist_ok=True)
    token_file = state / "revon-mcp-token"
    try:
        with token_file.open("x", encoding="utf-8") as out:
            out.write(server.make_token())
    except FileExistsError:
        pass
    token = server.read_token_file(token_file)
    if not token:
        raise ValueError("empty local server credential")
    status = server.probe(url, token, timeout=2)
    if not status["ok"]:
        if status.get("status") is not None:
            raise RuntimeError("another service answered on the configured port")
        # An interactive, on-demand task outlives the invoking agent's Windows job.
        script = Path(__file__).with_name("Start-RevonScreen.ps1")
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
                        str(script), "-PythonExe", sys.executable, "-TokenFile", str(token_file)],
                       check=True, timeout=30)
        for _ in range(20):
            if server.probe(url, token, timeout=1)["ok"]:
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("the interactive Revon screen server did not start")
    client = McpHttp(url, token, threading.Event())
    try:
        tools = client.tools()
        result = client.invoke("wait_for_settle", {"region": [0, 0, 16, 16],
                                                   "expect_change_ms": 0, "timeout_ms": 800})
        receipt = json.loads(result["content"][0]["text"])
        if result.get("isError") or receipt.get("state") not in {"unchanged", "settled"}:
            raise ValueError("Revon did not receive a valid observation")
    finally:
        client.close()
    with secret_store.update_provider(key, token):
        if (catalog.read_bytes() if catalog.exists() else None) != before:
            raise ValueError("Revon catalogue changed; retry")
        if not matches:
            catalog.parent.mkdir(parents=True, exist_ok=True)
            SessionStore.atomic(catalog, [*rows, {"id": identifier, "name": "VisFunc", "url": url, "auth": ""}])
    return {"client": "revon", "tools": len(tools), "state": receipt["state"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path, help="installed Revon Desktop/app directory")
    print(json.dumps(connect(parser.parse_args().app.resolve(), Path(os.environ["LOCALAPPDATA"]) / "VisFunc")))
