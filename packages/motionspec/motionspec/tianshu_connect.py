"""One-click Tianshu (Rivet) client setup for the VisFunc screen MCP server.

Writes an ``mcp.servers`` entry into Tianshu's user ``config.json`` that matches its
zod schema (``src/mcp/config.ts``): ``url`` + ``headers`` for Streamable HTTP, or
``command`` + ``args`` for stdio, plus a per-tool approval policy.

The entry never carries ``transportHint``. Tianshu's ``config mcp add-sse`` command
hard-codes ``transportHint: 'sse'`` (legacy SSE), while this server answers GET event
streams with 405 — it only speaks POST-based Streamable HTTP. Installing through this
module therefore avoids that mismatch and repairs an existing ``'sse'`` hint.

Config path resolution mirrors Tianshu ``src/config/paths.ts``:
``RIVET_CONFIG_PATH`` > ``RIVET_HOME`` > desktop ``launcher.json`` ``rivetHome`` >
platform default (``%LOCALAPPDATA%\\.rivet`` on Windows, ``~/.rivet`` elsewhere).
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import string
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

SERVER_ID = "visfunc"
PROTOCOL_VERSION = "2025-06-18"
DEFAULT_URL = "http://127.0.0.1:8765/mcp"

READ_TOOLS = (
    "wait_for_settle",
    "find_on_screen",
    "read_screen_text",
    "list_ui_elements",
    "screenshot",
    "watch_screen_changes",
    "read_screen_history",
)
ACTION_POLICY = {
    "click_text": {"capability": "execute", "requireApproval": True},
    "click_element": {"capability": "execute", "requireApproval": True},
    "click_point": {"capability": "execute", "requireApproval": True},
    "set_field_text": {"capability": "write", "requireApproval": True},
}


def tool_policy() -> dict:
    """Tianshu per-tool policy: read tools run freely, every action needs approval."""
    tools = {name: {"capability": "read"} for name in READ_TOOLS}
    tools.update({name: dict(rule) for name, rule in ACTION_POLICY.items()})
    return {"tools": tools}


def _home(env: dict) -> Path:
    return Path(env.get("USERPROFILE") or env.get("HOME") or Path.home())


def _default_rivet_home(env: dict, platform: str) -> Path:
    if platform == "win32":
        local = env.get("LOCALAPPDATA") or str(_home(env) / "AppData" / "Local")
        return Path(local) / ".rivet"
    return _home(env) / ".rivet"


def _launcher_path(env: dict, platform: str) -> Path:
    identifier = "app.tianshu.desktop"
    if platform == "win32":
        appdata = env.get("APPDATA") or str(_home(env) / "AppData" / "Roaming")
        return Path(appdata) / identifier / "launcher.json"
    if platform == "darwin":
        return _home(env) / "Library" / "Application Support" / identifier / "launcher.json"
    xdg = env.get("XDG_CONFIG_HOME") or str(_home(env) / ".config")
    return Path(xdg) / identifier / "launcher.json"


def resolve_config_path(env: dict | None = None, platform: str | None = None) -> Path:
    """Locate Tianshu's user config.json exactly the way Tianshu itself does."""
    env = dict(os.environ if env is None else env)
    platform = sys.platform if platform is None else platform
    from_env = env.get("RIVET_CONFIG_PATH")
    if from_env:
        return Path(from_env)
    home = (env.get("RIVET_HOME") or "").strip()
    if not home:
        try:
            data = json.loads(_launcher_path(env, platform).read_text(encoding="utf-8"))
            rivet_home = data.get("rivetHome")
            if isinstance(rivet_home, str) and rivet_home.strip():
                home = rivet_home.strip()
        except (OSError, ValueError):
            pass
    if not home:
        home = str(_default_rivet_home(env, platform))
    return Path(home) / "config.json"


def default_token_path(env: dict | None = None) -> Path:
    """VisFunc state dir, same convention as action_receipts.receipt_path()."""
    env = dict(os.environ if env is None else env)
    setting = env.get("VISFUNC_MCP_TOKEN_FILE")
    if setting:
        return Path(setting)
    root = Path(env.get("LOCALAPPDATA") or _home(env) / ".local" / "state")
    return root / "VisFunc" / "mcp-token"


def make_token() -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(43))


def read_token_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def write_token_file(path: str | Path, token: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(token + "\n", encoding="utf-8")
    return target


def normalize_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"url must be http(s)://host[:port]/mcp, got {url!r}")
    path = parts.path
    if path in ("", "/"):
        path = "/mcp"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def build_entry(
    *,
    url: str | None = None,
    token: str | None = None,
    command: str | None = None,
    allow_windows: tuple[str, ...] | list[str] = (),
    no_images: bool = False,
) -> dict:
    """A Tianshu mcp.servers entry. HTTP never sets transportHint (see module docstring)."""
    if command:
        args = ["-m", "motionspec", "agent-mcp"]
        for window in allow_windows:
            args += ["--allow-window", window]
        if no_images:
            args.append("--no-images")
        return {"command": command, "args": args, "policy": tool_policy()}
    if not token:
        raise ValueError("HTTP mode needs a bearer token")
    return {
        "url": normalize_url(url or DEFAULT_URL),
        "headers": {"Authorization": f"Bearer {token}"},
        "policy": tool_policy(),
    }


def load_config(path: str | Path) -> dict:
    target = Path(path)
    if not target.exists():
        return {}
    try:
        config = json.loads(target.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"{target} is not valid JSON; refusing to overwrite it: {exc}") from None
    if not isinstance(config, dict):
        raise ValueError(f"{target} must contain a JSON object")
    return config


def existing_token(config: dict, server_id: str = SERVER_ID) -> str | None:
    entry = (config.get("mcp") or {}).get("servers", {}).get(server_id) or {}
    auth = (entry.get("headers") or {}).get("Authorization", "")
    if isinstance(auth, str) and auth.startswith("Bearer "):
        return auth[len("Bearer "):].strip() or None
    return None


def _backup(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f"{path.name}.bak-visfunc-{stamp}-",
                                     delete=False) as backup:
        backup.write(path.read_bytes())
        return Path(backup.name)


def _save(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            handle.write(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def install_entry(
    config_path: str | Path, entry: dict, *, server_id: str = SERVER_ID
) -> dict:
    """Merge the entry into Tianshu's config, preserving every other key.

    Tianshu's loadConfig deep-merges defaults over this file, so a config that only
    contains the mcp block is valid. An existing entry is replaced (this also drops a
    legacy ``transportHint: 'sse'``); a byte-identical result is not rewritten.
    """
    path = Path(config_path)
    existed = path.exists()
    config = load_config(path)
    mcp = config.setdefault("mcp", {})
    if not isinstance(mcp, dict):
        raise ValueError("config.mcp must be an object")
    was_enabled = mcp.get("enabled") is True
    mcp["enabled"] = True
    servers = mcp.setdefault("servers", {})
    if not isinstance(servers, dict):
        raise ValueError("config.mcp.servers must be an object")
    changed = not was_enabled or servers.get(server_id) != entry
    backup = None
    if changed and existed:
        backup = _backup(path)
    servers[server_id] = entry
    if changed or not existed:
        _save(path, config)
    return {"path": str(path), "changed": changed, "backup": str(backup) if backup else None,
            "created": not existed}


def remove_entry(config_path: str | Path, *, server_id: str = SERVER_ID) -> dict:
    path = Path(config_path)
    config = load_config(path)
    servers = (config.get("mcp") or {}).get("servers", {})
    if server_id not in servers:
        return {"path": str(path), "removed": False}
    backup = _backup(path) if path.exists() else None
    del servers[server_id]
    _save(path, config)
    return {"path": str(path), "removed": True, "backup": str(backup) if backup else None}


def server_command(
    url: str = DEFAULT_URL,
    *,
    token_file: str | Path | None = None,
    allow_windows: tuple[str, ...] | list[str] = (),
    no_images: bool = False,
) -> str:
    parts = urlsplit(normalize_url(url))
    port = parts.port or (443 if parts.scheme == "https" else 8765)
    command = f"motionspec agent-mcp --http {parts.hostname}:{port}"
    if token_file:
        command += f' --token-file "{token_file}"'
    for window in allow_windows:
        command += f' --allow-window "{window}"'
    if no_images:
        command += " --no-images"
    return command


def _initialize() -> dict:
    return {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                   "clientInfo": {"name": "visfunc-connect", "version": "0.1.0"}},
    }


def _result(reply, expected_id):
    if not isinstance(reply, dict) or reply.get("id") != expected_id:
        raise ValueError("missing or mismatched MCP response")
    if "error" in reply:
        raise ValueError(f"MCP error in response {expected_id}")
    result = reply.get("result")
    if not isinstance(result, dict):
        raise ValueError("missing MCP result")
    return result


def _check_identity(reply):
    init = _result(reply, 1)
    info = init.get("serverInfo")
    if not isinstance(info, dict) or info.get("name") != "visfunc-screen":
        raise ValueError("endpoint did not identify itself as visfunc-screen")
    if init.get("protocolVersion") != PROTOCOL_VERSION:
        raise ValueError("unsupported MCP protocol version")
    return info


def _tool_report(label, info, reply):
    tools = [tool["name"] for tool in _result(reply, 2)["tools"]]
    if not all(isinstance(name, str) for name in tools):
        raise ValueError("invalid tool name")
    if not {"find_on_screen", "list_ui_elements", "wait_for_settle"}.issubset(tools):
        raise ValueError("endpoint did not advertise the screen tools")
    return {"ok": True, "url": label, "tools": tools,
            "actions_enabled": any(name in tools for name in ACTION_POLICY), "server": info}


_READY = {"jsonrpc": "2.0", "method": "notifications/initialized"}
_LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def probe_stdio(entry: dict, *, timeout: float = 10.0) -> dict:
    """Check the registered local transport by starting its screen server and listing tools."""
    args = entry.get("args", [])
    label = "stdio"
    if (not isinstance(entry.get("command"), str) or not isinstance(args, list)
            or args[:3] != ["-m", "motionspec", "agent-mcp"] or "--http" in args):
        return {"ok": False, "url": label, "error": "expected a motionspec agent-mcp stdio entry"}

    async def handshake():
        proc = await asyncio.create_subprocess_exec(
            entry["command"], *args, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        try:
            async def send(message):
                proc.stdin.write(json.dumps(message).encode() + b"\n")
                await proc.stdin.drain()

            await send(_initialize())
            info = _check_identity(json.loads(await proc.stdout.readline()))
            await send(_READY)
            await send(_LIST)
            return _tool_report(label, info, json.loads(await proc.stdout.readline()))
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 1.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

    try:
        return asyncio.run(asyncio.wait_for(handshake(), timeout))
    except asyncio.TimeoutError:
        return {"ok": False, "url": label, "error": "stdio handshake timed out"}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "url": label, "error": str(exc)}


def probe(url: str, token: str | None = None, *, timeout: float = 10.0) -> dict:
    """initialize -> notifications/initialized -> tools/list against a running server."""
    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if token:
        base_headers["Authorization"] = f"Bearer {token}"

    def post(message: dict, extra: dict | None = None):
        headers = dict(base_headers)
        headers.update(extra or {})
        request = urllib.request.Request(
            url, data=json.dumps(message).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.headers, (json.loads(body) if body else None)

    try:
        url = normalize_url(url)
        headers, init = post(_initialize())
        info = _check_identity(init)
        extra = {"MCP-Protocol-Version": PROTOCOL_VERSION}
        session = headers.get("Mcp-Session-Id")
        if session:
            extra["Mcp-Session-Id"] = session
        post(_READY, extra)
        _, listed = post(_LIST, extra)
        return _tool_report(url, info, listed)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        return {"ok": False, "url": url, "status": exc.code, "error": detail}
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "url": url, "error": str(exc)}
