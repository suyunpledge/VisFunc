"""Register the local VisFunc screen server in Windows MCP client profiles.

Run with the Python installation that imports motionspec. List is read-only.
Install only changes the named VisFunc entry; check launches the recorded command.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    config: Path
    keys: tuple[str, ...] = ("mcpServers",)
    style: str = "stdio"


def profiles(home: Path, roaming: Path) -> dict[str, Profile]:
    return {
        "cursor": Profile(home / ".cursor/mcp.json"),
        "kiro": Profile(home / ".kiro/settings/mcp.json"),
        "vscode": Profile(roaming / "Code/User/mcp.json", ("servers",), "typed"),
        "antigravity": Profile(home / ".gemini/config/mcp_config.json"),
        "kimi-code": Profile(home / ".kimi-code/mcp.json"),
        "qoder": Profile(home / ".qoder/settings.json"),
        "qoder-cn-ide": Profile(home / ".qoder-cn/mcp.json"),
        "codebuddy": Profile(home / ".codebuddy/.mcp.json"),
        "workbuddy": Profile(home / ".workbuddy/mcp.json"),
        "workbuddy-ai": Profile(home / ".workbuddy-ai/mcp.json"),
        "trae-cn": Profile(roaming / "Trae CN/User/mcp.json"),
        "trae-solo": Profile(roaming / "TRAE SOLO/User/mcp.json"),
        "trae-solo-cn": Profile(roaming / "TRAE SOLO CN/User/mcp.json"),
        "zcode": Profile(home / ".zcode/cli/config.json", ("mcp", "servers"), "typed"),
        "opencode": Profile(home / ".config/opencode/opencode.jsonc", ("mcp",), "argv"),
        "kilo": Profile(home / ".config/kilo/kilo.json", ("mcp",), "argv"),
        "pi": Profile(home / ".config/mcp/mcp.json"),
        "devin-cascade": Profile(home / ".codeium/windsurf/mcp_config.json"),
        "openhands": Profile(home / ".openhands/settings.json", ("agent_settings", "mcp_config"), "transport"),
        "codely": Profile(home / ".codely-cli/settings.json"),
        "cline": Profile(home / ".cline/data/settings/cline_mcp_settings.json", style="nested"),
        "droid": Profile(home / ".factory/mcp.json", style="factory"),
        "openclaw": Profile(home / ".openclaw/openclaw.json", ("mcp", "servers")),
        "minimax-code": Profile(home / ".minimax/mcp.json"),
    }


def server_command(python: str, allow_windows: list[str]) -> list[str]:
    command = [python, "-I", "-m", "motionspec", "agent-mcp", "--no-images"]
    for window in allow_windows:
        command.extend(["--allow-window", window])
    return command


def server_entry(style: str, argv: list[str]) -> dict:
    if style == "argv":
        return {"type": "local", "command": argv, "enabled": True}
    entry = {"command": argv[0], "args": argv[1:]}
    if style == "nested":
        return {"transport": {"type": "stdio", **entry}}
    if style == "transport":
        entry["transport"] = "stdio"
    if style == "factory":
        entry.update(command=Path(argv[0]).as_posix(), disabled=False)
    if style in {"typed", "factory"}:
        entry["type"] = "stdio"
    return entry


# Blank comments and trailing commas without moving string offsets. This lets
# us insert one property while preserving comments, BOM, newlines and formatting.
_TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/|,')


_TRAILING = re.compile(r"\s*[}\]]")


def jsonc(text: str) -> str:
    clean = _TOKENS.sub(lambda m: " " * len(m[0]) if m[0].startswith("/") else m[0], text)
    return _TOKENS.sub(
        lambda m: " " if m[0] == "," and _TRAILING.match(clean, m.end()) else m[0],
        clean,
    )


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate configuration key")
        result[key] = value
    return result


def _skip(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _child_pos(text: str, start: int, key: str) -> int:
    decoder = json.JSONDecoder()
    pos = _skip(text, start + 1)
    while text[pos] != "}":
        name, end = decoder.raw_decode(text, pos)
        value = _skip(text, _skip(text, end) + 1)
        if name == key:
            return value
        _, end = decoder.raw_decode(text, value)
        pos = _skip(text, end)
        if text[pos] == ",":
            pos = _skip(text, pos + 1)
    raise KeyError(key)


def merge_entry(raw: bytes, keys: tuple[str, ...], entry: dict) -> bytes:
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    if not text.strip():
        text = "{}\n"
    clean = jsonc(text)
    data = json.loads(clean, object_pairs_hook=_object)
    pos = _skip(clean, 0)
    for i, key in enumerate(keys):
        if not isinstance(data, dict):
            raise ValueError("configuration section must be an object")
        if key not in data:
            child = entry
            for parent in reversed(keys[i + 1:]):
                child = {parent: child}
            fragment = json.dumps(key) + ": " + json.dumps(child, ensure_ascii=False)
            text = text[:pos + 1] + fragment + (", " if data else "") + text[pos + 1:]
            return text.encode("utf-8-sig" if bom else "utf-8")
        data = data[key]
        pos = _child_pos(clean, pos, key)
    if data != entry:
        raise ValueError("an existing visfunc entry differs; inspect the native client configuration")
    return raw


def install(profile: Profile, entry: dict) -> bool:
    path = profile.config.resolve()
    original = path.read_bytes() if path.exists() else None
    updated = merge_entry(original or b"", (*profile.keys, "visfunc"), entry)
    return update_file(path, original, updated)


def update_file(path: Path, original: bytes | None, updated: bytes) -> bool:
    if updated == original:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        pending = Path(f.name)
        f.write(updated)
    try:
        if (path.read_bytes() if path.exists() else None) != original:
            raise ValueError("configuration changed during installation; retry")
        if original is None:
            if os.name == "nt":
                os.rename(pending, path)  # fails if another installer created the entry
            else:
                os.link(pending, path)
        elif os.name == "nt":
            # Preserve the existing profile's DACL, including on files containing credentials.
            import ctypes
            from ctypes import wintypes

            replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
            replace.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID]
            replace.restype = wintypes.BOOL
            if not replace(str(path), str(pending), None, 0, None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            pending.chmod(stat.S_IMODE(path.stat().st_mode))
            os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
    return True


def registered_command(profile: Profile) -> list[str]:
    entry = json.loads(jsonc(profile.config.read_text(encoding="utf-8-sig")), object_pairs_hook=_object)
    for key in (*profile.keys, "visfunc"):
        entry = entry[key]
    if profile.style == "nested":
        entry = entry["transport"]
    if entry.get("disabled") is True or entry.get("enabled") is False:
        raise ValueError("server disabled")
    if profile.style == "argv":
        if entry.get("type") != "local" or entry.get("enabled") is False:
            raise ValueError("expected enabled local server")
        return entry["command"]
    return [entry["command"], *entry["args"]]


def probe(argv: list[str]) -> dict:
    """Exercise the wire protocol and a small live region, without reading text."""
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26",
         "capabilities": {}, "clientInfo": {"name": "visfunc-check", "version": "1"}}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "wait_for_settle", "arguments":
         {"region": [0, 0, 16, 16], "expect_change_ms": 0, "timeout_ms": 800}}},
    ]
    wire = "".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages)
    proc = subprocess.run(argv, input=wire.encode(), capture_output=True, timeout=20,
                          cwd=Path(sys.executable).parent)
    if proc.returncode:
        raise ValueError(f"server exited with code {proc.returncode}")
    replies = {msg["id"]: msg for msg in map(json.loads, proc.stdout.splitlines())}
    init = replies[1]["result"]
    tools = {t["name"] for t in replies[2]["result"]["tools"]}
    if init["serverInfo"]["name"] != "visfunc-screen" or not {"wait_for_settle", "list_ui_elements"} <= tools:
        raise ValueError("unexpected server identity or tool catalogue")
    call = replies[3]["result"]
    if call.get("isError"):
        raise ValueError("tools/call could not observe the test region")
    receipt = json.loads(call["content"][0]["text"])
    if receipt.get("state") not in {"unchanged", "settled"}:
        raise ValueError("invalid observation receipt")
    return {"tools": len(tools), "state": receipt["state"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["list", "install", "check"])
    parser.add_argument("clients", nargs="*")
    parser.add_argument("--allow-window", action="append", default=[])
    args = parser.parse_args()
    known = profiles(Path.home(), Path(os.environ["APPDATA"]))
    if args.operation == "list":
        for name, profile in known.items():
            print(f"{name} [{'existing config' if profile.config.is_file() else 'available recipe'}]: {profile.config}")
        return 0
    if not args.clients or set(args.clients) - known.keys():
        parser.error("select client names from list")
    argv = server_command(sys.executable, args.allow_window)
    if args.operation == "install":
        probe(argv)
    failed = False
    for name in args.clients:
        profile = known[name]
        try:
            changed = args.operation == "install" and install(profile, server_entry(profile.style, argv))
            registered = registered_command(profile)
            if Path(registered[0]) != Path(argv[0]) or registered[1:] != argv[1:]:
                raise ValueError("registered command differs from this interpreter and window rules")
            print(json.dumps({"client": name, "changed": changed, **probe(registered)}))
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
