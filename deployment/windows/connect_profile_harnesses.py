"""Prepare desktop, project and import-based MCP clients using their native formats."""

import argparse
import json
import os
from pathlib import Path
import sys

if __package__:
    from .connect_harnesses import Profile, install, probe, registered_command, server_command, server_entry, update_file
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from connect_harnesses import Profile, install, probe, registered_command, server_command, server_entry, update_file


def deepseek(path, argv):
    # PyYAML is optional, needed only for Cordis profiles.
    import yaml

    raw = path.read_bytes() if path.is_file() else None
    text = (raw or b"").decode("utf-8-sig")
    rows = yaml.safe_load(text) if text.strip() else []
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("expected a Cordis plugin list")
    entry = {"id": "mcp-visfunc", "name": "@deepseek-ai/dsh-mcp-client",
             "config": {"serverName": "visfunc", "transport": "stdio", **server_entry("stdio", argv)}}
    hits = [r for r in rows if r.get("id") == entry["id"] or
            (r.get("name") == entry["name"] and (r.get("config") or {}).get("serverName") == "visfunc")]
    if hits and hits != [entry]:
        raise ValueError("conflicting Cordis server")
    if not hits:
        # Explicit flow lists and document terminators cannot accept a block-list suffix.
        suffix = yaml.safe_dump([entry], allow_unicode=True, sort_keys=False)
        content = (raw or b"") + b"\n" + suffix.encode("utf-8")
        if yaml.safe_load(content) != [*rows, entry]:
            raise ValueError("cannot safely append to this Cordis profile")
        update_file(path, raw, content)
    saved = next(r["config"] for r in yaml.safe_load(path.read_bytes()) if r.get("id") == entry["id"])
    return [saved["command"], *saved["args"]]


def prepare(target, path, argv):
    if target == "deepseek":
        return deepseek(path, argv)
    command = server_entry("stdio", argv)
    if target == "mcporter":
        profile = Profile(path)
        install(profile, command)
        return registered_command(profile)
    if target == "docker-agent":
        # JSON is a YAML document and preserves spaces and backslashes in Windows paths.
        body = {"agents": {"root": {"model": "openai/gpt-4o-mini", "instruction": "Use VisFunc for screen observations.",
                                    "toolsets": [{"type": "mcp", **command}]}}}
    else:
        body = {"mcpServers": {"visfunc": command}}
    raw = path.read_bytes() if path.exists() else None
    if raw is not None and json.loads(raw) != body:
        raise ValueError("existing import or agent file differs")
    if raw is None:
        update_file(path, None, (json.dumps(body, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    saved = json.loads(path.read_bytes())
    entry = saved["agents"]["root"]["toolsets"][0] if target == "docker-agent" else saved["mcpServers"]["visfunc"]
    return [entry["command"], *entry["args"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["deepseek", "docker-agent", "cherry", "mcporter"])
    p.add_argument("--path", type=Path, help="Cordis patch, Docker agent file or Cherry import file")
    args = p.parse_args()
    defaults = {"mcporter": Path.cwd() / "config/mcporter.json",
                "deepseek": Path.home() / ".dsh/profiles/desktop/cordis.patch.yml",
                "docker-agent": Path.home() / ".config/cagent/visfunc.yaml",
                "cherry": Path(os.environ["LOCALAPPDATA"]) / "VisFunc/cherry-import.json"}
    path = args.path or defaults[args.target]
    cmd = server_command(sys.executable, [])
    probe(cmd)
    print(json.dumps({"client": args.target, **probe(prepare(args.target, path.resolve(), cmd))}))
