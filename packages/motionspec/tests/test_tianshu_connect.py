"""Tests for the one-click Tianshu client setup (motionspec connect tianshu)."""

from __future__ import annotations

import json
import sys
import threading

import pytest

from motionspec import tianshu_connect as tc


# --- config path resolution (mirrors Tianshu src/config/paths.ts) -------------------------


def test_config_path_env_override(tmp_path):
    target = tmp_path / "custom.json"
    env = {"RIVET_CONFIG_PATH": str(target), "RIVET_HOME": str(tmp_path / "home")}
    assert tc.resolve_config_path(env, "win32") == target


def test_config_path_rivet_home(tmp_path):
    env = {"RIVET_HOME": str(tmp_path / "store")}
    assert tc.resolve_config_path(env, "win32") == tmp_path / "store" / "config.json"


def test_config_path_launcher_json(tmp_path):
    appdata = tmp_path / "Roaming"
    launcher = appdata / "app.tianshu.desktop" / "launcher.json"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(json.dumps({"rivetHome": str(tmp_path / "moved")}), encoding="utf-8")
    env = {"APPDATA": str(appdata)}
    assert tc.resolve_config_path(env, "win32") == tmp_path / "moved" / "config.json"


def test_config_path_windows_default(tmp_path):
    env = {"LOCALAPPDATA": str(tmp_path / "Local")}
    assert tc.resolve_config_path(env, "win32") == tmp_path / "Local" / ".rivet" / "config.json"


def test_config_path_posix_default(tmp_path):
    env = {"HOME": str(tmp_path)}
    assert tc.resolve_config_path(env, "linux") == tmp_path / ".rivet" / "config.json"


def test_config_path_ignores_broken_launcher(tmp_path):
    appdata = tmp_path / "Roaming"
    launcher = appdata / "app.tianshu.desktop" / "launcher.json"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("{not json", encoding="utf-8")
    env = {"APPDATA": str(appdata), "LOCALAPPDATA": str(tmp_path / "Local")}
    assert tc.resolve_config_path(env, "win32") == tmp_path / "Local" / ".rivet" / "config.json"


# --- entry building ----------------------------------------------------------------------


def test_http_entry_never_sets_transport_hint():
    entry = tc.build_entry(url="http://127.0.0.1:8765/mcp", token="t" * 43)
    assert "transportHint" not in entry
    assert entry["url"] == "http://127.0.0.1:8765/mcp"
    assert entry["headers"]["Authorization"] == "Bearer " + "t" * 43


def test_http_entry_policy_covers_every_tool():
    policy = tc.build_entry(url=tc.DEFAULT_URL, token="x")["policy"]["tools"]
    assert set(policy) == set(tc.READ_TOOLS) | set(tc.ACTION_POLICY)
    for name in tc.READ_TOOLS:
        assert policy[name] == {"capability": "read"}
    for name, rule in tc.ACTION_POLICY.items():
        assert policy[name]["requireApproval"] is True
        assert policy[name]["capability"] in ("execute", "write")


def test_stdio_entry_command_and_args():
    entry = tc.build_entry(command="py.exe", allow_windows=["App | app.exe", "Other"], no_images=True)
    assert entry["command"] == "py.exe"
    assert entry["args"] == [
        "-m", "motionspec", "agent-mcp",
        "--allow-window", "App | app.exe", "--allow-window", "Other", "--no-images",
    ]
    assert "transportHint" not in entry and "url" not in entry


def test_http_entry_requires_token():
    with pytest.raises(ValueError):
        tc.build_entry(url=tc.DEFAULT_URL)


def test_normalize_url():
    assert tc.normalize_url("http://127.0.0.1:8765") == "http://127.0.0.1:8765/mcp"
    assert tc.normalize_url("http://127.0.0.1:8765/") == "http://127.0.0.1:8765/mcp"
    assert tc.normalize_url("http://h:1/custom") == "http://h:1/custom"
    with pytest.raises(ValueError):
        tc.normalize_url("ftp://h/mcp")


# --- install / merge / repair -------------------------------------------------------------


def test_install_creates_config(tmp_path):
    target = tmp_path / "config.json"
    entry = tc.build_entry(url=tc.DEFAULT_URL, token="abc")
    result = tc.install_entry(target, entry)
    assert result["created"] and result["changed"] and result["backup"] is None
    config = json.loads(target.read_text(encoding="utf-8"))
    assert config["mcp"]["enabled"] is True
    assert config["mcp"]["servers"]["visfunc"] == entry


def test_install_preserves_other_keys(tmp_path):
    target = tmp_path / "config.json"
    target.write_text(json.dumps({"providers": {"deepseek": {"key": "k"}}, "models": [1, 2]}),
                      encoding="utf-8")
    tc.install_entry(target, tc.build_entry(url=tc.DEFAULT_URL, token="abc"))
    config = json.loads(target.read_text(encoding="utf-8"))
    assert config["providers"] == {"deepseek": {"key": "k"}}
    assert config["models"] == [1, 2]


def test_install_idempotent_and_backs_up_on_change(tmp_path):
    target = tmp_path / "config.json"
    entry = tc.build_entry(url=tc.DEFAULT_URL, token="abc")
    tc.install_entry(target, entry)
    again = tc.install_entry(target, entry)
    assert again["changed"] is False and again["backup"] is None
    assert list(tmp_path.glob("*.bak-visfunc-*")) == []
    rotated = tc.install_entry(target, tc.build_entry(url=tc.DEFAULT_URL, token="xyz"))
    assert rotated["changed"] and rotated["backup"]
    assert len(list(tmp_path.glob("*.bak-visfunc-*"))) == 1


def test_existing_token_reuse(tmp_path):
    target = tmp_path / "config.json"
    tc.install_entry(target, tc.build_entry(url=tc.DEFAULT_URL, token="keep-me"))
    config = tc.load_config(target)
    assert tc.existing_token(config) == "keep-me"
    assert tc.existing_token({}) is None


def test_install_repairs_legacy_sse_hint(tmp_path):
    target = tmp_path / "config.json"
    poisoned = {"url": tc.DEFAULT_URL, "headers": {"Authorization": "Bearer old"},
                "transportHint": "sse"}
    target.write_text(json.dumps({"mcp": {"enabled": True, "servers": {"visfunc": poisoned}}}),
                      encoding="utf-8")
    tc.install_entry(target, tc.build_entry(url=tc.DEFAULT_URL, token="old"))
    entry = tc.load_config(target)["mcp"]["servers"]["visfunc"]
    assert "transportHint" not in entry


def test_install_refuses_invalid_json(tmp_path):
    target = tmp_path / "config.json"
    target.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        tc.install_entry(target, tc.build_entry(url=tc.DEFAULT_URL, token="abc"))
    assert target.read_text(encoding="utf-8") == "{broken"


def test_remove_entry(tmp_path):
    target = tmp_path / "config.json"
    tc.install_entry(target, tc.build_entry(url=tc.DEFAULT_URL, token="abc"))
    assert tc.remove_entry(target)["removed"] is True
    assert tc.load_config(target)["mcp"]["servers"] == {}
    assert tc.remove_entry(target)["removed"] is False


def test_token_file_roundtrip(tmp_path):
    token = tc.make_token()
    assert len(token) == 43 and token.isalnum()
    path = tc.write_token_file(tmp_path / "VisFunc" / "mcp-token", token)
    assert tc.read_token_file(path) == token


def test_default_token_path_follows_receipt_convention(tmp_path):
    env = {"LOCALAPPDATA": str(tmp_path)}
    assert tc.default_token_path(env) == tmp_path / "VisFunc" / "mcp-token"
    assert tc.default_token_path({"VISFUNC_MCP_TOKEN_FILE": "x"}) == tc.Path("x")


# --- live HTTP probe ----------------------------------------------------------------------


@pytest.fixture
def server_factory(tmp_path, monkeypatch):
    from motionspec.agent import ScreenAgent, serve_http

    monkeypatch.setenv("VISFUNC_ACTION_DB", str(tmp_path / "receipts.sqlite3"))
    started = []

    def start(allow=(), token="probe-token"):
        ready = threading.Event()
        holder = {}
        agent = ScreenAgent(allowed_windows=list(allow))

        def on_ready(httpd):
            holder["httpd"] = httpd
            ready.set()

        thread = threading.Thread(
            target=serve_http, args=(agent, "127.0.0.1", 0),
            kwargs={"token": token, "ready": on_ready}, daemon=True,
        )
        thread.start()
        assert ready.wait(10), "server did not start"
        httpd = holder["httpd"]
        started.append((httpd, thread))
        return f"http://127.0.0.1:{httpd.server_port}/mcp", token

    yield start
    for httpd, thread in started:
        httpd.shutdown()
        thread.join(10)


def test_probe_lists_read_tools(server_factory):
    url, token = server_factory()
    result = tc.probe(url, token)
    assert result["ok"], result
    assert set(result["tools"]) == set(tc.READ_TOOLS)
    assert result["actions_enabled"] is False
    assert result["server"]["name"] == "visfunc-screen"


def test_probe_sees_action_tools_when_allowed(server_factory):
    url, token = server_factory(allow=["ProbeApp"])
    result = tc.probe(url, token)
    assert result["ok"], result
    assert set(result["tools"]) == set(tc.READ_TOOLS) | set(tc.ACTION_POLICY)
    assert result["actions_enabled"] is True


def test_probe_wrong_token(server_factory):
    url, _ = server_factory()
    result = tc.probe(url, "not-the-token")
    assert result["ok"] is False and result["status"] == 401


def test_probe_normalizes_base_url(server_factory):
    url, token = server_factory()
    base = url.rsplit("/mcp", 1)[0]
    assert tc.probe(base, token)["ok"] is True


def test_probe_connection_refused():
    result = tc.probe("http://127.0.0.1:1/mcp", "x", timeout=2)
    assert result["ok"] is False and "error" in result


# --- CLI end to end -----------------------------------------------------------------------


def test_cli_dry_run_writes_nothing(tmp_path, capsys):
    from motionspec.cli import main

    target = tmp_path / "config.json"
    code = main(["connect", "tianshu", "--config-path", str(target), "--dry-run"])
    assert code == 0
    assert not target.exists()
    out = capsys.readouterr().out
    assert "visfunc" in out and "transportHint" not in out


def test_cli_install_then_check(tmp_path, capsys, server_factory):
    from motionspec.cli import main

    url, token = server_factory()
    target = tmp_path / "config.json"
    code = main(["connect", "tianshu", "--config-path", str(target),
                 "--url", url, "--token", token, "--token-file", str(tmp_path / "tok")])
    assert code == 0
    entry = tc.load_config(target)["mcp"]["servers"]["visfunc"]
    assert entry["url"] == url and "transportHint" not in entry
    assert tc.read_token_file(tmp_path / "tok") == token
    capsys.readouterr()
    code = main(["connect", "tianshu", "--config-path", str(target), "--check"])
    assert code == 0
    assert "7 tools" in capsys.readouterr().out


def test_cli_check_failure_exit_code(tmp_path, capsys, server_factory):
    from motionspec.cli import main

    url, _ = server_factory()
    target = tmp_path / "config.json"
    main(["connect", "tianshu", "--config-path", str(target),
          "--url", url, "--token", "wrong", "--token-file", str(tmp_path / "tok")])
    capsys.readouterr()
    assert main(["connect", "tianshu", "--config-path", str(target), "--check"]) == 1


def test_cli_stdio_entry(tmp_path, capsys):
    from motionspec.cli import main

    target = tmp_path / "config.json"
    code = main(["connect", "tianshu", "--config-path", str(target), "--stdio",
                 "--allow-window", "ProbeApp"])
    assert code == 0
    entry = tc.load_config(target)["mcp"]["servers"]["visfunc"]
    assert entry["command"] == sys.executable
    assert "--allow-window" in entry["args"] and "ProbeApp" in entry["args"]


def test_cli_remove(tmp_path, capsys):
    from motionspec.cli import main

    target = tmp_path / "config.json"
    main(["connect", "tianshu", "--config-path", str(target), "--stdio"])
    capsys.readouterr()
    assert main(["connect", "tianshu", "--config-path", str(target), "--remove"]) == 0
    assert tc.load_config(target)["mcp"]["servers"] == {}


def test_cli_reuses_stored_token(tmp_path, capsys):
    from motionspec.cli import main

    target = tmp_path / "config.json"
    main(["connect", "tianshu", "--config-path", str(target),
          "--token", "first-token", "--token-file", str(tmp_path / "tok")])
    capsys.readouterr()
    main(["connect", "tianshu", "--config-path", str(target), "--token-file", str(tmp_path / "tok")])
    entry = tc.load_config(target)["mcp"]["servers"]["visfunc"]
    assert entry["headers"]["Authorization"] == "Bearer first-token"


def test_registered_stdio_check_lists_the_actual_child_tools(tmp_path, monkeypatch, capsys):
    from motionspec.cli import main

    monkeypatch.setenv("VISFUNC_ACTION_DB", str(tmp_path / "receipts.sqlite"))
    monkeypatch.setattr(tc, "probe", lambda *a, **k: pytest.fail("unexpected HTTP fallback"))
    config = tmp_path / "config.json"
    cmd = ["connect", "tianshu", "--config-path", str(config)]
    assert main([*cmd, "--stdio", "--allow-window", "Demo", "--no-images"]) == 0
    capsys.readouterr()
    assert main([*cmd, "--check"]) == 0
    output = capsys.readouterr().out
    assert "stdio: OK" in output and "click_element" in output and "screenshot" not in output
    entry = tc.load_config(config)["mcp"]["servers"]["visfunc"]
    failed = tc.probe_stdio({**entry, "command": str(tmp_path / "missing-python")})
    assert not failed["ok"] and failed["error"]


def test_connect_reenables_an_unchanged_entry_and_hides_dry_run_token(tmp_path, capsys):
    from motionspec.cli import main

    config = tmp_path / "config.json"
    entry = tc.build_entry(token="preview-secret")
    config.write_text(json.dumps({"mcp": {"enabled": False, "servers": {"visfunc": entry}}}))
    assert tc.install_entry(config, entry)["changed"]
    assert tc.load_config(config)["mcp"]["enabled"] is True
    saved = config.read_bytes()
    assert main(["connect", "tianshu", "--config-path", str(config), "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "[redacted]" in preview and "preview-secret" not in preview and config.read_bytes() == saved


def test_check_requires_the_screen_endpoint_and_its_tools():
    with pytest.raises(ValueError, match="visfunc-screen"):
        tc._check_identity({"id": 1, "result": {"serverInfo": {"name": "another-server"}}})
    with pytest.raises(ValueError, match="screen tools"):
        tc._tool_report("stdio", {"name": "visfunc-screen"}, {"id": 2, "result": {"tools": []}})
