import codecs
import json
from pathlib import Path
import sys

import pytest

from deployment.windows import connect_harnesses as hosts
from deployment.windows import connect_profile_harnesses as special


def test_jsonc_merge_preserves_source_and_is_repeatable():
    raw = codecs.BOM_UTF8 + b'{\r\n// profiles\r\n"mcp":{"servers":{"other":"https://host/x,}",},},}'
    entry = {"command": "C:\\App Dir\\python.exe", "args": ["-I"]}
    keys = ("mcp", "servers", "visfunc")
    updated = hosts.merge_entry(raw, keys, entry)
    data = json.loads(hosts.jsonc(updated.decode("utf-8-sig")))
    assert data["mcp"]["servers"] == {"other": "https://host/x,}", "visfunc": entry}
    added = ('"visfunc": ' + json.dumps(entry) + ', ').encode()
    assert updated.replace(added, b"", 1) == raw
    assert hosts.merge_entry(updated, keys, entry) == updated


@pytest.mark.parametrize("raw", [b'{"mcp":null}', b'{"mcp":{},"mcp":{}}',
                                  b'{"mcp":{"visfunc":{"command":"different"}}}'])
def test_conflict_leaves_profile_intact(tmp_path, raw):
    path = tmp_path / "settings.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        hosts.install(hosts.Profile(path, ("mcp",)), {"command": "python"})
    assert path.read_bytes() == raw


@pytest.mark.parametrize("name", list(hosts.profiles(Path("home"), Path("roaming"))))
def test_saved_command_roundtrips(tmp_path, name):
    profile = hosts.profiles(tmp_path / "home", tmp_path / "roaming")[name]
    cmd = hosts.server_command(sys.executable, ["My Window"])
    entry = hosts.server_entry(profile.style, cmd)
    assert hosts.install(profile, entry)
    assert not hosts.install(profile, entry)
    recorded = hosts.registered_command(profile)
    assert Path(recorded[0]) == Path(cmd[0])
    assert recorded[1:] == cmd[1:]


def test_disabled_registration_is_rejected(tmp_path):
    profile = hosts.Profile(tmp_path / "mcp.json")
    hosts.install(profile, {"disabled": True, "command": "python", "args": []})
    with pytest.raises(ValueError, match="disabled"):
        hosts.registered_command(profile)


@pytest.mark.parametrize("target", ["cherry", "docker-agent", "mcporter", "deepseek"])
def test_native_profiles_are_repeatable_and_preserve_conflicts(tmp_path, target):
    if target == "deepseek":
        pytest.importorskip("yaml")
    cmd = hosts.server_command(sys.executable, [])
    path = tmp_path / "profile"
    if target == "deepseek":
        path.write_bytes(b"# user plugins\n- id: original\n  name: original\n")
    assert special.prepare(target, path, cmd) == cmd
    original = path.read_bytes()
    assert special.prepare(target, path, cmd) == cmd
    assert path.read_bytes() == original
    if target == "deepseek":
        assert original.startswith(b"# user plugins\n- id: original")
    with pytest.raises(ValueError):
        special.prepare(target, path, [*cmd, "--allow-window", "different"])
    assert path.read_bytes() == original
