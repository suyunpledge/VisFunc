"""CLI-owned capture sessions release resources even on short waits."""

import pytest
from motionspec import frames, settle
from motionspec.cli import main


@pytest.mark.parametrize("screen", [True, False])
@pytest.mark.parametrize("fails", [True, False])
def test_settle_closes_capture_before_returning(monkeypatch, screen, fails, capsys):
    closed = []

    def source(*args, **kwargs):
        try:
            while True:
                yield (0.0, None) if screen else (0, 0.0, None)
        finally:
            closed.append(True)

    def watch(stream, **options):
        assert next(stream) == (0.0, None)
        if fails:
            raise ValueError("frame unavailable")
        return {"state": "settled"}, None

    monkeypatch.setattr(settle, "capture_screen", source)
    monkeypatch.setattr(settle, "watch", watch)
    monkeypatch.setattr(frames.FrameSource, "__init__", lambda self, *a, **kw: None)
    monkeypatch.setattr(frames.FrameSource, "selected_raw", source)
    argv = ["settle", "--screen" if screen else "local"]
    if fails:
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert "frame unavailable" in capsys.readouterr().err
    else:
        assert main(argv) == 0
    assert closed == [True]


@pytest.mark.parametrize("port", ["65536", "-1", "", "oops"])
def test_invalid_http_port_does_not_start_an_agent(port, monkeypatch):
    monkeypatch.setattr("motionspec.agent.serve_http", lambda *_a, **_kw: pytest.fail("started"))
    with pytest.raises(SystemExit) as exc:
        main(["agent-mcp", "--http", f"127.0.0.1:{port}"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "flags",
    [
        ["--dry-run", "--remove"],
        ["--dry-run", "--stop"],
        ["--start", "--remove"],
        ["--stop", "--check"],
        ["--check", "--dry-run"],
        ["--force"],
    ],
)
def test_connect_invalid_modes_never_write_or_launch(tmp_path, monkeypatch, flags):
    from motionspec import tianshu_connect as tc

    def unexpected(*args, **kwargs):
        pytest.fail("invalid flags reached the connector")

    for name in ("remove_entry", "install_entry", "start_server", "stop_server", "load_config"):
        monkeypatch.setattr(tc, name, unexpected)
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["connect", "tianshu", "--config-path", str(config), *flags])
    assert exc.value.code == 2
    assert config.read_text("utf-8") == "{}"


def test_config_and_token_may_not_overwrite_each_other(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["connect", "tianshu", "--config-path", str(config), "--token-file", str(config)])
    assert exc.value.code == 2
    assert config.read_text("utf-8") == "{}"
