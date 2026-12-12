"""CLI bindings for screen observation, desktop MCP and client setup."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack, closing
from pathlib import Path


def register_desktop(sub) -> None:
    parser = sub.add_parser("settle", help="wait until the screen (or a recording) stops changing")
    st_source = parser.add_mutually_exclusive_group(required=True)
    st_source.add_argument(
        "source", nargs="?", help="video file or frame directory recorded after an action"
    )
    st_source.add_argument("--screen", action="store_true", help="capture the live screen")
    parser.add_argument(
        "--region",
        nargs=4,
        type=int,
        metavar=("L", "T", "R", "B"),
        help="screen area to capture, in physical pixels",
    )
    parser.add_argument("--fps", type=float, help="frame rate of a frame directory")
    parser.add_argument("--max-fps", type=float, default=30.0, help="screen capture rate limit")
    parser.add_argument(
        "--quiet-ms", type=float, default=200.0, help="stillness required after the last change"
    )
    parser.add_argument(
        "--expect-ms",
        type=float,
        default=1000.0,
        help="report 'unchanged' if nothing changes within this time",
    )
    parser.add_argument("--timeout-ms", type=float, default=10_000.0)
    parser.add_argument(
        "--ambient-ms",
        type=float,
        default=3000.0,
        help="ignore areas that keep changing this long (video, caret); 0 waits for everything",
    )
    parser.add_argument(
        "--ignore",
        nargs=4,
        type=int,
        action="append",
        default=[],
        metavar=("L", "T", "R", "B"),
        help="area to exclude, such as a clock; repeatable",
    )
    parser.add_argument(
        "--read-text", action="store_true", help="also read the text inside the changed regions"
    )
    parser.add_argument("--save-frame", type=Path, help="write the final frame as PNG")
    parser.set_defaults(handler=_run_settle, command_parser=parser)

    parser = sub.add_parser(
        "screen-text", help="read all text on a screenshot with boxes and click points"
    )
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--region",
        nargs=4,
        type=int,
        action="append",
        metavar=("L", "T", "R", "B"),
        help="read only this area; repeatable",
    )
    parser.set_defaults(handler=_run_screen_text, command_parser=parser)

    parser = sub.add_parser("agent-mcp", help="serve screen tools for agents over MCP (stdio)")
    parser.add_argument("--max-fps", type=float, default=60.0, help="screen capture rate limit")
    parser.add_argument(
        "--history-seconds",
        type=float,
        default=20.0,
        help="sample window changes between calls for up to 60 s; 0 disables",
    )
    parser.add_argument(
        "--http",
        metavar="HOST:PORT",
        help="serve Streamable HTTP at http://HOST:PORT/mcp instead of stdio",
    )
    parser.add_argument(
        "--allow-window",
        action="append",
        default=[],
        metavar="TITLE",
        help="enable click/text tools in windows titled with TITLE; "
        "'TITLE | program.exe' also requires that program; repeatable",
    )
    parser.add_argument(
        "--destructive-label",
        action="append",
        metavar="LABEL",
        help="replace the default sensitive click labels; repeat for each label",
    )
    parser.add_argument(
        "--no-destructive-confirmation",
        action="store_true",
        help="disable the sensitive and unidentified click confirmation policy",
    )
    parser.add_argument(
        "--no-post-check",
        action="store_true",
        help="omit target-region verification from click receipts",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="omit the screenshot tool (for clients that pass images as text)",
    )
    parser.add_argument(
        "--max-wait-ms",
        type=float,
        help="cap waits per call; defaults to 8000 over HTTP for 10 s client timeouts",
    )
    parser.add_argument("--log-file", help="append one JSON line per tool call (rotates at 5 MB)")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="HTTP worker threads; calls on one window still run one at a time",
    )
    parser.add_argument(
        "--insecure-no-token",
        action="store_true",
        help="serve HTTP without VISFUNC_MCP_TOKEN (any local program may then "
        "read the screen and act on allowed windows)",
    )
    parser.add_argument(
        "--token-file",
        metavar="PATH",
        help="read the HTTP bearer token from this file when VISFUNC_MCP_TOKEN "
        "is unset; 'motionspec connect tianshu' writes one by default",
    )
    parser.set_defaults(handler=_run_agent_mcp, command_parser=parser)

    parser = sub.add_parser("connect", help="one-click setup of an agent client (tianshu)")
    parser.add_argument("client", choices=["tianshu"])
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="register a stdio server (Tianshu spawns agent-mcp itself) instead of HTTP",
    )
    parser.add_argument(
        "--url", metavar="URL", help="HTTP endpoint (default http://127.0.0.1:8765/mcp)"
    )
    parser.add_argument(
        "--token", help="bearer token; default: reuse the stored one, else generate"
    )
    parser.add_argument(
        "--token-file",
        metavar="PATH",
        help="where to keep the HTTP token (default: VisFunc state dir)",
    )
    parser.add_argument(
        "--allow-window",
        action="append",
        default=[],
        metavar="TITLE",
        help="windows the server may act on; repeatable",
    )
    parser.add_argument(
        "--no-images", action="store_true", help="omit the screenshot tool (for text-only clients)"
    )
    parser.add_argument(
        "--config-path",
        metavar="PATH",
        help="Tianshu config.json (default: resolved the way Tianshu itself does)",
    )
    parser.add_argument("--server-id", default="visfunc", help="server name in Tianshu's config")
    parser.add_argument("--dry-run", action="store_true", help="print the entry without writing")
    parser.add_argument(
        "--check",
        action="store_true",
        help="audit the stored entry, then probe the running server and list its tools",
    )
    parser.add_argument(
        "--remove", action="store_true", help="remove the server entry from Tianshu's config"
    )
    parser.add_argument(
        "--start",
        action="store_true",
        help="HTTP mode: also launch the server detached and wait until it answers",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="stop the server recorded by --start (identity-checked unless --force)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="with --stop: kill the recorded pid even if it does not confirm as visfunc-screen",
    )
    parser.add_argument(
        "--pid-file",
        metavar="PATH",
        help="server pid file (default: VisFunc state dir, VISFUNC_MCP_PID_FILE overrides)",
    )
    parser.set_defaults(handler=_run_connect, command_parser=parser)


def _run_settle(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .frames import FrameSource, write_image
    from .settle import capture_screen, watch

    try:
        if args.region and not args.screen:
            raise ValueError(
                "--region applies to --screen; use --ignore to exclude parts of a recording"
            )
        reader = None
        if args.read_text:  # Load OCR before watching so the wait is not delayed afterwards.
            from svsg.recognition.screen_text import ScreenTextReader

            reader = ScreenTextReader()
        with ExitStack() as stack:
            if args.screen:
                area = tuple(args.region) if args.region else None
                frames = stack.enter_context(closing(capture_screen(area, max_fps=args.max_fps)))
            else:
                source = FrameSource(args.source, fps=args.fps)
                raw = stack.enter_context(closing(source.selected_raw()))
                frames = ((t_ms, frame) for _, t_ms, frame in raw)
            result, last = watch(
                frames,
                quiet_ms=args.quiet_ms,
                expect_change_ms=args.expect_ms,
                timeout_ms=args.timeout_ms,
                ambient_ms=args.ambient_ms,
                ignore=[tuple(b) for b in args.ignore],
            )
        if reader is not None:
            from svsg.recognition.screen_text import lines_touching, widen_regions

            regions = [r["bbox_px"] for r in result["changed_regions"]]
            result["text"] = None
            if regions:
                text = reader.read(last, widen_regions(regions, last.shape[1]))
                text["lines"] = lines_touching(text, regions)
                result["text"] = text
        if args.save_frame is not None:
            write_image(args.save_frame, last)
            result["frame_path"] = str(args.save_frame)
    except ImportError as exc:
        parser.exit(2, f"install svsg[overlays] to read text: {exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"motionspec settle: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["state"] in ("settled", "unchanged") else 1


def _run_screen_text(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        from svsg.recognition.screen_text import ScreenTextReader

        result = ScreenTextReader().read(args.image, args.region)
    except ImportError as exc:
        parser.exit(2, f"install svsg[overlays] to read text: {exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"motionspec screen-text: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


def _run_agent_mcp(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import os

    from .agent import ScreenAgent, serve_http, serve_mcp

    max_wait = args.max_wait_ms
    if max_wait is None and args.http:
        max_wait = 8000.0
    agent = ScreenAgent(
        max_fps=args.max_fps,
        allowed_windows=args.allow_window,
        max_wait_ms=max_wait,
        images=not args.no_images,
        history_seconds=args.history_seconds,
        destructive_labels=args.destructive_label,
        confirm_sensitive_clicks=not args.no_destructive_confirmation,
        post_check=not args.no_post_check,
    )
    if args.http:
        host, _, port = args.http.rpartition(":")
        if (
            not host
            or not port.isascii()
            or not port.isdigit()
            or len(port) > 5
            or int(port) > 65535
        ):
            parser.exit(2, "motionspec agent-mcp: --http needs HOST:PORT\n")
        from .tianshu_connect import default_token_path, read_token_file

        token = os.environ.get("VISFUNC_MCP_TOKEN", "").strip()
        if not token and args.token_file:
            try:
                token = read_token_file(args.token_file)
            except OSError as exc:
                parser.exit(2, f"motionspec agent-mcp: cannot read --token-file: {exc}\n")
        if not token:
            stored = default_token_path()
            if stored.exists():
                try:
                    token = read_token_file(stored)
                except OSError:
                    token = ""
        if not token and not args.insecure_no_token:
            parser.exit(
                2,
                "motionspec agent-mcp: set VISFUNC_MCP_TOKEN (or --token-file, or run "
                "'motionspec connect tianshu' to create one) so that only clients "
                "holding it can read the screen or act; pass --insecure-no-token "
                "to serve without one\n",
            )
        serve_http(
            agent, host, int(port), token=token, workers=args.workers, log_file=args.log_file
        )
    else:
        serve_mcp(agent, log_file=args.log_file)
    return 0


def _run_connect(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from . import tianshu_connect as tc

    modes = sum((args.stop, args.remove, args.check))
    if modes > 1 or (modes and (args.dry_run or args.start)):
        parser.error("--stop, --remove and --check conflict with each other, --dry-run and --start")
    if args.force and not args.stop:
        parser.error("--force requires --stop")
    config_path = Path(args.config_path) if args.config_path else tc.resolve_config_path()
    if args.stop:
        result = tc.stop_server(args.pid_file, force=args.force)
        if result["ok"]:
            if result.get("stale"):
                print(f"stale pid file cleaned (pid {result['pid']} was not running)")
            else:
                print(f"server {result['pid']} stopped")
            return 0
        print(f"stop failed: {result['error']}")
        return 1
    if args.remove:
        try:
            result = tc.remove_entry(config_path, server_id=args.server_id)
        except (ValueError, OSError) as exc:
            parser.exit(2, f"motionspec connect: {exc}\n")
        state = "removed" if result["removed"] else "not present"
        print(f"{config_path}: server '{args.server_id}' {state}")
        return 0
    if args.check:
        try:
            return _check_connection(args, config_path)
        except (ValueError, OSError) as exc:
            parser.exit(2, f"motionspec connect: {exc}\n")
    return _install_connection(args, parser, config_path)


def _check_connection(args: argparse.Namespace, config_path: Path) -> int:
    from . import tianshu_connect as tc

    config = tc.load_config(config_path)
    entry = (config.get("mcp") or {}).get("servers", {}).get(args.server_id) or {}
    problems = tc.audit_entry(entry)
    if problems:
        for problem in problems:
            print(f"{config_path}: {problem}")
        return 1
    if entry.get("command") and not args.url:
        result = tc.probe_stdio(entry)
    else:
        url = args.url or entry.get("url") or tc.DEFAULT_URL
        _, token = _connection_token(args, config)
        result = tc.probe(url, token)
    if result["ok"]:
        actions = (
            "enabled"
            if result["actions_enabled"]
            else "disabled (start the server with --allow-window to enable clicks)"
        )
        print(f"{result['url']}: OK - {len(result['tools'])} tools, actions {actions}")
        print("tools: " + ", ".join(result["tools"]))
        return 0
    status = f"HTTP {result['status']} " if result.get("status") else ""
    print(f"{result['url']}: FAILED - {status}{result.get('error')}")
    if result.get("hint"):
        print(result["hint"])
    return 1


def _install_connection(
    args: argparse.Namespace, parser: argparse.ArgumentParser, config_path: Path
) -> int:
    from . import tianshu_connect as tc

    if args.start and args.stdio:
        parser.exit(
            2, "motionspec connect: --start applies to HTTP; Tianshu spawns stdio servers itself\n"
        )
    token = None
    token_path = None
    try:
        config = tc.load_config(config_path)
        if args.stdio:
            entry = tc.build_entry(
                command=sys.executable, allow_windows=args.allow_window, no_images=args.no_images
            )
        else:
            token_path, token = _connection_token(args, config)
            if token_path.resolve() == config_path.resolve() or (
                token_path.exists() and config_path.exists() and token_path.samefile(config_path)
            ):
                raise ValueError("--token-file and --config-path must refer to separate files")
            if not token:
                token = tc.make_token()
            entry = tc.build_entry(url=args.url or tc.DEFAULT_URL, token=token)
        if args.dry_run:
            print(f"would write {config_path} (server id '{args.server_id}'):")
            preview = (
                {**entry, "headers": {"Authorization": "Bearer [redacted]"}} if token else entry
            )
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return 0
        result = tc.install_entry(config_path, entry, server_id=args.server_id)
        if token_path is not None:
            tc.write_token_file(token_path, token)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"motionspec connect: {exc}\n")
    print(f"Tianshu config: {result['path']}")
    state = "written" if result["changed"] else "already up to date"
    backup = f" (backup: {result['backup']})" if result["backup"] else ""
    print(f"server '{args.server_id}' {state}{backup}")
    if args.start:
        started = tc.start_server(
            args.url or tc.DEFAULT_URL,
            token_file=token_path,
            allow_windows=args.allow_window,
            no_images=args.no_images,
            pid_path=args.pid_file,
        )
        if not started["ok"]:
            print(f"server start FAILED: {started.get('error')}")
            return 1
        note = " (already running)" if started.get("already_running") else ""
        actions = "enabled" if started["actions_enabled"] else "disabled"
        pid_note = f"pid {started['pid']}" if started.get("pid") else "pid not recorded"
        print(f"server running{note}: {pid_note}, {len(started['tools'])} tools, actions {actions}")
        if started.get("log"):
            print(f"log: {started['log']}")
        print("In Tianshu run /mcp and approve 'visfunc' on first connect.")
        print(
            "Verify: motionspec connect tianshu --check   Stop: motionspec connect tianshu --stop"
        )
        return 0
    if args.stdio:
        print("Restart Tianshu, then run /mcp and approve the server on first connect.")
    else:
        print(f"Token file: {token_path}")
        print("Start the screen server (or rerun with --start to launch it here):")
        print(
            "  "
            + tc.server_command(
                args.url or tc.DEFAULT_URL,
                token_file=token_path,
                allow_windows=args.allow_window,
                no_images=args.no_images,
            )
        )
        print("Then in Tianshu run /mcp and approve 'visfunc' on first connect.")
        print("Verify anytime: motionspec connect tianshu --check")
    return 0


def _connection_token(args: argparse.Namespace, config: dict) -> tuple[Path, str | None]:
    from . import tianshu_connect as tc

    path = Path(args.token_file) if args.token_file else tc.default_token_path()
    token = args.token or tc.existing_token(config, args.server_id)
    if not token and path.exists():
        token = tc.read_token_file(path)
    return path, token
