"""One-click Tianshu integration using the portable Windows runtime.

Run Connect-Tianshu.cmd (double-click) to register the screen MCP server in Tianshu's
config, start it detached and verify the real MCP handshake. Pass --check, --stop or
--remove to manage it later. The package's allowed-windows.txt rules apply when starting.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    os.environ.setdefault("VISFUNC_ACTION_DB", str(data / "action-receipts.sqlite3"))
    os.environ.setdefault("VISFUNC_MCP_TOKEN_FILE", str(data / "mcp-token"))
    os.environ.setdefault("VISFUNC_MCP_PID_FILE", str(data / "mcp-server.pid"))
    # The embeddable runtime's python312._pth does not add the script directory to
    # sys.path, so sibling modules like launch.py must be made importable explicitly.
    sys.path.insert(0, str(ROOT))
    from launch import allow_rules

    from motionspec.cli import main as motionspec_main

    argv = sys.argv[1:]
    command = ["connect", "tianshu", *(argv or ["--start"])]
    if not argv or "--start" in argv:
        rules_file = ROOT / "allowed-windows.txt"
        if rules_file.exists():
            for rule in allow_rules(rules_file):
                command += ["--allow-window", rule]
    return motionspec_main(command)


if __name__ == "__main__":
    sys.exit(main())
