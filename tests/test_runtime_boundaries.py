"""Executable package boundaries. Include deferred imports to catch latent cycles."""

import ast
import subprocess
import sys
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOTION = ROOT / "packages" / "motionspec"


def local_dependencies(path, package):
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and not node.module:
                yield from (alias.name for alias in node.names)
            elif node.level == 1:
                yield node.module
            elif not node.level and (node.module or "").startswith(package + "."):
                yield node.module.removeprefix(package + ".")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(package + "."):
                    yield alias.name.removeprefix(package + ".")


def test_motion_encoders_form_an_acyclic_graph():
    package = ROOT / "svsg" / "image_functions"
    graph = {
        path.stem: set(local_dependencies(path, "svsg.image_functions"))
        for path in package.glob("*.py")
    }
    # Raises CycleError with the module path, including cycles hidden by local imports.
    TopologicalSorter(graph).prepare()


def test_mcp_layers_do_not_depend_on_the_desktop_implementation():
    sources = MOTION / "motionspec"
    for name, excluded in {
        "mcp_tools": {"mcp_server", "mcp_transport", "agent"},
        "mcp_server": {"mcp_transport", "agent"},
        "mcp_transport": {"agent"},
    }.items():
        deps = set(local_dependencies(sources / f"{name}.py", "motionspec"))
        assert not deps.intersection(excluded), (name, deps.intersection(excluded))


def test_cli_help_and_dispatch_registration_without_video_or_desktop_imports():
    # A separate interpreter is essential. Pytest collection has already imported OpenCV.
    source = """
import sys
from typing import get_type_hints
sys.path.insert(0, sys.argv[1])
from motionspec.cli import build_parser
from motionspec import analyze
from motionspec.mcp_server import McpServer

assert callable(analyze) and get_type_hints(analyze)
parser = build_parser()
assert "analyze" in parser.format_help()
assert parser.parse_args(["demo"]).handler.__name__ == "_run_demo"
assert parser.parse_args(["agent-mcp"]).handler.__name__ == "_run_agent_mcp"
for name in ("cv2", "numpy", "motionspec.agent", "motionspec.motion", "svsg.api"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-I", "-c", source, str(MOTION)], check=True, timeout=30)
