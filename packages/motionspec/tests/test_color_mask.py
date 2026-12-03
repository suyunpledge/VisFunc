"""Check production dispatch, scan candidates and screen receipts against the NumPy path."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from motionspec import color_mask, segment, settle
from motionspec.frames import FrameSource


@pytest.fixture(autouse=True)
def reset_loader():
    color_mask._kernel.cache_clear()
    yield
    color_mask._kernel.cache_clear()


@pytest.fixture(scope="module")
def native_library(tmp_path_factory):
    source = Path(color_mask.__file__).parent / "native"
    if not shutil.which("cmake"):
        pytest.skip("building the optional mask parity fixture requires CMake")
    if sys.platform != "win32" and not any(shutil.which(c) for c in ("c++", "clang++", "g++")):
        pytest.skip("building the optional mask parity fixture requires C++")
    build = tmp_path_factory.mktemp("mask-build")
    # MinGW outside a VS developer shell needs an explicit generator and compiler on Windows.
    args = []
    if sys.platform == "win32" and shutil.which("g++") and shutil.which("ninja"):
        args = ["-G", "Ninja", "-DCMAKE_CXX_COMPILER=g++"]
    configure = subprocess.run(
        ["cmake", "-S", str(source), "-B", str(build), *args, "-DCMAKE_BUILD_TYPE=Release"],
        capture_output=True,
        text=True,
    )
    diagnostic = configure.stdout + configure.stderr
    if configure.returncode and any(
        message in diagnostic
        for message in (
            "No CMAKE_CXX_COMPILER could be found",
            "could not find any instance of Visual Studio",
            "CMAKE_MAKE_PROGRAM is not set",
        )
    ):
        pytest.skip("no C++ build toolchain for optional kernel tests")
    assert configure.returncode == 0, diagnostic
    subprocess.run(["cmake", "--build", str(build), "--config", "Release"], check=True)
    dest = build / "installed"
    subprocess.run(
        ["cmake", "--install", str(build), "--config", "Release", "--prefix", str(dest)], check=True
    )
    return next(p for p in dest.iterdir() if p.suffix in (".so", ".dll", ".dylib"))


def select(monkeypatch, library, expected):
    monkeypatch.setenv("MOTIONSPEC_MASK_LIBRARY", str(library))
    color_mask._kernel.cache_clear()
    assert color_mask.backend_name() == expected


def scan_and_settle_outputs():
    frames = []
    for i in range(72):
        frame = np.zeros((81, 135, 3), np.uint8)
        frame[4:18, 4:18, 0] = 255 * (i % 2)
        x = 15 + 3 * min(23, max(0, i - 10))
        frame[39:66, x : x + 22, 2] = 220
        frames.append(frame)
    scan = asdict(segment.scan(FrameSource(frames, fps=60), ambient_ms=220))
    if scan["ambient_cells"] is not None:
        scan["ambient_cells"] = scan["ambient_cells"].tolist()
    watch = settle.SettleWatcher(quiet_ms=100, expect_change_ms=500, ambient_ms=220)
    decisions = []
    for i, frame in enumerate(frames):
        if watch.push(frame, i * 1000 / 60):
            decisions.append((i, watch.result()))
            watch.rearm()
    return scan, decisions, watch.result()


@pytest.mark.parametrize("error", ["missing", "corrupt", "missing_symbol"])
def test_unavailable_backend_is_cached_and_both_paths_fall_back(monkeypatch, tmp_path, error):
    select(monkeypatch, "off", "numpy")
    expected = scan_and_settle_outputs()
    target = tmp_path / "unavailable.dll"
    if error == "corrupt":
        target.write_bytes(b"not a shared library")
    load = ctypes.CDLL
    attempts = []

    def counted(path):
        attempts.append(path)
        return object() if error == "missing_symbol" else load(path)

    monkeypatch.setattr(ctypes, "CDLL", counted)
    select(monkeypatch, target, "numpy")
    assert scan_and_settle_outputs() == expected
    assert attempts == [str(target)]


def test_compiled_kernel_matches_both_production_paths(monkeypatch, native_library):
    select(monkeypatch, "off", "numpy")
    expected = scan_and_settle_outputs()
    scan, decisions, _ = expected
    assert scan["candidates"] and scan["ambient"]
    assert any(r["state"] == "settled" and r["changed_regions"] for _, r in decisions)
    select(monkeypatch, native_library, "cpp")

    def unexpected_fallback(*args):
        pytest.fail("packed production frames must reach the compiled kernel")

    monkeypatch.setattr(color_mask, "numpy_mask", unexpected_fallback)
    assert scan_and_settle_outputs() == expected


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_fallback_matches_pixelwise_strict_threshold(monkeypatch, channels):
    select(monkeypatch, "off", "numpy")
    for dtype in (np.uint8, np.uint16, np.float32):
        a = np.full((5, 17, channels), 30, dtype)
        b = a.copy()
        for c in range(min(channels, 3)):
            b[:, 2 * c, c] -= 12
            b[:, 2 * c + 1, c] += 13
        if channels == 4:
            b[:, :, 3] = 255
        for roi in (np.s_[1:-1, 1:-1], np.s_[::-1, ::2]):
            first, second = a[roi], b[roi]
            delta = np.abs(first.astype(float) - second.astype(float))[:, :, :3].max(axis=2)
            for threshold in (-1, 0, 11.5, np.uint8(12), 13, 255, 256):
                mask = color_mask.changed_mask(first, second, threshold)
                np.testing.assert_array_equal(mask, (delta > threshold).astype(np.uint8))
                assert mask.dtype == np.uint8 and mask.flags.writeable


def test_strides_thresholds_and_layout_fallback(monkeypatch, native_library):
    select(monkeypatch, native_library, "cpp")
    rng = np.random.default_rng(108)
    for c in (1, 3, 4):
        a = rng.integers(0, 256, (19, 43, c), dtype=np.uint8)
        b = a.copy()
        b[:, :, -1] ^= 255
        for layout in (np.s_[:, 2:-2], np.s_[::-1, 2:-2], np.s_[:, ::2]):
            for threshold in (0, 12, np.uint8(254), 255, -1, 11.5):
                got = color_mask.changed_mask(a[layout], b[layout], threshold)
                expected = color_mask.numpy_mask(a[layout], b[layout], threshold)
                np.testing.assert_array_equal(got, expected)
                assert got.dtype == np.uint8 and got.flags.writeable
