"""Bounded decode lookahead must preserve ordered pixels, failures and release semantics."""

import threading

import cv2
import numpy as np
import pytest
from motionspec.frames import FrameSource, InvalidTimestamps, _one_ahead


def test_prefetch_is_one_frame_and_uses_one_owner_even_on_early_close():
    calls = []
    ready = threading.Event()
    closed = threading.Event()

    def raw():
        try:
            for i in range(10):
                calls.append(threading.get_ident())
                if i == 1:
                    ready.set()
                yield i
        finally:
            calls.append(threading.get_ident())
            closed.set()

    stream = _one_ahead(raw())
    assert next(stream) == 0
    assert ready.wait(5)
    stream.close()
    assert closed.is_set()
    assert len(calls) == 3 and len(set(calls)) == 1 and calls[0] != threading.get_ident()


def test_prefetch_propagates_original_exception_and_releases_capture():
    finished = []

    def raw():
        try:
            yield 0
            raise InvalidTimestamps("bad PTS")
        finally:
            finished.append(True)

    it = _one_ahead(raw())
    assert next(it) == 0
    with pytest.raises(InvalidTimestamps, match="bad PTS"):
        next(it)
    assert finished == [True]


def test_prefetch_without_threads_uses_sync_iterator(monkeypatch):
    def blocked(*args, **kwargs):
        raise RuntimeError("no threads")

    monkeypatch.setattr("motionspec.frames.ThreadPoolExecutor.submit", blocked)
    assert list(_one_ahead(i for i in range(4))) == [0, 1, 2, 3]


def test_large_video_decode_matches_serial_pixels_and_clock(tmp_path):
    path = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    if not writer.isOpened():
        pytest.skip("MJPG encoder unavailable")
    try:
        for i in range(15):
            frame = np.full((720, 1280, 3), 35, np.uint8)
            frame[200:400, 90 + i * 15 : 310 + i * 15] = (60, 201, 107)
            writer.write(frame)
    finally:
        writer.release()
    timed = dict(max_dim=480, start_ms=99, end_ms=402)
    a, b = FrameSource(path, **timed), FrameSource(path, prefetch=False, **timed)
    cap = cv2.VideoCapture(str(path))
    try:
        assert a.prefetch == (cap.getBackendName() == "FFMPEG")
    finally:
        cap.release()
    assert not b.prefetch
    for x, y in zip(a, b, strict=True):
        assert x[:2] == y[:2]
        np.testing.assert_array_equal(x[2], y[2])
    assert not FrameSource([frame, frame]).prefetch
