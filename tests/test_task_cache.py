"""Task-scoped pixel reuse and stable prompt prefixes for follow-up questions."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from svsg.contracts.image_functions import PixelQuery
from svsg.image_functions.compiler import FunctionImageCompiler
from svsg.l1_compiler.compiler import ImageMeta
from svsg.l3_orchestrator import build_context
from svsg.video_functions import VideoRuntime, bridge

FIXTURE = Path(__file__).resolve().parents[1] / "packages/query-sdk/test/data/video"
FRAME_BYTES = 16 * 12 * 4


def test_questions_and_probes_do_not_break_the_shared_geometry_prefix():
    with BytesIO() as stream, Image.new("RGB", (8, 8), "red") as image:
        image.putpixel((3, 4), (1, 2, 3))
        image.save(stream, "PNG")
        data = stream.getvalue()
    meta = ImageMeta(image_id="cache-test", width=8, height=8)

    def context(question, x, feedback=None):
        probe = PixelQuery(id="sample", op="pixel_rgba", x=x, y=4)
        ir = FunctionImageCompiler().compile(data, meta, queries=[probe])
        return build_context(question, ir, corrective_feedback=feedback)

    a = context("First?", 3)
    b = context("Second?", 3)
    c = context("Third?", 5)
    retry = context("First?", 3, [{"reason": "wrong_color"}])
    assert a.rsplit('"query":', 1)[0] == b.rsplit('"query":', 1)[0]
    geometry, probes = a.split('"measurements":')
    assert '"regions":' in geometry and c.startswith(geometry)
    assert "#010203FF" in probes and "#FF0000FF" in c
    assert retry.startswith(a[:-1])
    assert json.loads(b)["query"] == "Second?"
    assert "corrective_feedback" not in a and "wrong_color" in retry
    assert "\n" not in a


def test_repeat_difference_and_lru_eviction(monkeypatch):
    runtime = VideoRuntime.load(FIXTURE / "functions.json", max_cache_bytes=2 * FRAME_BYTES)
    reads = []
    original = bridge.read_artifact

    def read(root, name):
        reads.append(name)
        return original(root, name)

    monkeypatch.setattr(bridge, "read_artifact", read)
    for _ in range(6):
        assert runtime.delta_pixel(10, 11, 4, 5) == (40, 0, -25, 0)
    assert len(reads) == 2
    assert runtime.cache_info() == dict(
        hits=10, misses=2, entries=2, capacity=2, pixel_bytes=2 * FRAME_BYTES
    )
    for frame in (10, 16, 10, 11):
        runtime.raster(frame)
    assert len(reads) == 4 and reads[-1] == reads[1]
    runtime.clear_cache()
    assert runtime.cache_info() == dict(hits=0, misses=0, capacity=2, entries=0, pixel_bytes=0)
    runtime.raster(10)
    assert len(reads) == 5


def test_duplicate_queries_share_success_but_never_cache_a_failed_load(monkeypatch):
    runtime = VideoRuntime.load(FIXTURE / "functions.json")
    original = bridge.read_artifact
    attempts = []

    def read(root, name):
        attempts.append(name)
        return b"corrupt" if len(attempts) == 1 else original(root, name)

    monkeypatch.setattr(bridge, "read_artifact", read)
    with pytest.raises(ValueError, match="hash mismatch"):
        runtime.raster(10)
    assert runtime.cache_info()["entries"] == 0
    with ThreadPoolExecutor(6) as pool:
        values = list(pool.map(runtime.raster, [10, 11] * 9))
    assert len(attempts) == 3 and runtime.cache_info()["hits"] == 16
    assert all(value is values[i % 2] for i, value in enumerate(values))
    another = VideoRuntime(runtime.bundle, FIXTURE)
    assert another.raster(10) is not values[0]
    assert len(attempts) == 4


@pytest.mark.parametrize("budget", [0, FRAME_BYTES - 1])
def test_zero_or_insufficient_budget_does_not_retain_frames(budget):
    rt = VideoRuntime.load(FIXTURE / "functions.json", max_cache_bytes=budget)
    assert rt.raster(10) is not rt.raster(10)
    assert rt.cache_info() == dict(hits=0, misses=2, entries=0, capacity=0, pixel_bytes=0)


@pytest.mark.parametrize("budget", [-1, True, 1.5, 64 * 1024 * 1024 + 1])
def test_invalid_cache_budget_rejected(budget):
    with pytest.raises(ValueError, match="max_cache_bytes"):
        VideoRuntime.load(FIXTURE / "functions.json", max_cache_bytes=budget)
