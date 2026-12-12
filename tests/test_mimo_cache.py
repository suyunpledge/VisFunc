"""No online calls. Exercise routing with actual request bytes and fake MiMo usage."""

import hashlib
import io
import json
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import mimo_cache
from mimo_cache import MAX_AGE, LayoutHistory, Route, choose_route
from mimo_payg import Meter, encode_request
from surface_auto import freeze, plan
from surface_eval import PROMPT, payload
from surface_payg import dispatch

FLASH = "mimo-v2.6-flash"
PRO = "mimo-v2.6-pro"
KEYS = {"A": "example-account-one", "B": "example-account-two"}
MEDIA = [
    {"type": "text", "text": "128.3 ms"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,TESTIMAGE"}},
]
CASE = dict(id="1234567890ab", repeat=0, frames=12, design=dict(family="move", start=4, duration=8))
TEXT = {"after": "original measurement", "compact": "short"}
CLIPS = [(CASE, None, TEXT)]
COLD = dict(status=200, finish="stop", prompt=1024, cached=0, nanoyuan=1)
WARM = {**COLD, "cached": 896, "answer": "do not store this answer"}


@pytest.fixture
def fake(monkeypatch):
    sent = []

    class Fake:
        def open(self, request, timeout):
            data = json.loads(request.data)
            assert len(data["messages"]) == 1
            parts = data["messages"][0]["content"]
            sent.append((data["model"], parts))
            raw = {
                "model": data["model"],
                "usage": {
                    "prompt_tokens": 1024,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 640},
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"kind":"other","start_ms":130,"duration_ms":260}'},
                    }
                ],
            }
            response = io.BytesIO(json.dumps(raw).encode())
            response.status = 200
            return response

    monkeypatch.setattr("urllib.request.build_opener", lambda *_: Fake())
    monkeypatch.setattr("surface_payg.images", lambda *_: MEDIA)
    monkeypatch.setattr("surface_auto.images", lambda *_: MEDIA)
    return sent


def test_keyed_media_alias_and_privacy(tmp_path):
    path = tmp_path / "history.db"
    history = LayoutHistory(path)
    tag = history.tag(KEYS["A"], FLASH, MEDIA)
    assert history.choose(tag) == Route("prefix", "new_media")
    history.record(tag, "legacy", [WARM])
    restored = LayoutHistory(path)
    assert restored.choose(restored.tag(KEYS["A"], FLASH, list(MEDIA))).layout == "legacy"
    assert restored.choose(restored.tag(KEYS["B"], FLASH, MEDIA)).layout == "prefix"
    assert restored.choose(restored.tag(KEYS["A"], PRO, MEDIA)).layout == "prefix"
    assert restored.tag(KEYS["A"], FLASH, MEDIA[::-1]) != tag
    assert restored.tag(KEYS["A"], FLASH, [dict(type="text", text="0 ms"), MEDIA[1]]) != tag
    assert LayoutHistory(tmp_path / "other.db").tag(KEYS["A"], FLASH, MEDIA) != tag
    assert restored.tag(KEYS["A"], FLASH, []) is None
    on_disk = path.read_bytes()
    for value in [*KEYS.values(), WARM["answer"], "TESTIMAGE", MEDIA[0]["text"]]:
        assert value.encode() not in on_disk
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("select count(*) from media").fetchone() == (1,)


def test_history_expiration_future_and_failed_calls(tmp_path):
    now = [10000]
    history = LayoutHistory(tmp_path / "h", now=lambda: now[0])
    tag = history.tag(KEYS["B"], FLASH, MEDIA)
    history.record(tag, "legacy", [COLD])
    for bad in ({"status": 500}, {"finish": "length"}, {"cached": -1}, {"cached": 1025}):
        history.record(tag, "prefix", [{**WARM, **bad}])
    now[0] -= 1
    assert history.choose(tag) == Route("prefix", "expired")
    now[0] += MAX_AGE
    assert history.choose(tag).layout == "legacy"
    now[0] += 1
    assert history.choose(tag) == Route("prefix", "expired")


def test_groups_count_once_and_abandon_unproductive_legacy_route(tmp_path):
    history = LayoutHistory(tmp_path / "h")
    tag = history.tag(KEYS["A"], PRO, MEDIA)
    history.record(tag, "legacy", [COLD, COLD, COLD])
    legacy = history.choose(tag)
    assert legacy.layout == "legacy"
    assert choose_route(None, visual=False, media_route=legacy).layout == "prefix"
    assert choose_route("prefix", visual=True, media_route=legacy).reason == "fixed"
    history.record(tag, "legacy", [COLD, WARM])
    history.record(tag, "legacy", [COLD])
    assert history.choose(tag) == legacy
    history.record(tag, "legacy", [COLD])
    assert history.choose(tag) == Route("prefix", "cold_twice")
    history.record(tag, "prefix", [WARM])
    assert history.choose(tag) == Route("prefix", "recent_media")


def test_bounded_history_and_parallel_access(tmp_path, monkeypatch):
    monkeypatch.setattr(mimo_cache, "CAPACITY", 4)
    path = tmp_path / "h"

    def save(i):
        history = LayoutHistory(path, now=lambda: 124)
        tag = history.tag(str(i), PRO, MEDIA)
        history.record(tag, "legacy", [WARM])
        return tag

    with ThreadPoolExecutor(max_workers=4) as pool:
        tags = list(pool.map(save, range(12)))
    history = LayoutHistory(path, now=lambda: 125)
    assert sum(history.choose(t).layout == "legacy" for t in tags) == 4


def test_corrupt_optional_history_does_not_break_billing(tmp_path, fake):
    bad = tmp_path / "broken.db"
    bad.write_bytes(b"not SQLite")
    with pytest.warns(UserWarning, match="history unavailable"):
        history = LayoutHistory(bad)
    meter = Meter(tmp_path / "job.db", 1)
    rows = dispatch(CLIPS, KEYS, meter, ["frames"], history=history)
    assert all(r["layout"] == "prefix" and r["route"] == "no_history" for r in rows)
    assert len(fake) == meter.session()["sent"] == 2
    assert bad.read_bytes() == b"not SQLite"


def test_new_job_reuses_order_not_answer_and_replay_does_not_refresh(tmp_path, fake):
    now = [2000]
    history = LayoutHistory(tmp_path / "h", now=lambda: now[0])
    dispatch(CLIPS, KEYS, Meter(tmp_path / "old", 1), ["frames"], layout="legacy", history=history)
    new = [({**CASE, "id": "fedcba987654"}, None, {**TEXT, "after": "updated only"})]
    meter = Meter(tmp_path / "new", 1)
    arms = ["after", "frames", "frames_after", "frames_compact"]
    rows = dispatch(new, KEYS, meter, arms, history=history)
    assert len(fake) == 10 and meter.session()["sent"] == 8
    for r in rows:
        assert r["layout"] == ("legacy" if r["arm"] == "frames" else "prefix")
        if r["arm"] in ("frames_after", "frames_compact"):
            assert r["route"] == "new_combination"
        assert r["source"] == "provider"
    assert all(parts[0]["text"] == PROMPT for _, parts in fake if len(parts) == 2)
    assert sum(parts[-1].get("text") == PROMPT for _, parts in fake) == 4
    now[0] += MAX_AGE + 1
    restarted = Meter(meter.path, 1)
    saved = dispatch(new, KEYS, restarted, arms, history=history)
    assert all(r["route"] == "ledger" and r["source"] == "ledger" for r in saved)
    assert restarted.session()["reused"] == 8 and restarted.session()["nanoyuan"] == 0
    assert len(fake) == 10
    assert history.choose(history.tag(KEYS["A"], FLASH, MEDIA)).reason == "expired"
    with pytest.raises(ValueError, match="layout"):
        dispatch(new, KEYS, restarted, ["frames"], history=history, layout="prefix")
    changed = [(new[0][0], None, {**TEXT, "after": "changed again"})]
    with pytest.raises(RuntimeError, match="different request"):
        dispatch(changed, KEYS, restarted, ["frames_after"], history=history)
    assert len(fake) == 10


def test_slot_rotation_and_one_model_only(tmp_path, fake):
    history = LayoutHistory(tmp_path / "h")
    packet = payload("frames", MEDIA, TEXT, layout="prefix")
    history.record(history.tag(KEYS["A"], FLASH, packet), "legacy", [WARM])
    rows = dispatch(CLIPS, KEYS, Meter(tmp_path / "job", 1), ["frames"], history=history)
    assert [(r["model"], r["layout"]) for r in rows] == [(FLASH, "legacy"), (PRO, "prefix")]
    swapped = {"A": KEYS["B"], "B": KEYS["A"]}
    rows = dispatch(CLIPS, swapped, Meter(tmp_path / "other", 1), ["frames"], history=history)
    assert {r["layout"] for r in rows} == {"prefix"}
    assert len(fake) == 4
    with pytest.raises(ValueError, match="credential assignment"):
        dispatch(CLIPS, swapped, Meter(tmp_path / "job", 1), ["frames"], history=history)
    assert len(fake) == 4
    for key in KEYS.values():
        assert key.encode() not in (tmp_path / "job").read_bytes()


def test_prospective_plan_control_isolation_and_exact_dispatch(tmp_path, fake):
    history = LayoutHistory(tmp_path / "h")
    meter = Meter(tmp_path / "job", 1)
    tag = history.tag(KEYS["A"], FLASH, MEDIA)
    history.record(tag, "legacy", [WARM])
    expected = plan(CLIPS, history, KEYS)
    freeze(tmp_path, "repeat", CLIPS, history, KEYS, meter)
    rows = dispatch(CLIPS, KEYS, meter, ["frames"], history=history, paired=True)
    assert len(rows) == len(fake) == 4
    assert history.choose(tag).layout == "legacy"
    for row in rows:
        packet = payload("frames", MEDIA, TEXT, layout=row["layout"])
        assert row["digest"] == hashlib.sha256(encode_request(row["model"], packet)).hexdigest()
    history.record(tag, "prefix", [WARM])
    freeze(tmp_path, "repeat", CLIPS, history, KEYS, meter)
    assert json.loads((tmp_path / "repeat-plan.json").read_bytes()) == expected
    changed = [(CASE, None, {**TEXT, "compact": "changed"})]
    with pytest.raises(ValueError, match="inputs changed"):
        freeze(tmp_path, "repeat", changed, history, KEYS, meter)
    with pytest.raises(ValueError, match="retrospective"):
        freeze(tmp_path, "new", CLIPS, history, KEYS, meter)


def test_slow_slot_does_not_stall_another_model_or_reorder_output(tmp_path, fake, monkeypatch):
    cases = [({**CASE, "id": f"{i:012x}"}, i, TEXT) for i in range(3)]
    meter = Meter(tmp_path / "lanes", 2)
    call = meter.call_with_source
    first_pro = threading.Event()
    flash_advanced = threading.Event()
    order = {FLASH: [], PRO: []}

    def controlled(task, model, key, packet):
        name, _, slot, arm = task.split("/")
        i = int(name, 16)
        order[model].append((i, arm))
        assert key == KEYS[slot]
        if model == PRO and (i, arm) == (0, "frames"):
            first_pro.set()
            assert flash_advanced.wait(4), "a slow Pro request blocked the Flash lane"
        if model == FLASH and (i, arm) == (1, "frames"):
            assert first_pro.wait(4)
            flash_advanced.set()
        return call(task, model, key, packet)

    monkeypatch.setattr(meter, "call_with_source", controlled)
    result = dispatch(cases, KEYS, meter, ["frames_after", "frames"])
    expected = [(i, a) for i in range(3) for a in ("frames", "frames_after")]
    assert len(fake) == 12 and order == {FLASH: expected, PRO: expected}
    assert [(int(r["id"], 16), r["model"], r["arm"]) for r in result] == [
        (i, m, a) for i in range(3) for m in (FLASH, PRO) for a in ("frames", "frames_after")
    ]


def test_text_only_does_not_decode_video(tmp_path, fake, monkeypatch):
    monkeypatch.setattr("surface_payg.images", lambda *_: pytest.fail("unnecessary frame decode"))
    rows = dispatch(CLIPS, KEYS, Meter(tmp_path / "text", 1), ["compact", "after"])
    assert len(fake) == len(rows) == 4
    assert all(r["route"] == "shared_instruction" for r in rows)


def test_bad_format_invalidates_only_the_exact_request_without_resending(
    tmp_path, fake, monkeypatch
):
    history = LayoutHistory(tmp_path / "history")
    meter = Meter(tmp_path / "receipts", 1)
    arms = ("frames", "frames_after")
    dispatch(CLIPS, KEYS, meter, arms, layout="legacy", history=history, namespace="prime")
    call = meter.call_with_source

    def malformed(task, model, key, packet):
        row, sent = call(task, model, key, packet)
        if model == FLASH and task.endswith("/frames_after"):
            row["answer"] = '{"kind":"fade","start_ms":100,"duration_ms":200}'
            meter.settle(task, row)
        return row, sent

    monkeypatch.setattr(meter, "call_with_source", malformed)
    group = dispatch(CLIPS, KEYS, meter, arms, history=history, namespace="repeat")
    assert sum(r["format_fail"] for r in group) == 1
    assert len(fake) == 8
    monkeypatch.setattr(meter, "call_with_source", call)
    saved = dispatch(CLIPS, KEYS, meter, arms, history=history, namespace="repeat")
    assert all(r["source"] == "ledger" for r in saved) and len(fake) == 8
    again = dispatch(CLIPS, KEYS, meter, arms, history=history, namespace="followup")
    assert len(fake) == 12
    changed = [r for r in again if r["layout"] == "prefix"]
    assert [(r["model"], r["arm"], r["route"]) for r in changed] == [
        (FLASH, "frames_after", "format_failure")
    ]
