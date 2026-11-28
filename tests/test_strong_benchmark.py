"""Keep the model benchmark reproducible and charge every attempt to the same budget."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from analyzer_eval import fields
from motion_corpus import cases
from strong_client import Ledger, metered_usd
from strong_eval import media, predictions
from strong_inputs import select
from strong_report import histories
from uncertainty_eval import cohort
from uncertainty_report import field_counts, mask


@pytest.mark.parametrize("source", ["qt", "browser"])
def test_selects_two_distinct_holdouts_per_family(source):
    chosen = select(source)
    assert len(chosen) == len(set(chosen)) == 12
    assert set(
        Counter(c["family"] for c in cases(source, "test") if c["id"] in chosen).values()
    ) == {2}
    assert set(chosen).isdisjoint(c["id"] for c in cases(source, "dev"))


def test_m1_replay_visits_every_task_and_retains_failed_pairs(tmp_path):
    from zipfile import ZipFile

    from strong_report import report

    receipts = tmp_path / "receipts.zip"
    with ZipFile(receipts, "w"):
        pass
    with ZipFile(receipts) as archive:
        corpus = Path(__file__).resolve().parents[1] / "bench/corpus"
        result = report(archive, corpus, m1_paired=True)
    assert len(result["missing"]) == len(set(result["missing"])) == (30+12)*3*2
    assert all(name.endswith(("-V0.json", "-V3.json")) for name in result["missing"])


def test_frozen_payload_is_checked_before_any_provider_call(tmp_path):
    from strong_eval import trial

    (tmp_path / "clip.mp4").write_bytes(b"video")
    (tmp_path / "media.json").write_text('{"size":[80,40],"sparse":[]}')
    with pytest.raises(ValueError, match="frozen payload"):
        trial(None, tmp_path, "mimo", "V0", None, 0, expected_payload_sha256="mismatch")


@pytest.mark.parametrize("base,path", [
    ("https://api.openai.com/v1/responses", "/v1/responses"),
    ("https://ark.cn-beijing.volces.com/api/plan/v3", "/api/plan/v3/chat/completions"),
])
def test_connectivity_probe_uses_configured_api_path_without_credentials(monkeypatch, base, path):
    from urllib.error import HTTPError
    from urllib.parse import urlsplit

    import m1_model_eval

    def probe(request, timeout):
        assert urlsplit(request.full_url).path == path
        assert request.get_method() == "HEAD"
        assert request.data is None and not request.has_header("Authorization")
        raise HTTPError(request.full_url, 401, "unauthorized", {}, None)

    monkeypatch.setattr(m1_model_eval, "urlopen", probe)
    m1_model_eval.check_connection(base)


def test_seed_budget_counts_known_usage_and_keeps_unknown_attempts_reserved(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from strong_client import PaidModels, client

    ledger = Ledger(tmp_path / "cost.sqlite", 8)
    api = PaidModels.__new__(PaidModels)
    slot = SimpleNamespace(base_url="https://ark.cn-beijing.volces.com/api/plan/v3", key="fixture")
    api.slots = {"seed": slot}
    api.ledger, api.budget_seed_tariff = ledger, True
    monkeypatch.setattr(client, "post", lambda *a, **k: (200, {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 100}}, .1))
    known = api.call("seed", [], "test")
    assert known["seed_reference_cny"] == .015
    assert known["budget_usd"] == .003
    monkeypatch.setattr(client, "post", lambda *a, **k: (0, "connection lost", .1))
    lost = api.call("seed", [], "test")
    assert lost["budget_usd"] == .06 and not lost["usage_known"]
    with ledger.database() as db:
        assert db.execute("select count(*),sum(usd) from charge").fetchone() == (2, .063)


@pytest.mark.parametrize(("completion", "expected"), [
    ({}, "transport_fail"),
    ({"response_id": "test-reply", "finish_reason": "length"}, "format_fail"),
])
def test_empty_http_200_is_distinct_from_truncated_answer(tmp_path, completion, expected):
    from types import SimpleNamespace

    from strong_eval import trial
    from strong_report import metrics

    (tmp_path / "clip.mp4").write_bytes(b"test")
    (tmp_path / "media.json").write_text('{"size":[32,32],"sparse":[]}')
    reply = dict(status=200, answer="", input_tokens=0, output_tokens=0,
                 budget_usd=0, usage_known=False, **completion)
    api = SimpleNamespace(call=lambda *args, **kwargs: reply)
    receipt = trial(api, tmp_path, "mimo", "V0", None, 0)
    assert receipt["failure"] == expected
    # Replay archived receipts whose writer labeled both cases as a format failure.
    receipt["failure"] = "format_fail"
    row = metrics(receipt, {"id": "test", "family": "test"}, [])
    assert row["status"] == row["initial_status"] == expected
    assert row["score"] == 0
    assert row["errors"] == ([{"status": 200, "code": "missing_completion"}]
                             if expected == "transport_fail" else [])


def test_m2_only_uses_development_recordings():
    selected = cohort()
    assert {k: len(set(v)) for k, v in selected.items()} == {"qt": 21, "browser": 6}
    for source, scenes in selected.items():
        assert set(scenes) <= {c["id"] for c in cases(source, "dev")}
        assert set(scenes).isdisjoint(c["id"] for c in cases(source, "test"))


def test_m2_masks_follow_matched_elements_and_keep_failed_answers_in_denominator():
    result = {"predictions": [{"id": "s2"}, {"id": "s1"}], "objects": [
        {"match": 1, "fields": {"duration_ms": {}, "easing": {}}},
        {"match": None, "fields": {"duration_ms": {}}}]}
    assert mask(result, {"segments": {"s1": {"duration_ms": "truncated"}}, "count": "dropped"}) == {
        (0, "duration_ms"), ("count",)}
    pairs = [{"items": [{"base": "format_fail", "after": "correct"},
                        {"base": "correct", "after": "missing"}]}]
    counts = field_counts(pairs, lambda i: True)
    assert [counts[k] for k in ("n", "base", "marked", "gains", "losses")] == [2, 1, 1, 1, 1]


@pytest.mark.parametrize("model", ["gpt", "mimo", "seed"])
def test_m2_arms_only_change_summary_text(tmp_path, model):
    (tmp_path / "clip.mp4").write_bytes(b"same video")
    (tmp_path / "frame.png").write_bytes(b"same frame")
    (tmp_path / "media.json").write_text('{"size":[80,40],"sparse":[["frame.png",120]]}')
    arms = ("M2-base", "M2-marked")
    parts = []
    for arm in arms:
        (tmp_path / (arm + ".txt")).write_text(arm)
        content, frame_count = media(tmp_path, model, arm, 0)
        assert frame_count == (1 if model == "gpt" else None)
        assert content[-2] == {"type": "text", "text": arm}
        parts.append(content[:-2] + content[-1:])
    assert parts[0] == parts[1]


def test_model_unknown_is_distinct_from_zero_translation_and_format_failure():
    row = {
        "region": [0, 0, 50, 10],
        "start_ms": 0,
        "duration_ms": 100,
        "resize": [0, 10],
        "delta": None,
        "opacity": None,
        "easing": "linear",
    }
    truth = {**row, "delta": [0, 0], "rect": row["region"]}
    del truth["opacity"]
    parsed, bare = predictions(json.dumps([row]))
    assert (
        bare
        and fields(truth, parsed[0], implicit_stationary=False)["direction"]["state"] == "missing"
    )
    parsed, bare = predictions(json.dumps({"segments": [{**row, "delta": [0, 0]}]}))
    assert (
        not bare
        and fields(truth, parsed[0], implicit_stationary=False)["direction"]["state"] == "correct"
    )
    with pytest.raises(ValueError):
        predictions(json.dumps([dict(row, region=[1, 2, 0, 3])]))


def test_parallel_ledgers_reserve_before_call_and_release_only_settled_difference(tmp_path):
    path = tmp_path / "budget.sqlite"
    ledgers = [Ledger(path, 1) for _ in range(2)]

    def reserve(ledger):
        try:
            return ledger.reserve("frame", 0.7)
        except RuntimeError:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(reserve, ledgers))
    assert results.count(None) == 1
    key = next(k for k in results if k)
    ledgers[0].settle(key, 0.15)
    assert ledgers[1].reserve("next", 0.8)


def test_uses_billed_read_and_write_categories_and_keeps_previous_tool_turns():
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "input_tokens_details": {
            "cached_tokens": 400,
            "cache_write_tokens": 250,
            "cache_write_tokens_details": {"ttl_12h_tokens": 50, "ttl_30m_tokens": 200},
        },
    }
    assert metered_usd("gpt", usage) == pytest.approx(
        (350 * 2 + 400 * 0.1 + 200 * 2.5 + 50 * 5 + 100 * 10) / 1e6
    )
    assert metered_usd("mimo", usage) == 0
    receipt = {"attempts": [2, 3], "previous": {"attempts": [1]}}
    assert [t for run in histories(receipt) for t in run["attempts"]] == [2, 3, 1]
