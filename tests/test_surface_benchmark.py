"""Metering and scoring must be testable offline, without any API credentials."""

import csv
import hashlib
import io
import json
import os
import sqlite3
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from mimo_payg import ENDPOINT, MAX_OUTPUT, RESERVED_INPUT, Meter, charge, encode_request
from surface_cache import ARMS as CACHE_ARMS
from surface_cache import aggregate
from surface_eval import ARMS, COMPACT_ARMS, images, payload, score
from surface_payg import decode, dispatch
from surface_report import metrics, paired

FLASH = "mimo-v2.6-flash"
PRO = "mimo-v2.6-pro"


def test_published_tariff_accounts_for_cached_input_and_output():
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 250},
    }
    assert charge(FLASH, usage) == 835_000
    assert charge(PRO, usage) == 2_496_250
    for bad in [{"total_tokens": 0}, {"prompt_tokens": 100}, {"completion_tokens": False}]:
        with pytest.raises(ValueError):
            charge(PRO, {**usage, **bad})


def test_budget_reservation_across_workers_and_no_uncertain_resend(tmp_path):
    path = tmp_path / "cost.db"
    meter = Meter(path, (RESERVED_INPUT + MAX_OUTPUT * 2) / 1e6)

    def request(i):
        try:
            meter.reserve(str(i), "digest", FLASH)
            return i
        except RuntimeError:
            return None

    with ThreadPoolExecutor(3) as pool:
        accepted = [i for i in pool.map(request, range(3)) if i is not None]
    assert len(accepted) == 1
    task = str(accepted[0])
    restarted = Meter(path, 1)
    with pytest.raises(RuntimeError, match="unresolved"):
        restarted.reserve(task, "digest", FLASH)
    restarted.settle(task, {"status": 0, "error": "timeout"})
    assert restarted.reserve(task, "digest", FLASH)["status"] == 0
    with sqlite3.connect(path) as db:
        assert db.execute("select amount from attempts").fetchone()[0] > 0
    with pytest.raises(RuntimeError):
        restarted.reserve(task, "other", FLASH)


def test_same_task_once_no_plan_or_redirect(monkeypatch, tmp_path):
    sent = []

    class Mock:
        def open(self, request, timeout):
            assert request.full_url == ENDPOINT == "https://api.xiaomimimo.com/v1/chat/completions"
            body = json.loads(request.data)
            assert [m["role"] for m in body["messages"]] == ["user"]
            sent.append(request)
            result = {
                "model": PRO,
                "usage": {"prompt_tokens": 74, "completion_tokens": 27},
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            }
            response = io.BytesIO(json.dumps(result).encode())
            response.status = 200
            return response

    def build(handler):
        assert handler.redirect_request(None, None, 302, None, {}, "https://example.org") is None
        return Mock()

    monkeypatch.setattr("urllib.request.build_opener", build)
    meter = Meter(tmp_path / "ledger.db", 1)
    first = meter.call("clip", PRO, "fake", payload("after", [], {"after": "ok"}))
    assert first["nanoyuan"] == 384_000
    assert first == meter.call("clip", PRO, "fake", payload("after", [], {"after": "ok"}))
    assert len(sent) == 1
    assert meter.session() == dict(
        sent=1, reused=1, prompt=74, cached=0, output=27, nanoyuan=384_000
    )
    assert decode(first) == {}
    assert decode({**first, "finish": "length"}) is None


def test_paired_inputs_and_no_filename_or_truth_in_prompt():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    versions = {"before": "OLD SUMMARY", "after": "NEW SUMMARY"}
    base = payload("frames", [image], versions)
    for v in versions:
        text = payload(v, [image], versions)
        combined = payload("frames_" + v, [image], versions)
        assert combined == [text[0], image, text[1]]
        assert combined[:-1] == base
        assert len(text) == 2 and text[1]["text"] == versions[v]
        legacy = payload("frames_" + v, [image], versions, layout="legacy")
        assert combined == [legacy[-1], *legacy[:-1]]


def test_oriented_front_and_format_errors_are_separate_from_wrong_answers():
    case = {
        "design": dict(
            family="conceal", width=120, height=60, start=6, duration=15, flipX=True, flipY=False
        )
    }
    answer = dict(
        kind="conceal",
        start_ms=200,
        duration_ms=500,
        coverage_from=1,
        coverage_to=0,
        nx=0.447,
        ny=-0.894,
    )
    assert score(case, answer)["all_correct"]
    wrong = score(case, {**answer, "ny": 0.894})
    assert wrong["answer_wrong"] and not wrong["format_fail"] and not wrong["fields"]["front"]
    error = score(case, [])
    assert error["format_fail"] and not error["answer_wrong"] and error["missed"]
    mismatch = score(case, {**answer, "kind": "reveal"})
    assert mismatch["false_positive"] and mismatch["missed"]
    negative = score({"design": {**case["design"], "family": "fade_move"}}, answer)
    assert negative["false_positive"] and not negative["missed"]


def test_paired_score_rejects_missing_repeated_and_cross_account_cases():
    a = dict(id="1", slot="A", all_correct=False)
    b = dict(id="2", slot="B", all_correct=True)
    assert paired([a, b], [b, {**a, "all_correct": True}])["mean"] == 0.5
    for invalid in ([a], [b, a, b], [a, {**b, "slot": "A"}]):
        with pytest.raises(ValueError):
            paired([a, b], invalid)


def _audit_trial(case, row, snapshots, media, *, layout="legacy"):
    answer = json.loads(row["answer"]) if isinstance(row["answer"], str) else row["answer"]
    result = score(case, answer)
    for key, value in result.items():
        saved = row[key]
        if key == "fields" and isinstance(saved, str):
            saved = json.loads(saved)
        assert saved == value or (
            isinstance(saved, str) and saved == ("" if value is None else str(value))
        )
    alias = {**answer, "kind": "other"} if answer.get("kind") == "fade" else answer
    usage = {k: int(row[k]) for k in ("prompt", "cached", "output", "nanoyuan")}
    assert int(row["status"]) == 200
    assert usage["nanoyuan"] == charge(
        row["model"],
        {
            "prompt_tokens": usage["prompt"],
            "completion_tokens": usage["output"],
            "prompt_tokens_details": {"cached_tokens": usage["cached"]},
        },
    )
    if media is not None or not row["arm"].startswith("frames"):
        content = payload(row["arm"], media, snapshots, layout=layout)
        digest = hashlib.sha256(encode_request(row["model"], content)).hexdigest()
        assert digest == row["digest"]
    return dict(**result, **usage, alias_correct=score(case, alias)["all_correct"])


def test_surface_archive_reproduces_paired_scores_and_receipt_totals(tmp_path):
    """PNG hashes are optional because decoders and PNG encoders differ across builds."""
    bench = Path(__file__).resolve().parents[1] / "bench"
    directory = bench / "results/20261212-surface-motion"
    archive = bench / "corpus/surface-20261212.zip"
    index = json.loads((directory / "corpus.json").read_bytes())
    bill = json.loads((directory / "billing.json").read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == index["sha256"]
    updates = json.loads((directory / "updated-inputs.json").read_bytes())
    checked = Counter()
    with zipfile.ZipFile(archive) as z:
        for group, meta in index["groups"].items():
            manifest = z.read(f"{group}/chrome-holdout/manifest.json")
            assert hashlib.sha256(manifest).hexdigest() == meta["manifest"]
            scores = json.loads((directory / group / "scores.json").read_bytes())
            with (directory / group / "trials.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            by_id = {(r["id"], r["model"], r["arm"]): r for r in rows}
            arms = COMPACT_ARMS if group == "dev" else ARMS + COMPACT_ARMS
            assert len(by_id) == len(rows) == meta["clips"] * 2 * len(arms)
            before = {} if group == "dev" else json.loads(z.read(f"{group}/before-chrome.json"))
            after = json.loads(z.read(f"{group}/after-chrome.json"))
            fixed = (
                json.loads(z.read(f"{group}/hardened.json")) if group in ("first", "mixed") else {}
            )
            for case in json.loads(manifest)["rows"]:
                name = case["id"]
                video = z.read(f"{group}/chrome-holdout/{name}.mp4")
                assert hashlib.sha256(video).hexdigest() == case["sha256"]
                media = None
                if os.getenv("VISFUNC_VERIFY_PNG") == "1":
                    path = tmp_path / "sample.mp4"
                    path.write_bytes(video)
                    media = images(path, case["frames"])
                summaries = {"after": after[name]["summary"], "compact": after[name]["compact"]}
                if before:
                    summaries["before"] = before[name]["summary"]
                for model in (FLASH, PRO):
                    for arm in arms:
                        r = by_id[name, model, arm]
                        r.update(_audit_trial(case, r, summaries, media))
                        checked[group] += r["nanoyuan"]
                for row in updates:
                    if row["id"] != name:
                        continue
                    prior = by_id[name, row["model"], row["arm"]]
                    assert prior["slot"] == row["slot"] and prior["all_correct"] == row["prior"]
                    revised = {"after": fixed[name]["summary"], "compact": fixed[name]["compact"]}
                    assert prior["digest"] != row["digest"]
                    checked["refresh"] += _audit_trial(case, row, revised, media)["nanoyuan"]
            for model, totals in scores.items():
                parts = {a: [r for r in rows if (r["model"], r["arm"]) == (model, a)] for a in arms}
                assert {a: metrics(v) for a, v in parts.items()} == totals["arms"]
                for pair, saved in totals.get("paired", {}).items():
                    left, right = pair.split("->")
                    assert paired(parts[left], parts[right]) == saved
    checked["canary"] = bill["by_phase"]["canary"]["nanoyuan"]
    assert dict(checked) == {k: v["nanoyuan"] for k, v in bill["by_phase"].items()}
    assert sum(checked.values()) == bill["totals"]["nanoyuan"]


def test_resume_preserves_old_wire_bytes_and_never_rebills(monkeypatch, tmp_path):
    path = tmp_path / "online.sqlite"
    meter = Meter(path, 1)
    case = dict(
        id="0123456789ab", repeat=0, frames=11, design=dict(family="fade", start=5, duration=10)
    )
    summaries = dict(after="recorded measurement")
    keys = {"A": "fakeA", "B": "fakeB"}
    monkeypatch.setattr("surface_payg.images", lambda *_: [])
    for model, slot in ((FLASH, "A"), (PRO, "B")):
        task = f"{case['id']}/{model}/{slot}/after"
        content = payload("after", [], summaries, layout="legacy")
        digest = hashlib.sha256(encode_request(model, content)).hexdigest()
        meter.reserve(task, digest, model)
        meter.settle(
            task,
            dict(model=model, status=200, finish="stop", digest=digest, answer="{}", nanoyuan=1),
        )
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: pytest.fail("unexpected network"))
    restart = Meter(path, 1)
    args = ([(case, None, summaries)], keys, restart, ["after"])
    assert [r["layout"] for r in dispatch(*args)] == ["legacy", "legacy"]
    assert restart.session()["sent"] == 0 and restart.session()["reused"] == 2
    assert restart.session()["nanoyuan"] == 0
    with pytest.raises(ValueError, match="layout"):
        dispatch(*args, layout="prefix")
    with pytest.raises(RuntimeError, match="different request"):
        dispatch([(case, None, {"after": "changed"})], keys, restart, ["after"])


def test_cache_trials_reproduce_costs_prefix_bytes_and_scores(tmp_path):
    bench = Path(__file__).resolve().parents[1] / "bench"
    data = bench / "results/20261212-surface-motion/cache"
    corpus = json.loads((data / "corpus.json").read_bytes())
    bill = json.loads((data / "billing.json").read_bytes())
    total = Counter()
    for group, source, size in (
        ("pilot", "dev", 8),
        ("repeated", "mixed", 32),
        ("fresh", "fresh", 16),
    ):
        path = (
            bench / "corpus" / (corpus["archive"] if source == "fresh" else "surface-20261212.zip")
        )
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == corpus["sha256" if source == "fresh" else "prior_sha256"]
        )
        with (data / group / "trials.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        layouts = ("pilot",) if group == "pilot" else ("legacy", "prefix")
        by_id = {(r["id"], r["layout"], r["model"], r["arm"]): r for r in rows}
        assert len(rows) == len(by_id) == size * len(layouts) * 2 * len(CACHE_ARMS)
        with zipfile.ZipFile(path) as archive:
            inputs = json.loads(archive.read(f"{source}/after-chrome.json"))
            manifest = json.loads(archive.read(f"{source}/chrome-holdout/manifest.json"))
            cases = manifest["rows"]
            if group == "pilot":
                cases = [cases[2 * i + i % 2] for i in range(8)]
            for case in cases:
                name = case["id"]
                video = archive.read(f"{source}/chrome-holdout/{name}.mp4")
                assert hashlib.sha256(video).hexdigest() == case["sha256"] == inputs[name]["sha256"]
                media = None
                if os.getenv("VISFUNC_VERIFY_PNG") == "1":
                    movie = tmp_path / "cached.mp4"
                    movie.write_bytes(video)
                    media = images(movie, case["frames"])
                snapshots = dict(after=inputs[name]["summary"], compact=inputs[name]["compact"])
                for layout in layouts:
                    for m, model in enumerate((FLASH, PRO)):
                        for arm in CACHE_ARMS:
                            row = by_id[name, layout, model, arm]
                            assert row["slot"] == "AB"[(case["repeat"] + m) % 2]
                            row.update(
                                _audit_trial(
                                    case,
                                    row,
                                    snapshots,
                                    media,
                                    layout="prefix" if layout == "pilot" else layout,
                                )
                            )
                            row["elapsed_ms"] = int(row["elapsed_ms"])
                            total.update(
                                {k: row[k] for k in ("prompt", "cached", "output", "nanoyuan")}
                            )
        assert aggregate(rows) == json.loads((data / group / "scores.json").read_bytes())
    assert dict(total) == bill["totals"]
    assert total["nanoyuan"] <= 1_800_000_000


def test_auto_cache_comparison_reproduces_both_routes_and_actual_bill(tmp_path):
    from surface_auto import PRIME, cohort, exact_estimates, single_counts
    from surface_auto import aggregate as auto_scores
    from surface_cache import counts

    bench = Path(__file__).resolve().parents[1] / "bench"
    folder = bench / "results/20261212-auto-cache"
    corpus = json.loads((folder / "corpus.json").read_bytes())
    bill = json.loads((folder / "billing.json").read_bytes())
    archive = bench / "corpus" / corpus["archive"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == corpus["sha256"]
    previous_ids, previous_digests = set(), set()
    for filename, digest in corpus["prior"].items():
        old = bench / "corpus" / filename
        assert hashlib.sha256(old.read_bytes()).hexdigest() == digest
        with zipfile.ZipFile(old) as z:
            for n in z.namelist():
                if n.endswith("/manifest.json"):
                    for c in json.loads(z.read(n))["rows"]:
                        previous_ids.add(c["id"])
                        previous_digests.add(c["sha256"])
    assert len(previous_ids) == corpus["prior_clips"] == 128
    with (folder / "trials.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    remaining = {(r["phase"], r["id"], r["model"], r["arm"], r["layout"]): r for r in rows}
    assert len(rows) == len(remaining) == 1216
    assert {int(r["seq"]) for r in rows} == set(range(1, 1217))
    observed = Counter()
    with zipfile.ZipFile(archive) as z:
        for group, meta in corpus["groups"].items():
            phase = "new" if group == "new" else "repeat"
            frozen = (folder / f"{phase}-plan.json").read_bytes()
            assert hashlib.sha256(frozen).hexdigest() == bill["plans_sha256"][phase]
            choices = json.loads(frozen)
            manifest = z.read(group + "/chrome-holdout/manifest.json")
            measurements = z.read(group + "/after-chrome.json")
            assert hashlib.sha256(manifest).hexdigest() == meta["manifest"]
            assert hashlib.sha256(measurements).hexdigest() == meta["measurements"]
            cases = json.loads(manifest)["rows"]
            assert len(cases) == meta["count"]
            inputs = json.loads(measurements)
            for case in cases:
                name = case["id"]
                assert name not in previous_ids and case["sha256"] not in previous_digests
                previous_ids.add(name)
                previous_digests.add(case["sha256"])
                video = z.read(f"{group}/chrome-holdout/{name}.mp4")
                assert hashlib.sha256(video).hexdigest() == case["sha256"] == inputs[name]["sha256"]
                media = None
                if os.getenv("VISFUNC_VERIFY_PNG") == "1":
                    movie = tmp_path / "auto.mp4"
                    movie.write_bytes(video)
                    media = images(movie, case["frames"])
                snapshots = dict(after=inputs[name]["summary"], compact=inputs[name]["compact"])
                prior = "none" if phase == "new" else cohort(case)
                for m, model in enumerate((FLASH, PRO)):
                    slot = "AB"[(case["repeat"] + m) % 2]
                    for arm in CACHE_ARMS:
                        task = f"{name}/{model}/{slot}/{arm}"
                        decision = choices.pop(task)
                        candidates = [(phase, "prefix"), (phase, "legacy")]
                        if phase == "repeat" and arm in PRIME:
                            candidates.append(("prime", prior))
                        for batch, layout in candidates:
                            row = remaining.pop((batch, name, model, arm, layout))
                            assert (row["slot"], row["prior"]) == (slot, prior)
                            if batch != "prime":
                                assert row["planned"] == decision["layout"]
                                assert row["reason"] == decision["reason"]
                                if row["planned"] == layout:
                                    assert row["digest"] == decision["digest"]
                            row.update(_audit_trial(case, row, snapshots, media, layout=layout))
                            row["elapsed_ms"] = int(row["elapsed_ms"])
                            observed.update({k: row[k] for k in bill["totals"]})
            assert not choices
    assert not remaining
    assert len(previous_ids) == 176
    with (folder / "single.csv").open(encoding="utf-8", newline="") as f:
        singles = list(csv.DictReader(f))
    assert len(singles) == 288
    guard_file = (folder / "guard-plan.json").read_bytes()
    assert hashlib.sha256(guard_file).hexdigest() == bill["plans_sha256"]["guard"]
    guard = json.loads(guard_file)
    assert Counter(v[1] for v in guard.values()) == dict(
        format_failure=1, cold_twice=1, recent_media=14
    )
    assert len(rows) + len(singles) == bill["http_200"]
    with zipfile.ZipFile(archive) as z:
        manifest = z.read("single/chrome-holdout/manifest.json")
        measures = z.read("single/after-chrome.json")
        assert hashlib.sha256(manifest).hexdigest() == corpus["single"]["manifest"]
        assert hashlib.sha256(measures).hexdigest() == corpus["single"]["measurements"]
        inputs = json.loads(measures)
        for case in json.loads(manifest)["rows"]:
            name = case["id"]
            assert name not in previous_ids and case["sha256"] not in previous_digests
            previous_ids.add(name)
            previous_digests.add(case["sha256"])
            video = z.read(f"single/chrome-holdout/{name}.mp4")
            assert hashlib.sha256(video).hexdigest() == case["sha256"] == inputs[name]["sha256"]
            media = None
            if os.getenv("VISFUNC_VERIFY_PNG") == "1":
                movie = tmp_path / "only.mp4"
                movie.write_bytes(video)
                media = images(movie, case["frames"])
            snapshots = dict(after=inputs[name]["summary"], compact=inputs[name]["compact"])
            subset = [r for r in singles if r["id"] == name]
            assert len(subset) in (16, 20)
            assert len({(r["phase"], r["model"], r["arm"]) for r in subset}) == len(subset)
            for r in subset:
                assert r["slot"] == "AB"[(case["repeat"] + (r["model"] == PRO)) % 2]
                legacy = r["phase"] in ("single_seed", "single_old") and r["arm"] in (
                    "frames",
                    "frames_after",
                )
                if r["phase"] == "single_guard":
                    task = "/".join(r[k] for k in ("id", "model", "slot", "arm"))
                    earlier = [
                        s
                        for s in subset
                        if s["arm"] == r["arm"]
                        and s["model"] == r["model"]
                        and s["phase"] in ("single_seed", "single_old")
                    ]
                    assert len(earlier) == 2
                    bad = any(
                        str(s["format_fail"]) == "True" and s["phase"] == "single_old"
                        for s in earlier
                    )
                    cold = all(int(s["cached"]) * 2 < int(s["prompt"]) for s in earlier)
                    reason = "format_failure" if bad else ("cold_twice" if cold else "recent_media")
                    assert guard[task] == [r["layout"], reason]
                    legacy = not (bad or cold)
                assert r["layout"] == ("legacy" if legacy else "prefix")
                r.update(_audit_trial(case, r, snapshots, media, layout=r["layout"]))
                r["elapsed_ms"] = int(r["elapsed_ms"])
                observed.update({k: r[k] for k in bill["totals"]})
    assert len(previous_ids) == 192
    exact = (folder / "exact-plan.json").read_bytes()
    assert hashlib.sha256(exact).hexdigest() == bill["plans_sha256"]["exact"]
    split = json.loads(exact)
    assert split["paired_trial"] == bill["plans_sha256"]["repeat"]
    assert len(split["fit"]) == 12 and len(split["held_out"]) == 20
    assert len(split["routes"]) == 320
    for r in rows:
        if r["phase"] == "repeat":
            key = "/".join(r[k] for k in ("id", "model", "slot", "arm"))
            match = r["prior"] == "legacy" and r["arm"] in ("frames", "frames_after")
            assert split["routes"][key]["layout"] == ("legacy" if match else "prefix")
    recomputed = auto_scores(rows)
    recomputed["exact"] = exact_estimates(rows, split)
    recomputed["single"] = single_counts(singles)
    recomputed["physical_calls"] = counts(rows + singles)
    assert recomputed == json.loads((folder / "scores.json").read_bytes())
    assert dict(observed) == bill["totals"]
    assert observed["nanoyuan"] <= 2_500_000_000
    assert bill["local_replay"] == dict(
        sent=0, reused=len(rows) + len(singles), prompt=0, cached=0, output=0, nanoyuan=0
    )
    for entry in bill["by_slot_model"]:
        subset = [
            r for r in rows + singles if r["model"] == entry["model"] and r["slot"] == entry["slot"]
        ]
        assert len(subset) == entry["calls"]
        assert all(sum(r[k] for r in subset) == entry[k] for k in observed)
