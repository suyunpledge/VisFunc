"""Check observable channels, temporal samples and conservative fallbacks."""

import copy

import numpy as np
import pytest
from motionspec import analyze
from motionspec.claims import check
from motionspec.functions import catalogue
from motionspec.spec import summarize, validate
from motionspec.surface_effects import measure_bordered_resize, measure_surface_effect


def frames(effect):
    result = []
    yy, xx = np.indices((52, 100))
    for i in range(36):
        p = np.clip((i - 7) / 16, 0, 1)
        q = np.clip((i - 10) / 16, 0, 1)
        frame = np.full((124, 216, 3), 20, np.uint8)
        x = 24 + (round(p * 56) if effect in {"move", "recolor", "opacity"} else 0)
        rgb = np.array([32, 124, 210]) + (
            q * np.array([172, -52, -124]) if effect == "recolor" else 0
        )
        block = frame[36:88, x : x + 100]
        if effect in {"reveal", "flash", "reverse", "partial"}:
            t = p if effect != "reverse" else 1 - p
            if effect == "partial":
                t = 0.4 + 0.6 * t
            mask = (xx + 0.5) / 100 + (yy + 0.5) / 52 <= 2 * t
            block[mask] = rgb[::-1]
            if effect == "flash" and 11 < i < 19:
                frame[14:30, 132:146] = 200
        elif effect == "grow":
            block[:, : round(100 * p)] = rgb[::-1]
        else:
            alpha = 0.48 + 0.52 * p if effect == "opacity" else p if effect == "fade" else 1
            block[:] = 20 + alpha * (rgb[::-1] - 20)
            if effect == "recolor":
                block[10:14, 12:45] = 230
        result.append(frame)
    return result


def direct(effect):
    return measure_surface_effect(frames(effect), np.arange(36) * 25, (3, 8), 1.5, 12)


@pytest.mark.parametrize("gap", [0, 1, 4])
def test_bordered_resize_requires_continuous_surface_even_before_smoothing(gap):
    sequence = []
    for i in range(30):
        frame = np.full((112, 240, 3), 24, np.uint8)
        half = 62 + 2 * int(np.clip(i - 5, 0, 18))
        frame[20:92, 120 - half : 120 + half] = 225
        frame[25:87, 125 - half : 115 + half] = (95, 147, 208)
        frame[:, 120 : 120 + gap] = 24
        sequence.append(frame)
    result = measure_bordered_resize(sequence, np.arange(30) * 25, (30, 40), 1, 12)
    if gap:
        assert result is None
    else:
        assert result["channels"]["size"]["anchor"] == "center"
        assert result["channels"]["size"]["width_to"] == 196
        assert result["samples"][0]["x"] == 150


@pytest.mark.parametrize("effect", ["fade", "opacity", "move", "grow", "flash", "partial"])
def test_uncertain_or_non_diagonal_surfaces_do_not_override_fallback(effect):
    assert direct(effect) is None


@pytest.mark.parametrize("effect", ["recolor", "reveal", "reverse"])
@pytest.mark.parametrize("gap", [1, 9, "diagonal"])
def test_disconnected_buttons_do_not_form_a_single_surface(effect, gap):
    sequence = frames(effect)
    for i, frame in enumerate(sequence):
        x = 74 + (round(np.clip((i - 7) / 16, 0, 1) * 56) if effect == "recolor" else 0)
        if gap == "diagonal":
            rows = np.arange(36, 88)
            frame[rows, x + (rows - 36) // 3] = 20
        else:
            frame[:, x : x + gap] = 20
    assert measure_surface_effect(sequence, np.arange(36) * 25, (3, 8), 1.5, 12) is None


@pytest.mark.parametrize("effect,ends", [("reveal", (0, 1)), ("reverse", (1, 0))])
def test_measures_coverage_separately_from_boundary_travel(effect, ends):
    spec = analyze(frames(effect), fps=40)
    assert not validate(spec)
    (segment,) = spec["segments"]
    assert set(segment["channels"]) == {"clip"}
    channel = segment["channels"]["clip"]
    assert (channel["coverage_from"], channel["coverage_to"]) == ends
    assert np.sign(channel["front_normal"][0]) == ends[1] - ends[0]
    assert segment["timing"]["estimated_design"]["duration_ms"] == pytest.approx(400, abs=25)
    sample = min(segment["samples"], key=lambda row: abs(row["progress"] - 0.25))
    assert sample["progress"] == pytest.approx(0.25, abs=0.025)
    assert sample["clip.coverage"] == pytest.approx(0.125 if ends[0] == 0 else 0.875, abs=0.035)
    assert "diagonal wipe" in summarize(spec, mark_uncertain=True)
    claim = {"segment": "s1", "field": "coverage_to", "value": ends[1]}
    assert check(spec, [claim])["passed"]
    assert not check(spec, [{**claim, "value": ends[0]}])["passed"]
    assert not check(spec, [{**claim, "value": True}])["passed"]
    for name, invalid in [("coverage_to", 1.01), ("front_normal", [1, 1]), ("coverage_from", 0.4)]:
        broken = copy.deepcopy(spec)
        broken["segments"][0]["channels"]["clip"][name] = invalid
        assert validate(broken)
    segment["samples"][3]["clip.coverage"] = -1
    assert validate(spec)


def test_moving_fill_has_separate_clocks_and_no_material_alpha():
    spec = analyze(frames("recolor"), fps=40)
    assert not validate(spec)
    (segment,) = spec["segments"]
    move, color = (segment["channels"][k] for k in ("translate", "color"))
    assert move["delta"] == [56, 0]
    assert move["t_start_ms"] == 175 and color["t_start_ms"] == 250
    assert move["t_end_ms"] == 575 and color["t_end_ms"] == 650
    assert segment["t_end_ms"] == 650
    assert segment["timing"]["primary_channel"] == "translate"
    assert "colour rgb(32,124,210) -> rgb(204,72,86)" in summarize(spec)
    assert "visible 250-650 ms" in summarize(spec)
    assert all("color.a" not in row for row in segment["samples"])
    claim = {"segment": "s1", "field": "rgb_from", "value": [32, 124, 210]}
    assert check(spec, [claim])["passed"]
    for wrong in ([210, 124, 32], [32, 124, True], [32, 124, 256], 128):
        assert not check(spec, [{**claim, "value": wrong}])["passed"]
    assert (
        check(spec, [{**claim, "field": "coverage_to", "value": 1}])["verdict"]
        == "insufficient_evidence"
    )
    segment["samples"][-1]["color.r"] = 0.25
    assert validate(spec)


def test_compact_preserves_both_clocks_and_all_uncertainty_guards(tmp_path):
    spec = analyze(frames("reveal"), tmp_path, fps=40, compact_summary=True)
    before = copy.deepcopy(spec)
    compact = summarize(spec, compact=True)
    assert (tmp_path / "summary.md").read_text(encoding="utf-8") == compact
    assert compact in summarize(spec, compact=True, mark_uncertain=True)
    assert "visible 175-575 (400 ms)" in compact
    assert "design estimate linear, 175-575 (400 ms)" in compact
    assert "coverage 0.0% -> 100.0%" in compact
    assert len(compact) < len(summarize(spec)) / 2
    assert spec == before
    spec["coverage"]["dropped_candidates"] = 1
    spec["warnings"].append("incomplete capture")
    segment = spec["segments"][0]
    segment["truncated"] = True
    segment["element"] = {"class": "Control", "text": "untrusted label"}
    hidden = summarize(spec, compact=True)
    assert "analysis window ends" in hidden and "candidate windows were dropped" in hidden
    assert "truncated" in hidden and "incomplete capture" in hidden
    assert "untrusted label" not in hidden
    assert "coverage 0.0%" not in hidden and "design estimate linear" not in hidden


def test_compact_summary_cli_matches_export(tmp_path, capsys):
    import cv2
    from motionspec.cli import main

    source = tmp_path / "in"
    source.mkdir()
    for i, frame in enumerate(frames("recolor")):
        (source / f"{i:03}.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
    out = tmp_path / "out"
    assert main(["analyze", str(source), "-o", str(out), "--fps", "40", "--compact-summary"]) == 0
    saved = (out / "summary.md").read_text(encoding="utf-8")
    assert saved in capsys.readouterr().out and "rgb(32,124,210)" in saved


@pytest.mark.parametrize("jitter", [-1, 0, 1, 2])
@pytest.mark.parametrize("boundary", [7, 23])
def test_endpoint_jitter_does_not_invent_a_slower_design(jitter, boundary):
    sequence = []
    step = 5 if jitter else 1
    for i in range(32):
        n = int(np.clip(i - 7, 0, 16))
        x = 20 + n * step + (jitter if i == boundary else 0)
        frame = np.full((90, 224, 3), 20, np.uint8)
        frame[15:75, x : x + 96] = (208 - 8 * n, 95, 56 + 9 * n)
        sequence.append(frame)
    result = measure_surface_effect(sequence, np.arange(32) * 32.0, (0, 0), 1.0, 12)
    move = result["channels"]["translate"]
    assert move["t_start_ms"] == 224 and move["duration_ms"] == 512
    assert move["delta"] == [16 * step, 0]
    best = move["easing"]["named"][0]
    assert best["name"] == "linear" and best["duration_ms"] == 512


@pytest.mark.parametrize("effect,field", [("reveal", "clip.coverage"), ("recolor", "color.g")])
def test_evidence_export_and_opt_out(effect, field, tmp_path):
    pytest.importorskip("svsg.video_functions")
    spec = analyze(frames(effect), tmp_path, fps=40, functions=True)
    assert (tmp_path / spec["segments"][0]["sheet"]).is_file()
    (entry,) = catalogue(tmp_path / "functions.json")["segments"]
    assert entry["sampled"][field]["unit"] == "ratio"
    assert "color.a" not in entry["sampled"]
    old = analyze(frames(effect), fps=40, element_evidence=False)
    assert not any({"color", "clip"}.intersection(s["channels"]) for s in old["segments"])


@pytest.mark.parametrize("vertical", [True, False])
def test_centered_resize_joins_opposing_edges_but_not_separate_buttons(vertical):
    def scene(split):
        for i in range(32):
            half = 68 + 2 * int(np.clip(i - 6, 0, 16))
            frame = np.full((188, 360, 3), 28, np.uint8)
            frame[56:132, 180 - half : 180 + half] = (190, 96, 44)
            if split:
                frame[:, 157:203] = 28
            yield frame.transpose(1, 0, 2).copy() if vertical else frame

    spec = analyze(list(scene(False)), fps=40)
    assert not validate(spec)
    (segment,) = spec["segments"]
    size = segment["channels"]["size"]
    assert size["anchor"] == "center"
    axis = "height" if vertical else "width"
    assert size[axis + "_to"] - size[axis + "_from"] == 64
    assert "(fixed center)" in summarize(spec)
    separate = analyze(list(scene(True)), fps=40)
    assert len(separate["segments"]) == 2
    assert all(s["channels"]["size"]["anchor"] != "center" for s in separate["segments"])
