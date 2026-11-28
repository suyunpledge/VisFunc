"""Run identical data-only queries through Python and the compiled browser/Node SDK."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.parse import urlsplit

from svsg.video_functions import VideoRuntime

SDK = Path(__file__).resolve().parents[1] / "packages/query-sdk"
TOLERANCE = 1e-10


def cases(bundle):
    def call(op, **args):
        return {"kind": "call", "argument": {"id": "q", "op": op, **args}}

    w, h = bundle.width_px, bundle.height_px
    for f in bundle.frames:
        for x, y in ((0, 0), (w - 1, h - 1), (w // 2, h // 2), (min(4, w - 1), min(5, h - 1))):
            yield call("pixel_rgba", frame_index=f.frame_index, x=x, y=y)
        for box in ([0, 0, 1, 1], [0, 0, w, h], [w // 3, h // 3, w, h]):
            yield call("mean_rgba", frame_index=f.frame_index, box=box)
    for a, b in zip(bundle.frames, bundle.frames[1:], strict=False):
        yield call(
            "delta_rgba",
            before_frame=a.frame_index,
            after_frame=b.frame_index,
            x=min(4, w - 1),
            y=min(5, h - 1),
        )
    for m in bundle.motions:
        yield {"kind": "timing", "argument": m.segment_id}
        for mode, curves in (("sampled", m.samples), ("fitted", m.fits)):
            for name, curve in curves.items():
                if mode == "sampled":
                    knots = curve.knots
                    times = {knots[0][0], knots[-1][0], knots[len(knots) // 2][0]}
                    times.add((knots[0][0] + knots[min(1, len(knots) - 1)][0]) / 2)
                    times.add(knots[-1][0] + 0.001)
                else:
                    a, b = curve.t_start_ms, curve.t_end_ms
                    times = {a, b, a + (b - a) * 0.17, (a + b) / 2, b + 0.001}
                for t in sorted(times):
                    yield call(
                        "motion_value", segment_id=m.segment_id, name=name, mode=mode, t_ms=t
                    )
        yield call("motion_value", segment_id=m.segment_id, name="constructor", t_ms=m.t_start_ms)
    f = bundle.frames[0].frame_index if bundle.frames else 0
    for args in ({"x": w, "y": 0}, {"x": False, "y": 0}, {"x": 0, "y": 0, "extra": 1}):
        yield call("pixel_rgba", frame_index=f, **args)
    yield call("pixel_rgba", frame_index=987654, x=0, y=0)
    yield call("mean_rgba", frame_index=f, box=[0, 0, 0, 1])
    yield call("delta_rgba", before_frame=f, after_frame=f, x=0, y=0)
    yield call("motion_value", segment_id="not_exported", name="x", t_ms=0)


def expected(rt, case):
    if case["kind"] == "call":
        return rt.call(case["argument"])
    m = next(m for m in rt.bundle.motions if m.segment_id == case["argument"])
    t = m.timing
    visible = dict(
        t_start_ms=m.t_start_ms, t_end_ms=m.t_end_ms, duration_ms=m.t_end_ms - m.t_start_ms
    )
    d = t.estimated_design if t else None
    return dict(
        visible_change=t.visible_change.model_dump() if t else visible,
        estimated_design=d.model_dump(
            include={"t_start_ms", "t_end_ms", "duration_ms", "easing", "rmse"}
        )
        if d
        else None,
        design_unavailable_reason=t.design_unavailable_reason if t else "legacy_missing_timing",
    )


def equivalent(a, b, float_ok=False):
    if type(a) is dict:
        return (
            type(b) is dict
            and a.keys() == b.keys()
            and all(
                equivalent(v, b[k], k == "value" and a.get("op") == "motion_value")
                for k, v in a.items()
            )
        )
    if isinstance(a, (tuple, list)):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(equivalent(x, y) for x, y in zip(a, b, strict=True))
        )
    if type(a) in (int, float):
        return type(b) in (int, float) and (abs(a - b) <= TOLERANCE if float_ok else a == b)
    return type(a) is type(b) and a == b


@contextmanager
def browser_runtime():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge", headless=True)
        try:
            yield browser
        finally:
            browser.close()


def browser_results(browser, path, bundle, suite):
    # Serve only this case's enumerated artifacts via local, intercepted browser fetches.
    files = {"/functions.json": path, "/run-cases.mjs": SDK / "test/run-cases.mjs"}
    files.update({"/" + p.name: p for p in (SDK / "dist").glob("*.js")})
    files.update({"/" + f.raster_file: path.parent / f.raster_file for f in bundle.frames})

    def route(request):
        resource = urlsplit(request.request.url).path
        if resource == "/":
            request.fulfill(content_type="text/html", body="<!doctype html><title>SDK test</title>")
        elif resource in files:
            mime = "text/javascript" if resource.endswith((".js", ".mjs")) else "application/json"
            request.fulfill(path=files[resource], content_type=mime)
        else:
            request.abort()

    with browser.new_context() as context:
        context.route("**/*", route)
        page = context.new_page()
        page.goto("http://127.0.0.1/")
        return page.evaluate(
            """async cases => {
          const {openVideoFunctions} = await import('/index.js');
          const {runCases} = await import('/run-cases.mjs');
          return runCases(await openVideoFunctions('/functions.json'),cases);
        }""",
            suite,
        )


def compare(path, browser):
    rt = VideoRuntime.load(path)
    suite = list(cases(rt.bundle))
    proc = subprocess.run(
        ["node", str(SDK / "test/query.mjs"), str(path)],
        input=json.dumps(suite),
        capture_output=True,
        text=True,
        encoding="utf8",
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    received = json.loads(proc.stdout)
    node_counts, node_error = score(rt, suite, received)
    result = dict(
        manifest=path.parent.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        counts=node_counts,
        max_motion_error=node_error,
    )
    if browser:
        counts, maximum = score(rt, suite, browser_results(browser, path, rt.bundle, suite))
        assert counts == node_counts
        result.update(browser_counts=counts, browser_max_motion_error=maximum)
    return result


def score(rt, suite, received):
    counts = Counter()
    maximum = 0
    for case, reply in zip(suite, received, strict=True):
        op = case["argument"]["op"] if case["kind"] == "call" else "timing"
        try:
            result = expected(rt, case)
        except (ValueError, OSError, TypeError):
            assert not reply["ok"], (case, reply)
            counts["rejected"] += 1
        else:
            assert reply["ok"] and equivalent(result, reply["result"]), (case, result, reply)
            if op == "motion_value":
                maximum = max(maximum, abs(result["value"] - reply["result"]["value"]))
            counts["accepted"] += 1
        counts[op] += 1
    return counts, maximum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifests", type=Path, nargs="*")
    p.add_argument("--out", type=Path)
    p.add_argument("--browser", action="store_true", help="also run the same suite in Edge")
    args = p.parse_args()
    paths = args.manifests or sorted((SDK / "test/data").glob("*/functions.json"))
    with browser_runtime() if args.browser else nullcontext(None) as browser:
        results = [compare(path, browser) for path in paths]
        version = browser.version if browser else None
    output = json.dumps(
        dict(absolute_motion_tolerance=TOLERANCE, browser_version=version, results=results),
        ensure_ascii=False,
        indent=2,
    )
    print(output)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
