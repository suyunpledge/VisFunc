"""Paired V0/V3 model runs on the complete, frozen M1 holdout."""

import argparse
import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from motion_corpus import BENCH, cases, save
from motionspec.spec import summarize
from strong_client import MODELS, Ledger, PaidModels, missing_completion
from strong_eval import media, trial, write_result
from strong_inputs import analyze, frame_data
from strong_report import delivery_status, histories


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(work):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(61127)
    manifest = {"split": "m1-test", "sources": {}, "scenes": {}}
    for source in ("qt", "browser"):
        corpus = BENCH / "corpus" / f"{source}-m1-test.zip"
        manifest["sources"][source] = digest(corpus.read_bytes())
        with ZipFile(corpus) as clips:
            for case in cases(source, "m1-test"):
                scene = case["id"]
                folder = work / "inputs" / scene
                folder.mkdir(parents=True, exist_ok=True)
                video = folder / "clip.mp4"
                video.write_bytes(clips.read(scene + "/video.mp4"))
                spec = analyze(video, sheets=False, raw_frames=False)
                summary = summarize(spec)
                (folder / "summary.txt").write_bytes(summary.encode())
                frames, times = frame_data(video)
                sparse = []
                # Sample the full clip in both conditions, including Chromium's variable PTS.
                for i in sorted(
                    {
                        int(np.argmin(abs(times - t)))
                        for t in np.linspace(times[0], times[-1], min(8, len(times)))
                    }
                ):
                    name = f"frame-{i}.png"
                    ok, encoded = cv2.imencode(".png", frames[i])
                    if not ok:
                        raise ValueError("failed to encode sparse frame")
                    (folder / name).write_bytes(encoded.tobytes())
                    sparse.append([name, round(float(times[i]), 3)])
                save(
                    folder / "media.json", {"size": list(frames[0].shape[1::-1]), "sparse": sparse}
                )
                manifest["scenes"][scene] = {
                    "source": source,
                    "family": case["family"],
                    "video_sha256": digest(video.read_bytes()),
                    "summary_sha256": digest(summary.encode()),
                    "sparse": [[t, digest((folder / name).read_bytes())] for name, t in sparse],
                    "payloads": {
                        f"{m}/{cond}": digest(
                            json.dumps(media(folder, m, cond, 0)[0], sort_keys=True).encode()
                        )
                        for m in MODELS
                        for cond in ("V0", "V3")
                    },
                }
    save(work / "inputs.json", manifest)


def check_connection(base_url):
    """Verify TLS before dispatching a batch. Send no key or inference payload."""
    endpoint = base_url if base_url.endswith("/responses") else base_url + "/chat/completions"
    try:
        with urlopen(Request(endpoint, method="HEAD"), timeout=22):
            pass
    except HTTPError:
        pass  # Even a 401 or 405 proves that TLS completed and HTTP responded.


def archive_receipts(work, output):
    manifest = json.loads((work / "inputs.json").read_bytes())
    sessions = set()
    staged = output.with_suffix(".partial")
    if staged == output:
        raise ValueError("choose a ZIP filename for the receipts")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for scene, item in manifest["scenes"].items():
            for model in MODELS:
                for cond in ("V0", "V3"):
                    name = f"{model}-{scene}-{cond}.json"
                    data = (work / "trials" / name).read_bytes()
                    for attempt in histories(json.loads(data)):
                        if (
                            (attempt["scene"], attempt["model"], attempt["condition"])
                            != (scene, model, cond)
                            or attempt["media_sha256"] != item["video_sha256"]
                            or attempt["payload_sha256"] != item["payloads"][f"{model}/{cond}"]
                            or attempt["session_uuid"] in sessions
                        ):
                            raise ValueError(f"receipt differs from the frozen trial: {name}")
                        sessions.add(attempt["session_uuid"])
                    archive.writestr(name, data)
    staged.replace(output)


def run(work, slots, model, workers, recover):
    manifest = json.loads((work / "inputs.json").read_bytes())
    out = work / "trials"
    out.mkdir(exist_ok=True)
    tasks = []
    for scene in manifest["scenes"]:
        for cond in ("V0", "V3"):
            path = out / f"{model}-{scene}-{cond}.json"
            previous = json.loads(path.read_bytes()) if path.exists() else None
            if previous:
                last = previous["attempts"][-1] if previous["attempts"] else {}
                status = last.get("status")
                temporary = status in (0, 408, 429) or (
                    status is not None and (500 <= status <= 599 or missing_completion(last))
                )
                if (
                    not recover
                    or delivery_status(previous) != "transport_fail"
                    or "previous" in previous
                    or not temporary
                ):
                    continue
            tasks.append((scene, cond, path, previous))
    if not tasks:
        return
    random.Random(61127).shuffle(tasks)
    api = PaidModels(slots, Ledger(work / "cost.sqlite", 8), [model], budget_seed_tariff=True)
    check_connection(api.slots[model].base_url)
    paused = threading.Event()
    lock = threading.Lock()
    consecutive = 0

    def one(task):
        nonlocal consecutive
        if paused.is_set():
            return
        scene, cond, path, previous = task
        folder = work / "inputs" / scene
        expected = manifest["scenes"][scene]
        result = trial(
            api,
            folder,
            model,
            cond,
            None,
            0,
            expected_payload_sha256=expected["payloads"][f"{model}/{cond}"],
        )
        if (
            result["payload_sha256"] != expected["payloads"][f"{model}/{cond}"]
            or result["media_sha256"] != expected["video_sha256"]
        ):
            raise RuntimeError("input differs from frozen manifest")
        result["session_uuid"] = uuid4().hex
        if previous:
            result["previous"] = previous
        write_result(path, result)
        print(path.stem, result.get("failure", "ok"), flush=True)
        with lock:
            attempts = result["attempts"]
            status = attempts[-1]["status"] if attempts else None
            network_failure = status == 0 or bool(attempts and missing_completion(attempts[-1]))
            consecutive = consecutive + 1 if network_failure else 0
            if (
                status in (401, 402, 403)
                or consecutive >= workers
                or result.get("failure") == "budget_limit"
            ):
                if not paused.is_set():
                    print(
                        "Paused dispatch after repeated transport, account or budget failure.",
                        flush=True,
                    )
                paused.set()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "run", "recover", "archive"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--providers", type=Path)
    parser.add_argument("--output", type=Path, help="verified receipt archive destination")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.work)
    elif args.step == "archive":
        if not args.output:
            parser.error("archive requires --output")
        archive_receipts(args.work, args.output)
    elif args.providers and args.model:
        run(args.work, args.providers, args.model, args.workers, args.step == "recover")
    else:
        parser.error("run and recover require --providers and --model")
