"""Rebuild the frozen RGB frames and scoring masks from the pinned OVIS RGBD source."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def checked_source(cache, name, digest, revision):
    import requests

    target = cache / name
    if not target.exists():
        url = f"https://huggingface.co/datasets/QuanzhuNiu/OVIS_RGBD/resolve/{revision}/{name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with requests.get(url, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with tmp.open("wb") as writer:
                for chunk in response.iter_content(1024 * 1024):
                    writer.write(chunk)
        with tmp.open("rb") as reader:
            if hashlib.file_digest(reader, "sha256").hexdigest() != digest:
                raise ValueError(f"download checksum mismatch: {name}")
        tmp.replace(target)
    with target.open("rb") as reader:
        if hashlib.file_digest(reader, "sha256").hexdigest() != digest:
            raise ValueError(f"source checksum mismatch: {name}")
    return target


def rebuild(trial, root):
    from pycocotools.mask import decode

    study = json.loads((trial / "study.json").read_bytes())
    sources = json.loads((trial / "sources.json").read_bytes())
    plan = json.loads((trial / "plan.json").read_bytes())
    cache = root / "source"
    revision = study["source_revision"]
    annotations = checked_source(
        cache, "annotations/annotations_train.json", sources["annotations_sha256"], revision
    )
    by_id = {a["id"]: a for a in json.loads(annotations.read_bytes())["annotations"]}
    sums = {a["sequence"]: a["source_rgbd_sha256"] for a in sources["sequence_sources"]}
    cases = {case["source"]: case for case in plan["cases"].values()}
    for rec in study["source_metadata"]:
        seq = rec["seq"]
        case = cases[seq]
        dest = root / study["dataset"] / seq
        dest.mkdir(parents=True, exist_ok=True)
        for j, (i, name) in enumerate(zip(case["frame_ids"], rec["names"], strict=True)):
            raw = checked_source(cache, f"train/{name}", sums[seq][j], revision)
            frame = dest / f"{i:06d}.png"
            mask = dest / f"{i:06d}.mask.png"
            with Image.open(raw) as im:
                if im.mode != "RGBA":
                    raise ValueError("expected RGB plus depth")
                im.convert("RGB").save(frame, compress_level=1)
                ids = np.zeros((im.height, im.width), np.uint16)
            for k, ident in enumerate(rec["people"]):
                rle = by_id[ident]["segmentations"][i]
                if rle:
                    visible = decode(rle).astype(bool)
                    overlap = visible & (ids != 0)
                    ids[visible] = 2000 + k
                    ids[overlap] = 10000
            Image.fromarray(ids).save(mask)
            for path, field in ((frame, "image_sha256"), (mask, "mask_sha256")):
                if hashlib.sha256(path.read_bytes()).hexdigest() != case[field][j]:
                    raise ValueError(f"derived PNG checksum mismatch: {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    rebuild(args.trial, args.data)
