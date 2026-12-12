"""Offline Chromium fixtures for mixed effects and negative controls, without an analyzer."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTH, HEIGHT, FPS = 448, 256, 30
FAMILIES = ("recolor", "reveal", "conceal", "move", "fade", "fade_move", "grow", "zoom")
PALETTE = [
    [29, 123, 196],
    [207, 76, 49],
    [21, 150, 116],
    [156, 68, 201],
    [212, 142, 40],
    [54, 95, 218],
    [169, 41, 84],
    [39, 163, 176],
]
HTML = """
<style>
body {margin:0}
article {position:absolute; left:50%; top:50%; display:flex; box-sizing:border-box;
  align-items:center; justify-content:center; gap:10px; overflow:hidden;
  color:white; font:600 15px Arial; white-space:nowrap}
i {display:block; width:12px; height:12px; border:2px solid; border-radius:50%}
</style>
<article><i></i><span></span></article>
<script>
const card = document.querySelector("article")
window.paint = ([c, p]) => {
  const rgb = c.rgb.map((v,i) => Math.round(v + p*(c.end[i]-v)))
  const q = c.family === "conceal" ? 1-p : p
  const polygon = [[0,0],[2*q,0],[0,2*q]].map(([x,y]) =>
    ((c.flipX ? 1-x : x)*100)+"% "+((c.flipY ? 1-y : y)*100)+"%").join(",")
  const x = c.dx*(p-.5), y = c.dy*(p-.5)
  document.body.style.background = c.dark ? "#152030" : "#eef1f8"
  document.querySelector("span").textContent = c.text
  Object.assign(card.style, {
    backgroundColor:"rgb("+rgb.join(",")+")",
    borderRadius:c.radius+"px",
    opacity:c.family.startsWith("fade") ? p : 1,
    width:(c.width+(c.family==="grow" ? p*74 : 0))+"px",
    height:c.height+"px",
    clipPath:["reveal","conceal"].includes(c.family) ? "polygon("+polygon+")" : "none",
    transform:"translate(-50%,-50%) translate("+x+"px,"+y+"px) scale("+
      (c.family==="zoom" ? .68+p*.45 : 1)+")"
  })
}
</script>
"""


def design(seed, family):
    rng = random.Random(seed)
    a, b = rng.sample(PALETTE, 2)
    moving = family in {"move", "fade_move", "recolor"}
    return dict(
        family=family,
        start=rng.randint(6, 10),
        duration=rng.randint(13, 20),
        width=rng.randrange(134, 192, 2),
        height=rng.randrange(52, 96, 2),
        radius=rng.choice([0, 4, 9, 13]),
        text=rng.choice(["Studio", "Library", "Track 7"]),
        dx=rng.choice([-1, 1]) * rng.randrange(46, 118, 2) if moving else 0,
        dy=rng.randrange(-34, 36, 2) if moving else 0,
        rgb=a,
        end=b if family == "recolor" else a,
        dark=rng.choice([True, False]),
        flipX=rng.choice([True, False]),
        flipY=rng.choice([True, False]),
        crf=rng.choice([20, 24, 28]),
    )


def render(page, path, case):
    count = case["start"] + case["duration"] + 8
    cache = {}
    frames = []
    for index in range(count):
        tick = max(0, min(case["duration"], index - case["start"]))
        if tick not in cache:
            p = tick / case["duration"]
            if case.get("curve") == "smoothstep":
                p = p * p * (3 - 2 * p)
            page.evaluate("args => window.paint(args)", [case, p])
            cache[tick] = page.screenshot(type="png")
        frames.append(cache[tick])
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-framerate",
            str(FPS),
            "-c:v",
            "png",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-crf",
            str(case["crf"]),
            "-bf",
            "0",
            "-n",
            str(path),
        ],
        input=b"".join(frames),
        check=True,
    )
    return count


def generate(
    root: Path, seed: int, repeats: int, executable=None, *, mixed=False, border_check=False
):
    if border_check:
        mixed = True
    if repeats < 1 or (mixed and repeats % 4):
        raise ValueError("mixed captures require a positive multiple of four repeats")
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, offline=True)
        page.set_content(HTML)
        if mixed:
            page.add_style_tag(
                content="""
              article {font: bold 13px Arial; box-shadow: inset 0 0 0 2px #ffffff69}
              i {border:0; width:13px; height:13px; background:#fff; border-radius:2px;
                 transform: rotate(45deg)}
              article::after {content:""; width:16px; height:2px; background:#ffffffb3}
            """
            )
        if border_check:
            page.add_style_tag(content="article {box-shadow: inset 0 0 0 4px #ffffff69}")
        version = browser.version
        for family in ("grow", "move", "zoom", "recolor") if border_check else FAMILIES:
            for i in range(repeats):
                n = len(rows)
                prefix = "border:" if border_check else "mixed:" if mixed else ""
                key = hashlib.sha256(f"{prefix}{seed}:{n}".encode()).hexdigest()[:12]
                case = design(seed + n, family)
                if mixed:
                    case.update(
                        text=("LAB", "FILES", "SORT", "ITEM 4")[i % 4],
                        curve="smoothstep" if i % 4 >= 2 else "linear",
                    )
                path = root / (key + ".mp4")
                count = render(page, path, case)
                rows.append(
                    dict(
                        id=key,
                        design=case,
                        frames=count,
                        repeat=i,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
            print(f"{len(rows)} clips", flush=True)
        browser.close()
    manifest = dict(seed=seed, chromium=version, fps=FPS, width=WIDTH, height=HEIGHT, rows=rows)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--mixed", action="store_true", help="new style, linear and smoothstep")
    parser.add_argument("--border-check", action="store_true", help="four-pixel border controls")
    args = parser.parse_args()
    generate(
        args.root,
        args.seed,
        args.repeats,
        args.executable,
        mixed=args.mixed,
        border_check=args.border_check,
    )
