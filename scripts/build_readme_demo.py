"""Rebuild the README's Quick Start recording, evidence and summary excerpt.

Run from the repository root after installing ./packages/motionspec. FFmpeg is
only used to make the display GIF; the analyzer measures the original MP4.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from motionspec.synth import slide, write_video


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs" / "assets" / "quickstart"
START = "<!-- quickstart-demo:start -->"
END = "<!-- quickstart-demo:end -->"


def demo_block(summary: str, *, chinese: bool) -> str:
    """Display selected cells from the real summary without inventing numbers."""
    rows = [line for line in summary.splitlines() if line.startswith("| s")]
    if len(rows) != 1:
        raise ValueError(f"expected one Quick Start segment, got {len(rows)}")
    sid, visible, design, kind, change, _, confidence = (
        cell.strip() for cell in rows[0].strip("|").split("|")
    )
    cells = [
        f"{sid} · {kind} · {confidence}",
        change,
        f"{'可见变化' if chinese else 'Visible'}: {visible}",
        f"{'估计设计时序' if chinese else 'Estimated design'}: {design}",
    ]
    excerpt = "<br>".join(f"<code>{html.escape(cell)}</code>" for cell in cells)
    heading = "### 3 秒看懂：录屏 → 证据 → 测量" if chinese else "### In three seconds: recording → evidence → measurements"
    left = "输入：卡片右移的录屏" if chinese else "Input: a card sliding right"
    right = "输出：检测区域 + 测量摘要" if chinese else "Output: detected region + measured summary"
    gif_alt = "快速上手示例：Quick setup 卡片向右滑动" if chinese else "Quick Start recording: the Quick setup card slides right"
    evidence_alt = "分析器输出的证据图，s1 框标出卡片移动区域" if chinese else "Analyzer evidence image: s1 marks the region containing the card movement"
    description = (
        "把录屏和 `summary.md` 一起交给模型：从画面辨认控件，用测量值解释它怎么动。"
        if chinese else
        "Give the model the recording and `summary.md`: identify the control from the pixels, then quantify its motion from the measurements."
    )
    links = (
        "[完整摘要](docs/assets/quickstart/summary.md) · [轨迹与拟合证据图](docs/assets/quickstart/s1.png) · "
        "[原始 MP4](docs/assets/quickstart/slide.mp4) · [重新生成](docs/assets/quickstart/README.md)"
        if chinese else
        "[Full summary](docs/assets/quickstart/summary.md) · [Trajectory and curve evidence](docs/assets/quickstart/s1.png) · "
        "[Source MP4](docs/assets/quickstart/slide.mp4) · [Rebuild this demo](docs/assets/quickstart/README.md)"
    )
    note = (
        "GIF 增加了首尾停顿以便观察；摘要测量的是原始 60 fps 视频，区分可见变化与曲线拟合的估计设计时序。"
        if chinese else
        "The GIF adds opening and closing pauses for viewing. Measurements use the original 60 fps video and distinguish visible change from the curve-fitted design estimate."
    )
    return f"""{START}
{heading}

{description}

<table>
<tr><th>{left}</th><th>{right}</th></tr>
<tr>
<td width="50%" valign="top"><img src="docs/assets/quickstart/slide.gif" width="400" alt="{gif_alt}"></td>
<td width="50%" valign="top"><img src="docs/assets/quickstart/overview.png" width="400" alt="{evidence_alt}"><br>{excerpt}</td>
</tr>
</table>

{links}

{note}
{END}"""


def main() -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("FFmpeg is required to rebuild the README GIF.")
    # Keep generation outside the checkout, then replace only known demo files.
    with TemporaryDirectory(prefix="visfunc-readme-") as directory:
        work = Path(directory)
        frames, _ = slide()
        write_video(work / "slide.mp4", frames)
        subprocess.run(
            [sys.executable, "-m", "motionspec", "analyze", "slide.mp4", "-o", "analysis"],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(work / "slide.mp4"),
                "-filter_complex",
                "fps=30,tpad=start_mode=clone:start_duration=0.3:stop_mode=clone:stop_duration=1.2,"
                "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a",
                "-loop", "0", str(work / "slide.gif"),
            ],
            check=True,
        )
        summary = (work / "analysis" / "summary.md").read_text(encoding="utf-8")
        spec = json.loads((work / "analysis" / "spec.json").read_text(encoding="utf-8"))
        if len(spec["segments"]) != 1:
            raise ValueError("Quick Start demo should contain exactly one detected segment")
        updates = {}
        for filename, chinese in (("README.md", False), ("README.zh.md", True)):
            path = ROOT / filename
            original = path.read_text(encoding="utf-8")
            if original.count(START) != 1 or original.count(END) != 1:
                raise ValueError(f"{filename}: expected one pair of demo markers")
            before, remainder = original.split(START, 1)
            _, after = remainder.split(END, 1)
            updates[path] = before + demo_block(summary, chinese=chinese) + after
        DESTINATION.mkdir(parents=True, exist_ok=True)
        for stale in DESTINATION.glob("frame-*.png"):
            stale.unlink()
        for source in (work / "analysis").iterdir():
            shutil.copyfile(source, DESTINATION / source.name)
        for filename in ("slide.mp4", "slide.gif"):
            shutil.copyfile(work / filename, DESTINATION / filename)
        for path, contents in updates.items():
            path.write_text(contents, encoding="utf-8")
    print(f"Rebuilt {DESTINATION.relative_to(ROOT)} and both README demo excerpts.")


if __name__ == "__main__":
    main()
