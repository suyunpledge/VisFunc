# Quick Start visual demo

These files are generated from the same `motionspec.synth.slide()` recording as
the root README's Quick Start. The GIF, evidence image and summary describe one
run of the analyzer; the summary excerpt in each root README is copied from its
table cells by the generation script.

## Rebuild

Install Python 3.11+ and FFmpeg, then run from the repository root:

```bash
python -m pip install -e "./packages/motionspec"
python scripts/build_readme_demo.py
```

The script creates the default 640 × 400, 60 fps `slide.mp4`, runs
`python -m motionspec analyze slide.mp4 -o analysis`, and copies its actual
`summary.md`, `spec.json`, `overview.png`, `s1.png` and source-frame evidence here.
The summary and spec retain their relative evidence references.

For display, FFmpeg samples the MP4 at 30 fps and adds a 300 ms opening hold and
a 1,200 ms closing hold to `slide.gif`. Motion runs at its original speed; these
extra holds are absent from the measured MP4. Each GIF loop lasts about 2.3 s.
The original clip contains 47 frames; its first-to-last timestamp span is
766.667 ms, while its encoded playback duration includes the final frame.

The analyzer measures a 299.4 px rightward displacement, visible from 167–517 ms,
and estimates an `out-cubic` design interval of 167–567 ms. The synthetic source
was authored for a 300 px, 400 ms move. The distinction between visible timing
and estimated design timing is preserved in the displayed output.

Rebuilding with another codec or OpenCV release can change pixels and hashes;
the script regenerates the evidence and README excerpts together. It does not
rewrite historical benchmark results.
