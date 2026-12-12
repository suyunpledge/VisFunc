# VisFunc

English · [中文](README.zh.md)

**VisFunc turns images, recordings and desktop actions into visual evidence you can verify.** Start with the [measurement summary](packages/motionspec/README.md) to see when, where and how much changed. Check uncertain details against the [pixel, contour and spatial queries](svsg/README.md).

<!-- quickstart-demo:start -->
### In three seconds: recording → evidence → measurements

Give the model the recording and `summary.md`: identify the control from the pixels, then quantify its motion from the measurements.

<table>
<tr><th>Input: a card sliding right</th><th>Output: detected region + measured summary</th></tr>
<tr>
<td width="50%" valign="top"><img src="docs/assets/quickstart/slide.gif" width="400" alt="Quick Start recording: the Quick setup card slides right"></td>
<td width="50%" valign="top"><img src="docs/assets/quickstart/overview.png" width="400" alt="Analyzer evidence image: s1 marks the region containing the card movement"><br><code>s1 · transform · high</code><br><code>tracked anchor moves (+299.4, +0) px</code><br><code>Visible: 167-517 (350 ms)</code><br><code>Estimated design: out-cubic, 167-567 (400 ms)</code></td>
</tr>
</table>

[Full summary](docs/assets/quickstart/summary.md) · [Trajectory and curve evidence](docs/assets/quickstart/s1.png) · [Source MP4](docs/assets/quickstart/slide.mp4) · [Rebuild this demo](docs/assets/quickstart/README.md)

The GIF adds opening and closing pauses for viewing. Measurements use the original 60 fps video and distinguish visible change from the curve-fitted design estimate.
<!-- quickstart-demo:end -->

### Moving fills, diagonal wipes and fixed-centre resizing

VisFunc measures movement and fill colour on separate timelines. It distinguishes the travel of a diagonal edge from the area revealed and tracks opposite sides of a centred resize. Run `motionspec analyze clip.mp4 -o result --compact-summary` for one line per segment, including visible timing, estimated design timing and reasons for uncertainty.

On **32 synthetic Chromium clips with inset borders**, both models received only measurements from the full frame sequence. The number of clips with every field correct rose from **14 to 29 for MiMo V2.6 Flash** and **15 to 29 for Pro**. Compact summaries also scored 29 each with 32% fewer input tokens including the question. Both models missed two centred resizes. The M1 table below uses a different corpus and metric. [Paired requests, failures, costs and reproduction](bench/results/20261212-surface-motion/report.md)

**MiMo pay-as-you-go jobs now choose the request order automatically.** New inputs put the question first. Repeated visual requests can reuse a recent order when the full content matches. Across two independent jobs on the same eight clips, cached input rose from 35.00% to 70.34%, charges fell 48.2%, and both jobs scored 67/80. On a separate 20-clip comparison, automatic ordering cost 21.9% less than always putting the question first, with 157/200 fully correct answers versus 162/200. Frames with compact measurements scored 40/40 under both policies. [Ordering, cost and accuracy](bench/results/20261212-auto-cache/report.md)

Resuming a job restores metered receipts to avoid duplicate charges. Python and TypeScript query runtimes retain up to four verified frames per task within 64 MiB. [Earlier fixed-order comparison and local cache](bench/results/20261212-surface-motion/cache/report.md)

### M1 holdout results

Each cell shows the **mean scene score with visual input alone → with the same input plus a measurement summary**. Three models answered independently on 42 frozen UI clips, giving 126 trials per condition.

| Model | Qt animations, 30 clips | Chromium recordings, 12 clips |
| --- | ---: | ---: |
| GPT-6.1 Sol | 81.0% → 93.8% | 75.0% → 100.0% |
| MiMo V2.6 Flash | 24.8% → 93.8% | 37.5% → 83.3% |
| Doubao Seed 2.1 Pro | 30.1% → 77.1% | 38.2% → 100.0% |
| Three-model mean | 45.3% → 88.2% | 50.2% → 94.4% |

On clips where both answers were valid, the summary still improved MiMo’s mean score by 47.1 / 47.9 percentage points (Qt / Chromium), Seed’s by 51.8 / 42.7, and GPT’s by 8.4 / 10.0. These clips cover held-out examples of familiar UI motion families.

GPT received eight timestamped frames spanning each clip. MiMo and Seed received the original video. Only the locally measured full-video summary differed between conditions. Valid answers went from 88/126 to 116/126. Answers with the correct count and every applicable field went from 21/126 to 107/126. Format and transport failures score zero. [Paired intervals, failures and raw answers](bench/results/20261128-m1-model-comparison/report.md)

<details>
<summary>Historical comparison on a separate 24-clip holdout, including dense frames and OpenCV</summary>

| Input or measurement method | Qt animations (12 held out) | Chrome recordings (12 held out) | Valid answers / 72 |
| --- | ---: | ---: | ---: |
| Video or timestamped sparse frames | 48.1% | 52.3% | 60 |
| Dense timestamped frames | 37.7% | 42.1% | 49 |
| Model measures the clip with OpenCV in a sandbox | 39.0% | 51.2% | 39 |
| **Video or sparse frames + VisFunc summary** | **82.7%** | **78.2%** | **69** |

This model comparison used the analyzer before four-edge tracking was introduced. The three models answered once per condition on the same clips. MiMo and Seed received video, GPT received timestamped frames. Each scene score counts the applicable motion fields and the number of animations. Scenes and models have equal weight. Missing fields earn no credit, and failed answers score zero. Actual input token counts varied between the dense-frame and summary conditions. The Qt clips were rendered and the Chrome clips recorded from local test pages. [Benchmark, confidence intervals and raw answers](bench/results/20261127-strong-baselines/report.md)

**MiMo and Seed gained the most from the summary.** GPT already scored 91.7% on Chrome with sparse frames and 95.8% with dense frames. Its OpenCV scripts also produced fully correct answers on all nine Chrome clips for which it returned a valid answer. MiMo hit its output limit on 21 dense-frame tasks. These delivery differences matter when a program consumes the result.

| Model | Qt, visual input alone → with summary | Chrome, visual input alone → with summary |
| --- | ---: | ---: |
| MiMo V2.6 Flash | 32.2% → 80.9% | 27.8% → 63.9% |
| Doubao Seed 2.1 Pro | 39.0% → 71.2% | 37.5% → 72.2% |
| GPT-6.1 Sol | 73.1% → 95.8% | 91.7% → 98.6% |

</details>

## Quick start

From the repository root with Python 3.11+, install the motion analyzer. Once installed, measurement runs locally without a model key.

```bash
python -m pip install -e "./packages/motionspec"
```

Generate the sample recording and measure it. For your own recording, replace `slide.mp4` in the last command.

```bash
python -c "from motionspec.synth import slide, write_video; frames, _ = slide(); write_video('slide.mp4', frames)"
python -m motionspec analyze slide.mp4 -o slide-out
```

Open `slide-out/summary.md`. The card's tracked anchor moves **299.4 px right**. The change is visible from **167 to 517 ms (350 ms)**. Fitting an `out-cubic` curve puts the design interval at **167 to 567 ms (400 ms)**. The sample was authored to move 300 px in 400 ms. Near the end it travels less than a pixel per frame.

Give the model the clip (or timestamped frames) and the contents of `summary.md`. A useful question for this sample is “Which element moved, how far, and what supports each duration?” The adjacent `spec.json` contains the underlying measurements, and the evidence images let you inspect the detected region. [Motion guide](packages/motionspec/README.md)

### How reliable are the measurements?

On **56 synthetic clips from seven previously untested motion families**, the analyzer frozen for the V2 evaluation scored **60.8%** (95% scene-bootstrap interval **51.3–69.8%**). All scored fields and the segment count were correct on **17/56** clips. It missed 25 of 88 reference segments and produced one extra. Simultaneously expanding panels scored 95.8%, while staggered rotations scored 2.9%. The archive, design truth and scoring rules were frozen before analysis. A separate eight-clip spring-zoom series repeats a mechanism already present in the project. [Per-family scores, intervals and replay](bench/results/20261127-novel-families/report.md)

The current analyzer also tracks oriented bounding boxes (OBBs) for separate, fully visible rectangular surfaces, measuring rotation, centre movement and scale independently. In a paired replay of the **eight known V2 staggered-rotation clips**, this raised the scene score from **2.9% to 97.1%**: all **24/24** reference segments were detected, and **7/8** clips had every scored field and count correct. The other 48 non-rotation scenes produced identical evaluation results. One rotation clip still has easing and timing errors. This corpus was consulted during development, so this is a regression result, not a new independent holdout. Use `--no-oriented-boxes` to disable the new path. [Rotation replay, limitations and reproduction](bench/results/20261130-rotation-review/report.md)

On the original analyzer-only holdout, mean scene scores were **69.8% on 30 Qt scenes** and **72.2% on 12 Chrome recordings**. All scored fields and the animation count were correct in 13/30 and 6/12 scenes. These scores compare the analyzer directly with the recorded ground truth. [Analyzer evaluation](docs/analyzer-evaluation-20261127.md)

The default analyzer tracks the four visible edges of a resizing panel and the motion of a displaced neighbour separately. On a fresh holdout from the same families, this raised the scene score from 70.6% to 91.1% on Qt and from 70.8% to 100% on Chrome. All 16 reflow scenes passed. Use `--no-layout-edges` to turn off four-edge tracking. Across 141 frozen clips, 48 scene scores improved and 93 stayed level. That revision reported one extra segment on an early Chrome paint and left some Qt fade endpoints unmeasured. [Default-tracker replay](bench/results/20261127-default-edges/report.md)

On a subsequent same-family holdout of 61 Qt and 12 Chromium recordings, the current analyzer found **112 of 113 reference segments**, up from 104, with one extra segment in both versions. It recovered the eight missing tracks in two-row swaps and measured both relative opacity endpoints in 12/12 fades (previously 0/12). Five fill-colour controls produced no opacity channel. Staggered moves stayed at 24/24 detected tracks. The paired field scores and remaining timing errors are in the [V3 evaluation](bench/results/20261127-v3-elements/report.md).

### What happens when the summary marks a field as uncertain?

`--mark-uncertain` is an opt-in diagnostic. For example, a pixel blend can come from a colour change or a fade. The marked summary explains why the opacity endpoints are uncertain and keeps the observed change visible. On 27 development clips, the option flagged **5 of 30** wrong or missing object fields. It also flagged 11 fields that were already within tolerance.

| Model | Mean scene score, ordinary → marked summary | True gaps answered correctly, out of the 5 flagged |
| --- | ---: | ---: |
| GPT-6.1 Sol | 95.7% → 96.0% | 5/5 → 5/5 |
| MiMo V2.6 Flash | 85.0% → 72.0% | 4/5 → 3/5 |
| Doubao Seed 2.1 Pro | 89.0% → 87.2% after transport recovery | 4/5 → 3/5 |

Both groups received identical visual input in independent sessions. GPT already recovered all five gaps with the ordinary summary. On one fade MiMo originally got both opacity endpoints right, then left both blank with the marker. Its format failures rose from 3 to 6. Seed's ordinary-summary score was 81.5% when two network failures counted as zero, and 89.0% after independent retries. The ordinary summary remains the default. [Paired results, both Seed scores and field-level errors](bench/results/20261127-uncertainty/report.md)

## Advanced use

### Query pixels and motion by time

Use a function when you need a reproducible answer at a particular frame, coordinate or timestamp. In the earlier 24-clip strong-baseline holdout, visual input plus the function catalogue and optional queries scored **46.9% on Qt and 66.0% on Chrome**, compared with **82.7% and 78.2%** for the summary. The query workflow delivered 50/72 valid answers and the summary delivered 69/72. Extra turns and delivery failures contributed to the gap. [Function-query comparison](bench/results/20261127-strong-baselines/report.md)

Install the image runtime from the repository root, then export the measurements and evidence frames from the quick start.

```bash
python -m pip install -e ".[functions]"
python -m motionspec functions slide-out/spec.json -o slide-functions
python -m motionspec query slide-functions/functions.json --list
```

Save this as `query.json` to read the top-left pixel in frame 0 and the tracked anchor's x coordinate at 250 ms.

```json
[
  {"id": "color", "op": "pixel_rgba", "frame_index": 0, "x": 0, "y": 0},
  {"id": "position", "op": "motion_value", "segment_id": "s1", "name": "x", "t_ms": 250}
]
```

```bash
python -m motionspec query slide-functions/functions.json query.json
```

The pixel result is `[41, 45, 49, 255]` with a timestamp and pixel hash. The motion result is `261.0 source_px` with provenance `motion_estimate`. The same runtime represents still images as pixels, regions, contours and spatial relations. [Video function protocol](docs/video-functions.md) · [Still-image guide](svsg/README.md)

Browser and Node clients can evaluate the same exported pixels, signed frame differences and motion curves locally with the read-only TypeScript SDK. [SDK examples](packages/query-sdk/README.md) · [Python parity and high-resolution replay measurements](bench/results/20261128-query-sdk-profile/report.md) · [60 fps scanner latency, dropped frames and C++ mask comparison](bench/results/20261128-screen-60fps/report.md)

## Desktop and image tools

Connect a Windows agent to the screen observation tools using its native stdio configuration, a loopback HTTP connector, or a skill bridge. [Client setup (中文)](deployment/windows/harnesses.zh.md) · [Verification across 37 integration targets](bench/results/20261204-harness-mcp/README.md)

The motion scanner and screen watcher can use a shared C++ color mask. Both fall back automatically when the library is unavailable. [Build and selection](packages/motionspec/README.md#optional-c-color-mask) · [60 fps production replay](bench/results/20261128-native-color-mask/report.md)

On Windows x64, extract the portable bundle and double-click `Start.cmd` to start the image API and desktop MCP server. [Deployment guide (中文)](deployment/windows/README.zh.md) · [Production hardening (中文)](docs/agent-production-20261123.md)

Prebuilt bundles are on GitHub Releases: [desktop bundle (with the Tianshu one-click connector)](https://github.com/suyunpledge/VisFunc/releases/download/v2026.11.29/SVSG-Windows-x64-Desktop.zip) · [full bundle (adds local detectors, Qt and FFmpeg)](https://github.com/suyunpledge/VisFunc/releases/download/v2026.11.29/SVSG-Windows-x64.zip) · [release page and checksums](https://github.com/suyunpledge/VisFunc/releases/tag/v2026.11.29). For Tianshu Harness only, extract and double-click `Connect-Tianshu.cmd` to register, start and verify the screen MCP server in one step.

### Read subtitles and UI icons

Install local OCR to read Chinese and English captions and locate icons in screenshots or exported video frames. Results include source-pixel boxes and frame provenance. A verified word gap in a caption or code is recorded in `spacing_review`. Automatic subtitle search keeps likely titles in `detached_text_candidates`. For video manifests it can also resolve a fluctuating title box using nearby frames, with the supporting indices in `temporal_review`. A requested `--frame` receives the same review as that frame in the full sequence.

Use `--player-toolbar` for bottom-bar icons and player readouts. `--icon-dir` selects your own PNG template bank. `--fallback-icon-dir` first runs the built-in toolbar detector, then checks unused positions against your templates with support from nearby controls. [Evaluation and options](docs/subtitle-icon-evaluation-20261122.md) · [Earlier recording results](docs/player-recordings-20261122.md) · [Temporal OCR and unfamiliar icon styles](docs/temporal-player-overlays-20261122.md)

The latest recording benchmark measures opening-title false positives, raised captions, and volume and fullscreen controls across five players, including a held-out Shaka Player skin. [Results and reproduction steps](docs/volume-title-player-20261122.md)

```bash
python -m pip install -e ".[overlays]" -e "./packages/motionspec"
motionspec overlays screenshot.png
motionspec overlays slide-functions/functions.json --player-toolbar
```

These rules were tuned on video captions and player toolbars. On ordinary application screens they report a forward arrow as a play button and can give several different readings for the same text; use `screen-text` below instead.

### For agents: wait for the screen, find where to click, read the text

`motionspec agent-mcp` is a resident MCP server. Once an agent client registers it, the agent can call these tools:

- `wait_for_settle` observes longer operations or input from another tool. Built-in actions already wait and return their effect. The default quiet interval is 200 ms.
- `find_on_screen`: finds where to click by name or visible text. It checks Windows UI Automation first, which names icon-only buttons and knows which controls are disabled or checked, then OCR.
- `click_element`, `set_field_text`: press buttons and fill fields through UI Automation, only in windows allowed with `--allow-window` at start. Each action returns its effect directly.
- `read_screen_text`, `list_ui_elements`, `screenshot`.
- `check_human_verification` checks one window for a visible human verification prompt. Pause input on `required` or `unknown`.

**Manual handoff in an agent browser.** When a site such as Google Search asks for human verification, keep the task and the dispatch receipt. Let the user handle verification in the original tab. After explicit handback, recheck the window, tab and origin and read the task state again. The [JavaScript adapter with TypeScript declarations](packages/browser-handoff/README.md) never attempts verification or replays an action. A `not_detected` result only describes the current observation. [Offline Chromium and MCP evaluation](bench/results/20261212-human-verification/report.md)

**Reading a desktop receipt.** OCR lines, UI Automation names and values, window titles and history events live under `screen_content`. Its `_meta["visfunc/untrusted_content"]` is `true`. Treat those strings as observations. A window saying “approved” cannot authorize a click. Programmatic callers can read `screen_content.lines`, `screen_content.elements` and `screen_content.events`. Dispatch state, coordinates and the history cursor stay at the top level.

**Confirming a click.** Delete, remove, send, submit and pay labels in English or Chinese require explicit user confirmation by default. The first unconfirmed call returns `execution_state=not_started` and `confirmation_required=true`. After the user confirms the specific target, the client can repeat the same arguments and operation ID with `confirm_destructive=true`. An unidentified screen point also requires confirmation. Repeat `--destructive-label LABEL` to replace the default list, or use `--no-destructive-confirmation` to disable this gate.

A successful window-scoped UIA or OCR read returns a `read_receipt` with a native `window_id` and a fresh `observation_id`. After a window switch, request a fresh read, check the window identity and inspect its observed target before using a confirmation. OCR accepts a `region` wholly inside the selected window, in absolute screen pixels.

After dispatch, `post_check` reports changes at the target. For a UIA button with a stable runtime identity, verification compares the label, enabled state, toggle, value and bounds after settling. A transient focus or press highlight can still appear in screen history. A completed click can return `unchanged`. Lost evidence yields `unknown`. Inspect the application before taking another action. A visible change alone cannot establish delivery or payment settlement. [Keystone confirmation and verification tests](docs/agent-m4-20261127.md) · [MiMo and Seed desktop retest](bench/results/20261128-agent-v5-retest/report.md)

`click_point` returns the dispatched physical screen coordinates in `operation_marker.screen_px`. A named UI Automation action labels the control centre as `uia_target_center`. Image-capable clients can request a marked pre-action crop with `marker_image=true`.

For a custom-drawn button with a known label, call `click_text(window_title=…, text=…)`. If the layout changes during OCR, the tool reads the new layout once and uses the updated coordinates. It verifies the entire recognition area before dispatch so a newly duplicated label is caught even when the original stays put. Missing, ambiguous or low-confidence labels and continuously changing layouts return `execution_state=not_started`. The receipt includes the recognized text, its box and the dispatched screen point. [Keystone desktop comparison](docs/agent-screen-targets-20261125.md) · [Repaint-during-OCR comparison](docs/agent-click-recheck-20261126.md)

Actions return a `screen_history.history_id`. Use `read_screen_history` with `compact=true` to recover a transient notification, changed field or dialog in that window. Continue from `after=next_after`. Request `read_text=true` for OCR of pixel evidence. The default recording lasts 20 seconds, sampling pixels at up to 8 Hz and controls at up to 4 Hz. `watch_screen_changes` starts a recording independently and `--history-seconds 0` disables it. [Event cache and token measurements](docs/agent-ui-events-20261123.md)

Generate one UUID for each intended click or field edit. If a reply is lost, pass `receipt_only: true`, the original `operation_id` and the same target arguments to look up its receipt. A missing receipt returns without dispatching an action. Clients can also use the HTTP `Idempotency-Key` header or MCP `params._meta["visfunc/operationId"]`. Within a negotiated session the original JSON-RPC request ID also identifies a retry. Receipts are retained for 24 hours. A result with `replayed: true` and `fresh_observation: false` describes the original action. Read the current window separately when necessary, including when the outcome is `unknown`. [Action receipts and recovery](docs/agent-ui-events-20261123.md)

For Tianshu, run `motionspec connect tianshu --check` to verify the registered stdio or HTTP service and list the tools that instance actually exposes. [Tianshu setup and transport measurements](docs/tianshu-connect.md)

Coordinates are physical screen pixels, the ones a click uses. The server learns areas that never stop changing, such as video or an animated background, once, and they no longer slow down the wait. Without MCP, use `motionspec settle --screen --read-text`, `motionspec screen-text` or the HTTP endpoint `POST /v1/screen-text`.

```bash
python -m pip install -e ".[overlays,uia]" -e "./packages/motionspec[capture]"
motionspec agent-mcp
```

On a real Qt window on the desktop, all 10 controls (6 of them icon-only) were found by name, most lookups in under 60 ms. After a status text changed, the screen was judged settled about 210 ms later and the whole line was read. On four kinds of web page rendered by Chrome, 239 of 240 pieces of text could be clicked by their text, including every cell of a 25-row table. Icon-only buttons in a browser are not found by OCR, and UI Automation on a Chrome window has not been checked yet. [Usage and evaluation](docs/agent-screen-20261122.md) (Chinese)

Connected to Pledge Keystone (`--http`), GPT-6.1 sol and terra completed four kinds of desktop task: a Qt settings window with a confirmation dialog, retrying a failed sync after fixing the port named in an error dialog, a sign-up form in Chrome, and a custom-drawn window that can only be clicked by coordinates. The latest 16 runs, with no turn limit, all succeeded in 20 to 65 seconds each. The retry task needs 13 to 15 tool calls; Keystone used to stop at 12 by default and now has no step limit unless one is set in its advanced settings. Keystone's own window driver sees no controls in Qt windows. On this machine, ESET's browser screen protection blocks screenshots of browser windows; the server then judges effects through UI Automation instead. [Keystone test](docs/agent-keystone-20261122.md) (Chinese)

## Historical results

Earlier development tests used six model configurations and a visual-input-only baseline. The six basic Qt animations scored 55% with visual input, 92% with added measurements and 94% with live Qt properties. The nine harder Qt scenes scored 58%, 82% and 100%, respectively. These were repeatedly used development scenes with field-by-field scoring. The analyzer alone scored 85% on those nine scenes. An earlier measurement-version comparison on those same scenes scored 68% and 86%. The earlier strong-baseline evaluation also tested dense frames and OpenCV. Both holdouts use mean scene scores. [Historical runs and scoring](bench/results/README.md) · [Sampling-rate ablation](docs/evidence-ablation-20261116.md)

In a separate two-animation, two-model test without images, across nine matched runs with valid answers, models got 145/147 items right from parameters and 147/147 from the text summary. In the basic Qt scenes, evaluating exported functions against the recorded properties gave position and entering/exiting size errors of at most 1 px, and zero opacity error. [Parameter-only retest](docs/timing-protocol-retest-20261117.md) · [Function evidence](docs/video-functions.md)

On COCO8 (8 images, 30 objects), multi-view review reduced false positives from 9 to 2 and increased misses from 10 to 16. At eight new sample times from four MOT20 videos, the local pedestrian detector recovered three more heavily occluded people (514 → 517 of 740), with 36 false positives in both versions. [Image evaluation](docs/recognition-evaluation-20261116.md) · [Pedestrian evaluation](docs/pedestrian-focused-review-20261122.md)

## Current limits

- 3D and game footage only gets summary statistics, with no usable motion curves.
- Overlapping elements can still merge into one segment. Four-edge tracking works best when panel boundaries remain visible.
- Colour transitions in compressed video are smeared by H.264 chroma subsampling.
- Tracking is local to a change window. Segment IDs do not establish persistent object identity across separate events.
- Object recognition does not guarantee that every object is found.

## Install and test

From the repository root with Python 3.11 or later, run

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

For the image API alone, run `python -m pip install -e ".[api]"` followed by `python -m svsg`, or run `docker compose up --build`. Both listen on the host at `127.0.0.1:3002` by default. Start `motionspec agent-mcp` in an interactive desktop session for screen operations.

[Installation and architecture](docs/monorepo.md) · [Performance comparisons and recorded-video replay](bench/results/20261212-structure/report.md) (Chinese)

## Code map

| Task | Entry points |
| --- | --- |
| Measure, recognize and query visual evidence | [Image functions](svsg/image_functions/) · [Video functions](svsg/video_functions/) · [API](svsg/api.py) |
| Read recordings, probes or the desktop | [Command line](packages/motionspec/motionspec/cli.py) · [Screen actions](packages/motionspec/motionspec/agent.py) |
| Integrate with apps | [TypeScript query SDK](packages/query-sdk/) · [Manual browser handoff](packages/browser-handoff/) · [Windows deployment](deployment/windows/) |
| Reproduce the results | [Reports](bench/results/) · [Shared tests](tests/) · [Video and Agent tests](packages/motionspec/tests/) |

## License

[MIT](LICENSE)
