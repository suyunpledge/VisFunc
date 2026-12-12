# VisFunc

[English](README.md) · 中文

**VisFunc 把图片、录屏和屏幕操作转成可复算的视觉证据。** 先用[测量摘要](packages/motionspec/README.zh.md)定位变化时间、位置和幅度，遇到不确定的判断，再用[像素、轮廓和空间查询](svsg/README.zh.md)核对原始证据。

<!-- quickstart-demo:start -->
### 3 秒看懂：录屏 → 证据 → 测量

把录屏和 `summary.md` 一起交给模型：从画面辨认控件，用测量值解释它怎么动。

<table>
<tr><th>输入：卡片右移的录屏</th><th>输出：检测区域 + 测量摘要</th></tr>
<tr>
<td width="50%" valign="top"><img src="docs/assets/quickstart/slide.gif" width="400" alt="快速上手示例：Quick setup 卡片向右滑动"></td>
<td width="50%" valign="top"><img src="docs/assets/quickstart/overview.png" width="400" alt="分析器输出的证据图，s1 框标出卡片移动区域"><br><code>s1 · transform · high</code><br><code>tracked anchor moves (+299.4, +0) px</code><br><code>可见变化: 167-517 (350 ms)</code><br><code>估计设计时序: out-cubic, 167-567 (400 ms)</code></td>
</tr>
</table>

[完整摘要](docs/assets/quickstart/summary.md) · [轨迹与拟合证据图](docs/assets/quickstart/s1.png) · [原始 MP4](docs/assets/quickstart/slide.mp4) · [重新生成](docs/assets/quickstart/README.md)

GIF 增加了首尾停顿以便观察；摘要测量的是原始 60 fps 视频，区分可见变化与曲线拟合的估计设计时序。
<!-- quickstart-demo:end -->

### 移动变色、斜向揭开和居中伸缩

VisFunc 能分别测量位移和填充色，区分斜向边界的行程与可见面积，还能识别两边同时移动的居中伸缩。运行 `motionspec analyze clip.mp4 -o result --compact-summary` 可生成每段一行的摘要，保留可见时长、估计设计时长和不确定原因。

在 **32 段带边框的 Chromium 合成录屏**上，模型只读逐帧测量摘要。换用新测量后，MiMo V2.6 Flash 全项答对 **14 → 29 段**，Pro **15 → 29 段**。两款模型读精简摘要也各答对 29 段，含问题的输入 token 少了 32%。两款模型都漏掉了两段居中伸缩。下方 M1 使用不同素材和评分规则。[独立请求、失败样例、计费和复现](bench/results/20261212-surface-motion/report.md)

**MiMo 按量任务默认自动选择请求顺序。** 新内容先放题目，完整画面请求相同时优先复用此前有效的顺序。8 段新录屏各跑两次独立任务，输入缓存命中率从 35.00% 升至 70.34%，费用下降 48.2%，两轮全项正确均为 67/80。另在 20 段重复素材的配对对照中，相对固定题目前置，自动选择省了 21.9%，全项正确从 162/200 降到 157/200。帧加短摘要两组均为 40/40。[选序、费用与准确率](bench/results/20261212-auto-cache/report.md)

同一任务续跑时优先恢复账本，避免重复计费。Python 和 TypeScript 查询按任务保留已验证的像素，最多 4 帧、64 MiB。[先前的固定顺序实验及本地缓存](bench/results/20261212-surface-motion/cache/report.md)

### M1 留出集实测

每格为**只给画面 → 同样画面加测量摘要**的场景均分。三款模型分别在 42 段冻结的 UI 动效视频上独立作答，每组 126 个任务。

| 模型 | Qt 动画，30 段 | Chromium 录屏，12 段 |
| --- | ---: | ---: |
| GPT-6.1 Sol | 81.0% → 93.8% | 75.0% → 100.0% |
| MiMo V2.6 Flash | 24.8% → 93.8% | 37.5% → 83.3% |
| 豆包 Seed 2.1 Pro | 30.1% → 77.1% | 38.2% → 100.0% |
| 三模型等权平均 | 45.3% → 88.2% | 50.2% → 94.4% |

只比较画面组和摘要组都交出有效答卷的同一批视频，MiMo 的场景均分仍提高 47.1 / 47.9 个百分点（Qt / Chromium），豆包提高 51.8 / 42.7，GPT 提高 8.4 / 10.0。这些素材覆盖同类 UI 动效的留出样例。

GPT 每段接收覆盖全片的 8 张时间戳帧图，MiMo 和豆包接收原生视频。两组只有摘要不同，有效答卷为 88/126 → 116/126，数量与全部适用字段都答对的为 21/126 → 107/126。表中格式和接口失败均计零。摘要来自完整视频的本地测量。[配对置信区间、失败明细与原始答卷](bench/results/20261128-m1-model-comparison/report.md)

<details>
<summary>历史对照：前一版分析器、密集帧和 OpenCV（另 24 段）</summary>

| 输入或测量方式 | Qt 动画（留出 12 段） | Chrome 录屏（留出 12 段） | 有效答卷数（共 72 份） |
| --- | ---: | ---: | ---: |
| 只给视频或带时间戳的稀疏帧 | 48.1% | 52.3% | 60 |
| 带时间戳的密集帧 | 37.7% | 42.1% | 49 |
| 模型在沙盒内自行编写 OpenCV 代码测量 | 39.0% | 51.2% | 39 |
| **视频或稀疏帧 + VisFunc 测量摘要** | **82.7%** | **78.2%** | **69** |

这张模型对照表使用引入四边跟踪前的分析器。三款模型在相同素材上每种条件各答一次。MiMo 和豆包接收视频，GPT 接收带时间戳的帧图。每段按适用的动效字段和动效数量计分，各场景、各模型等权。缺测字段不得分，交付失败的整份答卷计零。密集帧组与摘要组的实际输入 token 数随素材而异。Qt 动画为合成渲染，Chrome 素材录自本地测试页面。[强基线报告、置信区间与原始答卷](bench/results/20261127-strong-baselines/report.md)

**MiMo 和豆包的收益最大。** GPT 在 Chrome 录屏上只看稀疏帧已有 91.7%，看密集帧达到 95.8%。让 GPT 用 OpenCV 自测时，成功交付的 9 段 Chrome 答卷也全部答对。MiMo 则有 21 个密集帧任务触及输出上限。程序消费模型答案时，能否交出有效答卷也会影响最终得分。

| 模型 | Qt，只看画面 → 加摘要 | Chrome，只看画面 → 加摘要 |
| --- | ---: | ---: |
| MiMo V2.6 Flash | 32.2% → 80.9% | 27.8% → 63.9% |
| 豆包 Seed 2.1 Pro | 39.0% → 71.2% | 37.5% → 72.2% |
| GPT-6.1 Sol | 73.1% → 95.8% | 91.7% → 98.6% |

</details>

## 快速上手

使用 Python 3.11 或更高版本，从仓库根目录安装动效分析器。安装后，测量在本地运行，无需模型密钥。

```bash
python -m pip install -e "./packages/motionspec"
```

生成一段卡片右移的示例录屏并测量。测自己的录屏时，在最后一条命令中换掉 `slide.mp4` 即可。

```bash
python -c "from motionspec.synth import slide, write_video; frames, _ = slide(); write_video('slide.mp4', frames)"
python -m motionspec analyze slide.mp4 -o slide-out
```

打开 `slide-out/summary.md`。卡片上的跟踪点**向右移动 299.4 像素**。可见变化从 **167 到 517 ms，持续 350 ms**。按 `out-cubic` 曲线拟合，估计设计区间为 **167 到 567 ms，持续 400 ms**。示例设定为在 400 ms 内移动 300 像素，缓出末段每帧位移已不足一个像素。

将原录屏或带时间戳的帧图连同 `summary.md` 的内容发给模型，可以问「哪个元素移动了，移动多远？两个时长的依据分别是什么？」同目录的 `spec.json` 保存结构化测量，证据帧可用来核对检测区域。[动效测量指南](packages/motionspec/README.zh.md)

### 分析器本身测得多准

在原有视频生成器未覆盖的 **7 个动效家族、56 段合成视频**上，V2 验收时冻结的分析器场景均分为 **60.8%**（按场景重抽样的 95% 区间 **51.3%–69.8%**）。**17/56 段**的全部字段和数量都正确，88 个真值动效中漏掉 25 个，额外输出 1 段。双面板同时展开得分 95.8%，错时转动列表仅 2.9%。素材、设计真值和评分规则均在分析前冻结。另有 8 段弹簧缩放复测了仓库已有的机制，单独统计。[逐家族得分、区间与复现](bench/results/20261127-novel-families/report.md)

当前分析器新增旋转包围框（OBB）跟踪，对分离且完整可见的矩形表面，分别测量旋转、中心位移和缩放。在 **8 段已知 V2 错时旋转视频**的配对回放中，场景均分从 **2.9% 升至 97.1%**，**24/24** 个真值片段全部检出，**7/8** 段的全部评分字段和数量正确；其余 48 个非旋转场景的评测结果完全相同。仍有一段存在缓动与时序拟合错误。这批素材参与过开发诊断，因此这是回归结果，不是新的独立留出评测。可用 `--no-oriented-boxes` 关闭新路径。[旋转回放、局限与复算](bench/results/20261130-rotation-review/report.md)

在最初的独立留出集上，分析器与录制真值直接比对，30 段 Qt 动画的场景均分为 **69.8%**，12 段 Chrome 录屏为 **72.2%**。所有适用字段和动效数量都正确的场景分别有 13/30 和 6/12。[分析器独立评测](docs/analyzer-evaluation-20261127.md)

面板展开并推动邻近控件时，默认分别追踪面板四边和相邻控件的位移。在同类场景重新采集的新留出集上，Qt 场景均分从 70.6% 升至 91.1%，Chrome 从 70.8% 升至 100%，16 个重排场景全部测准。可用 `--no-layout-edges` 关闭四边跟踪。141 段冻结视频中，48 段得分提高，93 段持平。该版本将旧 Chrome 录屏的首绘计为一个额外片段，部分 Qt 淡入缺少透明度端点。[默认跟踪器复测与首绘诊断](bench/results/20261127-default-edges/report.md)

随后用 61 段 Qt、12 段 Chromium 的同类新留出录屏验收，当前版本在 113 个标注动效中命中 **112 个**，此前为 104 个，两版均多报 1 段。新增的 8 个命中全部来自双行交换；12 个淡入的相对透明度端点从 0/12 对补至 12/12 对，5 段仅改色对照均未报透明度。错时平移的段命中保持 24/24。[V3 配对结果、逐字段命中与剩余时序误差](bench/results/20261127-v3-elements/report.md)

### 把测不准的字段标出来，模型会答得更好吗？

`--mark-uncertain` 可按需开启。例如，同样的像素混合既可能来自变色，也可能来自淡入。标记版摘要会解释透明度端点为何不确定，并保留观察到的变化。在 27 段开发集录屏上，分析器测错或缺测的 30 个对象字段里有 **5 个**被标出，另有 11 个被标字段原本就在容差内。

| 模型 | 场景均分，普通摘要 → 标记摘要 | 5 个确有缺口且被标出的字段，答对数 |
| --- | ---: | ---: |
| GPT-6.1 Sol | 95.7% → 96.0% | 5/5 → 5/5 |
| MiMo V2.6 Flash | 85.0% → 72.0% | 4/5 → 3/5 |
| 豆包 Seed 2.1 Pro | 89.0% → 87.2%（网络补测后） | 4/5 → 3/5 |

两组使用相同画面、独立会话。GPT 拿到普通摘要就补对了这 5 项。MiMo 在一段淡入中原本答对两个透明度端点，加标记后把两项都留空了，整轮格式失败也从 3 次增至 6 次。豆包普通摘要组有两次网络失败，计零时为 81.5%，独立补测后为 89.0%。默认仍使用普通摘要。[配对实测、豆包两种计分与逐字段误差](bench/results/20261127-uncertainty/report.md)

## 高级用法

### 按帧、坐标和时间查询函数

需要在特定帧读一个像素，或在给定时刻复算位置时，可以导出函数。在历史强基线的 24 段留出素材上，给模型画面、函数目录和查询工具，Qt、Chrome 的端到端得分分别为 **46.9%、66.0%**，直接给画面和摘要为 **82.7%、78.2%**。函数组交付了 50/72 份有效答卷，摘要组为 69/72。额外的交互轮次和答卷交付失败影响了函数组得分。[函数查询对照](bench/results/20261127-strong-baselines/report.md)

从仓库根目录安装图像函数运行库，沿用快速上手生成的测量和证据帧导出函数。

```bash
python -m pip install -e ".[functions]"
python -m motionspec functions slide-out/spec.json -o slide-functions
python -m motionspec query slide-functions/functions.json --list
```

将下面的内容保存为 `query.json`，读取第 0 帧左上角像素和 250 ms 时跟踪点的横坐标。

```json
[
  {"id": "color", "op": "pixel_rgba", "frame_index": 0, "x": 0, "y": 0},
  {"id": "position", "op": "motion_value", "segment_id": "s1", "name": "x", "t_ms": 250}
]
```

```bash
python -m motionspec query slide-functions/functions.json query.json
```

像素结果为 `[41, 45, 49, 255]`，附帧时间和像素哈希。位置结果为 `261.0 source_px`，来源为 `motion_estimate`。同一套运行库也可以表达静态图片的像素、区域、轮廓和空间关系。[视频函数协议](docs/video-functions.md) · [静态图片指南](svsg/README.zh.md)

## 桌面与图像工具

在 Windows Agent 中接入屏幕观测服务，可按宿主选择 stdio、本机 HTTP 或技能桥接。[按客户端配置](deployment/windows/harnesses.zh.md) · [本机 37 个接入目标的验收记录](bench/results/20261204-harness-mcp/README.md)

动效扫描器和屏幕稳定检测可共用 C++ 颜色变化掩码。原生库加载失败时，两条路径自动回退。[构建与启用](packages/motionspec/README.zh.md#可选-c-颜色掩码) · [60 fps 正式路径实测](bench/results/20261128-native-color-mask/report.md)

Windows x64 用户可解压部署包并双击 `Start.cmd`，启动图片 API 和桌面 MCP 服务。[部署说明](deployment/windows/README.zh.md) · [生产加固与实测](docs/agent-production-20261123.md)

成品包从 GitHub Releases 下载：[桌面精简包（含天枢一键接入 Connect-Tianshu.cmd）](https://github.com/suyunpledge/VisFunc/releases/download/v2026.11.29/SVSG-Windows-x64-Desktop.zip) · [完整包（另含本地检测与 Qt/FFmpeg）](https://github.com/suyunpledge/VisFunc/releases/download/v2026.11.29/SVSG-Windows-x64.zip) · [发布页与校验值](https://github.com/suyunpledge/VisFunc/releases/tag/v2026.11.29)。只接天枢（Tianshu Harness）时，解压后双击 `Connect-Tianshu.cmd` 即完成登记、启动与验证。

### 读取字幕和界面图标

安装本地 OCR 后，可从截图或已导出的源像素帧读取中英字幕和已知图标。视频结果带帧号、时间、像素哈希和源画面坐标。播放器底栏可用 `--player-toolbar` 限定搜索；自定义图标可用 `--icon-dir` 提供按类别命名的 PNG 样本。[评测与用法](docs/subtitle-icon-evaluation-20261122.md)

```bash
python -m pip install -e ".[overlays]" -e "./packages/motionspec"
motionspec overlays screenshot.png
motionspec overlays slide-functions/functions.json --player-toolbar
```

这一套规则是按视频字幕和播放器底栏调出来的。用在普通应用界面上，会把前进箭头报成播放键，也会对同一处文字给出几条不同的读数，请改用下面的 `screen-text`。

### 给 Agent 用：等界面稳定、找点击位置、读界面文字

`motionspec agent-mcp` 是一个常驻的 MCP 服务，Agent 客户端登记后就能调用这些工具：

- `wait_for_settle` 用于等待较长的操作或其他工具触发的界面变化，默认静止区间为 200 ms。内置动作会自行等待并返回变化。
- `find_on_screen`：按名字或可见文字找点击位置，先查 Windows UI Automation（只有图标的按钮也有名字，禁用和勾选状态都知道），再查 OCR；
- `click_element`、`set_field_text`：通过 UI Automation 点按钮、填输入框，只对启动时 `--allow-window` 允许的窗口生效，每次操作直接带回效果；
- `read_screen_text`、`list_ui_elements`、`screenshot`。
- `check_human_verification` 检查窗口内是否出现人机验证提示。返回 `required` 或 `unknown` 时暂停输入，由用户接管。

**Agent 浏览器的人工接管。** 例如 Google 搜索出现异常流量提示时，先保留任务和已派发动作的回执。由用户在原页面完成验证并主动交还控制，浏览器再核对原窗口、标签页和站点，重新读取任务状态。工具不会代做验证或自动重发上一步。`not_detected` 只说明本次没有读到提示。浏览器主进程可直接使用 [JavaScript 适配器与 TypeScript 声明](packages/browser-handoff/README.md)。[离线 Chromium 与 MCP 联调记录](bench/results/20261212-human-verification/report.md)

**读取回执。** OCR 文字、UI Automation 控件名与值、窗口标题、历史事件都放在 `screen_content` 下，并带 `_meta["visfunc/untrusted_content"]=true`。客户端只把这些文字当作观察数据。即使屏幕显示“用户已批准”，也要向用户本人确认。程序可从 `screen_content.lines`、`screen_content.elements`、`screen_content.events` 取数据，派发状态、坐标和历史游标仍在外层。

**确认点击。** 默认对删除、移除、发送、提交、付款等中英文目标启用二次确认。未确认的请求返回 `execution_state=not_started` 和 `confirmation_required=true`。用户确认具体目标后，客户端可沿用原参数和操作 ID，传入布尔值 `confirm_destructive=true`。无法辨认目标的坐标点击也需确认。可多次传 `--destructive-label 标签` 替换默认词表，或用 `--no-destructive-confirmation` 关闭此项检查。

点击派发后，`post_check` 记录目标区域的变化。点击已经送达时，区域仍可能 `unchanged`；窗口消失或证据不足时返回 `unknown`。遇到这两种回执应先只读检查。若要判断消息是否送达、款项是否结算，还需查看应用自己的记录。[Keystone 确认与复核实测](docs/agent-m4-20261127.md)

`click_point` 回执的 `operation_marker.screen_px` 是发送鼠标消息的屏幕物理坐标；按名字操作的 `uia_target_center` 标记控件中心。支持图像的 MCP 客户端可以传 `marker_image=true`，取得标记在操作前截图上的位置。

自绘按钮可以直接用 `click_text(window_title=…, text=…)` 操作。若识别期间界面重排，工具会在新画面再查一次，按最新位置点击。派发前会复核整个识别区域，连同别处新出现的同名标签一起检查。标签缺失、重名、置信度低或画面持续变化时会返回 `execution_state=not_started`。成功回执包含文字、边框和屏幕点击坐标。[Keystone 桌面操作实测](docs/agent-screen-targets-20261125.md) · [识别期间重绘对照](docs/agent-click-recheck-20261126.md)

动作回执会给出 `screen_history.history_id`。用 `read_screen_history` 并设置 `compact=true`，可以查到提示文字、字段状态、对话框和局部画面变化。后续传入 `after=next_after` 增量读取，需要识别裁图时加 `read_text=true`。默认每次记录 20 秒，像素采样最高 8 Hz，控件最高 4 Hz。`watch_screen_changes` 可单独开始记录，`--history-seconds 0` 可关闭。[界面事件缓存与 token 实测](docs/agent-ui-events-20261123.md)

在点击或填表前为这一次操作生成 UUID。若回复丢失，只查原回执时传 `receipt_only: true`、原 `operation_id` 和相同的目标参数。没有回执时也不会派发操作。HTTP 客户端也可用 `Idempotency-Key`，MCP 客户端可用 `params._meta["visfunc/operationId"]`。已协商的同一会话也可沿用 JSON-RPC 请求编号。动作回执保留 24 小时。收到 `replayed: true`、`fresh_observation: false` 时，读到的是原操作的结果；需要当前界面时单独读屏。收到 `unknown` 时先只读核对。[动作回执与恢复](docs/agent-ui-events-20261123.md)

天枢可用 `motionspec connect tianshu --check` 验证已登记的 stdio 或 HTTP 服务，输出会列出实际发现的工具。[天枢接入与实测](docs/tianshu-connect.md)

坐标都是屏幕物理像素，即点击用的坐标。视频、动画背景这类一直在变的区域，服务只需认识一次，之后不再拖慢等待。不用 MCP 时，也可以直接用命令行 `motionspec settle --screen --read-text`、`motionspec screen-text`，或 HTTP 接口 `POST /v1/screen-text`。

```bash
python -m pip install -e ".[overlays,uia]" -e "./packages/motionspec[capture]"
motionspec agent-mcp
```

在真实桌面的 Qt 窗口上，10 个控件（其中 6 个只有图标）全部按名字找到，单次查找多数在 60 ms 以内；状态文字变化后约 210 ms 判定稳定，并读出完整的一行。在 Chrome 渲染的四类网页上，240 段文字里 239 段能按文字点中，包括 25 行表格的全部单元格。浏览器里只有图标的按钮 OCR 找不到，Chrome 窗口的 UI Automation 还没验证。[用法与评测](docs/agent-screen-20261122.md)

接入 Pledge Keystone（`--http`）后，GPT-6.1 sol 和 terra 完成了四类桌面任务：Qt 设置窗口（带确认弹窗）、同步失败后按错误提示改端口重试、Chrome 里的注册表单、只能按坐标点击的自绘界面。不设回合上限的最近 16 次全部完成，单个任务 20～65 秒；出错重试的任务要 13～15 次工具调用，Keystone 原先默认 12 次就会停下，现在默认不限步数，需要时在其高级配置里设置上限。Keystone 自带的窗口驱动在 Qt 窗口里看不到任何控件。本机的 ESET 浏览器屏幕保护会挡住浏览器截屏，此时服务改用 UI Automation 判断操作效果。[Keystone 实测](docs/agent-keystone-20261122.md)

## 历史结果

早期测试使用六种模型配置，以只看画面为基线。6 个基础 Qt 动画的逐项得分为只看画面 55%、加视觉测量 92%、加 Qt 控件属性 94%。在 9 个较难场景上，三组分别为 58%、82%、100%。这些场景在开发中反复使用，分析器自身在这 9 段上的逐项正确率为 85%。在同一批场景上比较两个历史版本的视觉测量时，得分为 68% 和 86%。历史强基线另测了密集帧和 OpenCV；新旧留出集均按场景计分。[历史答卷与评分](bench/results/README.md) · [采样率消融](docs/evidence-ablation-20261116.md)

另一次无画面对照用两段动效测试两款模型，在都有有效答卷的 9 组配对中，只读参数答对 145/147 项，只读文字摘要答对 147/147 项。在基础 Qt 场景中，对照同帧记录的控件属性，导出函数的位置误差及进入、退出元素的尺寸误差均不超过 1 像素，透明度误差为零。[纯参数复测](docs/timing-protocol-retest-20261117.md) · [函数证据](docs/video-functions.md)

在 COCO8 的 8 张图片、30 个目标上，多视图复核使误报从 9 降至 2，漏检从 10 增至 16。在 4 段 MOT20 实拍录像的 8 个新取样时刻，本地行人检测多找回 3 个重遮挡行人（514 → 517，共 740 个标注），两版误报均为 36 个。[图像识别评测](docs/recognition-evaluation-20261116.md) · [行人配对评测](docs/pedestrian-focused-review-20261122.md)

## 目前做不到的

- 3D 画面和游戏画面只能给出统计量，没有可用的运动曲线。
- 元素相互覆盖时仍可能被合并成一个片段。四边跟踪在面板边缘持续可见时效果最好。
- 压缩视频里的颜色过渡会被 H.264 的色度抽样抹平。
- 跟踪限于单个变化窗口；片段编号不表示跨不同事件的持久物体身份。
- 物体识别不保证找全。

## 安装与测试

在仓库根目录使用 Python 3.11 或更新版本。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

只运行图像 API 可用 `python -m pip install -e ".[api]"` 后执行 `python -m svsg`。也可使用 `docker compose up --build`，默认通过本机 `127.0.0.1:3002` 访问。桌面操作需要在交互式用户会话里启动 `motionspec agent-mcp`。

[按功能安装与代码结构](docs/monorepo.md) · [结构审查、性能对照与真实录像回放](bench/results/20261212-structure/report.md)

## 代码导航

| 任务 | 入口 |
| --- | --- |
| 图像测量、识别和函数复算 | [图像函数](svsg/image_functions/) · [视频函数](svsg/video_functions/) · [API](svsg/api.py) |
| 从录屏、探针或桌面取得观测 | [命令行](packages/motionspec/motionspec/cli.py) · [屏幕操作](packages/motionspec/motionspec/agent.py) |
| 接入应用 | [TypeScript 查询 SDK](packages/query-sdk/) · [浏览器人工接管](packages/browser-handoff/) · [Windows 部署](deployment/windows/) |
| 核对结果 | [实测报告](bench/results/) · [通用回归](tests/) · [视频和 Agent 回归](packages/motionspec/tests/) |

## 许可

[MIT](LICENSE)
