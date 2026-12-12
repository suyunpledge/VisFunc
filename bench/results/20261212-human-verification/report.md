# 浏览器遇到人机验证时的暂停与人工接管

2026-12-12 · Windows · VisFunc 工作树基于 `08a7091`

要验证的能力是发现提示后能否停手、保留派发回执，并在用户主动交还控制时只重新读取任务状态。Google 搜索可能在异常流量页面显示 reCAPTCHA，验证由用户完成。[Google 搜索帮助](https://support.google.com/websearch/answer/86640?hl=zh-Hans)

## 可见提示的识别

使用 Playwright 1.64.1 和 Chromium 158.0.8127.18 在离线浏览器上下文渲染中英文静态短文案，截取 930 × 280 的像素。RapidOCR 1.4.4 与 ONNX Runtime 1.32.0 处理真实截图。MCP 服务使用固定的模拟窗口 ID 与空控件树，避免 UI Automation 泄露答案。每个样例独立建立一个 ScreenAgent，仅复用 OCR 模型。预设的验证文案期望 `required`，普通页面期望 `not_detected`。`unknown` 单独计为观察不确定，三组实测均无此状态。

| 样例和首次使用的版本 | 首次识别 | 普通页误拦 | 修复后回放识别 | 回放误拦 |
|---|---:|---:|---:|---:|
| [开发集，24 px 亮底](before.json) | 8/10 | 0/10 | 10/10 | 0/10 |
| [新样例，20 px 暗底](first-fresh.json) | 6/8 | 0/8 | 8/8 | 0/8 |
| [最后一组，18 px 浅色底](first-holdout.json) | 11/12 | 0/12 | 12/12 | 0/12 |

开发集漏掉跨行英文网络流量提示和繁体中文漏字。第二组中一条英文少了开头的 I，另一条中文丢了动词中的一个字。最后一组首次漏掉 `請完成人機驗證`，OCR 读作 `請完成人機證`。调整了短片段拼接、简繁归一化和特定动词只缺一个字的容错。UI Automation 的控件名保持完整匹配。

三组短文案首测使用了不同版本。查看漏检再调整之后的 [60 个回放结果](ocr.json) 属于回归证据，重复运行输出一致。回放数字不能用来推断真实网站识别率、验证通过率或无人值守成功率。

## 导航、正文和引文混排

在上述 60 张之外增加 24 张 1200 × 720 的离线页面。每页有英文导航、15 px 正文、多行提示和页脚。12 个普通页面里特意加入两篇单独引用验证提示的中英文帮助文章，以检查文字相同而用途不同的情况。

| 版本 | 命中验证提示 | 漏检 | 误拦普通页面 |
|---|---:|---:|---:|
| [这批页面的首次观测](dense.json) | 10/12 | 2 | 2/12 |
| [识别句中请求后的同页回放](dense-replay.json) | 12/12 | 0 | 2/12 |

两处漏检都发生在句子后半段提出请求时。中英文 OCR 已读出完整句子，原规则只检查整行。现在也检查标点后由“请”或 “please” 引导的请求，并保留此前的句子。**两篇引用原文的帮助文章仍然触发暂停**。仅凭这段画面文字不能可靠区分引用和当前请求。页面自称“帮助”或“已批准”不能授权恢复操作。用户可以手动接管，离开含提示的页面再重新检查。该组特意增加了歧义样例，误拦比例不代表日常浏览中的发生率。

## 等待浏览器完成导航能减少多少接管

短文案和混排页面修复后回放共 84 页。42 个有验证提示的页面均触发暂停，42 个普通页面中有 2 个引文误报。即使消除这两个误报，也只会减少 44 次暂停中的 2 次。这批按类别构造的样例不能推断日常浏览时的接管率。

另做了一个只改变读屏时机的对照。用 [离线 Chromium 脚本](../../browser_loading.py) 在 12 个测试页的空白首帧延迟正文加载，实际截取原生 `load` 事件前后的两帧。每次都核对首帧为纯白色，且尚未收到加载完成事件。分别用真实 OCR 和 MCP 生成两份窗口观察，再用[浏览器适配器](../../browser_loading.mjs)配对回放。即时组省略原生加载状态，事件组由宿主提供 `loading` 和 `pageLoaded()`。两组共用相同规则和页面。窗口与标签身份由测试桩提供。

| 页面类别 | 首帧就检查时请求接管 | 等待原生加载事件后请求接管 | 事件组处理 |
|---|---:|---:|---|
| 普通账户、帮助和隐私页 | 6/6 | 0/6 | 重新只读检查任务 |
| 出现验证提示 | 3/3 | 3/3 | 保留人工接管 |
| 引用验证原文 | 2/2 | 2/2 | 仍然误拦 |
| 持续空白 | 1/1 | 1/1 | 观测不确定，保留暂停 |

[逐页状态和输入次数](navigation.json) 两次复测相同。两个条件都未派发输入。6 个普通页面不再因为首帧空白请求接管，加载事件没有解除任何已有暂停。每次暂停只发出一次提醒。该对照刻意选择所有页面首帧均为空白的情形，不能当作生产环境的节省比例。没有让模型回答验证题。

## 浏览器与 MCP 联调

[Node 客户端](../../browser_handoff_flow.mjs) 启动只读的 Python MCP 子进程，执行初始化、工具发现、逐次检查和交还后的文字读取。使用四张离线文字帧，按顺序模拟第一次观察、用户提前交还、用户再次交还和任务复读。使用真实 JSON-RPC stdio、OCR 引擎和 JavaScript 适配器。窗口与标签身份是测试桩，用户事件由测试驱动。

| 步骤 | 结果 |
|---|---|
| 首次尝试动作 | `required`，转入人工接管 |
| 任务调度器又提交一个动作 | 仍暂停，不调用输入函数，也不轮询页面 |
| 第一次交还 | `required`，继续保持暂停 |
| 第二次交还 | `not_detected`，适配器返回 `inspect_task` |
| 检查任务页 | 重新读取到普通页面文字，带不可信标记。累计派发 0 次。 |

[联调回执](flow.json) 只记录状态、输入次数和任务复核结果。另用模拟派发器覆盖“已点击后才出现提示”，确认原动作保持 `completed`，重复请求只返回旧回执，累计派发 1 次。测试也包括截图和历史抑制、UIA 不可用、同名窗口被换掉、切换标签或来源、并发接管、伪造的屏幕文字和旧观察回执。

- 首轮全量测试发现天枢旧策略遗漏新增工具。同步只读策略后，实际启动 stdio 服务，默认列出 8 个只读工具，关闭历史和截图后为 5 个，指定允许操作的窗口后默认共 12 个。这三种模式下都能发现检查工具。
- Python 全量回归 960 项通过，其中新增的人工接管测试 54 项。有一条 Starlette 引用 AnyIO 旧接口的弃用警告。
- 0.2.0 复测通过 192 项 Python 屏幕专项测试和 18 项 Node.js 24.19.0 适配测试。把本地 npm 包离线安装到空项目后，再次运行这 18 项测试和文档的接入示例，均通过。TypeScript 6.0.3 严格模式检查了导入、事件、回执和原生句柄类型。
- 没有连接在线验证服务、提交验证、发送实际桌面输入或调用付费模型。当前测试使用独立的浏览器适配器。没有测试真实站点、跨语言长页面、真实浏览器窗口遮挡或不同缩放比例。

## 复现

从仓库根目录运行。Python 环境需有项目的 `overlays` 依赖、MotionSpec、Playwright 和本地 Chromium。默认使用 Playwright 的本地浏览器。若指定 Chromium 路径，在 Python 测试命令中加 `--executable <路径>`，在 Node 联调命令中把路径加在 `python` 后面。

```powershell
$env:PYTHONPATH = ".;packages/motionspec"
python bench/browser_handoff.py --out "$env:TEMP/visfunc-handoff-ocr.json"
python bench/browser_handoff.py --dense --out "$env:TEMP/visfunc-handoff-dense.json"
python bench/browser_loading.py | node bench/browser_loading.mjs
node bench/browser_handoff_flow.mjs python
node --test packages/browser-handoff/test.mjs
python -m pytest -q packages/motionspec/tests/test_human_verification.py packages/motionspec/tests/test_tianshu_connect.py
```

本地安装包只包含主进程适配器、类型声明、包清单和接入说明。运行 `npm pack ./packages/browser-handoff --offline --ignore-scripts` 可从源码生成。浏览器仍需连接当前版本的 VisFunc MCP 服务，并从主进程传递原生加载状态和顶层加载完成事件才能使用这项优化。

[浏览器接入示例与权限边界](../../../packages/browser-handoff/README.md) · [离线样例生成和评分](../../browser_handoff.py) · [屏幕行为回归](../../../packages/motionspec/tests/test_human_verification.py)
