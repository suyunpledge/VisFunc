# Agent 浏览器遇到人机验证时的人工接管

把 `BrowserHandoff` 放在浏览器主进程的动作调度器里。每个任务创建一个实例，首次操作时绑定当前的 Windows 原生窗口、浏览器标签页和站点。VisFunc 从界面文字判断是否应停止输入。遇到验证提示时，由用户在原窗口操作，浏览器保留任务目标和最后一次动作的回执。

例如 Google 搜索提示网络流量异常时，按 [Google 搜索帮助](https://support.google.com/websearch/answer/86640?hl=zh-Hans) 由本人处理网页上的验证。这个模块不回答验证题、不代点验证控件，也不判断网站是否已接受验证。

## 接入主进程

这个目录是本地 ES 模块，自带 TypeScript 声明，无运行时依赖。可直接导入 `index.mjs`，或在浏览器项目中从本地路径安装整个目录并导入 `@svsg/browser-handoff`。MCP 服务需使用包含 `check_human_verification` 的当前代码。客户端初始化后，用 `tools/list` 确认有这项工具。

下例的 `browser`、`mcp` 和 `task` 由宿主提供。`readContext` 必须同步获取受信任的活动标签信息。窗口 ID 用原生 HWND，扩展 API 的窗口编号通常是另一套编号。当前标签页应在前台且内容可见。

0.2 版可选接收浏览器主进程的顶层导航状态和加载完成事件。加载时丢弃尚未派发的动作，保留已完成的回执。页面加载完毕后，适配器只复核窗口和当前提示，供任务重新规划。已经出现的人机验证和不确定状态都不会被加载事件解除。同一次暂停中，只有首次通知的 `notifyUser` 为真。

```js
import { BrowserHandoff } from "@svsg/browser-handoff";

async function call(name, args) {
  const result = await mcp.callTool({ name, arguments: args });
  const first = result.content?.[0];
  if (result.isError || first?.type !== "text") throw new Error("MCP read failed");
  return JSON.parse(first.text);
}

const gate = new BrowserHandoff({
  readContext() {
    const tab = browser.activeTabSnapshot();
    return {
      windowId: tab.hwnd,
      tabId: tab.id,
      windowTitle: tab.nativeWindowTitle,
      origin: new URL(tab.committedUrl).origin,
      loading: tab.loading, // 主进程提供的布尔值。没有配套事件时省略此字段。
    };
  },
  check: args => call("check_human_verification", args),
});

function handleResult(result) {
  if (result.state === "observed") return task.observe(result.receipt);
  if (result.state === "inspect_task") return task.inspectCurrentPageReadOnly();
  if (result.state === "waiting_for_page") {
    task.suspendAndDropQueuedInputs(result.receipt);
    return;
  }
  if (result.state === "paused") {
    task.suspendAndDropQueuedInputs(result.receipt);
    // 保留接管面板，仅首次暂停时提醒用户。
    browser.showManualControl(result.reason, { notify: result.notifyUser });
  }
  // busy 表示另一个请求仍在运行。不要自动排队或重试。
}

// 在正常审批完成后，只派发当前这一步。不要在回调里排队后续操作。
async function dispatchApprovedStep(step) {
  const result = await gate.step(({ windowTitle }) => call(step.tool, {
    ...step.args,
    window_title: windowTitle,
    operation_id: step.operationId,
  }));
  return handleResult(result);
}

// 仅绑定本任务标签页的原生顶层加载事件。不要使用网页脚本发送的消息。
browser.onTopLevelLoad?.(async () => handleResult(await gate.pageLoaded()));

// 以下两个处理器只能绑定浏览器自己的用户界面，不向网页或模型暴露。
browser.onTakeControl(() => {
  gate.pauseForUser();
  task.suspendAndDropQueuedInputs();
});
browser.onManualReturn(async () => handleResult(await gate.returnFromUser()));
```

`step.tool` 应是宿主已批准的单个 VisFunc 动作，使用该动作的唯一 UUID。浏览器应统一限制其他输入通道，并在实际派发时复核原标签页。暂停不能撤销已经送出的操作。保留原回执，交还后先检查任务是否已完成，再规划新动作。若丢失回复，用原 UUID 和相同参数加 `receipt_only=true` 查回执。不要将交还事件绑定到定时器、网页消息、模型工具或队列重放。

## 观察与决定

| 结果 | 宿主处理 |
|---|---|
| `human_verification.state=required` | 停止输入，通知用户接管。此时 `confirm_destructive` 无法解除暂停。 |
| `unknown` | 无法可靠观察。保留暂停，检查窗口是否可见、是否切窗、OCR 和 UI Automation 是否可用。 |
| `not_detected` | 当前读屏没有发现匹配的提示。仍需核对实际任务状态。 |
| `context_changed` | 回到原窗口、标签页和来源后再由用户交还。若任务确实转到其他站点，结束旧任务，在新上下文中重新取得授权。 |
| `invalid_context` | 首次就无法确定绑定对象时不能继续使用此实例。检查原生句柄和来源后新建任务。 |
| `inspect_action` | 保留已派发动作的回执。检查执行结果，不自动重复点击。 |
| `waiting_for_page` | 任务等待顶层导航结束。丢弃待发动作，保存已派发动作的回执。若导航失败或超时，通知用户或取消任务。 |
| `inspect_task` | 加载或人工交还后的复核已完成。仅重新读取页面，不自动执行上一条指令。 |

`gate.waitingForPage` 表示仍在等宿主事件。没有配套事件时不要传 `loading`，现有宿主可继续使用原来的即时检查。遇到已知验证时随时调用 `pauseForUser()`，它会取消加载等待。不要通过 `loading` 表示验证、脚本活动或页面是否空白。适配器没有轮询和自动超时放行。

`check_human_verification` 接收 `window_title`、可选的 `expected_window_id` 及默认开启的 `use_ocr`。通过 UI Automation 观察控件名称，再读取目标窗像素。可靠的阴性观察附带新的 `read_receipt.observation_id`。空白、低置信度读屏、控件截断、窗口变化和观测失败都会阻止浏览器继续派发。只有 UI Automation 可用时，直接调用检查工具可指定 `use_ocr=false`，但这不能清除之前由 OCR 发现的暂停。上面的浏览器适配器始终要求 OCR。

**权限边界**　MCP 服务只掌握本进程内的窗口观测，无法验证谁按下了交还按钮，也无法独立识别浏览器标签页。窗口检查本身不会向页面发出输入。检测到提示后，服务会在匹配窗口暂停输入并清除对应的事件历史。用匹配的原生句柄重新检查且未发现提示时，服务可以清除该窗口的暂停标记。用户手动交还的约束由宿主执行。不要同时向模型开放可直接调用的底层输入接口。进程重启后需由宿主保留暂停状态，不能仅靠内存标记恢复任务。

**已知限制**　只检测目前支持的中英文可见提示。只有图片、陌生语言、被遮挡的页面和识别错误都可能漏报，帮助文章里独立成行的验证文案也可能误触发。浏览器始终应提供手动接管入口。按窗口匹配可能让同窗其他标签一起暂停。手动触发浏览器暂停时也要停用宿主自身的录屏与队列。敏感场景建议以 `--history-seconds 0 --no-images` 运行，这会停用历史与截图工具，仍允许本机 OCR 处理像素。

混排页面首测中，12 个验证提示读到了 10 个，12 个普通页有 2 个被误拦。处理句中请求后，同页回放补回两个漏检。两篇单独引用验证原文的帮助文章仍需人工判断。另一次受控慢加载测试里，6 个普通页面不再因首帧空白触发接管，3 个验证提示仍然全部暂停。[离线 Chromium、真实 OCR 和 MCP 联调结果](../../bench/results/20261212-human-verification/report.md)
