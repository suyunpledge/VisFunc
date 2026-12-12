# 一键接入天枢（Tianshu Harness）

`motionspec connect tianshu` 把 VisFunc 屏幕 MCP 服务写进天枢的用户配置，一条命令完成登记、令牌生成和工具审批策略；加 `--start` 连服务一起拉起并等到就绪，`--check` 先审计配置再对运行中的服务做真实握手验证，`--stop` 停掉自己拉起的服务。天枢侧不需要改任何代码，也不经过 Keystone。

适用版本：天枢 Harness 3.37.x（内部代号 Rivet，npm 包 `tianshu-harness`）。配置格式依据其 `src/mcp/config.ts` 的 `mcpServerConfigSchema`，路径解析依据其 `src/config/paths.ts`。

## 为什么不能直接用天枢的 `add-sse`

天枢 CLI 的 `tianshu config mcp add-sse <id> <url>` 会把条目硬写成 `transportHint: 'sse'`（旧版 SSE 协议）。VisFunc 的 HTTP 端点只讲 POST 式 Streamable HTTP，对 GET 事件流直接返回 **405 "this server does not open event streams"**——两者接不上（已实测：`SseError: Non-200 status code (405)`）。

`connect tianshu` 写出的条目**从不携带 `transportHint`**，天枢因此走默认的 Streamable HTTP；如果配置里已有 `add-sse` 留下的 `'sse'` 条目，重新运行 connect 会把它修复掉。stdio 方式用天枢自己的 `add-stdio` 或本命令的 `--stdio` 都没有这个问题。

## HTTP 方式（推荐：一个服务供多个 Agent 共用）

一条命令完成登记 + 启动 + 验证：

```powershell
motionspec connect tianshu --start
```

它写入配置、生成令牌、后台拉起服务（日志在 VisFunc 状态目录 `mcp-server.log`，pid 记录在 `mcp-server.pid`），并等到 initialize → tools/list 真握手成功才返回。之后在天枢会话里运行 `/mcp`，首次连接时批准 `visfunc`。

也可以分步来：

```powershell
# 1) 登记 + 生成令牌（写入天枢 config.json 的 mcp.servers.visfunc）
motionspec connect tianshu

# 2) 按上一步打印的命令启动服务（令牌从文件读，不必设环境变量）
motionspec agent-mcp --http 127.0.0.1:8765 --token-file "$env:LOCALAPPDATA\VisFunc\mcp-token"

# 3) 验证：先审计配置条目，再真实 initialize → tools/list 握手
motionspec connect tianshu --check

# 停止 --start 拉起的服务（先确认对方确实是 visfunc-screen 才动手）
motionspec connect tianshu --stop
```

`--start` 是幂等的：端口上已有健康服务时直接复用，不会重复绑定（Windows 的 SO_REUSEADDR 允许二次绑定成功，所以启动前先探测）。`--stop` 默认先向记录的 URL 做身份确认，确认不了就拒绝动手并提示 `--force`；pid 已不存在时只清理过期 pid 文件。

要允许点击/填表，启动服务时加 `--allow-window`（connect 也会把它写进打印的启动命令）：

```powershell
motionspec connect tianshu --allow-window "窗口标题 | 程序名.exe"
motionspec agent-mcp --http 127.0.0.1:8765 --token-file "$env:LOCALAPPDATA\VisFunc\mcp-token" --allow-window "窗口标题 | 程序名.exe"
```

**默认注册 8 个只读工具**，加上 `--allow-window` 后共 12 个。关闭截图或历史功能会减少工具数。`check_human_verification` 仅检查可见提示。遇到人机验证时应暂停任务，由用户接管。[浏览器接入](../packages/browser-handoff/README.md)

## stdio 方式（天枢自己拉起子进程）

```powershell
motionspec connect tianshu --stdio --allow-window "窗口标题 | 程序名.exe"
```

写出的条目是 `command = 当前 Python 解释器绝对路径`、`args = ["-m","motionspec","agent-mcp", …]`，重启天枢后 `/mcp` 批准即可。注意该解释器必须已安装 `motionspec`（以及 OCR/UIA 可选依赖）；每个天枢会话各拉一个进程，截屏流与 OCR 模型不共享。

## 写出的配置长什么样

HTTP 条目（`mcp.servers.visfunc`）：

```json
{
  "url": "http://127.0.0.1:8765/mcp",
  "headers": { "Authorization": "Bearer <43 位随机令牌>" },
  "policy": {
    "tools": {
      "check_human_verification": { "capability": "read" },
      "wait_for_settle":      { "capability": "read" },
      "find_on_screen":       { "capability": "read" },
      "read_screen_text":     { "capability": "read" },
      "list_ui_elements":     { "capability": "read" },
      "screenshot":           { "capability": "read" },
      "watch_screen_changes": { "capability": "read" },
      "read_screen_history":  { "capability": "read" },
      "click_text":           { "capability": "execute", "requireApproval": true },
      "click_element":        { "capability": "execute", "requireApproval": true },
      "click_point":          { "capability": "execute", "requireApproval": true },
      "set_field_text":       { "capability": "write",   "requireApproval": true }
    }
  }
}
```

天枢的 `mcpToolPolicySchema` 将 8 个只读工具标为 `read` 直接放行。4 个动作工具标为 `execute`/`write` 并设置 `requireApproval`，每次调用先经天枢审批。服务端还会检查 `--allow-window` 允许规则，并对删除和付款等目标要求 `confirm_destructive` 二次确认。未列出的工具天枢按 unknown 处理，同样需要确认。

合并行为：只改 `mcp.enabled` 与 `mcp.servers.visfunc`，其余键（providers、models 等）原样保留；改动前自动备份为 `config.json.bak-visfunc-<时间戳>`；条目已一致时不重写。天枢 `loadConfig` 会把默认配置深合并到该文件上，所以即使天枢还没生成过配置，connect 新建的最小文件也能被正常读取。

## 命令参考

| 参数 | 作用 |
|---|---|
| `--stdio` | 写 stdio 条目（天枢拉起子进程），默认写 HTTP 条目 |
| `--url URL` | HTTP 端点，默认 `http://127.0.0.1:8765/mcp`；只给主机端口会自动补 `/mcp` |
| `--token T` | 显式指定令牌；默认复用配置里已有的，其次读令牌文件，都没有才生成 |
| `--token-file PATH` | 令牌落盘位置，默认 `%LOCALAPPDATA%\VisFunc\mcp-token`（`VISFUNC_MCP_TOKEN_FILE` 可覆盖） |
| `--allow-window TITLE` | 可重复；进 stdio 条目的 args 和打印的 HTTP 启动命令 |
| `--no-images` | 去掉 screenshot 工具（纯文本客户端） |
| `--config-path PATH` | 显式指定天枢 config.json；默认按天枢自己的优先级解析 |
| `--server-id NAME` | 配置里的服务名，默认 `visfunc` |
| `--dry-run` | 只打印将写入的条目，不落盘 |
| `--check` | 先审计存储的条目（残留 `transportHint:'sse'`、command/url 同存等直接判失败并给修复指引），再对运行中的服务做 initialize → tools/list 真握手，报告工具数与动作开关；失败退出码 1 |
| `--remove` | 从配置移除该条目（带备份） |
| `--start` | HTTP 模式：登记后后台拉起服务并等到真握手成功；端口已有健康服务时直接复用。与 `--stdio` 互斥 |
| `--stop` | 停掉 `--start` 记录的服务；先做身份确认，确认不了需 `--force`；pid 已死则清理过期 pid 文件 |
| `--force` | 配合 `--stop`：跳过身份确认直接终止记录的 pid |
| `--pid-file PATH` | 服务 pid 文件位置，默认 `%LOCALAPPDATA%\VisFunc\mcp-server.pid`（`VISFUNC_MCP_PID_FILE` 可覆盖） |

配置路径优先级（与天枢 `paths.ts` 一致）：`RIVET_CONFIG_PATH` > `RIVET_HOME` > 桌面端 `launcher.json` 的 `rivetHome`（Windows 在 `%APPDATA%\app.tianshu.desktop\launcher.json`）> 平台默认（Windows `%LOCALAPPDATA%\.rivet\config.json`，其他 `~/.rivet/config.json`）。

`agent-mcp --http` 的令牌读取顺序：环境变量 `VISFUNC_MCP_TOKEN` > `--token-file` > 默认令牌文件（存在时）。三者皆无仍拒绝启动，除非显式 `--insecure-no-token`。

## 故障排查

| 症状 | 原因与处理 |
|---|---|
| `--check` 报 HTTP 405 | 配置里残留 `transportHint: 'sse'`（`add-sse` 写的）。重跑 `connect tianshu` 修复；`--check` 现在会在探测前直接审计出这个问题 |
| `--check` 报 HTTP 401 | 令牌不一致：服务用的令牌与配置里的不同。用打印的 `--token-file` 命令启动，或 `--token` 显式对齐 |
| `--check` 连接被拒绝 | 服务没起。`motionspec connect tianshu --start` 或按打印的命令启动 |
| `--start` 报 server exited | 端口被占或解释器缺依赖；看打印的日志路径（默认 VisFunc 状态目录 `mcp-server.log`） |
| `--stop` 报 did not confirm | 记录的 pid 活着但该 URL 不应答 visfunc-screen（可能 pid 被复用）。确认无误后加 `--force` |
| 只有 8 个只读工具 | 检查服务的 `--allow-window` 配置，默认不注册动作工具 |
| 天枢里看不到工具 | 首次连接需 `/mcp` 批准；改配置后重启天枢或热重载 |
| `read_screen_text` 读不到文字 | 未安装 OCR（`pip install -e ".[overlays]"`）；UIA 路径仍可用 |
| 锁屏/UAC 时工具报错 | 设计行为：安全桌面下拒绝读屏与操作，解锁后重试 |

## 实测记录（2026-11-29）

用天枢原版 `src/mcp/transport-factory.ts`（与其发布冒烟 `smoke:mcp` 同一条生产路径）+ 官方 MCP SDK 1.32.2 验证：HTTP Streamable 握手 91 ms、stdio 236 ms；`wait_for_settle` 真实截屏、`list_ui_elements` 经 UIA 读到真实窗口控件树；`transportHint:'sse'` 如预期 405；带 `--allow-window` 时 11 工具齐全，对不存在的放行窗口点击在派发前被拒绝、回执库零预留。探针脚本与日志见 `D:\_visfunc-tianshu-probe\`（本机留档）。

### 验证登记的 Agent 实例

同一台机器可以同时运行多个屏幕服务。检查 stdio 配置时，成功输出以 `stdio: OK` 开头，后面列出该子进程实际提供的工具。开启 `--no-images` 的配置应省去 `screenshot`。配置使用 HTTP 时，成功输出显示实际访问的 URL。

用一个支持点击的纯文本 stdio 实例和一个支持截图的只读 HTTP 实例做了三次对照。旧命令三次都误查 HTTP，返回 7 个工具。新版三次都检查了配置中的 stdio，返回 10 个工具。本机天枢的连接模块在三个独立连接中也发现了相同的 10 个工具。此项验证只进行了握手与工具发现。[逐次记录](../bench/results/20261129-agent-transports/comparison.json)
