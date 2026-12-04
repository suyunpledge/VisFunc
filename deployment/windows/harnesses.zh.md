# 在 Windows Agent 中接入 VisFunc

VisFunc 的桌面 MCP 服务可以读取控件、屏幕文字、变化和稳定状态。以下默认配置发布六个观测工具，关闭图像返回。宿主在当前 Windows 用户的交互桌面运行。容器或远程机器里的 Python 观测的是它所在的会话。

## 安装并验收

源码使用已经能运行 MotionSpec 的 Python。在本目录执行下列命令。便携包内可将 `python` 替换为 `.\runtime\python.exe`。安装器将当前解释器的绝对路径写入配置，移动安装后应在客户端更新该路径。

```powershell
python connect_harnesses.py list
python connect_harnesses.py install cursor kiro vscode
python connect_harnesses.py check cursor kiro vscode
```

`list` 列的是适配表，旁边注明配置文件是否存在。只选择已安装的宿主。安装器保留已有注释、其他服务和 BOM；遇到不同的同名条目会退出。检查会从解释器目录启动已登记的命令，验证服务名、工具清单，再实际观察左上角 16 × 16 像素。成功时输出 `tools` 和 `state`。已有会话可能需要重新加载 MCP 或新开会话。各宿主继续执行自己的工具授权规则。

| 客户端 | 接入位置或差异 |
| --- | --- |
| Cursor、Kiro、Devin/Cascade、Antigravity | 分别使用各自的用户级 MCP 文件，Devin 桌面使用 Windsurf 扩展的配置路径。 |
| VS Code | 用户配置中的 `servers`，显式写入 `type: stdio`。 |
| Kimi Code、Qoder、Qoder CN IDE、CodeBuddy | CLI 和桌面使用各自的配置位置。可用的客户端名见 `list`。 |
| WorkBuddy、WorkBuddy AI、TRAE CN、TRAE SOLO、TRAE SOLO CN | 不同发行版可并存，分别写入对应用户目录。 |
| OpenCode、Kilo | 使用 `type: local` 和完整命令数组，支持 JSONC。 |
| ZCode、OpenClaw | 在 `mcp.servers` 登记，ZCode 还需要传输类型。OpenClaw 可用 `openclaw mcp probe visfunc --json` 验证模型侧工具名。 |
| Cline、Factory Droid、Codely/Tuanjie Cowork | Cline 使用嵌套的 `transport`。Droid 使用正斜杠的可执行文件路径。Codely 将启动参数直接写入保存的记录，并读回复核。 |
| MiniMax Code、OpenHands Agent Canvas | MiniMax 本机运行时读取 `.minimax/mcp.json`。OpenHands 本地 Agent Server 使用 `agent_settings.mcp_config` 和 `transport: stdio`。显式筛选 MCP 服务的自定义 OpenHands profile 还需选中 VisFunc。 |
| Pi | 本机 Pi 0.85.1 使用 `pi install npm:pi-mcp-adapter@7.0.1`，然后执行 `python connect_harnesses.py install pi`；用适配器的 `doctor --json` 核对工具数。 |

这些配置格式来自本机客户端和各项目的接口说明。[Kiro](https://kiro.dev/docs/mcp/configuration/) · [Antigravity](https://antigravity.google/docs/mcp) · [Qoder](https://docs.qoder.com/cli/mcp-reference) · [Pi MCP adapter](https://github.com/nicobailon/pi-mcp-adapter)

## 宿主自己的注册命令

在运行 MotionSpec 的 Python 环境中取得解释器路径，再选择对应的一行执行。Claude、Codex 和 Copilot 各自管理配置文件。Hermes 会显示工具选择提示。

```powershell
$py = python -c "import sys; print(sys.executable)"
claude mcp add --scope user visfunc -- $py -I -m motionspec agent-mcp --no-images
codex mcp add visfunc -- $py -I -m motionspec agent-mcp --no-images
copilot mcp add visfunc -- $py -I -m motionspec agent-mcp --no-images
step mcp add visfunc -- $py -I -m motionspec agent-mcp --no-images
hermes mcp add visfunc --command $py --args -I -m motionspec agent-mcp --no-images
python -m motionspec connect tianshu --stdio --no-images
```

Copilot 使用其用户级 stdio 注册入口，命令取 `$py`，参数依次为 `-I -m motionspec agent-mcp --no-images`。检查可使用 `claude mcp get visfunc`、`codex mcp get visfunc`、`copilot mcp get visfunc`、`step mcp get visfunc`、`hermes mcp test visfunc`，或 `python -m motionspec connect tianshu --check`。

## 专用入口

| 宿主 | 操作与复核 |
| --- | --- |
| DeepSeek Harness | `python connect_profile_harnesses.py deepseek` 追加 Cordis 的 stdio 客户端。需要 PyYAML。默认作用于桌面 profile，重启该 profile 后加载。 |
| Cherry Studio | `python connect_profile_harnesses.py cherry` 生成 `%LOCALAPPDATA%\VisFunc\cherry-import.json`。在“设置 → MCP → 添加 → 从 JSON 导入”中粘贴文件内容，服务详情会显示连接状态和工具数。 |
| Keystone / Revon Qt | `python connect_revon.py 'D:\Revon\Desktop\app'`，参数替换为实际安装目录。连接器使用回环 HTTP 和宿主的凭据存储。服务由当前交互用户的按需计划任务 `VisFunc Revon screen MCP` 托管。注册脚本退出后仍可连接，重启电脑后可再次执行脚本，或用 `Start-ScheduledTask -TaskName 'VisFunc Revon screen MCP'` 启动。 |
| Docker Agent | `python connect_profile_harnesses.py docker-agent` 生成 `~/.config/cagent/visfunc.yaml`。运行 `docker agent debug toolsets "$env:USERPROFILE/.config/cagent/visfunc.yaml" --json` 可查工具。样例模型为 `openai/gpt-4o-mini`，Docker 会检查相应提供商的环境变量。实际模型可在该文件内选择。 |
| LangGraph | `uv run --script langgraph_visfunc.py --python $py` 从隔离环境通过官方 MCP 适配器加载工具，由实际图中的 `ToolNode` 完成一次观察。自己的图可以在同一 MCP session 中加载工具，以复用跨调用的观测历史。[LangChain MCP](https://docs.langchain.com/oss/python/langchain/mcp) |
| StepClaw 阶跃桌面 | 本机版本随附 MCPorter 技能。使用 Node 24 安装 `npm install -g mcporter@0.17.1`，为每个实际使用的工作区运行 `python connect_profile_harnesses.py mcporter --path "<工作区>/config/mcporter.json"`。从该工作区运行 `mcporter list visfunc --schema`。 |
| AutoClaw 2 | 安装上述 MCPorter 后运行 `python connect_profile_harnesses.py mcporter --path "$env:LOCALAPPDATA/VisFunc/mcporter.json"`。在“我的 Skills → 创建 → 添加技能文件夹”选择本目录的 `visfunc-observe`。新会话可按技能中的示例实际读取变化状态。 |

Docker 的项目级 MCP 工具集支持独立的可执行文件、参数和工作目录。[Docker Agent MCP](https://docs.docker.com/ai/docker-agent/tools/mcp/)

## 使用范围

默认提供 `list_ui_elements`、`find_on_screen`、`read_screen_text`、`wait_for_settle`、`watch_screen_changes`、`read_screen_history`。需要操作窗口时，在相应宿主明确指定允许操作的窗口，并沿用 VisFunc 的确认和执行后回执。MCPorter 每次单独启动的 stdio 进程有独立的内存历史。同一会话需要持续观察时使用常驻 stdio 连接或本机 HTTP 服务。
