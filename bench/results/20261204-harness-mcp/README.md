# 本机 Agent 框架的 VisFunc MCP 验收

2026-12-04，在 Windows 交互桌面为 **37 个接入目标**配置了 VisFunc。计数单位是能单独配置的客户端发行版、运行时或项目级适配器。TRAE 的三个发行版分别计数，StepClaw 的五个工作区合计一个目标。同一配置对应的 CLI 和桌面外壳仅计一次。

## 验证结果

| 验证层级 | 数量 | 目标与观测结果 |
| --- | ---: | --- |
| 宿主运行时代码执行工具 | 2 | Revon 从已保存的连接器和凭据发起 HTTP 调用。LangGraph 的已编译图通过 `ToolNode` 发起 stdio 调用。两者均得到 `unchanged`。 |
| 宿主命令或界面确认连接、工具清单 | 10 | Claude Code、OpenCode、Kilo、Factory Droid、Codely、Hermes、OpenClaw、Pi、Cherry Studio、Docker Agent。另从登记命令或导入配置实际调用观测工具。Cherry 的服务详情显示“已连接，工具 (6)”。Docker 的原生诊断列出六个工具名。 |
| 宿主技能通过 MCPorter 调用 | 2 | StepClaw 的五个工作区各返回一次 `unchanged`；AutoClaw 2 的界面显示本地技能已启用，并单独执行了技能中的观测命令。 |
| 从持久化配置读取并实测 stdio | 23 | Cursor、Kiro、VS Code、Antigravity、Kimi Code、Qoder、Qoder CN IDE、CodeBuddy、WorkBuddy、WorkBuddy AI、TRAE CN、TRAE SOLO、TRAE SOLO CN、ZCode、Devin/Cascade、OpenHands、Cline、MiniMax Code、Codex、GitHub Copilot、StepCode、天枢、DeepSeek Harness。逐份读取实际落盘的程序与参数，离开仓库目录启动，核对服务标识、六个工具和真实回执。该层尚未逐个验证宿主聊天界面的模型调用。 |

探测使用 `wait_for_settle` 观测屏幕左上角 16 × 16 像素。全部默认配置关闭图像返回和点击权限。测试没有向模型提交对话。这些结果验证了工具的可达性；OCR 准确率、模型选择工具的成功率和点击成功率需要另外评测。[逐项验收记录](receipts.json)

## 实测中修正的差异

- Factory Droid 的注册命令吞掉 Windows 路径中的反斜杠，Codely 的注册命令遗漏 `args`。修正后分别从宿主自己的列表确认连接。
- 天枢桌面安装使用独立数据目录。路径解析保留显式配置与已有标准配置的优先级，并能定位这台机器实际使用的桌面 profile。
- Keystone 的 HTTP 进程曾随注册命令一起退出。改为交互用户的按需任务，并修复 `pythonw.exe` 缺少 `stderr` 时的服务启动与请求日志。关闭安装进程，再从新的进程读取原生目录和凭据，成功调用工具。
- 本机 Pi 使用适配器 `7.0.1`。StepClaw 的内置技能使用 MCPorter `0.17.1`。AutoClaw 2 通过“添加技能文件夹”导入后，产品界面才确认该技能已启用。
- Docker Agent 示例指定模型，避免诊断过程中等待本机 Docker Model Runner 自动发现。诊断使用临时占位环境变量完成工具枚举。LangGraph 使用有生命周期的 MCP session，以便同一进程内复用观测历史。

按用户要求跳过 Kimi 桌面版。已安装的 SWE-agent 1.1.0 和本机 Anvil 源码未确认有可配置的原生 MCP 客户端入口，本轮没有为它们写入配置；Anvil 已有独立的 SVSG 视觉集成。旧版配置目录和数据迁移目录未单独计数。

本次提交的代码在干净副本中运行全量 Python 回归，**797 通过、1 跳过**。此前开发工作区还包含其他实验的测试，用相同的测试目录得到 **822 通过、1 跳过**。两次跳过的都是依赖可选包 `rapidocr_onnxruntime` 的 OCR 测试。提交前复测还将无令牌场景的测试指向临时目录，以便在已配置 MCP 令牌的机器上也能验证启动拒绝行为。

重新计算 24 份通用注册器管理的真实配置，逐份得到与现有文件完全相同的字节。Keystone 在注册脚本退出后仍只监听 `127.0.0.1:18765`，按需任务无登录触发器。

部署指南含客户端配置位置、原生注册命令以及复测方法。[Windows 宿主适配指南](../../../deployment/windows/harnesses.zh.md)
