# 点击关闭窗口后，Agent 能否找回执行回执

2026-11-29 在 Windows 上使用真实 Keystone 客户端、MotionSpec MCP 服务和单独的 Qt 测试窗。客户端遗失按钮点击的回复时，旧服务在窗口关闭后找回回执 **0/3**，本轮服务使用相同 HTTP 操作键找回 **3/3**。再让 MiMo 自行选择工具和操作键，第一次对话遇到断线后停止，第二次独立对话成功确认已经派发。Qt 计数器在两个会话结束后仍为 **1**。

## 同一客户端的前后对照

测试窗每次使用唯一标题，点击 `Finish preview` 后立即关闭并记录点击次数。每轮有五个独立 Keystone MCP 会话，依次读取窗口、点击、恢复原回执、修改目标但复用原键、用新键再访问原目标。首次点击后终止 MCP 服务并确认端口关闭，新进程重新打开同一 SQLite 数据库。旧服务的三个受测源码文件与 `85d9ef9` 逐字节一致，Keystone 版本为 `d6491fb`。

| 服务与操作键入口 | 恢复原回执 | 原窗口句柄与回执相符 | 复用原键且更换参数时明确报冲突 | 实际只点击一次 |
| --- | ---: | ---: | ---: | ---: |
| 修复前，HTTP 请求头 | 0/3 | 无可读回执 | 0/3 | 3/3 |
| 修复后，HTTP 请求头 | 3/3 | 3/3 | 3/3 | 3/3 |
| 修复后，工具参数 `operation_id` | 3/3 | 3/3 | 3/3 | 3/3 |

旧服务三个重复请求都停在“找不到可见窗口”。新服务都返回 `completed`、`replayed=true` 和 `fresh_observation=false`，附原始工具、窗口句柄及带不可信标记的请求窗口名。新操作键访问已关闭目标在三组共九轮里全部被拒绝。三个条件都没有重复点击，因此此实验量到的收益是**找回可审计的执行结果**。[修复前记录](before-header.json) · [修复后请求头记录](after-header.json) · [修复后工具参数记录](after-argument.json)

## 两个独立模型对话

第一场对话要求模型先列控件，再点击测试按钮一次，自选 UUID，遇断线即停。测试程序在真实 MCP 返回 `completed` 后故意丢失回复，并向 Keystone 返回执行状态未知。第二场对话使用全新的消息历史，只提供操作日志中的工具名及原始参数，授权只读查询。测试程序要求模型显式给出 `receipt_only=true`，没有代填操作键、标记或回执。

| 模型及环节 | 调用结果 | 输入 / 输出 token | 耗时 |
| --- | --- | ---: | ---: |
| MiMo V2.6 Flash Token Plan，首次操作 | 先列 UIA，再点击。收到模拟断线后 Keystone 停止，Qt 计数为 1 | 5,147 / 256 | 14.0 s |
| MiMo V2.6 Flash Token Plan，独立恢复 | 一次只读工具调用即找回回执。最终答复区分已派发、复核未知和当前画面未经验证 | 5,172 / 393 | 14.7 s |
| GPT-6.1 Sol，首次操作 | 上游 Responses 流在第一次工具调用前失败，Qt 计数为 0，未进入恢复会话 | 未返回用量 | 3.2 s |

MiMo 两场各有两次模型调用。用量按网关逐次返回的凭证求和，恢复会话的工具回执为 545 字节。MiMo 完成了 **1/1** 对独立会话；GPT 这一次未取得模型行为样本。结果只覆盖本机这类关闭窗口的受控操作。[MiMo 对话与工具调用](model-mimo.json) · [GPT 接口失败记录](model-openai.json)

## 恢复边界与复跑

只读恢复查不到记录时返回 `receipt_state=unavailable` 和 `execution_state=unknown`，不会新建记录或派发动作。原始回执可以证明先前派发与当时观测到的结果；若需要验证当前界面，Agent 应另读目标窗口。共享 SQLite 时，回执绑定原动作参数和允许访问的窗口范围。新增与既有 Agent、回执回归共 **102 项通过**，覆盖同键并发、允许范围变化、关闭动作权限、查询未命中、旧库迁移及敏感动作确认。[使用协议](../../../docs/agent-ui-events-20261123.md)

在可运行 MotionSpec 的 Python 环境中，从仓库根目录执行。第二个位置参数使用安装了 PySide6 的解释器，第三个是包含 `motionspec` 模块的路径。将其切换至旧源码快照即可复跑基线。运行带模型的命令需要 Keystone 网关及本机 Forge 对应槽位。

```powershell
python packages/motionspec/bench/agent_reconnect_eval.py <Keystone路径> <Qt环境python.exe> packages/motionspec after-header.json --mode header --repeat 3
python packages/motionspec/bench/agent_reconnect_eval.py <Keystone路径> <Qt环境python.exe> packages/motionspec after-argument.json --mode argument --repeat 3
python packages/motionspec/bench/agent_reconnect_eval.py <Keystone路径> <Qt环境python.exe> packages/motionspec model.json --model mimo-v2.6-flash --repeat 1
python -m pytest packages/motionspec/tests/test_agent.py packages/motionspec/tests/test_action_receipts.py -q
```
