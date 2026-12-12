# VisFunc 的安装与代码结构

VisFunc 从像素、视频时间轴或桌面控件中取证。一般先读 `summary.md`，遇到不确定的数值时再查 `functions.json` 和对应的帧文件。只需要离线分析时，无需启动 HTTP 服务或配置模型账号。

## 按功能安装

从仓库根目录运行命令。统一开发环境使用 Python 3.11 或更新版本。

| 使用场景 | 安装命令 |
| --- | --- |
| 本地开发与回归 | `python -m pip install -r requirements-dev.txt` |
| 录屏分析与 Qt 轨迹转换 | `python -m pip install -e ./packages/motionspec` |
| 视频导出函数、复算像素与运动 | `python -m pip install -e ".[functions]" -e ./packages/motionspec` |
| 从像素测量轮廓、纹理和运动 | `python -m pip install -e ".[parts]"` |
| 图像 API | `python -m pip install -e ".[api]"` |
| Windows 屏幕采样、OCR 和 UI Automation | `python -m pip install -e ".[overlays,uia]" -e "./packages/motionspec[capture]"` |

Qt 演示需要另外安装 PySide6。检测器、模型调用、OCR 和桌面控制各有独立依赖。参见[根包配置](../pyproject.toml)、[视频包配置](../packages/motionspec/pyproject.toml)和 [Windows 部署说明](../deployment/windows/README.zh.md)。

## 一次任务经过哪些代码

| 输入 | 从哪里开始 | 结果如何使用 |
| --- | --- | --- |
| 录屏、视频、帧目录 | [命令注册](../packages/motionspec/motionspec/cli.py) → [视频分析](../packages/motionspec/motionspec/analyze.py) → [规格](../packages/motionspec/motionspec/spec.py) | `summary.md` 面向读者，`spec.json` 用于校验，`--functions` 另外导出可查询证据 |
| Qt 控件轨迹 | [探针](../packages/motionspec/motionspec/qt_probe.py) → [轨迹转换](../packages/motionspec/motionspec/trace.py) | 使用相同的时序协议，标明数据来自控件属性 |
| 静态图或已导出的证据帧 | [栅格](../svsg/image_functions/raster.py) → [多尺度测量](../svsg/image_functions/parts.py) | 轮廓与运动锚点只描述观测。跨遮挡关联和语义身份需要单独验证 |
| `functions.json` | [Python 查询](../svsg/video_functions/runtime.py) 或 [TypeScript SDK](../packages/query-sdk/) | 在任务内按需加载像素证据。引用的帧和清单应一起迁移 |
| 桌面和浏览器 | [桌面命令](../packages/motionspec/motionspec/cli_desktop.py) → [MCP](../packages/motionspec/motionspec/mcp_server.py) → [ScreenAgent](../packages/motionspec/motionspec/agent.py) | 默认只读，显式允许的窗口才能操作。通过操作编号和回执避免重复执行 |
| 图像请求 | [服务配置](../svsg/config.py) → [应用工厂](../svsg/api.py) | 函数编译、识别和 OCR 都复用请求校验器，按配置启用后端 |

### 运动测量边界

`parts.py` 负责选择协议版本、合成透明背景和输出参数。每帧从同一份原尺寸像素分别缩放，各层保持原来的采样方法。协议 1 到 7 逐层增加测量项，历史调用仍使用原来的开关。

[光流](../svsg/image_functions/optical_flow.py)和[前景锚点分配](../svsg/image_functions/anchor_selection.py)可以被不同版本共用。它们不依赖上层入口。[区域关联](../svsg/image_functions/reappearance.py)先以双向运动距离排除无法匹配的候选对，再计算外观差异。所有可能通过的候选仍参与双向竞争。版本 7 的小目标测量保持显式启用，参见[真实遮挡回放与局限](../bench/results/20261212-structure/report.md)。

### Agent 边界

- [工具声明](../packages/motionspec/motionspec/mcp_tools.py)集中定义输入结构、协议版本和使用提示。
- [请求分发](../packages/motionspec/motionspec/mcp_server.py)验证请求、核对当前可用工具、按窗口排队并管理动作回执。[传输层](../packages/motionspec/motionspec/mcp_transport.py)处理标准输入输出和 HTTP 连接。
- [桌面引擎](../packages/motionspec/motionspec/agent.py)在采样和操作复核期间保留同一区域的状态。并发操作结束后，采集流回落到最多 8 路。不同窗口名指向同一块屏幕时共用区域锁。
- 屏幕文字按不可信数据处理。敏感操作需要用户确认。遇到人机验证时停止输入，使用[浏览器人工接管](../packages/browser-handoff/README.md)复核任务是否可以继续。
- 新增工具时同步检查[天枢的工具策略](../packages/motionspec/motionspec/tianshu_connect.py)和[协议回归](../packages/motionspec/tests/test_mcp_protocol.py)。现有 `from motionspec.agent import ScreenAgent, McpServer, serve_mcp, serve_http` 导入方式保持有效。

### 缓存和回执

| 机制 | 复用范围 | 应检查的指标 |
| --- | --- | --- |
| `VideoRuntime` 栅格缓存 | 当前任务内解码过的帧 | `cache_info()`、条目数和字节预算 |
| [屏幕事件](../packages/motionspec/motionspec/screen_history.py) | 短期变化和裁剪 | 事件覆盖、过期状态和实际返回大小 |
| [动作回执](../packages/motionspec/motionspec/action_receipts.py) | 同一操作编号、参数及窗口策略 | 已执行、未执行、结果未知和重放次数 |
| [提供商提示缓存](../bench/mimo_cache.py) | 模型接口统计的可复用输入前缀 | 账单命中 token、总费用及任务准确率 |

重放回执只能说明此前操作的状态。如果要判断屏幕此刻是否变化，需重新观测。模型缓存策略的证据和费用定义见[配对实测](../bench/results/20261212-auto-cache/report.md)。

## 本地服务与容器

本机执行 `python -m svsg`，默认地址为 `127.0.0.1:3002`。使用支持可选 `env_file` 的 Docker Compose 时，运行 `docker compose up --build` 即可启动图像 API。可以不创建 `.env`。如需调整端口，可在环境变量或 `.env` 中指定 `SVSG_PORT`。

容器固定监听 `0.0.0.0:3002`。Compose 只将宿主机的 `127.0.0.1` 映射到容器，`SVSG_PORT` 控制宿主机端口。直接使用 `docker run` 时可指定 `-p 127.0.0.1:3002:3002`。探活请求为 `GET /healthz`。默认镜像只包含图像 API 依赖，未安装 OCR 时 `/v1/screen-text` 会返回 503。

桌面采集使用交互式用户会话。`motionspec agent-mcp` 默认提供标准输入输出服务，配置说明见[天枢连接器](tianshu-connect.md)。

## 验证与排错

```bash
python -m pytest
python -m mypy --python-version 3.12
python -m ruff check svsg tests
python packages/motionspec/tools/validate_functions.py --out out/function-checks
npm --prefix packages/query-sdk ci
npm --prefix packages/query-sdk test
npm --prefix packages/browser-handoff test
```

根目录的 pytest 配置同时收集 `tests/` 和 `packages/motionspec/tests/`。设置 `VISFUNC_VERIFY_PNG=1` 可额外从归档视频重建模型输入帧。需要重放旧实验时，应保留冻结计划与原有校验值。[依赖边界测试](../tests/test_runtime_boundaries.py)检查函数模块的循环依赖、MCP 分层和轻量命令启动。

如遇旧版本干扰，在当前仓库根目录重新执行安装命令，再从仓库外运行 `python -c "import motionspec, svsg; print(motionspec.__file__, svsg.__file__)"` 核对路径。可编辑安装由包管理器维护。

## 版本历史

2026-11-16 的合并在当前 `main` 上对应 `7a5aa23`。其 `packages/motionspec` 目录与第二父提交 `8fa4e45` 的根目录具有相同的 Git tree。可以运行以下命令核对。

```bash
git rev-parse 7a5aa23:packages/motionspec "8fa4e45^{tree}"
git log --graph --oneline -- packages/motionspec
```

后续开发统一在本仓库完成。迁移旧工作区的修改时，逐项核对变更，保留本仓库的时序协议、输入校验和跨模块回归。
