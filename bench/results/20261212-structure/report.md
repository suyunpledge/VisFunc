# VisFunc 结构审查与复测

2026-12-12，Windows。代码基线为 `12bd389`，包含此前未提交的 V6/V7、缓存策略和浏览器接管实验。复测版本为 `86cf74c`。本轮使用离线测量、本地浏览器和本机容器，模型调用为零。

**结论** 同样的输入得到相同参数，四组 1080p 测量的中位耗时下降 9.0% 到 21.3%。短时遮挡后最小人物的导出覆盖仍然不足。此次验证不支持提高语义识别准确率的主张。

## 性能与输出一致性

[原始计时和输出摘要值](motion-profile.json) · [复测程序](../../vision_pipeline_profile.py)

每行是一次调用 `compile_parts` 处理 4 帧 1920×1080 已解码像素的耗时。固定 OpenCV 单线程，基线和新实现使用同一组栅格。每个实现先预热一次，再各运行 8 次，逐轮交换先后次序。统计量为 8 次耗时的中位数。降幅按 `1 − 新中位数 / 原中位数` 计算。

| 协议 | 输入 | 原中位数 | 新中位数 | 降幅 | 新实现更快的配对 |
| --- | --- | ---: | ---: | ---: | ---: |
| V4 细节 | 不透明 | 1369.7 ms | 1167.7 ms | 14.7% | 8/8 |
| V4 细节 | 半透明 | 1464.0 ms | 1332.9 ms | 9.0% | 7/8 |
| V7 小目标 | 不透明 | 5714.7 ms | 4530.6 ms | 20.7% | 7/8 |
| V7 小目标 | 半透明 | 5316.7 ms | 4182.6 ms | 21.3% | 8/8 |

输入由固定随机种子生成，包括背景平移与局部色块移动。另取 47×32、256×144、641×359、1281×721 四种尺寸，逐一运行 7 个协议版本。28 组输出与表内 4 组输出共 32 组，紧凑 JSON 的 SHA-256 全部相同。计时范围仅包含像素测量，不含视频解码、序列化、网络和模型推理。未独占 CPU，每一行只有一个合成场景，不能据此推算实时帧率或其他机器的延迟。

主要改动包括单次合成原图透明背景、裁剪量化颜色的支持范围、先判断运动距离再计算轮廓与纹理、按块计算邻域运动和复用前景密度。没有修改遮挡判定的距离上限、双向竞争规则或 24 个锚点的预算。测试将优化后的代价矩阵与全量候选对逐项比对。

## 真实视频与函数复算

[参数包校验](replay.json) · [原 OVIS 样本与计分说明](../20261130-micro-return/report.md) · [视频复算记录](round-trip.json)

- 使用 6 段归档 OVIS 录像，每段 8 个时刻。输入图片与标注按冻结计划逐项验 SHA-256。V6、V7 各复算一次，12 份送模参数完全匹配归档。候选、导出、几何和事件统计也分别与 [V6](../20261130-micro-return/pool-before.json)、[V7](../20261130-micro-return/pool-after.json) 一致。
- 五次重现中，候选池的首帧命中为 V6 的 4/5 和 V7 的 5/5。两版的 24 个导出锚点均为 0/5。小目标排序仍需在开发集单独研究。这里使用历史样本检查回归，没有重跑模型或把旧样本当作新留出集。
- 压缩滑动和弹簧动画共 100 个源帧。导出的 19 个证据帧与解码后像素完全相同，292 个采样值的最大误差为 0。22 个拟合值的最大复算差为 `6.131×10⁻⁸`，另核对 17 个差分对。此项检验计算一致性，不能证明原始设计参数可以由画面唯一恢复。

## 运行边界与验收

| 范围 | 检验结果 |
| --- | --- |
| Python | 从 Git 导出的干净副本运行全量回归，启用输入帧复核，1015 项全部通过，耗时 212.94 秒。包含 C++ 颜色掩码与回退路径的一致性测试 |
| TypeScript 和浏览器 | 查询 SDK 8/8，人工接管模块 18/18。离线 Chromium 与标准输入输出 MCP 的状态依次为 `required`、`required`、`not_detected`，未发送操作，重新检查了任务 |
| 静态检查 | `svsg` 的 77 个 Python 文件通过 mypy。Ruff 检查根包、根测试及本轮重构的 Python 文件 |
| 命令行 | 根命令与 12 个子命令的帮助文本摘要值一致。独立进程验证命令注册、帮助和协议分发不导入 OpenCV、NumPy 或桌面实现 |
| Windows wheel | Python 3.12.10 独立环境安装两个本地 wheel，25 个包依赖一致。标准输入输出握手列出 8 个只读工具，47 帧样例测到一段运动，导出的 3 个查询示例全部成功。额外 148 项专项测试通过 |
| Docker | Python 3.11 精简镜像在本机回环端口通过 `/healthz` 和 `/v1/compile-functions`，像素值为 `#0A184CC0`。镜像未安装 OCR，`/v1/screen-text` 如期返回 503 |
| 账单与历史证据 | Windows 导出曾将冻结计划转换为 CRLF。固定计划文件为 LF 后，四份原始计划与账单摘要值匹配，未改账单和哈希 |

独立环境另测了 OpenCV 5.1.0.95、NumPy 2.5.5、FastAPI 0.168.0 与 Pillow 13.0.0 的组合。测试客户端有第三方弃用提示，开发环境指向 AnyIO，独立环境指向 Starlette 对 httpx 的兼容层。没有屏蔽提示。

## 复现

使用[开发环境](../../../docs/monorepo.md)。以下命令从仓库根目录的 PowerShell 运行。`$base` 必须指向可信的基线源代码，比较程序会导入其中的运动模块。

```powershell
$base = Join-Path $env:TEMP ("visfunc-baseline-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $base
git archive --format=tar -o "$base.tar" 12bd389 svsg/image_functions
tar -xf "$base.tar" -C $base
python -m bench.vision_pipeline_profile --compare-with $base --repeats 8
$env:VISFUNC_VERIFY_PNG = "1"
python -m pytest
python packages/motionspec/tools/validate_functions.py --out out/function-checks
npm --prefix packages/query-sdk ci
npm --prefix packages/query-sdk test
npm --prefix packages/browser-handoff test
```

OVIS 的源帧和掩码未重新分发。持有与原计划校验值相符的本地副本时，可将 `$data` 设为含 `ovis/` 的目录运行下面的命令。这里的 `before` 和 `after` 表示历史实验的 V6 和 V7 两个协议，二者均由本轮代码重新计算。

```powershell
$trial = "bench/results/20261130-micro-return"
New-Item -ItemType Directory -Path out -Force
python -m bench.micro_return_audit $trial $data foreground_motion out/v6.json --archive-arm before
python -m bench.micro_return_audit $trial $data micro_motion out/v7.json --archive-arm after
```
