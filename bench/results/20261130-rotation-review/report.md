# OBB 旋转追踪：V2 已知语料回归

在原封不动的 V2 视频与评分器上，三个项目错时转动的场景均分从 **2.9% 提升到 97.1%**：24 个物体全部匹配，漏段从 17 降到 0，额外段从 1 降到 0，8 个场景中 7 个所有字段正确。24 个旋转角的最大绝对误差为 **0.82°**。单个表盘转动从 **90.0% 提升到 100.0%**，8 个场景全部正确，最大角度误差为 **0.47°**。

这是**已知语料回归**。开发过程中查看过这批视频及误差，用于定位压缩轮廓、角度跨界和静止端点检查的问题，因此这些结果不构成新的独立留出评测。原 [V2 历史报告](../20261127-novel-families/report.md)、素材、真值和容差均未修改。

## 比较口径与完整结果

基线是改动前主分支 [105002a](https://github.com/suyunpledge/VisFunc/commit/105002aa7e53a7da6a8ca63347817e25e9d255bc)，改后代码为 [ad9c7df](https://github.com/suyunpledge/VisFunc/commit/ad9c7df42a6d04e5b8123f7fd7cf91d68a255f4f)。两者在同一 Linux 环境中运行：Python 3.12.14、OpenCV 5.1.0、NumPy 2.3.5；评分器固定 OpenCV 单线程与随机种子。分析前校验压缩包以及每个视频、真值文件的 SHA-256，未重新渲染素材。

每行包含 8 个场景。分数仍按原协议，对场景内适用字段和片段数量等权计分，再对场景等权平均；旋转角容差仍为 5°。

| 家族 | 改前场景均分 | 改后场景均分 | 改后全对场景 | 改后漏段 / 额外段 |
| --- | ---: | ---: | ---: | ---: |
| 三个项目错时转动 | 2.9% | **97.1%** | 7/8 | 0 / 0 |
| 表盘转动 | 90.0% | **100.0%** | 8/8 | 0 / 0 |
| 双面板同时展开 | 95.8% | 95.8% | 7/8 | 0 / 0 |
| 偏心缩放 | 92.9% | 92.9% | 6/8 | 0 / 0 |
| 滚动视差 | 92.0% | 92.0% | 7/8 | 1 / 0 |
| 同时平移与变色 | 75.0% | 75.0% | 0/8 | 0 / 0 |
| 对角裁剪揭示 | 32.5% | 32.5% | 0/8 | 0 / 0 |
| 已知机制对照：弹簧缩放 | 64.6% | 64.6% | 0/8 | 0 / 0 |

其余六个家族的 **48 个逐场景结果 JSON 与基线完全相同**，包括预测、匹配和字段误差。完整 64 段（包含弹簧缩放对照）的均分为 **68.2% → 81.2%**，改后场景 bootstrap 95% 区间为 **75.1%–86.9%**；全对场景 **24/64 → 35/64**，漏段 **18 → 1**，额外段 **1 → 0**。两版均无规格校验失败或分析器异常。此处统计包含弹簧缩放对照的 64 段，基线也包含历史 V2 之后已有的改进，不能直接与历史 V2 报告中 56 段的 60.8% 比较。

完整逐场景数据：[before.json](before.json) · [after.json](after.json)；运行环境、源码与结果指纹：[run.json](run.json)。

## 实现与仍存在的误差

新路径对可分离、完整可见的矩形表面拟合最小外接旋转矩形（OBB），分别跟踪中心、长短边与连续角度。旋转不再通过屏幕轴对齐包围框的宽高变化推断缩放。不同物体保留各自的起点和曲线；角度按矩形的 180° 对称性展开，支持连续跨越 90°、180° 及完整一周。纯平移和 reflow 保持原路径，`--no-oriented-boxes` 可关闭新路径。

压缩轮廓采用二值掩膜清理和边缘内部直线拟合。孤立的边缘方向异常必须得到相邻帧的中心、角度和尺寸支持；缺失或遮挡的组件不会被补成观测。几何分解同时检查剪切、非均匀缩放、颜色变化和静止阶段的内容变化。近正方形、裁剪、重叠、轮廓不足或关联不明确时沿用原有分析路径。角度展开要求相邻采样之间没有 90° 别名，观测到超过 30° 的单帧变化也会回退。功能与字段说明见 [MotionSpec 文档](../../../packages/motionspec/README.zh.md)。

**剩余旋转误差是曲线与设计时序。** `staggered_turns-02` 的 `object-3` 角度在容差内，但拟合为 `ease-in-out`，真值为 `linear`；估计设计起点为 316.633 ms，真值为 433.333 ms，估计时长为 683.3 ms，真值为 433.333 ms。这三项错误保留在完整分数中，没有剔除该场景。非矩形及遮挡等回退场景仍可能出现旧特征追踪误差，本次结果不代表任意真实录屏的成功率。

## 测试与复算

新增 **17 项回归测试**覆盖双向角度跨界、360°、错时多物体、带纹理的压缩视频、平移/旋转/缩放独立时序、源坐标与函数查询导出、往返旋转，以及剪切、单帧形变、慢淡出、内部内容变化、近正方形、裁剪和遮挡的回退。

最终套件结果：**736 passed、5 skipped、5 deselected**，2 条警告，133.59 秒，退出码 0。被排除的 5 项在未修改的 `105002a` 基线中也失败：一项隔离 Python 子进程无法读取本环境的 user-site editable 安装，四项 Tianshu 子服务停止检查遇到托管运行环境的进程退出行为。它们与旋转代码无关，未将这些失败记为通过。

<details>
<summary>明确排除的基线失败测试</summary>

- `tests/test_deployment_launch.py::test_connect_tianshu_runs_without_the_script_dir_on_sys_path`
- `packages/motionspec/tests/test_tianshu_connect.py::test_start_stop_lifecycle`
- `packages/motionspec/tests/test_tianshu_connect.py::test_start_is_idempotent`
- `packages/motionspec/tests/test_tianshu_connect.py::test_start_detects_a_server_already_on_the_port`
- `packages/motionspec/tests/test_tianshu_connect.py::test_cli_start_check_stop`

</details>

从已安装项目依赖的仓库中，可用两个固定提交复算完整 64 段。输出放在相邻目录；评分器会从各自 worktree 读取对应实现和同一份冻结素材。

```bash
git fetch origin
git worktree add --detach ../visfunc-rotation-before 105002aa7e53a7da6a8ca63347817e25e9d255bc
git worktree add --detach ../visfunc-rotation-after ad9c7df42a6d04e5b8123f7fd7cf91d68a255f4f
python ../visfunc-rotation-before/bench/novel_eval.py --output ../rotation-before.json
python ../visfunc-rotation-after/bench/novel_eval.py --output ../rotation-after.json
python -m pytest packages/motionspec/tests/test_oriented_motion.py packages/motionspec/tests/test_reflow.py
```

[冻结清单](../../corpus/novel-v2.json) · [评分协议](../../corpus/novel-v2-protocol.md) · [视频与真值包](../../corpus/novel-v2.zip) · [新增测试](../../../packages/motionspec/tests/test_oriented_motion.py)
