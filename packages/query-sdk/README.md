# TypeScript 只读函数查询 SDK

浏览器或 Node 可以直接读取 Python 导出的 `functions.json`。像素查询按需加载同目录下的栅格文件。运动曲线和时序查询只读取清单。运行时没有第三方依赖。本仓库提供源码和构建脚本，可打成 npm 安装包。

```sh
cd packages/query-sdk
npm ci
npm test
npm pack
```

在消费项目中安装生成的 `.tgz`，即可从 `@svsg/query-sdk` 导入。也可以把 `dist/` 部署到静态站点，在浏览器模块中从 `./dist/index.js` 导入。浏览器需要安全上下文（HTTPS 或 localhost）、Web Crypto、DecompressionStream 和 fetch。已在 Node 24 与 Microsoft Edge 中验证。

### 重复查询同一组帧

同一任务内复用一个 `VideoRuntime`。运行时按最近使用顺序保留最多 4 帧，默认 RGBA 预算 64 MiB。文件和像素摘要都匹配才可复用。并发请求可共用正在读取的同一帧，失败时会移除该条目。返回的像素数组属于调用方，修改结果不会污染缓存。

在构造器第三个参数或 `openVideoFunctions` 的第二个参数传 `{ maxCacheBytes: 0 }` 可禁用。预算为 0 到 67,108,864 的整数，不包括解码临时对象和调用方仍持有的结果。`runtime.cacheInfo()` 返回命中、未命中、容量、条目数和预留像素字节。`runtime.clearCache()` 清空本实例的缓存和计数。

Python 使用 `VideoRuntime.load(path, max_cache_bytes=...)`、`cache_info()` 和 `clear_cache()`。[相邻帧重复查询实测](../../bench/results/20261212-surface-motion/cache/report.md)

### 浏览器

将示例目录 `test/data/video/` 与栅格文件原样部署为 `/examples/video/`。这份样例的第 10 帧像素为 `[10,20,30,255]`。从 137.5 到 250 ms 的两个位置样本插值得到 193.75 ms 的 `x = 6`。

```ts
import { openVideoFunctions } from "@svsg/query-sdk";

const runtime = await openVideoFunctions("/examples/video/functions.json");
const pixel = await runtime.call({ id: "p", op: "pixel_rgba", frame_index: 10, x: 4, y: 5 });
const position = await runtime.call({
  id: "position", op: "motion_value", segment_id: "s1", name: "x", t_ms: 193.75,
});
console.log(pixel.value, position.value, position.unit, position.support_ms);
console.log(runtime.timing("s1"));
```

### Node 本地文件

```ts
import { readFile } from "node:fs/promises";
import { VideoRuntime } from "@svsg/query-sdk";

const manifest = new URL("./example/functions.json", import.meta.url);
const runtime = new VideoRuntime(JSON.parse(await readFile(manifest, "utf8")),
  name => readFile(new URL(name, manifest)));
const result = await runtime.call({ id: "d", op: "delta_rgba",
  before_frame: 10, after_frame: 11, x: 4, y: 5 });
console.log(result.value); // [40, 0, -25, 0] for test/data/video
```

| 查询 | 求值语义 |
| --- | --- |
| `pixel_rgba` | 返回指定证据帧上的 RGBA8 像素及源像素哈希。索引须为安全整数。 |
| `mean_rgba` | 在左闭右开的源像素矩形 `[left,top,right,bottom]` 上计算四通道均值。 |
| `delta_rgba` | 同一坐标，后一帧减前一帧，结果保留符号。两个索引须是证据链上相邻的一对。 |
| `motion_value` | 默认求采样点或分段线性插值。显式指定 `mode: "fitted"` 可求三次贝塞尔或阻尼弹簧。返回单位、来源、支持时间、置信度和外推标记。 |

`runtime.timing(segmentId)` 返回片段的可见变化区间、估计设计区间、设计估计缺失原因。历史清单缺少时序时，原因是 `legacy_missing_timing`。时间以源毫秒计。即便估计设计区间更长，查询仍须落在所选曲线的支持区间内。帧索引、函数名和时间可从导出的清单，或 `motionspec query functions.json --list` 获取。纯 Qt 探针包可直接查询属性和时序，像素查询会拒绝。

区间行与 zlib 两种栅格编码均校验文件 SHA-256、像素 SHA-256、尺寸和解压上限。SDK 解析求值所需字段，完整导出格式的验证以 Python 合约为准。JavaScript 的数字不保留 JSON 中 `1` 与 `1.0` 的拼写差异，坐标与索引按安全整数值检查。

从仓库根目录运行 `python bench/query_sdk_parity.py` 可对随包样例逐条复算；添加 `--browser` 会在已安装的 Edge 中通过同一套调用（需要 Python Playwright）。[函数协议](../../docs/video-functions.md) · [对照样例与实测](../../bench/results/20261128-query-sdk-profile/report.md)
