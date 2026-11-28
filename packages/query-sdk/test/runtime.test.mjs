import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { VideoRuntime } from "../dist/index.js";
const load = async (file) =>
  JSON.parse(await readFile(new URL(file, import.meta.url), "utf8"));
const video = await load("./data/video/functions.json"),
  probe = await load("./data/probe/functions.json");
const read = (name) =>
  readFile(new URL("./data/video/" + name, import.meta.url));
const pixel = { id: "p", op: "pixel_rgba", frame_index: 10, x: 4, y: 5 };
test("reads both raster encodings and signed differences", async () => {
  const rt = new VideoRuntime(video, read);
  assert.deepEqual((await rt.call(pixel)).value, [10, 20, 30, 255]);
  assert.deepEqual(
    (
      await rt.call({
        id: "d",
        op: "delta_rgba",
        before_frame: 10,
        after_frame: 11,
        x: 4,
        y: 5,
      })
    ).value,
    [40, 0, -25, 0],
  );
  assert.equal(
    (await rt.call({ ...pixel, frame_index: 16 })).frames[0].pixel_sha256,
    video.frames[2].image_functions.pixel_sha256,
  );
  await assert.rejects(rt.call({ ...pixel, frame_index: 12 }));
  await assert.rejects(rt.call({ ...pixel, x: true }));
  await assert.rejects(rt.call({ ...pixel, extra: 1 }));
});
test("probe times and flags are independent of returned objects and the input", async () => {
  const data = structuredClone(probe),
    rt = new VideoRuntime(data);
  const m = data.motions[0],
    f = m.samples.x;
  const q = {
    id: "time",
    op: "motion_value",
    segment_id: m.segment_id,
    name: "x",
    t_ms: f.knots[0][0],
  };
  const first = await rt.call(q);
  assert.equal(first.value, f.knots[0][1]);
  assert.equal(first.provenance, f.provenance);
  f.knots[0][1] = 999;
  first.inferred_channels.push("fake");
  assert.notEqual((await rt.call(q)).value, 999);
  assert.deepEqual((await rt.call(q)).inferred_channels, []);
  const t = rt.timing(q.segment_id);
  assert.ok(t.estimated_design.t_end_ms > t.visible_change.t_end_ms);
  await assert.rejects(rt.call({ ...q, t_ms: t.estimated_design.t_end_ms }));
  t.estimated_design.duration_ms = -1;
  assert.ok(rt.timing(q.segment_id).estimated_design.duration_ms > 0);
  await assert.rejects(rt.call(pixel));
});
test("corrupt artifacts reject and a later valid read succeeds", async () => {
  let corrupt = true;
  const rt = new VideoRuntime(video, async (name) =>
    corrupt ? new Uint8Array([0]) : read(name),
  );
  await assert.rejects(rt.call(pixel), /artifact hash/);
  corrupt = false;
  assert.deepEqual((await rt.call(pixel)).value, [10, 20, 30, 255]);
  const data = structuredClone(video);
  data.frames[0].raster_file = "../wrong";
  assert.throws(() => new VideoRuntime(data));
});
test("checks decoded pixels even if artifact bytes match their filename", async () => {
  const data = structuredClone(video),
    f = data.frames[0],
    raster = JSON.parse(await read(f.raster_file));
  raster.row_intervals[0][0][1] = "#FFFFFFFF";
  const bytes = Buffer.from(JSON.stringify(raster)),
    hash = createHash("sha256").update(bytes).digest("hex");
  Object.assign(f, {
    raster_file: "raster-" + hash + ".json",
    raster_sha256: hash,
  });
  await assert.rejects(
    new VideoRuntime(data, async () => bytes).call(pixel),
    /pixel digest/,
  );
});
