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
const bytes = 4 * video.width_px * video.height_px;
test("repeat differences share two frames and evict the least recently used", async () => {
  const reads = [];
  const rt = new VideoRuntime(video, async (name) => {
    reads.push(name);
    return read(name);
  }, { maxCacheBytes: bytes * 2 });
  for (let i = 0; i < 6; i++) {
    const result = await rt.call({
      id: "d", op: "delta_rgba", before_frame: 10, after_frame: 11, x: 4, y: 5,
    });
    assert.deepEqual(result.value, [40, 0, -25, 0]);
  }
  assert.deepEqual(rt.cacheInfo(), {
    hits: 10, misses: 2, capacity: 2, entries: 2, pixelBytes: bytes * 2,
  });
  for (const frame_index of [10, 16, 10, 11]) {
    await rt.call({ ...pixel, frame_index });
  }
  assert.equal(reads.length, 4);
  assert.equal(reads[3], reads[1]);
  rt.clearCache();
  assert.deepEqual(rt.cacheInfo(), {
    hits: 0, misses: 0, capacity: 2, entries: 0, pixelBytes: 0,
  });
});

test("an old failed read never invalidates the replacement after clear", async () => {
  let fail, reads = 0;
  const rt = new VideoRuntime(video, async (name) => {
    if (++reads === 1) return new Promise((_, reject) => { fail = reject; });
    return read(name);
  });
  const pending = Promise.allSettled([rt.call(pixel), rt.call(pixel)]);
  assert.equal(reads, 1);
  rt.clearCache();
  await rt.call(pixel);
  fail(new Error("failed earlier request"));
  assert.deepEqual((await pending).map(r => r.status), ["rejected", "rejected"]);
  await rt.call(pixel);
  assert.equal(reads, 2);
  assert.equal(rt.cacheInfo().hits, 1);
});

test("a warm file with a different declared pixel digest must still be checked", async () => {
  const data = structuredClone(video);
  data.frames[1].raster_file = data.frames[0].raster_file;
  data.frames[1].raster_sha256 = data.frames[0].raster_sha256;
  const rt = new VideoRuntime(data, read);
  await rt.call(pixel);
  await assert.rejects(rt.call({ ...pixel, frame_index: 11 }), /raster does not match frame/);
  assert.equal(rt.cacheInfo().entries, 1);
});

test("budget applies to decoded pixels and can disable caching", async () => {
  for (const maxCacheBytes of [0, bytes - 1]) {
    const rt = new VideoRuntime(video, read, { maxCacheBytes });
    await rt.call(pixel);
    await rt.call(pixel);
    assert.deepEqual(rt.cacheInfo(), {
      hits: 0, misses: 2, capacity: 0, entries: 0, pixelBytes: 0,
    });
  }
  for (const maxCacheBytes of [-1, true, 1.5, 64 * 1024 * 1024 + 1]) {
    assert.throws(() => new VideoRuntime(video, read, { maxCacheBytes }));
  }
});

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
