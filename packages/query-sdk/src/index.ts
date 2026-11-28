import {
  check,
  finite,
  index,
  label,
  object,
  parseManifest,
  type Fit,
  type Query,
  type Sample,
  type Unit,
  type Frame,
  type Motion,
  type Timing,
} from "./model.js";
import { loadRaster, readLimited, type ReadArtifact } from "./raster.js";
export type { Query, Timing, Unit, Box } from "./model.js";
export type { ReadArtifact } from "./raster.js";

interface Base {
  id: string;
  sequence_id: string;
}
type FrameEvidence = Pick<
  Frame,
  "frame_index" | "timestamp_ms" | "pixel_sha256"
>;
export interface PixelResult extends Base {
  op: "pixel_rgba" | "mean_rgba" | "delta_rgba";
  value: number[];
  provenance: "decoded_pixels";
  frames: FrameEvidence[];
}
export interface MotionResult extends Base {
  op: "motion_value";
  value: number;
  unit: Unit;
  evaluation: "sample" | "interpolated" | "fit";
  provenance: "motion_estimate" | "qt_property_sample" | "fit";
  support_ms: number[];
  rmse?: number;
  segment_id: string;
  confidence: Motion["confidence"];
  truncated: boolean;
  inferred_channels: string[];
  lower_bound_channels: string[];
  id_scope: "motion_segment_not_object_track";
}
export type Result = PixelResult | MotionResult;
const fields: Record<Query["op"], readonly string[]> = {
  motion_value: ["segment_id", "name", "t_ms", "mode"],
  pixel_rgba: ["frame_index", "x", "y"],
  mean_rgba: ["frame_index", "box"],
  delta_rgba: ["before_frame", "after_frame", "x", "y"],
};
function evaluate(
  curve: Sample | Fit,
  t: number,
): Pick<
  MotionResult,
  "value" | "unit" | "evaluation" | "provenance" | "support_ms" | "rmse"
> {
  if (curve.op === "piecewise_linear") {
    const knots = curve.knots;
    check(
      t >= knots[0][0] && t <= knots.at(-1)![0],
      "time outside sample support",
    );
    let lo = 0,
      hi = knots.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (knots[mid][0] < t) lo = mid + 1;
      else hi = mid;
    }
    const [b, vb] = knots[lo];
    const metadata = { unit: curve.unit, provenance: curve.provenance };
    if (b === t)
      return { ...metadata, value: vb, evaluation: "sample", support_ms: [b] };
    const [a, va] = knots[lo - 1],
      w = (t - a) / (b - a);
    return {
      ...metadata,
      value: va * (1 - w) + vb * w,
      evaluation: "interpolated",
      support_ms: [a, b],
    };
  }
  check(t >= curve.start && t <= curve.end, "time outside fit support");
  let value: number;
  if (curve.op === "cubic_bezier") {
    const tau = (t - curve.start) / (curve.end - curve.start);
    const [x1, y1, x2, y2] = curve.params;
    const cubic = (u: number, a: number, b: number) =>
      3 * (1 - u) ** 2 * u * a + 3 * (1 - u) * u ** 2 * b + u ** 3;
    let lo = 0,
      hi = 1;
    for (let i = 0; i < 48; i++) {
      const u = (lo + hi) / 2;
      if (cubic(u, x1, x2) < tau) lo = u;
      else hi = u;
    }
    value = cubic((lo + hi) / 2, y1, y2);
  } else {
    const [d, w] = curve.params,
      seconds = (t - curve.start) / 1000,
      wd = w * Math.sqrt(1 - d ** 2);
    value =
      1 -
      Math.exp(-d * w * seconds) *
        (Math.cos(wd * seconds) + ((d * w) / wd) * Math.sin(wd * seconds));
  }
  return {
    value,
    unit: "ratio",
    evaluation: "fit",
    provenance: "fit",
    rmse: curve.rmse,
    support_ms: [curve.start, curve.end],
  };
}
export class VideoRuntime {
  readonly #bundle: ReturnType<typeof parseManifest>;
  readonly #read?: ReadArtifact;
  #cache?: { hash: string; pixels: Promise<Uint8Array> };
  constructor(manifest: unknown, readArtifact?: ReadArtifact) {
    this.#bundle = parseManifest(manifest);
    this.#read = readArtifact;
  }
  timing(segmentId: string): Timing {
    const m = this.#bundle.motions.get(segmentId);
    check(m, "unknown motion segment");
    return structuredClone(m.timing);
  }
  async #pixels(frame: Frame) {
    check(this.#read, "provide a raster artifact reader for pixel queries");
    // Include the declared pixel digest too: equal file references must still match each frame.
    const hash = frame.raster_sha256 + frame.pixel_sha256;
    if (this.#cache?.hash !== hash) {
      const pixels = loadRaster(
        frame,
        this.#bundle.width,
        this.#bundle.height,
        this.#read,
      );
      this.#cache = { hash, pixels };
      pixels.catch(() => {
        if (this.#cache?.pixels === pixels) this.#cache = undefined;
      });
    }
    return this.#cache.pixels;
  }
  call(q: Extract<Query, { op: "motion_value" }>): Promise<MotionResult>;
  call(q: Exclude<Query, { op: "motion_value" }>): Promise<PixelResult>;
  call(q: Query): Promise<Result>;
  async call(q: Query): Promise<Result> {
    const input = object(q);
    check(
      typeof q.id === "string" &&
        /^[A-Za-z0-9_]{1,32}$/.test(q.id) &&
        Object.hasOwn(fields, q.op),
      "invalid query id or operation",
    );
    check(
      Object.keys(input).every(
        (k) => k === "id" || k === "op" || fields[q.op].includes(k),
      ),
      "unexpected query field",
    );
    const { sequence, width, height, frames, indices, motions } = this.#bundle;
    const base = { id: q.id, sequence_id: sequence };
    if (q.op === "motion_value") {
      const segment = motions.get(label(q.segment_id, 128)),
        name = label(q.name, 64),
        t = finite(q.t_ms);
      check(segment && t >= 0, "unknown motion segment or invalid time");
      check(
        q.mode === undefined || q.mode === "sampled" || q.mode === "fitted",
        "invalid evaluation mode",
      );
      const curve =
        q.mode === "fitted"
          ? segment.fits.get(name)
          : segment.samples.get(name);
      check(curve, "function not available for this segment");
      return {
        ...base,
        op: q.op,
        ...evaluate(curve, t),
        segment_id: segment.id,
        confidence: segment.confidence,
        truncated: segment.truncated,
        inferred_channels: [...segment.inferred_channels],
        lower_bound_channels: [...segment.lower_bound_channels],
        id_scope: "motion_segment_not_object_track",
      };
    }
    const ids =
      q.op === "delta_rgba"
        ? [index(q.before_frame), index(q.after_frame)]
        : [index(q.frame_index)];
    const refs = ids.map((i) => {
      const f = frames.get(i);
      check(f, "frame was not exported");
      return f;
    });
    if (q.op === "delta_rgba")
      check(
        indices[indices.indexOf(ids[0]) + 1] === ids[1],
        "difference outside exported chain",
      );
    let value: number[];
    if (q.op === "mean_rgba") {
      check(
        Array.isArray(q.box) && q.box.length === 4,
        "expected a four-coordinate box",
      );
      const [l, t, r, b] = q.box.map(index);
      check(
        l < r && t < b && r <= width && b <= height,
        "mean box outside raster",
      );
      const pixels = await this.#pixels(refs[0]);
      const sums = [0, 0, 0, 0];
      for (let y = t; y < b; y++)
        for (let i = (y * width + l) * 4; i < (y * width + r) * 4; i += 4)
          for (let c = 0; c < 4; c++) sums[c] += pixels[i + c];
      value = sums.map((sum) => sum / ((r - l) * (b - t)));
    } else {
      const x = index(q.x),
        y = index(q.y);
      check(x < width && y < height, "pixel outside raster");
      const i = (y * width + x) * 4;
      const rgba = async (f: Frame) =>
        Array.from((await this.#pixels(f)).subarray(i, i + 4));
      value = await rgba(refs[0]);
      if (q.op === "delta_rgba") {
        const after = await rgba(refs[1]);
        value = after.map((v, j) => v - value[j]);
      }
    }
    return {
      ...base,
      op: q.op,
      value,
      provenance: "decoded_pixels",
      frames: refs.map(({ frame_index, timestamp_ms, pixel_sha256 }) => ({
        frame_index,
        timestamp_ms,
        pixel_sha256,
      })),
    };
  }
}
export async function openVideoFunctions(manifestURL: string | URL) {
  async function read(url: string | URL) {
    const response = await fetch(url);
    check(response.ok && response.body, "cannot load function artifact");
    return { bytes: await readLimited(response.body), url: response.url };
  }
  const { bytes, url } = await read(manifestURL);
  return new VideoRuntime(
    JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)),
    async (name) => (await read(new URL(name, url))).bytes,
  );
}
