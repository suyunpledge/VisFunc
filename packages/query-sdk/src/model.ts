// Parse the fields used by the read-only evaluator. Semantic observations stay opaque.
export type Box = readonly [number, number, number, number];
export type Query =
  | { id: string; op: "pixel_rgba"; frame_index: number; x: number; y: number }
  | { id: string; op: "mean_rgba"; frame_index: number; box: Box }
  | {
      id: string;
      op: "delta_rgba";
      before_frame: number;
      after_frame: number;
      x: number;
      y: number;
    }
  | {
      id: string;
      op: "motion_value";
      segment_id: string;
      name: string;
      t_ms: number;
      mode?: "sampled" | "fitted";
    };

export function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
export function object(value: unknown): Record<string, unknown> {
  check(
    value !== null && typeof value === "object" && !Array.isArray(value),
    "expected an object",
  );
  return value as Record<string, unknown>;
}
export function list(value: unknown, limit: number) {
  check(Array.isArray(value) && value.length <= limit, "invalid array length");
  return value as unknown[];
}
export function finite(value: unknown): number {
  check(
    typeof value === "number" && Number.isFinite(value),
    "expected a finite number",
  );
  return value;
}
export function index(value: unknown): number {
  check(
    typeof value === "number" && Number.isSafeInteger(value) && value >= 0,
    "expected a nonnegative integer",
  );
  return value;
}
export function label(value: unknown, max: number): string {
  check(
    typeof value === "string" && value.length > 0 && [...value].length <= max,
    "invalid string",
  );
  return value;
}
export function digest(value: unknown): string {
  check(
    typeof value === "string" &&
      value.length === 64 &&
      /^[0-9a-f]+$/.test(value),
    "invalid SHA-256",
  );
  return value;
}
function enumeration<const T extends string>(
  v: unknown,
  choices: readonly T[],
): T {
  check(
    choices.some((x) => x === v),
    "unsupported protocol value",
  );
  return v as T;
}
const units = [
  "source_px",
  "ratio",
  "degrees",
  "luma_0_255",
  "property_units",
] as const;
export type Unit = (typeof units)[number];
export type Sample = {
  op: "piecewise_linear";
  unit: Unit;
  provenance: "motion_estimate" | "qt_property_sample";
  knots: [number, number][];
};
export type Fit = {
  op: "cubic_bezier" | "damped_spring";
  start: number;
  end: number;
  params: number[];
  rmse: number;
};
export interface Frame {
  frame_index: number;
  timestamp_ms: number;
  pixel_sha256: string;
  raster_file: string;
  raster_sha256: string;
}
export interface Timing {
  visible_change: { t_start_ms: number; t_end_ms: number; duration_ms: number };
  estimated_design: {
    t_start_ms: number;
    t_end_ms: number;
    duration_ms: number;
    easing: string;
    rmse: number;
  } | null;
  design_unavailable_reason: string | null;
}
function curveTable<T>(
  value: unknown,
  limit: number,
  parse: (curve: Record<string, unknown>) => T,
) {
  const entries = Object.entries(object(value));
  check(entries.length <= limit, "too many curves");
  return new Map(entries.map(([name, curve]) => [name, parse(object(curve))]));
}
function interval(value: unknown) {
  const o = object(value),
    a = finite(o.t_start_ms),
    b = finite(o.t_end_ms),
    d = finite(o.duration_ms);
  check(
    a >= 0 && b >= a && Math.abs(b - a - d) <= 1e-5,
    "inconsistent timing interval",
  );
  return { t_start_ms: a, t_end_ms: b, duration_ms: d };
}
function motion(raw: unknown) {
  const m = object(raw),
    start = finite(m.t_start_ms),
    end = finite(m.t_end_ms);
  check(start >= 0 && end >= start, "invalid motion interval");
  check(
    m.id_scope === undefined ||
      m.id_scope === "motion_segment_not_object_track",
    "invalid motion identity",
  );
  const samples = curveTable<Sample>(m.samples, 32, (c) => {
    check(
      (c.op ?? "piecewise_linear") === "piecewise_linear",
      "unsupported sample operation",
    );
    const knots = list(c.knots, 4096).map((pair): [number, number] => {
      const p = list(pair, 2);
      check(p.length === 2, "invalid knot");
      return [finite(p[0]), finite(p[1])];
    });
    check(
      knots.length > 0 &&
        knots[0][0] >= start &&
        knots.at(-1)![0] <= end &&
        knots.every(([t], i) => i === 0 || t > knots[i - 1][0]),
      "invalid sample times",
    );
    return {
      op: "piecewise_linear",
      knots,
      unit: enumeration(c.unit, units),
      provenance: enumeration(c.provenance ?? "motion_estimate", [
        "motion_estimate",
        "qt_property_sample",
      ]),
    };
  });
  const fits = curveTable<Fit>(m.fits ?? {}, 16, (c) => {
    const op = enumeration(c.op, ["cubic_bezier", "damped_spring"]);
    const a = finite(c.t_start_ms),
      b = finite(c.t_end_ms),
      params = list(c.params, 4).map(finite),
      rmse = finite(c.rmse);
    check(
      start <= a && a < b && b <= end && rmse >= 0,
      "invalid fit interval or error",
    );
    check(
      op === "cubic_bezier"
        ? params.length === 4 &&
            [params[0], params[2]].every((v) => v >= 0 && v <= 1)
        : params.length === 2 &&
            params[0] > 0 &&
            params[0] < 1 &&
            params[1] > 0,
      "invalid fit parameters",
    );
    check(
      (c.unit === undefined || c.unit === "ratio") &&
        (c.provenance === undefined || c.provenance === "fit"),
      "invalid fit metadata",
    );
    return { op, start: a, end: b, params, rmse };
  });
  const truncated = m.truncated === undefined ? false : m.truncated;
  check(typeof truncated === "boolean", "invalid truncated flag");
  let timing: Timing = {
    visible_change: {
      t_start_ms: start,
      t_end_ms: end,
      duration_ms: end - start,
    },
    estimated_design: null,
    design_unavailable_reason: "legacy_missing_timing",
  };
  if (m.timing != null) {
    const t = object(m.timing);
    check(
      (t.version ?? "svsg.motion-timing/1") === "svsg.motion-timing/1",
      "unsupported timing version",
    );
    const visible = interval(t.visible_change);
    check(
      visible.t_start_ms === start && visible.t_end_ms === end,
      "inconsistent visible interval",
    );
    let design: Timing["estimated_design"] = null;
    if (t.estimated_design != null) {
      check(!truncated, "truncated motion cannot claim a design estimate");
      const d = object(t.estimated_design),
        di = interval(d),
        rmse = finite(d.rmse);
      check(
        !truncated &&
          di.duration_ms > 0 &&
          rmse >= 0 &&
          rmse <= 0.05 &&
          Math.abs(
            di.t_start_ms -
              finite(d.basis_t_start_ms) -
              finite(d.start_shift_ms),
          ) <= 1e-5,
        "inconsistent design estimate",
      );
      design = { ...di, easing: label(d.easing, 64), rmse };
    }
    check(
      design === null
        ? typeof t.design_unavailable_reason === "string"
        : t.design_unavailable_reason === null,
      "inconsistent design uncertainty",
    );
    timing = {
      visible_change: visible,
      estimated_design: design,
      design_unavailable_reason: design
        ? null
        : String(t.design_unavailable_reason),
    };
  }
  function flags(value: unknown) {
    const flags = value === undefined ? [] : value;
    check(
      Array.isArray(flags) && flags.every((v) => typeof v === "string"),
      "invalid channel flags",
    );
    return [...flags] as string[];
  }
  return {
    id: label(m.segment_id, 128),
    start,
    end,
    timing,
    samples,
    fits,
    confidence: enumeration(m.confidence, ["low", "medium", "high"]),
    truncated,
    inferred_channels: flags(m.inferred_channels),
    lower_bound_channels: flags(m.lower_bound_channels),
  };
}
export type Motion = ReturnType<typeof motion>;
export function parseManifest(raw: unknown) {
  const o = object(raw),
    version = enumeration(o.version, [
      "svsg.video-functions/1",
      "svsg.probe-functions/1",
    ]);
  const width = index(o.width_px),
    height = index(o.height_px),
    sequence = label(o.sequence_id, 128);
  const start = finite(o.t_start_ms),
    end = finite(o.t_end_ms);
  check(
    width > 0 && height > 0 && start >= 0 && start <= end,
    "invalid source dimensions or interval",
  );
  const frames = new Map<number, Frame>();
  let previousIndex = -1,
    previousTime = -Infinity;
  for (const raw of list(o.frames, 256)) {
    const f = object(raw),
      i = index(f.frame_index),
      t = finite(f.timestamp_ms),
      image = object(f.image_functions);
    const sha = digest(f.raster_sha256),
      filename = "raster-" + sha + ".json";
    check(
      f.raster_file === filename &&
        image.width_px === width &&
        image.height_px === height,
      "frame artifact mismatch",
    );
    check(
      i > previousIndex && t > previousTime && t >= start && t <= end,
      "invalid frame order or interval",
    );
    frames.set(i, {
      frame_index: i,
      timestamp_ms: t,
      pixel_sha256: digest(image.pixel_sha256),
      raster_sha256: sha,
      raster_file: filename,
    });
    previousIndex = i;
    previousTime = t;
  }
  const probe = version === "svsg.probe-functions/1";
  check(
    probe
      ? frames.size === 0 && o.clock === "probe"
      : frames.size > 0 && (o.clock === "index" || o.clock === "container"),
    "invalid frames or clock for bundle",
  );
  const indices = [...frames.keys()],
    differences = list(o.differences, 255);
  check(
    differences.length === Math.max(0, indices.length - 1),
    "invalid difference chain",
  );
  differences.forEach((d, i) =>
    check(
      object(d).before_frame === indices[i] &&
        object(d).after_frame === indices[i + 1],
      "invalid frame pair",
    ),
  );
  const motions = new Map<string, Motion>();
  for (const raw of list(o.motions ?? [], 256)) {
    const m = motion(raw);
    check(
      !motions.has(m.id) && m.start >= start && m.end <= end,
      "duplicate or out-of-range motion",
    );
    motions.set(m.id, m);
  }
  return { sequence, width, height, frames, indices, motions };
}
