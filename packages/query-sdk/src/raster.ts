import { check, object, type Frame } from "./model.js";

const LIMIT = 96 * 1024 * 1024;
export type ReadArtifact = (filename: string) => Promise<Uint8Array>;

export async function readLimited(
  stream: ReadableStream<Uint8Array>,
  limit = LIMIT,
): Promise<Uint8Array<ArrayBuffer>> {
  const chunks: Uint8Array[] = [];
  const reader = stream.getReader();
  let size = 0;
  try {
    for (;;) {
      const next = await reader.read();
      if (next.done) break;
      size += next.value.length;
      if (size > limit) {
        await reader.cancel();
        throw new Error("artifact exceeds byte budget");
      }
      chunks.push(next.value);
    }
  } finally {
    reader.releaseLock();
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}
async function sha256(bytes: Uint8Array<ArrayBuffer>) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...hash].map((b) => b.toString(16).padStart(2, "0")).join("");
}
export async function loadRaster(
  ref: Frame,
  width: number,
  height: number,
  read: ReadArtifact,
) {
  check(width * height <= 16 * 1024 * 1024, "raster exceeds the pixel budget");
  const input = await read(ref.raster_file);
  check(
    input instanceof Uint8Array && input.length <= LIMIT,
    "invalid raster artifact",
  );
  // The reader may return a reusable buffer. Hash and parse the same private snapshot.
  const bytes = new Uint8Array(input);
  check(
    (await sha256(bytes)) === ref.raster_sha256,
    "raster artifact hash mismatch",
  );
  const r = object(
    JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)),
  );
  check(
    r.version === "svsg.raster/1" &&
      r.width_px === width &&
      r.height_px === height &&
      r.pixel_sha256 === ref.pixel_sha256,
    "raster does not match frame",
  );
  check(
    Object.hasOwn(r, "row_intervals") !== Object.hasOwn(r, "rgba8_zlib_base64"),
    "expected one raster encoding",
  );
  const size = width * height * 4;
  let pixels: Uint8Array<ArrayBuffer>;
  if (Object.hasOwn(r, "row_intervals")) {
    const rows = r.row_intervals;
    check(Array.isArray(rows) && rows.length === height, "invalid raster rows");
    pixels = new Uint8Array(size);
    let offset = 0,
      spans = 0;
    for (const row of rows) {
      check(
        Array.isArray(row) && (spans += row.length) <= 100000,
        "too many intervals",
      );
      let start = 0;
      for (const interval of row) {
        check(
          Array.isArray(interval) && interval.length === 2,
          "invalid raster interval",
        );
        const [end, color] = interval;
        check(
          Number.isSafeInteger(end) &&
            end > start &&
            end <= width &&
            typeof color === "string" &&
            color.length === 9 &&
            /^#[\da-f]{8}$/i.test(color),
          "invalid raster interval",
        );
        const value = parseInt(color.slice(1), 16);
        for (let x = start; x < end; x++) {
          pixels[offset++] = value >>> 24;
          pixels[offset++] = value >>> 16;
          pixels[offset++] = value >>> 8;
          pixels[offset++] = value;
        }
        start = end;
      }
      check(start === width, "incomplete raster row");
    }
  } else {
    const encoded = r.rgba8_zlib_base64;
    check(
      typeof encoded === "string" &&
        encoded.length <= size * 2 + 128 &&
        encoded.length % 4 === 0 &&
        !/[^A-Za-z0-9+/=]/.test(encoded),
      "invalid base64 raster",
    );
    const compressed = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    const stream = new Blob([compressed])
      .stream()
      .pipeThrough(new DecompressionStream("deflate"));
    pixels = await readLimited(stream, size);
    check(pixels.length === size, "incorrect decompressed raster size");
  }
  check(
    (await sha256(pixels)) === ref.pixel_sha256,
    "raster pixel digest mismatch",
  );
  return pixels;
}
