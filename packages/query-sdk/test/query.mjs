import { runCases } from "./run-cases.mjs";
// Adapter used by the Python parity benchmark. Inputs contain calls, never expected answers.
import { readFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { VideoRuntime } from "../dist/index.js";
const path = resolve(process.argv[2]);
const runtime = new VideoRuntime(
  JSON.parse(await readFile(path, "utf8")),
  (name) => readFile(resolve(dirname(path), name)),
);
let input = "";
for await (const part of process.stdin) input += part;
process.stdout.write(
  JSON.stringify(await runCases(runtime, JSON.parse(input))),
);
