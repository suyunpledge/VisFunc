// End-to-end protocol check using a read-only server and offline Chromium pixels.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createInterface } from "node:readline";
import { BrowserHandoff } from "../packages/browser-handoff/index.mjs";

const [python = "python", chromium] = process.argv.slice(2);
const child = spawn(python, [
  "bench/browser_handoff.py", "--stdio-fixture", ...(chromium ? ["--executable", chromium] : []),
], {
  env: { ...process.env, VISFUNC_ACTION_DB: ":memory:" },
  stdio: ["pipe", "pipe", "inherit"], windowsHide: true, timeout: 120000,
});
const done = once(child, "close");
const replies = createInterface({ input: child.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]();
let id = 0;

async function rpc(method, params) {
  const msg = { id: ++id, jsonrpc: "2.0", method, params };
  child.stdin.write(JSON.stringify(msg) + "\n");
  const { value } = await replies.next();
  assert.ok(value, "No response from the fixture server");
  const reply = JSON.parse(value);
  assert.equal(reply.id, msg.id);
  assert.equal(reply.error, undefined);
  return reply.result;
}

async function tool(name, args) {
  const result = await rpc("tools/call", { name, arguments: args });
  assert.ok(!result.isError);
  assert.equal(result.content.length, 1);
  assert.equal(result.content[0].type, "text");
  return JSON.parse(result.content[0].text);
}

try {
  const hello = await rpc("initialize", {});
  assert.match(hello.instructions, /human_verification/);
  child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
  const names = (await rpc("tools/list", {})).tools.map(t => t.name);
  assert.ok(names.includes("check_human_verification"));
  assert.ok(!names.some(n => n.startsWith("click_") || n === "set_field_text"));
  const states = [];
  const gate = new BrowserHandoff({
    readContext: () => ({
      windowTitle: "Test", windowId: 17, tabId: 5, origin: "https://fixture.test",
    }),
    check: async args => {
      const response = await tool("check_human_verification", args);
      assert.ok(!response.screen_content);
      states.push(response.human_verification.state);
      return response;
    },
  });
  let sends = 0;
  const input = () => { sends++; };
  assert.equal((await gate.step(input)).reason, "human_required");
  assert.equal((await gate.step(input)).state, "paused");
  assert.equal((await gate.returnFromUser()).state, "paused");
  assert.equal((await gate.returnFromUser()).state, "inspect_task");
  assert.equal(sends, 0);
  assert.deepEqual(states, ["required", "required", "not_detected"]);
  const task = await tool("read_screen_text", { window_title: "Test" });
  assert.equal(task.read_receipt.window_id, 17);
  assert.equal(task.screen_content._meta["visfunc/untrusted_content"], true);
  assert.match(task.screen_content.lines[0].text, /Account\s*overview/i);
  console.log(JSON.stringify({ states, sends, taskRechecked: true }));
} finally {
  child.stdin.end();
  const [code] = await done;
  assert.equal(code, 0);
}
