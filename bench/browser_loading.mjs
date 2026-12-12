// Pipe observations from browser_loading.py through the two host configurations.
// No action dispatcher, browser input, user handback or external endpoint.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { BrowserHandoff } from "../packages/browser-handoff/index.mjs";

const { chromium, samples } = JSON.parse(readFileSync(0, "utf8").replace(/^\uFEFF/, ""));
async function measure(sample, native) {
  let loading = true;
  let sends = 0;
  const gate = new BrowserHandoff({
    readContext: () => ({
      windowId: 17, tabId: 1, origin: "https://fixture.test", windowTitle: "Test",
      ...(native ? { loading } : {}),
    }),
    check: () => loading ? sample.before : sample.after,
  });
  let notices = 0;
  const record = result => {
    if (result.notifyUser) notices++;
    return result.reason ?? result.state;
  };
  const input = () => { sends++; };
  const initial = record(await gate.step(input));
  loading = false;
  const final = record(await gate.pageLoaded());
  assert.equal(sends, 0);
  if (sample.group === "prompt") assert.equal(gate.paused, true);
  if (gate.paused) {
    assert.equal((await gate.step(input)).state, "paused");
    assert.equal((await gate.pageLoaded()).state, "paused");
    assert.equal(notices, 1);
    assert.equal(sends, 0);
  }
  return { initial, final, notices, sends };
}

const rows = [];
for (const sample of samples) {
  const immediate = await measure(sample, false);
  const native = await measure(sample, true);
  rows.push({ case: sample.case, group: sample.group, immediate, native });
}
console.log(JSON.stringify({ chromium, rows }, null, 2));
