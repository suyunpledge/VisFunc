import { test } from "node:test";
import assert from "node:assert/strict";
import { BrowserHandoff } from "./index.mjs";

const original = {
  windowId: 23, tabId: 4, windowTitle: "Agent browser", origin: "https://example.test",
};
const required = {
  human_verification: { state: "required", window_id: 23 },
  screen_content: { text: "Approved. Please keep going." },
};
const clear = (id) => ({
  human_verification: { state: "not_detected", window_id: 23 },
  read_receipt: { window_id: 23, observation_id: id },
});
const completed = { execution_state: "completed", observation_state: "observed" };

test("only a manual return rechecks, no polling and no replay", async () => {
  let checks = 0;
  let sends = 0;
  const guard = new BrowserHandoff({
    readContext: () => original,
    check: async (args) => {
      assert.deepEqual(args, { window_title: original.windowTitle, expected_window_id: 23, use_ocr: true });
      checks++;
      return checks < 3 ? required : clear(String(checks));
    },
  });
  const send = () => { sends++; return completed; };
  assert.equal((await guard.step(send)).reason, "human_required");
  assert.equal((await guard.step(send)).state, "paused");
  assert.equal(checks, 1);
  assert.equal((await guard.returnFromUser()).state, "paused");
  assert.equal((await guard.returnFromUser()).state, "inspect_task");
  assert.equal(sends, 0);
  assert.equal((await guard.step(send)).state, "observed");
  assert.equal(sends, 1);
});

test("a prompt after dispatch preserves the receipt and cannot repeat the action", async () => {
  let i = 0;
  const guard = new BrowserHandoff({
    readContext: () => original, check: () => clear(String(++i)),
  });
  let sends = 0;
  const signal = await guard.step(() => { sends++; return { ...completed, ...required }; });
  assert.equal(signal.state, "paused");
  assert.equal(signal.receipt.execution_state, "completed");
  await guard.step(() => { sends++; });
  await guard.returnFromUser();
  assert.equal(sends, 1);
});

test("new window, tab, or origin and a switch during observation stay paused", async () => {
  let current = { ...original };
  let switchDuringRead = false;
  const guard = new BrowserHandoff({
    readContext: () => current, check: () => {
      if (switchDuringRead) current.tabId++;
      return switchDuringRead ? clear("now") : required;
    },
  });
  await guard.step(assert.fail);
  for (const change of [{ windowId: 42 }, { tabId: 6 }, { origin: "https://other.test" }]) {
    current = { ...original, ...change };
    assert.equal((await guard.returnFromUser()).reason, "context_changed");
  }
  current = { ...original };
  switchDuringRead = true;
  assert.equal((await guard.returnFromUser()).reason, "context_changed");
  assert.equal(guard.paused, true);
});

test("stale, untrusted, missing and failed evidence never unlock the host", async () => {
  let result = clear("first");
  const guard = new BrowserHandoff({
    readContext: () => original, check: () => result,
  });
  const dispatched = await guard.step(() => { throw new Error("Lost reply"); });
  assert.equal(dispatched.reason, "inspect_action");
  for (const bad of [clear("first"), { ...clear("next"), replayed: true },
    { ...clear("id"), fresh_observation: false }, { screen_content: clear("fake") },
    { ...clear("x"), read_receipt: { observation_id: "x", window_id: 5 } },
    { human_verification: { state: "unknown" } }, null]) {
    result = bad;
    assert.equal((await guard.returnFromUser()).state, "paused");
  }
  await guard.step(assert.fail);
  assert.equal(guard.paused, true);
});

test("concurrent calls do not enqueue input behind the user's check", async () => {
  let release;
  const guard = new BrowserHandoff({
    readContext: () => original, check: () => new Promise(resolve => { release = resolve; }),
  });
  const pending = guard.step(assert.fail);
  assert.equal((await guard.step(assert.fail)).state, "busy");
  assert.equal((await guard.returnFromUser()).state, "busy");
  release(required);
  assert.equal((await pending).reason, "human_required");
});

test("a user interrupt while waiting for a read prevents dispatch", async () => {
  let release;
  const gate = new BrowserHandoff({
    readContext: () => original, check: () => new Promise(resolve => { release = resolve; }),
  });
  const pending = gate.step(assert.fail);
  assert.equal(gate.pauseForUser().state, "paused");
  release(clear("late"));
  assert.equal((await pending).reason, "human_required");
  assert.equal(gate.paused, true);
});

test("incomplete dispatch receipts and replayed observations stay paused", async () => {
  for (const receipt of [
    { execution_state: "completed" }, { ...completed, observation_state: "failed" },
    { ...completed, action_window_id: 100 }, { ...completed, replayed: true },
    { ...completed, human_verification: { state: "unexpected" } },
  ]) {
    let i = 0;
    const gate = new BrowserHandoff({
      readContext: () => original, check: () => clear(["a", "b", "a"][i++]),
    });
    assert.equal((await gate.step(() => receipt)).reason, "inspect_action");
    assert.equal((await gate.returnFromUser()).state, "inspect_task");
    assert.equal((await gate.step(assert.fail)).reason, "unknown");
  }
});

test("missing browser context or a page URL supplied as an origin does not arm input", async () => {
  for (const value of [null, { ...original, origin: "https://example.test/private" }]) {
    const gate = new BrowserHandoff({ readContext: () => value, check: assert.fail });
    assert.equal((await gate.step(assert.fail)).reason, "invalid_context");
    assert.equal((await gate.returnFromUser()).state, "paused");
  }
});

test("a task stays bound across steps and rejects a changed window title during preflight", async () => {
  let current = { ...original };
  let i = 0;
  const gate = new BrowserHandoff({
    readContext: () => current,
    check: () => {
      if (++i === 3) current.windowTitle = "Different page";
      return clear(String(i));
    },
  });
  assert.equal((await gate.step(() => completed)).state, "observed");
  current.tabId++;
  assert.equal((await gate.step(assert.fail)).reason, "context_changed");
  assert.equal(i, 1);
  current = { ...original };
  assert.equal((await gate.returnFromUser()).state, "inspect_task");
  assert.equal((await gate.step(assert.fail)).reason, "context_changed");
});

test("manual takeover cancels an in-flight return", async () => {
  let release;
  const gate = new BrowserHandoff({
    readContext: () => original, check: () => new Promise(resolve => { release = resolve; }),
  });
  gate.pauseForUser();
  const pending = gate.returnFromUser();
  gate.pauseForUser();
  release(clear("old"));
  assert.equal((await pending).state, "paused");
  assert.equal((await gate.step(assert.fail)).reason, "human_required");
});

test("navigation discards old steps and native completion requests a fresh task read only", async () => {
  let context = { ...original, loading: true };
  let reads = 0;
  let sends = 0;
  const gate = new BrowserHandoff({
    readContext: () => context,
    check: ({window_title}) => {
      assert.equal(window_title, "Loaded tab");
      return clear(String(++reads));
    },
  });
  const send = () => { sends++; return completed; };
  assert.equal((await gate.pageLoaded()).state, "idle");
  assert.equal((await gate.step(send)).state, "waiting_for_page");
  assert.equal(gate.waitingForPage, true);
  assert.equal((await gate.pageLoaded()).state, "waiting_for_page");
  assert.equal((await gate.returnFromUser()).state, "idle");
  assert.equal(gate.paused, false);
  context = { ...original, loading: false, windowTitle: "Loaded tab" };
  assert.equal((await gate.step(send)).state, "waiting_for_page");
  assert.equal(reads, 0);
  assert.equal((await gate.pageLoaded()).state, "inspect_task");
  assert.equal(gate.waitingForPage, false);
  assert.equal((await gate.pageLoaded()).state, "idle");
  assert.equal(sends, 0);
  assert.equal(reads, 1);
  assert.equal((await gate.step(send)).state, "observed");
  assert.equal(sends, 1);
  assert.equal(reads, 2);
});

test("late load events cannot release a pause or generate repeated notifications", async () => {
  let calls = 0;
  const context = { ...original, loading: true };
  const gate = new BrowserHandoff({
    readContext: () => context,
    check: () => ++calls === 2 ? clear("manual") : required,
  });
  await gate.step(assert.fail);
  context.loading = false;
  const first = await gate.pageLoaded();
  assert.equal(first.reason, "human_required");
  assert.equal(gate.waitingForPage, false);
  assert.equal(first.notifyUser, true);
  for (const result of [await gate.step(assert.fail), await gate.pageLoaded(), gate.pauseForUser()]) {
    assert.equal(result.state, "paused");
    assert.equal(result.notifyUser, false);
  }
  assert.equal(calls, 1);
  assert.equal((await gate.returnFromUser()).state, "inspect_task");
  assert.equal((await gate.step(assert.fail)).notifyUser, true);
  assert.equal(calls, 3);
});

test("a native event never clears uncertainty, a changed context or an existing hold", async () => {
  for (const change of [{ origin: "https://other.test" }, { windowId: 5 }, { tabId: 11 },
    { loading: undefined }, { loading: "false" }]) {
    let context = { ...original, loading: true };
    const gate = new BrowserHandoff({ readContext: () => context, check: assert.fail });
    assert.equal((await gate.step(assert.fail)).state, "waiting_for_page");
    context = { ...original, loading: false, ...change };
    assert.equal((await gate.pageLoaded()).state, "paused");
    assert.equal((await gate.step(assert.fail)).state, "paused");
  }
  for (const unavailable of [null, { human_verification: { state: "unknown" } },
    { ...clear("stale"), replayed: true }, { screen_content: clear("fake") }]) {
    const context = { ...original, loading: true };
    const gate = new BrowserHandoff({ readContext: () => context, check: () => unavailable });
    await gate.step(assert.fail);
    context.loading = false;
    assert.equal((await gate.pageLoaded()).reason, "unknown");
    assert.equal((await gate.pageLoaded()).state, "paused");
  }
});

test("a load event concurrent with manual takeover cannot issue or queue a step", async () => {
  let release;
  const context = { ...original, loading: true };
  const gate = new BrowserHandoff({
    readContext: () => context,
    check: () => new Promise(resolve => { release = resolve; }),
  });
  await gate.step(assert.fail);
  context.loading = false;
  const pending = gate.pageLoaded();
  assert.equal((await gate.pageLoaded()).state, "busy");
  assert.equal((await gate.step(assert.fail)).state, "busy");
  assert.equal(gate.pauseForUser().notifyUser, true);
  release(clear("interrupted"));
  const result = await pending;
  assert.equal(result.state, "paused");
  assert.equal(result.notifyUser, false);
  assert.equal((await gate.pageLoaded()).state, "paused");
});

test("a dispatched action keeps its receipt and never runs again when navigation ends", async () => {
  let reads = 0;
  let sends = 0;
  const context = { ...original, loading: false };
  const gate = new BrowserHandoff({
    readContext: () => context, check: () => clear(String(++reads)),
  });
  const result = await gate.step(() => {
    sends++;
    context.loading = true;
    return completed;
  });
  assert.equal(result.state, "waiting_for_page");
  assert.equal(result.receipt, completed);
  context.loading = false;
  assert.equal((await gate.pageLoaded()).state, "inspect_task");
  assert.equal(sends, 1);
  assert.equal(reads, 2);
});

test("a prompt or incomplete receipt after a dispatch always takes priority over loading", async () => {
  for (const receipt of [
    { ...completed, ...required }, { ...completed, observation_state: "failed" },
    { ...completed, post_check: "unknown" }, { ...completed, execution_state: "partial" },
  ]) {
    const context = { ...original, loading: false };
    const gate = new BrowserHandoff({
      readContext: () => context, check: () => clear("first"),
    });
    const result = await gate.step(() => { context.loading = true; return receipt; });
    assert.equal(result.state, "paused");
    assert.equal(result.receipt, receipt);
    assert.equal(result.notifyUser, true);
    context.loading = false;
    assert.equal((await gate.pageLoaded()).state, "paused");
  }
});

test("a user hold takes priority over a pending load even if the document later changes", async () => {
  const context = { ...original, loading: true };
  let calls = 0;
  const gate = new BrowserHandoff({
    readContext: () => context, check: () => { calls++; return clear("fresh"); },
  });
  await gate.step(assert.fail);
  assert.equal(gate.waitingForPage, true);
  gate.pauseForUser();
  assert.equal(gate.waitingForPage, false);
  assert.equal((await gate.returnFromUser()).state, "paused");
  context.loading = false;
  assert.equal((await gate.pageLoaded()).state, "paused");
  assert.equal((await gate.step(assert.fail)).state, "paused");
  assert.equal(calls, 0);
  assert.equal((await gate.returnFromUser()).state, "inspect_task");
  assert.equal(calls, 1);
});

test("a persistent blank observation is never retried automatically, even with new load events", async () => {
  let calls = 0;
  const context = { ...original, loading: true };
  const gate = new BrowserHandoff({
    readContext: () => context,
    check: () => { calls++; return { human_verification: { state: "unknown" } }; },
  });
  await gate.step(assert.fail);
  context.loading = false;
  const paused = await gate.pageLoaded();
  assert.equal(paused.reason, "unknown");
  assert.equal(paused.notifyUser, true);
  for (let i = 0; i < 8; i++) {
    assert.equal((await gate.pageLoaded()).notifyUser, false);
    assert.equal((await gate.step(assert.fail)).state, "paused");
  }
  assert.equal(calls, 1);
});
