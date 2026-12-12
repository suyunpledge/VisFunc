// One instance per browser task. Keep this object in privileged browser code.
// Expose neither its methods nor its trusted callbacks to page scripts or model tools.
function snapshot(readContext) {
  const context = readContext();
  const { windowId, tabId, windowTitle, origin, loading } = context ?? {};
  if (!Number.isSafeInteger(windowId) || windowId <= 0 ||
      !(Number.isSafeInteger(tabId) && tabId >= 0 || typeof tabId === "string" && tabId.trim()) ||
      typeof windowTitle !== "string" || !windowTitle.trim() || typeof origin !== "string" ||
      (loading !== undefined && typeof loading !== "boolean")) {
    throw new TypeError("A browser window, tab, title and origin are required");
  }
  const url = new URL(origin);
  if (!["https:", "http:"].includes(url.protocol) || url.origin !== origin) {
    throw new TypeError("Use the canonical page origin without path or credentials");
  }
  return { windowId, tabId, origin, windowTitle, ...(loading === undefined ? {} : { loading }) };
}

function sameTab(a, b) {
  return a.windowId === b.windowId && a.tabId === b.tabId && a.origin === b.origin;
}

/**
 * readContext() comes from the browser, never from OCR or a page script.
 * check(args) returns the parsed check_human_verification MCP report.
 * Input callbacks are never retained, scheduled, retried, or run by handback.
 */
export class BrowserHandoff {
  #readContext;
  #check;
  #scope = null;
  #hold = null;
  #waitingForPage = false;
  #busy = false;
  #reads = new Set();

  constructor({ readContext, check }) {
    this.#readContext = readContext;
    this.#check = check;
  }

  get paused() {
    return this.#hold !== null;
  }

  get waitingForPage() {
    return this.#waitingForPage;
  }

  #pause(context, reason, receipt) {
    const notifyUser = !this.#hold;
    this.#waitingForPage = false;
    this.#hold = { context, reason };
    return this.#paused(receipt, notifyUser);
  }

  #paused(receipt, notifyUser = false) {
    return {
      state: "paused", reason: this.#hold.reason, notifyUser,
      ...(receipt ? { receipt } : {}),
    };
  }

  // The host may see a prompt that desktop accessibility and OCR cannot see.
  // An in-flight check must not send an input after this request.
  pauseForUser() {
    // Replacing the hold also cancels any earlier handback still in progress.
    if (this.#hold) return this.#pause(this.#hold.context, this.#hold.reason);
    try {
      this.#scope ??= snapshot(this.#readContext);
      return this.#pause(this.#scope, "human_required");
    } catch {
      return this.#pause(null, "invalid_context");
    }
  }

  async #inspect(context) {
    const current = snapshot(this.#readContext);
    if (!sameTab(context, current)) return "context_changed";
    if (current.loading) return "unknown";
    const report = await this.#check({
      window_title: current.windowTitle,
      expected_window_id: current.windowId,
      use_ocr: true,
    });
    const after = snapshot(this.#readContext);
    if (!sameTab(context, after)) return "context_changed";
    const status = report?.human_verification;
    if (report?.replayed || report?.fresh_observation === false) return "unknown";
    if (status?.state === "required") return "human_required";
    if (after.loading || current.windowTitle !== after.windowTitle) return "context_changed";
    const read = report?.read_receipt;
    if (status?.state !== "not_detected" || status.window_id !== current.windowId ||
        read?.window_id !== current.windowId || typeof read.observation_id !== "string" ||
        !read.observation_id.trim() || this.#reads.has(read.observation_id)) return "unknown";
    this.#reads.add(read.observation_id);
    return null;
  }

  // Call on an explicit handback in the browser's own UI, never on a timer.
  async returnFromUser() {
    if (this.#busy) return { state: "busy" };
    if (!this.#hold) return { state: "idle" };
    if (!this.#hold.context) return this.#paused();
    this.#busy = true;
    const held = this.#hold;
    const { context } = held;
    try {
      const reason = await this.#inspect(context);
      if (held !== this.#hold) return this.#paused();
      if (reason) return this.#pause(context, reason);
      this.#hold = null;
      return { state: "inspect_task" };
    } catch {
      return this.#pause(context, "unknown");
    } finally {
      this.#busy = false;
    }
  }

  // A native load event can only request a new observation. It can never
  // release a human hold, run an input callback or replay a discarded step.
  async pageLoaded() {
    if (this.#busy) return { state: "busy" };
    if (this.#hold) return this.#paused();
    if (!this.#waitingForPage) return { state: "idle" };
    return this.#preflight(null, true);
  }

  async step(send) {
    if (this.#busy) return { state: "busy" };
    if (this.#hold) return this.#paused();
    return this.#preflight(send, false);
  }

  async #preflight(send, loadEvent) {
    let context;
    try {
      context = snapshot(this.#readContext);
    } catch {
      return this.#pause(this.#scope, "invalid_context");
    }
    this.#scope ??= context;
    if (!sameTab(this.#scope, context)) return this.#pause(this.#scope, "context_changed");
    if (context.loading || (this.#waitingForPage && !loadEvent)) {
      this.#waitingForPage = true;
      return { state: "waiting_for_page" };
    }
    if (loadEvent && context.loading !== false) return this.#pause(context, "unknown");
    this.#busy = true;
    let receipt;
    let started = false;
    try {
      const reason = await this.#inspect(context);
      if (this.#hold) return this.#paused();
      if (reason) return this.#pause(context, reason);
      const before = snapshot(this.#readContext);
      if (!sameTab(context, before) || before.windowTitle !== context.windowTitle ||
          before.loading !== context.loading) {
        return this.#pause(context, "context_changed");
      }
      if (loadEvent) {
        this.#waitingForPage = false;
        return { state: "inspect_task" };
      }
      started = true;
      receipt = await send({ ...context });
      if (this.#hold) return this.#paused(receipt);
      if (receipt?.human_verification?.state === "required") {
        return this.#pause(context, "human_required", receipt);
      }
      if (!receipt || receipt.replayed || receipt.fresh_observation === false ||
          receipt.execution_state !== "completed" || receipt.observation_state !== "observed" ||
          receipt.post_check === "unknown" ||
          (receipt.action_window_id != null && receipt.action_window_id !== context.windowId) ||
          (receipt.human_verification && receipt.human_verification.state !== "not_detected")) {
        return this.#pause(context, "inspect_action", receipt);
      }
      const after = snapshot(this.#readContext);
      if (!sameTab(context, after)) {
        return this.#pause(context, "context_changed", receipt);
      }
      if (after.loading) {
        this.#waitingForPage = true;
        return { state: "waiting_for_page", receipt };
      }
      return { state: "observed", receipt };
    } catch {
      if (this.#hold) return this.#paused(receipt);
      return this.#pause(context, started ? "inspect_action" : "unknown", receipt);
    } finally {
      this.#busy = false;
    }
  }
}
