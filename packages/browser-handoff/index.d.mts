/** A native browser snapshot. windowId must be the Windows HWND. */
export interface BrowserContext {
  windowId: number;
  tabId: number | string;
  origin: string;
  windowTitle: string;
  /** Optional native top-level navigation state. Never read this from page text. */
  loading?: boolean;
}

export interface CheckArguments {
  window_title: string;
  expected_window_id: number;
  use_ocr: true;
}

export interface VerificationReport {
  human_verification: {
    state: "required" | "unknown" | "not_detected";
    source?: string;
    window_id?: number;
  };
  read_receipt?: { window_id: number; observation_id: string };
  replayed?: boolean;
  fresh_observation?: boolean;
}

export interface ActionReceipt extends Partial<VerificationReport> {
  execution_state: "completed" | "not_started" | "partial" | "unknown";
  action_window_id?: number;
  observation_state?: "observed" | "failed";
  post_check?: "changed" | "unchanged" | "unknown";
}

export interface Paused<T = ActionReceipt> {
  state: "paused";
  /** One notification per pause. Always keep input suspended while paused. */
  notifyUser: boolean;
  reason: "human_required" | "unknown" | "context_changed" | "invalid_context" | "inspect_action";
  receipt?: T;
}

export class BrowserHandoff {
  constructor(callbacks: {
    readContext: () => BrowserContext;
    check: (args: CheckArguments) => VerificationReport | Promise<VerificationReport>;
  });
  readonly paused: boolean;
  readonly waitingForPage: boolean;
  pauseForUser(): Paused;
  /** Invoke only for an explicit handback from trusted browser UI. */
  returnFromUser(): Promise<Paused | { state: "busy" | "idle" | "inspect_task" }>;
  /** Native load completion can request a read but cannot release a human hold. */
  pageLoaded(): Promise<Paused | { state: "busy" | "idle" | "waiting_for_page" | "inspect_task" }>;
  step<T extends ActionReceipt>(
    send: (context: BrowserContext) => T | Promise<T>,
  ): Promise<Paused<T> | { state: "busy" } | { state: "waiting_for_page"; receipt?: T } |
    { state: "observed"; receipt: T }>;
}
