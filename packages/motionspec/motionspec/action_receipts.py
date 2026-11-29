"""Reserve a desktop operation before dispatch. Only its digest and status go to disk."""

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from uuid import UUID

RETENTION_SECONDS = 86400
MAX_RECEIPTS = 50000


def receipt_path():
    setting = os.environ.get("VISFUNC_ACTION_DB")
    if setting:
        return setting
    root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "state")
    return str(root / "VisFunc" / "action-receipts.sqlite3")


def operation_key(scope, request_id, operation_id):
    if operation_id is not None:
        try:
            key = UUID(operation_id)
        except (TypeError, ValueError, AttributeError):
            raise ValueError("operation ID must be a UUID") from None
        return "operation:" + key.hex
    if not scope:
        raise ValueError(
            "initialize an MCP session or supply an Idempotency-Key UUID before acting"
        )
    if type(request_id) not in (str, int):
        raise ValueError("action request ID must be a string or integer")
    identity = json.dumps([scope, request_id], separators=(",", ":")).encode()
    return "rpc:" + hashlib.sha256(identity).hexdigest()


class ActionReceipts:
    def __init__(self, path=":memory:"):
        self.path = path
        self.lock = threading.Lock()
        self.db = None
        self.counts = {"reserved": 0, "replays": 0, "conflicts": 0}

    def _connection(self):
        if self.db is None:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, check_same_thread=False)
            try:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS receipts "
                    "(key TEXT PRIMARY KEY, fingerprint TEXT, expires INTEGER, receipt TEXT)"
                )
                db.execute("CREATE INDEX IF NOT EXISTS expiry ON receipts(expires)")
            except BaseException:
                db.close()
                raise
            self.db = db
        return self.db

    def _replay(self, saved, fingerprint, confirmed):
        if saved[0] != fingerprint:
            self.counts["conflicts"] += 1
            raise ValueError("operation ID already used with different arguments or window policy")
        receipt = (
            json.loads(saved[1])
            if saved[1]
            else {
                "execution_state": "unknown",
                "next_step": "Inspect current state. Do not repeat the action.",
            }
        )
        if (
            confirmed
            and receipt.get("confirmation_required")
            and receipt["execution_state"] == "not_started"
        ):
            return None
        self.counts["replays"] += 1
        return {**receipt, "replayed": True}

    def reserve(self, key, name, args, *, precheck=None, window_policy=None, receipt_only=False):
        confirmed = not receipt_only and args.get("confirm_destructive") is True
        if name in ("click_element", "click_text", "click_point"):
            args = {k: v for k, v in args.items() if k != "confirm_destructive"}
        canonical = json.dumps([name, args], sort_keys=True, separators=(",", ":"), allow_nan=False)
        legacy_digest = hashlib.sha256(canonical.encode()).hexdigest()
        fingerprint = legacy_digest
        if window_policy is not None:
            if precheck is None:
                raise ValueError("window-scoped actions require a live authorization check")
            policy = sorted(set((title, exe or "") for title, exe in window_policy))
            scoped = json.dumps([legacy_digest, policy], separators=(",", ":"))
            fingerprint = "v2:" + hashlib.sha256(scoped.encode()).hexdigest()
        if precheck is not None or receipt_only:
            # A closed target or locked desktop must not hide a previous dispatch result.
            def cached():
                with self.lock:
                    saved = (
                        self._connection()
                        .execute(
                            "SELECT fingerprint, receipt FROM receipts WHERE key=? AND expires>?",
                            (key, int(time.time())),
                        )
                        .fetchone()
                    )
                    if saved and (window_policy is None or saved[0] != legacy_digest):
                        return self._replay(saved, fingerprint, confirmed)
                    return None

            replay = cached()
            if replay is not None:
                return replay
            if receipt_only:
                return {
                    "execution_state": "unknown",
                    "receipt_state": "unavailable",
                    "next_step": "Inspect current state. This lookup dispatched no action.",
                }
            # UI Automation can block. Never hold a database or global lock while checking
            # the live target. Recheck atomically before inserting or promoting below.
            try:
                precheck()
            except Exception:
                # Another server may have just executed this operation and closed the window.
                replay = cached()
                if replay is not None:
                    return replay
                raise
        with self.lock:
            db = self._connection()
            with db:
                db.execute("BEGIN IMMEDIATE")
                now = int(time.time())
                db.execute("DELETE FROM receipts WHERE expires <= ?", (now,))
                saved = db.execute(
                    "SELECT fingerprint, receipt FROM receipts WHERE key=?", (key,)
                ).fetchone()
                if saved:
                    if window_policy is not None and saved[0] == legacy_digest:
                        # Pre-scope receipts still prevent a second action. Only bind one to
                        # this policy after the live target has passed the original check.
                        db.execute(
                            "UPDATE receipts SET fingerprint=? WHERE key=?", (fingerprint, key)
                        )
                        saved = (fingerprint, saved[1])
                    replay = self._replay(saved, fingerprint, confirmed)
                    if replay is None:
                        db.execute("UPDATE receipts SET receipt=NULL WHERE key=?", (key,))
                    return replay
                if db.execute("SELECT count(*) FROM receipts").fetchone()[0] >= MAX_RECEIPTS:
                    raise ValueError("action receipt store full; action not dispatched")
                db.execute(
                    "INSERT INTO receipts VALUES (?, ?, ?, NULL)",
                    (key, fingerprint, now + RETENTION_SECONDS),
                )
            self.counts["reserved"] += 1
        return None

    def stats(self):
        with self.lock:
            return dict(self.counts)

    def finish(self, key, receipt):
        with self.lock:
            db = self._connection()
            with db:
                db.execute("UPDATE receipts SET receipt=? WHERE key=?", (json.dumps(receipt), key))

    def close(self):
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None
