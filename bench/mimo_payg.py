"""MiMo online CNY billing for bounded multimodal benchmarks. No plan fallback."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from contextlib import closing
from decimal import Decimal
from pathlib import Path

ENDPOINT = "https://api.xiaomimimo.com/v1/chat/completions"
# Nanoyuan/token, in cache-hit, cache-miss, output order. Online pricing, 2026-12-12.
# https://mimo.mi.com/docs/zh-CN/price/pay-as-you-go
RATES = {"mimo-v2.6-flash": (20, 1000, 2000), "mimo-v2.6-pro": (25, 3000, 6000)}
MAX_OUTPUT = 192
RESERVED_INPUT = 16_000


def charge(model, usage):
    """Return integer nanoyuan. A missing receipt is not a zero-cost completion."""
    hit, miss, out = RATES[model]
    a = usage["prompt_tokens"]
    b = usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if (
        any(type(n) is not int or n < 0 for n in (a, b, cached))
        or a == 0
        or cached > a
        or usage.get("total_tokens", a + b) != a + b
    ):
        raise ValueError("invalid usage receipt")
    return cached * hit + (a - cached) * miss + b * out


class _Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def encode_request(model, content):
    """Build the stateless request bytes, also used to audit receipts offline."""
    if model not in RATES:
        raise ValueError("unsupported model")
    return json.dumps(
        dict(
            model=model,
            temperature=0,
            max_tokens=MAX_OUTPUT,
            messages=[{"role": "user", "content": content}],
            thinking={"type": "disabled"},
            response_format={"type": "json_object"},
        ),
        ensure_ascii=False,
    ).encode()


class Meter:
    """Reserve before sending. A restart never resends an uncertain delivery."""

    def __init__(self, path: Path, budget_cny):
        self.path = path
        self.limit = int(Decimal(str(budget_cny)) * 10**9)
        self._lock = threading.Lock()
        self._session = dict(sent=0, reused=0, prompt=0, cached=0, output=0, nanoyuan=0)
        if self.limit <= 0:
            raise ValueError("positive CNY budget required")
        with closing(self.db()) as db, db:
            db.execute(
                "create table if not exists attempts("
                "task text primary key, digest text, amount integer, receipt text)"
            )

    def db(self):
        return sqlite3.connect(self.path, timeout=30)

    def session(self):
        """Counts for this process only. A replayed receipt incurs no provider traffic."""
        with self._lock:
            return self._session.copy()

    def bind_slots(self, keys):
        """A slot label alone must not authorize cross-account receipt reuse."""
        with closing(self.db()) as db, db:
            db.execute("begin immediate")
            db.execute(
                "create table if not exists accounts (slot text primary key,salt blob,tag blob)"
            )
            for slot, key in keys.items():
                saved = db.execute("select salt,tag from accounts where slot=?", (slot,)).fetchone()
                salt = saved[0] if saved else secrets.token_bytes(32)
                tag = hmac.digest(key.encode(), salt + slot.encode(), "sha256")
                if not saved:
                    db.execute("insert into accounts values(?,?,?)", (slot, salt, tag))
                elif not hmac.compare_digest(tag, saved[1]):
                    raise ValueError("credential assignment differs from the saved ledger")

    def reserve(self, task, digest, model):
        _, miss, out = RATES[model]
        worst = RESERVED_INPUT * miss + MAX_OUTPUT * out
        with closing(self.db()) as db, db:
            db.execute("begin immediate")
            prior = db.execute(
                "select digest,receipt from attempts where task=?", (task,)
            ).fetchone()
            if prior is not None:
                if prior[0] != digest or not prior[1]:
                    raise RuntimeError("different request or unresolved dispatch for this task")
                return json.loads(prior[1])
            spent = db.execute("select coalesce(sum(amount),0) from attempts").fetchone()[0]
            if spent + worst > self.limit:
                raise RuntimeError("CNY budget reservation unavailable")
            db.execute("insert into attempts values(?,?,?,null)", (task, digest, worst))
        return None

    def settle(self, task, row):
        # Retain the full reservation if the provider did not return trustworthy usage.
        with closing(self.db()) as db, db:
            db.execute(
                "update attempts set amount=coalesce(?,amount), receipt=? where task=?",
                (row.get("nanoyuan"), json.dumps(row, allow_nan=False), task),
            )

    def call(self, task, model, key, content):
        return self.call_with_source(task, model, key, content)[0]

    def call_with_source(self, task, model, key, content):
        """Return (receipt, sent_now). Replaying a receipt never refreshes remote history."""
        if not key or model not in RATES:
            raise ValueError("missing credential or unsupported model")
        # This adapter is for short text and the fixture's seven small local frames.
        if (
            sum(len(part.get("text", "").encode()) for part in content) > 9000
            or sum(part["type"] == "image_url" for part in content) > 7
        ):
            raise ValueError("request exceeds fixture budget")
        body = encode_request(model, content)
        digest = hashlib.sha256(body).hexdigest()
        saved = self.reserve(task, digest, model)
        if saved is not None:
            with self._lock:
                self._session["reused"] += 1
            return saved, False
        row = {"digest": digest, "model": model, "status": 0, "answer": None}
        row["sent_at"] = int(time.time())
        start = time.perf_counter()
        try:
            request = urllib.request.Request(
                ENDPOINT,
                data=body,
                headers={
                    "Authorization": "Bearer " + key,
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.build_opener(_Direct()).open(request, timeout=60) as response:
                row["status"] = response.status
                result = json.load(response)
            if result.get("model") != model:
                raise ValueError("unexpected model")
            usage = result["usage"]
            row.update(
                nanoyuan=charge(model, usage),
                prompt=usage["prompt_tokens"],
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                output=usage["completion_tokens"],
            )
            choice = result["choices"][0]
            row["finish"] = choice.get("finish_reason")
            row["answer"] = choice["message"].get("content")
        except urllib.error.HTTPError as exc:
            row.update(status=exc.code, error="HTTPError")
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            row["error"] = type(exc).__name__
        row["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
        self.settle(task, row)
        with self._lock:
            self._session["sent"] += 1
            if "nanoyuan" in row:
                for field in ("prompt", "cached", "output", "nanoyuan"):
                    self._session[field] += row[field]
        return row, True
