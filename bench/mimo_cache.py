"""Bounded MiMo request-layout hints. No requests, answers or credentials on disk."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import time
import warnings
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from mimo_payg import ENDPOINT, encode_request

DEFAULT_HISTORY = Path.home() / ".cache" / "visfunc" / "mimo-layout.sqlite"
# Local heuristics, not statements about the provider's cache lifetime or block size.
MAX_AGE = 3600
CAPACITY = 4096


class Route(NamedTuple):
    layout: str
    reason: str


class LayoutHistory:
    """Record both time-stamped media and complete visual requests per key/model.

    A shared image by itself is a weaker signal than a repeated request. Never
    infer that a new summary can use the same cached suffix.
    """

    def __init__(self, path, *, now=time.time):
        self.path = Path(path)
        self.now = now
        self._salt = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._db()) as db, db:
                db.execute("begin immediate")
                db.execute("create table if not exists config (id integer primary key, salt blob)")
                db.execute("insert or ignore into config values(1,?)", (secrets.token_bytes(32),))
                db.execute(
                    "create table if not exists media (tag blob primary key, layout text,"
                    " seen integer, cold integer)"
                )
                db.execute("create index if not exists recent on media(seen)")
                salt = db.execute("select salt from config where id=1").fetchone()[0]
                if not isinstance(salt, bytes) or len(salt) != 32:
                    raise ValueError("invalid cache salt")
            self._salt = salt
        except (OSError, ValueError, sqlite3.Error):
            self._disable()

    def _db(self):
        return sqlite3.connect(self.path, timeout=2)

    def _disable(self):
        self._salt = None
        warnings.warn("MiMo layout history unavailable, using instruction first", stacklevel=2)

    def tag(self, key, model, media):
        if not media or not self._salt:
            return None
        # Do not store even a stable cross-machine identifier of the key or media.
        digest = hashlib.sha256(encode_request(model, media)).digest()
        return hmac.digest(key.encode(), self._salt + ENDPOINT.encode() + digest, "sha256")

    def choose(self, tag):
        if tag is None or self._salt is None:
            return Route("prefix", "no_history")
        try:
            with closing(self._db()) as db:
                prior = db.execute(
                    "select layout,seen,cold from media where tag=?", (tag,)
                ).fetchone()
        except sqlite3.Error:
            self._disable()
            return Route("prefix", "no_history")
        if not prior:
            return Route("prefix", "new_media")
        layout, seen, cold = prior
        if (
            layout not in ("legacy", "prefix", "invalid")
            or type(seen) is not int
            or not 0 <= int(self.now()) - seen < MAX_AGE
            or type(cold) is not int
            or cold < 0
        ):
            return Route("prefix", "expired")
        if layout == "invalid":
            return Route("prefix", "format_failure")
        if layout == "legacy" and cold >= 2:
            return Route("prefix", "cold_twice")
        return Route(layout, "recent_media")

    def reject(self, tag):
        """Invalidate a previous hint without refreshing it or triggering another call."""
        if tag is None or self._salt is None:
            return
        try:
            with closing(self._db()) as db, db:
                db.execute("update media set layout='invalid' where tag=?", (tag,))
        except sqlite3.Error:
            self._disable()

    def record(self, tag, layout, receipts):
        """Observe a group once, even when several summaries reuse the same media."""
        if tag is None or self._salt is None:
            return
        valid = [
            r
            for r in receipts
            if r.get("status") == 200
            and "nanoyuan" in r
            and r.get("finish") == "stop"
            and type(r.get("cached")) is int
            and type(r.get("prompt")) is int
            and 0 <= r["cached"] <= r["prompt"]
            and r["prompt"] > 0
        ]
        if not valid:
            return
        # One cold first send is normal. Two groups without substantial reuse
        # should not keep a legacy ordering alive indefinitely.
        cold = int(not any(2 * r["cached"] >= r["prompt"] for r in valid))
        now = int(self.now())
        try:
            with closing(self._db()) as db, db:
                db.execute("begin immediate")
                db.execute("delete from media where seen<=? or seen>?", (now - MAX_AGE, now))
                db.execute(
                    "insert into media values(?,?,?,?) on conflict(tag) do update set "
                    "cold=case when media.layout=excluded.layout and excluded.cold=1 "
                    "then min(media.cold+1,2) else excluded.cold end,"
                    "layout=excluded.layout,seen=excluded.seen",
                    (tag, layout, now, cold),
                )
                db.execute(
                    "delete from media where rowid in (select rowid from media "
                    "order by seen desc,rowid desc limit -1 offset ?)",
                    (CAPACITY,),
                )
        except sqlite3.Error:
            self._disable()


def choose_route(requested, *, visual, media_route, exact=None):
    """Used by the sender and the pre-registered paired comparison."""
    if requested in ("prefix", "legacy"):
        return Route(requested, "fixed")
    if not visual:
        return Route("prefix", "shared_instruction")
    if exact is not None:
        if exact.reason in ("recent_media", "cold_twice", "format_failure"):
            return exact
        if media_route.layout == "legacy":
            return Route("prefix", "new_combination")
    return media_route
