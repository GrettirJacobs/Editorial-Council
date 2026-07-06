#!/usr/bin/env python3
"""Deterministic held-occupancy lease for the shared local Ollama GPU (:11435).

A7 Phase 0. The corpus local worker, Thucydides (via openclaw), and the
context/wiki/mio clerks all hit the one Ollama at 127.0.0.1:11435 with zero mutual
awareness -> Thucydides debate calls time out under fleet load (the
3-of-9-dark finding). This module is a capacity=1 mutex so they take turns:

  * a latency-sensitive caller (a debate voice) waits a BOUNDED time then SKIPS
    (on_timeout="raise" -> GpuBusy) instead of racing to a 600s timeout;
  * a throughput caller (the corpus worker via _call_ollama) blocks until its turn,
    degrading to proceed-anyway only if a pathological wait exceeds the bound.

Design + rationale: design-docs/Scheduler_Clerk_Design_2026_06_21/DESIGN.md. Reuses
the control_table BEGIN IMMEDIATE + lease_until + reclaim pattern. Pure stdlib; NO
LLM in the enforcement path (the project guidelinessec7/sec13 — judgment enters later, above
this, as a caller). DISABLED by default: set COUNCIL_GPU_LEASE=on to enforce; any
other value is a no-op passthrough (the kill-switch).

This is the deterministic L0 of the layered Scheduler Clerk (A7); L1 generalizes it
to a multi-resource broker by adding rows, L2 adds a recommend-only policy planner.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import sqlite3
import time
import urllib.request
from pathlib import Path

RESOURCE = "local-ollama:11435"          # the single arbitrated resource (capacity 1)

_BUSY_TIMEOUT_MS = 30000                  # SQLite busy_timeout (mirrors control_table)
_POLL_BASE = 0.5
_POLL_MAX = 5.0


class GpuBusy(Exception):
    """Could not acquire the GPU within the wait budget (caller should skip/spill)."""


class GpuUnavailable(Exception):
    """The GPU/Ollama is not responding to /api/ps (dead resource)."""


def _enabled() -> bool:
    return os.environ.get("COUNCIL_GPU_LEASE", "off").strip().lower() in (
        "1", "on", "true", "yes")


def _db_path() -> Path:
    p = os.environ.get("COUNCIL_GPU_LEASE_DB")
    if p:
        return Path(p).expanduser()
    return Path.home() / "council" / "clerks" / "distribution-clerk" / "logs" / "gpu_lease.db"


def _ttl() -> float:
    # Lease lifetime — MUST exceed the slowest single Ollama call (~600s observed,
    # ~423s/ch continuity) so a live holder is never reaped mid-call (the war_peace
    # OOM hazard). One acquire wraps one call, so no heartbeat is needed.
    return float(os.environ.get("COUNCIL_GPU_LEASE_TTL", "1200"))


def _wait_block() -> float:
    # Default block bound for throughput callers; > TTL so reclaim of a dead holder
    # guarantees a waiter eventually acquires.
    return float(os.environ.get("COUNCIL_GPU_LEASE_WAIT", "1800"))


def _wait_stale() -> float:
    # Cull a crashed/queued waiter older than this so it can't block younger waiters
    # forever (it never gets to self-deregister). > the longest legit wait + slack.
    return float(os.environ.get("COUNCIL_GPU_LEASE_STALE", "2400"))


def _ollama_url() -> str:
    return os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435")


def _connect() -> sqlite3.Connection:
    db = _db_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), isolation_level=None,
                           timeout=_BUSY_TIMEOUT_MS / 1000)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
    conn.execute("""CREATE TABLE IF NOT EXISTS gpu_slot (
        resource TEXT PRIMARY KEY, holder TEXT, model TEXT,
        acquired_ts REAL, lease_until REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS lease_wait (
        token TEXT PRIMARY KEY, holder TEXT, enqueued_ts REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS lease_log (
        ts REAL, holder TEXT, model TEXT, wait_s REAL, outcome TEXT)""")
    return conn


def _ollama_alive(timeout: float = 5.0) -> bool:
    """A $0 read-only /api/ps probe — the liveness oracle. A reserve that silently
    skips a DEAD resource is exactly what hid the 3-weeks-dark voices, so callers
    that care (debate) pass check_alive=True and get GpuUnavailable, not silence."""
    try:
        req = urllib.request.Request(f"{_ollama_url()}/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            json.loads(resp.read())  # any valid JSON envelope == alive
        return True
    except Exception:
        return False


def _log(conn: sqlite3.Connection, holder: str, model: str, wait_s: float, outcome: str) -> None:
    try:
        conn.execute(
            "INSERT INTO lease_log(ts,holder,model,wait_s,outcome) VALUES(?,?,?,?,?)",
            (time.time(), holder, model, round(wait_s, 2), outcome))
    except sqlite3.Error:
        pass  # telemetry must never break the enforcement path


def _try_claim(conn: sqlite3.Connection, holder: str, model: str, token: str,
               now: float, ttl: float) -> bool:
    """One BEGIN IMMEDIATE attempt to take the single slot. Crash-safe (reclaims an
    expired holder) + aged-priority (a free slot goes to the OLDEST registered
    waiter, so the corpus worker can't re-grab ahead of a waiting voice)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM gpu_slot WHERE resource=? AND lease_until < ?",
                     (RESOURCE, now))                       # reclaim a dead holder
        conn.execute("DELETE FROM lease_wait WHERE enqueued_ts < ?",
                     (now - _wait_stale(),))                # cull crashed waiters
        held = conn.execute("SELECT 1 FROM gpu_slot WHERE resource=?",
                            (RESOURCE,)).fetchone()
        if held is not None:
            conn.execute("COMMIT")
            return False                                    # slot occupied
        oldest = conn.execute(
            "SELECT token FROM lease_wait ORDER BY enqueued_ts, token LIMIT 1").fetchone()
        if oldest is not None and oldest[0] != token:
            conn.execute("COMMIT")
            return False                                    # yield to an older waiter
        conn.execute(
            "INSERT INTO gpu_slot(resource,holder,model,acquired_ts,lease_until) "
            "VALUES(?,?,?,?,?)", (RESOURCE, holder, model, now, now + ttl))
        conn.execute("DELETE FROM lease_wait WHERE token=?", (token,))
        conn.execute("COMMIT")
        return True
    except sqlite3.Error:
        conn.execute("ROLLBACK")
        raise


def _release(conn: sqlite3.Connection, holder: str, token: str) -> None:
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM gpu_slot WHERE resource=? AND holder=?",
                     (RESOURCE, holder))
        conn.execute("DELETE FROM lease_wait WHERE token=?", (token,))
        conn.execute("COMMIT")
    except sqlite3.Error:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")


@contextlib.contextmanager
def acquire(holder: str, model: str = "", *, wait: float | None = None,
            on_timeout: str = "proceed", check_alive: bool = False,
            ttl: float | None = None):
    """Acquire the single Spark-GPU slot for the duration of the block.

    No-op passthrough unless COUNCIL_GPU_LEASE=on (the kill-switch).

    holder       : a label for telemetry/ownership, e.g. "ollama" or "debate:thucydides".
    on_timeout   : "proceed" (throughput caller: degrade past `wait` and run anyway)
                   or "raise" (latency-sensitive caller: raise GpuBusy so it skips/spills).
    check_alive  : if True, raise GpuUnavailable when /api/ps does not answer.

    Never blocks forever: bounded by `wait` then either raises (raise) or degrades
    (proceed). On any exit the slot + waiter rows for this token are released.
    """
    if not _enabled():
        yield None
        return
    wait = _wait_block() if wait is None else wait
    ttl = _ttl() if ttl is None else ttl
    if check_alive and not _ollama_alive():
        raise GpuUnavailable(f"{RESOURCE} not responding to /api/ps")

    token = f"{os.getpid()}:{holder}:{time.monotonic_ns()}"
    conn = _connect()
    t0 = time.time()
    holding = False
    try:
        conn.execute(
            "INSERT OR REPLACE INTO lease_wait(token,holder,enqueued_ts) VALUES(?,?,?)",
            (token, holder, t0))
        delay = _POLL_BASE
        while True:
            now = time.time()
            if _try_claim(conn, holder, model, token, now, ttl):
                holding = True
                break
            if now - t0 >= wait:
                break
            time.sleep(min(delay + random.uniform(0, _POLL_BASE), _POLL_MAX))
            delay = min(delay * 1.5, _POLL_MAX)        # backoff + jitter (anti-herd)
        waited = time.time() - t0
        if not holding:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("DELETE FROM lease_wait WHERE token=?", (token,))
            if on_timeout == "raise":
                _log(conn, holder, model, waited, "busy")
                raise GpuBusy(f"{RESOURCE} busy after {waited:.0f}s")
            _log(conn, holder, model, waited, "degraded-proceed")
        else:
            _log(conn, holder, model, waited, "acquired")
        yield None
    finally:
        if holding:
            _release(conn, holder, token)
        else:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("DELETE FROM lease_wait WHERE token=?", (token,))
        conn.close()


def status() -> dict:
    """Read-only snapshot for ops/telemetry (also when disabled)."""
    conn = _connect()
    try:
        now = time.time()
        slot = conn.execute(
            "SELECT holder,model,acquired_ts,lease_until FROM gpu_slot WHERE resource=?",
            (RESOURCE,)).fetchone()
        waiters = conn.execute("SELECT COUNT(*) FROM lease_wait").fetchone()[0]
        held = None
        if slot is not None:
            held = {"holder": slot[0], "model": slot[1],
                    "held_for_s": round(now - slot[2], 1),
                    "expires_in_s": round(slot[3] - now, 1)}
        return {"enabled": _enabled(), "resource": RESOURCE,
                "held": held, "waiters": waiters, "db": str(_db_path())}
    finally:
        conn.close()


if __name__ == "__main__":
    print(json.dumps(status(), indent=2))
