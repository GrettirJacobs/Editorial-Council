#!/usr/bin/env python3
"""Cross-process free-tier rate governor for multi-provider cloud lanes.

The corpus dispatcher runs many ``pipeline.py`` processes concurrently. When more
than one routes to the same FREE provider, they must COLLECTIVELY stay under that
provider's per-minute and per-day limits — a per-process token bucket
(``llm_backends._TokenBucket``) can't coordinate across processes, so N processes
each get the full rate and the provider 429s (and on OpenRouter a *failed* call
still burns the daily quota). This governor keeps the shared rate + daily state in
SQLite — the same atomic ``BEGIN IMMEDIATE`` pattern as the dispatcher's control
table — so every process reserves a slot from one shared budget.

Design (recon-grounded, ``design-docs/Cloud_Inference_Lanes_Recon_2026_06_19``):
  * per-provider **token bucket** (rpm) — refilled by elapsed time, reserved atomically.
  * per-provider **daily counter** (rpd) — UTC-midnight reset, incremented atomically.
  * ``pick_and_reserve(eligible)`` → the first provider (in preference order) with
    BOTH a token and daily budget, reserving one call; or ``None`` when all are
    exhausted → the caller spills to the paid lane (DeepSeek) / local.
  * configure limits ~20% UNDER the published numbers so we self-throttle before
    the provider 429s; a throttle-/cap-exhausted lane should NOT be retried in
    place (it burns quota) — ``pick_and_reserve`` spills to the next lane instead.

The default ``LANES`` are the recon's no-train-preferred free providers (Groq,
Cerebras, Mistral); Google Gemini's FREE tier is deliberately excluded (it trains
on inputs + human-reviews — paid/Vertex only). Numbers are conservative starting
points — verify against each provider's live limits at wiring time.

Pure stdlib + sqlite3. A NEW, ISOLATED module: NOT yet wired into ``llm_backends``
(routing free-provider calls through it is a hot-path edit, gated to a drain gap).
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager

BUSY_TIMEOUT_MS = 30_000

# provider -> {rpm, rpd, base_url, model_id, api_key_env, trains_on_input}
# rpm/rpd are set ~20% under the published free-tier limits (self-throttle margin).
# Verify the live numbers before wiring — free tiers shift (the recon's #5 caveat).
LANES: dict[str, dict] = {
    "groq": {  # contractually no-train; ZDR all tiers — the cleanest free lane
        "rpm": 24, "rpd": 800,
        "base_url": "https://api.groq.com/openai/v1",
        "model_id": "openai/gpt-oss-120b", "api_key_env": "GROQ_API_KEY",
        "trains_on_input": False,
    },
    "mistral": {  # API (NOT le Chat) is no-train by default; 1 req/s, ~1B tok/mo
        "rpm": 48, "rpd": 5000,
        "base_url": "https://api.mistral.ai/v1",
        "model_id": "mistral-large-latest", "api_key_env": "MISTRAL_API_KEY",
        "trains_on_input": False,
    },
    "cerebras": {  # strong no-store defaults (verify ToS); slow rpm but big TPD
        "rpm": 4, "rpd": 800,
        "base_url": "https://api.cerebras.ai/v1",
        "model_id": "gpt-oss-120b", "api_key_env": "CEREBRAS_API_KEY",
        "trains_on_input": False,
    },
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lane_state (
  provider    TEXT PRIMARY KEY,
  tokens      REAL NOT NULL,      -- current bucket tokens
  cap         REAL NOT NULL,      -- bucket capacity (== rpm, the burst ceiling)
  refill_rate REAL NOT NULL,      -- tokens/sec (rpm / 60)
  last_refill REAL NOT NULL,      -- unix ts of the last refill
  day         TEXT NOT NULL,      -- UTC date (YYYY-MM-DD) of calls_today
  calls_today INTEGER NOT NULL DEFAULT 0,
  rpd         INTEGER NOT NULL    -- daily call cap
);
"""


def _utc_day(now: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(now))


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=BUSY_TIMEOUT_MS / 1000)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)


@contextmanager
def _immediate(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def register_lane(conn: sqlite3.Connection, provider: str, rpm: int, rpd: int,
                  now: float | None = None) -> None:
    """Register/refresh a lane's limits. Preserves an existing row's live counters
    (tokens/calls_today) so a re-register on restart doesn't reset the budget;
    only updates the limit fields. Starts a fresh lane with a full bucket."""
    now = time.time() if now is None else now
    rate = rpm / 60.0
    with _immediate(conn):
        row = conn.execute("SELECT provider FROM lane_state WHERE provider=?",
                           (provider,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO lane_state (provider, tokens, cap, refill_rate, "
                "last_refill, day, calls_today, rpd) VALUES (?,?,?,?,?,?,0,?)",
                (provider, float(rpm), float(rpm), rate, now, _utc_day(now), rpd))
        else:
            conn.execute(
                "UPDATE lane_state SET cap=?, refill_rate=?, rpd=? WHERE provider=?",
                (float(rpm), rate, rpd, provider))


def register_lanes(conn: sqlite3.Connection, config: dict | None = None,
                   now: float | None = None) -> None:
    """Register every lane in ``config`` (defaults to ``LANES``)."""
    for provider, cfg in (config or LANES).items():
        register_lane(conn, provider, cfg["rpm"], cfg["rpd"], now=now)


def reserve(conn: sqlite3.Connection, provider: str, now: float | None = None) -> bool:
    """Atomically reserve ONE call against ``provider``'s rpm bucket AND daily cap.

    Refills the token bucket by elapsed time and resets the daily counter on a UTC
    day change, then — only if a token is available AND the daily cap isn't reached
    — consumes one of each and returns True. Returns False (lane exhausted; caller
    should spill to the next lane) without consuming. The refill/day-reset is
    persisted either way so state stays current. Unknown provider → False."""
    now = time.time() if now is None else now
    today = _utc_day(now)
    with _immediate(conn):
        r = conn.execute("SELECT * FROM lane_state WHERE provider=?", (provider,)).fetchone()
        if r is None:
            return False
        calls_today = 0 if r["day"] != today else r["calls_today"]
        tokens = min(r["cap"], r["tokens"] + (now - r["last_refill"]) * r["refill_rate"])
        ok = tokens >= 1.0 and calls_today < r["rpd"]
        if ok:
            tokens -= 1.0
            calls_today += 1
        conn.execute(
            "UPDATE lane_state SET tokens=?, last_refill=?, day=?, calls_today=? WHERE provider=?",
            (tokens, now, today, calls_today, provider))
    return ok


def pick_and_reserve(conn: sqlite3.Connection, eligible: list[str],
                     now: float | None = None) -> str | None:
    """Return the first lane in ``eligible`` (preference order) that has both an
    rpm token and daily budget, reserving one call on it; or ``None`` when all are
    exhausted (caller spills to the paid/local lane). The reservation is atomic per
    lane, so concurrent processes never over-draw a shared budget."""
    now = time.time() if now is None else now
    for provider in eligible:
        if reserve(conn, provider, now=now):
            return provider
    return None


def status(conn: sqlite3.Connection, now: float | None = None) -> dict:
    """Observability snapshot: per-lane remaining daily budget + (refilled) tokens.
    Read-only — does NOT consume or persist."""
    now = time.time() if now is None else now
    today = _utc_day(now)
    out: dict = {}
    for r in conn.execute("SELECT * FROM lane_state"):
        calls_today = 0 if r["day"] != today else r["calls_today"]
        tokens = min(r["cap"], r["tokens"] + (now - r["last_refill"]) * r["refill_rate"])
        out[r["provider"]] = {
            "tokens_available": round(tokens, 2),
            "rpm_cap": int(r["cap"]),
            "calls_today": calls_today,
            "rpd": r["rpd"],
            "daily_remaining": max(0, r["rpd"] - calls_today),
            "exhausted": not (tokens >= 1.0 and calls_today < r["rpd"]),
        }
    return out
