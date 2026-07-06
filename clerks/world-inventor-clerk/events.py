"""Event store for the World Inventor Clerk — ESAA pattern on stdlib SQLite.

Adapted from worldbuilding clerk. Append-only event log for world
invention sessions.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    stream  TEXT    NOT NULL,
    type    TEXT    NOT NULL,
    agent   TEXT    NOT NULL,
    chapter TEXT,
    entity  TEXT,
    data    TEXT    NOT NULL,
    ts      TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_events_stream ON events (stream);
CREATE INDEX IF NOT EXISTS idx_events_stream_type ON events (stream, type);
"""

EVENT_TYPES = {
    "session_started",
    "session_ended",
    "declaration_made",
    "implication_discovered",
    "question_surfaced",
    "entity_created",
    "relationship_created",
    "mode_changed",
    "audit_run",
}


class EventStore:
    """Append-only event store backed by SQLite."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path), isolation_level="DEFERRED")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def append(self, stream: str, event_type: str, agent: str,
               data: dict, chapter: str | None = None,
               entity: str | None = None) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        cur = self._conn.execute(
            "INSERT INTO events (stream, type, agent, chapter, entity, data, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (stream, event_type, agent, chapter, entity,
             json.dumps(data, ensure_ascii=False), ts),
        )
        self._conn.commit()
        return cur.lastrowid

    def events(self, stream: str, event_type: str | None = None,
               limit: int | None = None) -> list[dict]:
        sql = "SELECT id, stream, type, agent, chapter, entity, data, ts FROM events WHERE stream = ?"
        params: list = [stream]
        if event_type:
            sql += " AND type = ?"
            params.append(event_type)
        sql += " ORDER BY id ASC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {"id": r[0], "stream": r[1], "type": r[2], "agent": r[3],
             "chapter": r[4], "entity": r[5],
             "data": json.loads(r[6]), "ts": r[7]}
            for r in rows
        ]

    def event_count(self, stream: str, event_type: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM events WHERE stream = ?"
        params: list = [stream]
        if event_type:
            sql += " AND type = ?"
            params.append(event_type)
        return self._conn.execute(sql, params).fetchone()[0]
