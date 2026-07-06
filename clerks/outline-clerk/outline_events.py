#!/usr/bin/env python3
"""Event store for the Outline Clerk — ESAA pattern on stdlib SQLite.

Append-only event log. Every extraction, enrichment, and human review is
an immutable event.  The current outline state is a materialized view
projected from the event stream.

Pattern adapted from the ESAA paper (arXiv:2602.23193).  This is an
independent implementation using only Python stdlib — no external deps.

Event stream per manuscript: all events share a ``stream`` key equal to
the manuscript_id.  Events are ordered by ``id`` (auto-increment).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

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
CREATE INDEX IF NOT EXISTS idx_events_chapter ON events (stream, chapter);
"""

# Event types
EVENT_TYPES = {
    # Phase 2 — extraction events
    "scene_extracted",
    "chapter_outlined",
    "thread_identified",
    "theme_identified",
    "seed_planted",
    "seed_paid",
    "arc_beat_added",

    # Enrichment events
    "scene_enriched",
    "scene_added",
    "thread_enriched",
    "theme_enriched",
    "seed_enriched",
    "seed_reclassified",
    "arc_beat_enriched",
    "entity_corrected",

    # Human review events
    "human_accepted",
    "human_rejected",
    "human_classified",
    "human_note",

    # Meta events
    "build_started",
    "build_completed",
    "enrich_started",
    "enrich_completed",
}


# ---------------------------------------------------------------------------
# EventStore class
# ---------------------------------------------------------------------------

class EventStore:
    """Append-only event store backed by SQLite."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            isolation_level="DEFERRED",
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def append(self, stream: str, event_type: str, agent: str,
               data: dict, chapter: str | None = None,
               entity: str | None = None) -> int:
        """Append an event. Returns the event id."""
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
               chapter: str | None = None,
               agent: str | None = None,
               limit: int | None = None) -> list[dict]:
        """Query events. Returns list of dicts ordered by id."""
        sql = "SELECT id, stream, type, agent, chapter, entity, data, ts FROM events WHERE stream = ?"
        params: list = [stream]
        if event_type:
            sql += " AND type = ?"
            params.append(event_type)
        if chapter:
            sql += " AND chapter = ?"
            params.append(chapter)
        if agent:
            sql += " AND agent = ?"
            params.append(agent)
        sql += " ORDER BY id ASC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": r[0], "stream": r[1], "type": r[2], "agent": r[3],
                "chapter": r[4], "entity": r[5],
                "data": json.loads(r[6]), "ts": r[7],
            }
            for r in rows
        ]

    def event_count(self, stream: str,
                    event_type: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM events WHERE stream = ?"
        params: list = [stream]
        if event_type:
            sql += " AND type = ?"
            params.append(event_type)
        return self._conn.execute(sql, params).fetchone()[0]

    def agents_seen(self, stream: str) -> list[str]:
        """Return distinct agent names that have written to this stream."""
        rows = self._conn.execute(
            "SELECT DISTINCT agent FROM events WHERE stream = ? ORDER BY agent",
            (stream,),
        ).fetchall()
        return [r[0] for r in rows]

    def latest_build_agent(self, stream: str) -> str | None:
        """Return the agent that ran the most recent build_completed."""
        row = self._conn.execute(
            "SELECT agent FROM events WHERE stream = ? AND type = 'build_completed' "
            "ORDER BY id DESC LIMIT 1",
            (stream,),
        ).fetchone()
        return row[0] if row else None


# ---------------------------------------------------------------------------
# State projection — events → outline dict
# ---------------------------------------------------------------------------

def project_outline(store: EventStore, stream: str) -> dict:
    """Build the current outline state by replaying all events.

    This is the materialized view — equivalent to ESAA's roadmap.json.
    Each event type applies a mutation to the running state.
    """
    outline: dict = {
        "metadata": {
            "manuscript_id": stream,
            "generated": "",
            "source_chapters": 0,
            "total_scenes": 0,
            "continuity_version": None,
            "outline_clerk_version": "",
            "agents": [],
            "event_count": 0,
        },
        "chapters": {},
        "scenes": {},
        "plot_threads": {},
        "themes": {},
        "seeds": {},
        "character_arcs": {},
    }

    events = store.events(stream)
    outline["metadata"]["event_count"] = len(events)
    outline["metadata"]["agents"] = store.agents_seen(stream)

    for evt in events:
        t = evt["type"]
        d = evt["data"]
        ch = evt.get("chapter")
        entity = evt.get("entity")
        agent = evt["agent"]

        if t == "build_started":
            outline["metadata"]["source_chapters"] = d.get("source_chapters", 0)
            outline["metadata"]["continuity_version"] = d.get("continuity_version")
            outline["metadata"]["outline_clerk_version"] = d.get("version", "")

        elif t == "build_completed" or t == "enrich_completed":
            outline["metadata"]["generated"] = evt["ts"]

        elif t == "chapter_outlined":
            ch_id = d.get("chapter_id", ch)
            if ch_id:
                outline["chapters"][ch_id] = {
                    "title": d.get("title", ""),
                    "word_count": d.get("word_count", 0),
                    "pov": d.get("pov"),
                    "scenes": d.get("scenes", []),
                    "summary": d.get("summary", ""),
                }

        elif t == "scene_extracted" or t == "scene_enriched" or t == "scene_added":
            sc_id = entity or d.get("scene_id")
            if sc_id:
                existing = outline["scenes"].get(sc_id, {})
                existing.update(d)
                existing.setdefault("_created_by", agent)
                if t in ("scene_enriched", "scene_added"):
                    existing["_enriched_by"] = agent
                outline["scenes"][sc_id] = existing

        elif t == "thread_identified" or t == "thread_enriched":
            pt_id = entity or d.get("thread_id")
            if pt_id:
                existing = outline["plot_threads"].get(pt_id, {})
                existing.update(d)
                existing.setdefault("_created_by", agent)
                if t == "thread_enriched":
                    existing["_enriched_by"] = agent
                outline["plot_threads"][pt_id] = existing

        elif t == "theme_identified" or t == "theme_enriched":
            th_id = entity or d.get("theme_id")
            if th_id:
                existing = outline["themes"].get(th_id, {})
                existing.update(d)
                existing.setdefault("_created_by", agent)
                if t == "theme_enriched":
                    existing["_enriched_by"] = agent
                outline["themes"][th_id] = existing

        elif t == "seed_planted" or t == "seed_enriched":
            seed_id = entity or d.get("seed_id")
            if seed_id:
                existing = outline["seeds"].get(seed_id, {})
                existing.update(d)
                existing.setdefault("_created_by", agent)
                if t == "seed_enriched":
                    existing["_enriched_by"] = agent
                outline["seeds"][seed_id] = existing

        elif t == "seed_paid":
            seed_id = entity or d.get("seed_id")
            if seed_id and seed_id in outline["seeds"]:
                outline["seeds"][seed_id]["paid"] = d.get("paid_at")

        elif t == "seed_reclassified":
            seed_id = entity or d.get("seed_id")
            if seed_id and seed_id in outline["seeds"]:
                outline["seeds"][seed_id].update(d)
                outline["seeds"][seed_id]["_enriched_by"] = agent

        elif t == "arc_beat_added" or t == "arc_beat_enriched":
            char_id = entity or d.get("char_id")
            if char_id:
                arc = outline["character_arcs"].setdefault(char_id, {
                    "continuity_id": char_id,
                    "arc_type": "flat",
                    "arc_summary": "",
                    "beats": [],
                    "_created_by": agent,
                })
                if d.get("arc_type"):
                    arc["arc_type"] = d["arc_type"]
                if d.get("arc_summary"):
                    arc["arc_summary"] = d["arc_summary"]
                if d.get("beat"):
                    arc["beats"].append(d["beat"])
                if t == "arc_beat_enriched":
                    arc["_enriched_by"] = agent

        elif t == "entity_corrected":
            # Generic correction — applies to any entity type
            registry = d.get("registry")  # "scenes", "plot_threads", etc.
            eid = entity or d.get("entity_id")
            if registry and eid and registry in outline:
                if eid in outline[registry]:
                    outline[registry][eid].update(d.get("corrections", {}))
                    outline[registry][eid]["_corrected_by"] = agent

        elif t in ("human_accepted", "human_rejected", "human_classified"):
            registry = d.get("registry")
            eid = entity or d.get("entity_id")
            if registry and eid and registry in outline:
                if eid in outline[registry]:
                    outline[registry][eid]["_reviewed_by"] = agent
                    outline[registry][eid]["_review_status"] = t.replace("human_", "")
                    if d.get("note"):
                        outline[registry][eid]["_review_note"] = d["note"]

    # Compute total scenes.
    outline["metadata"]["total_scenes"] = len(outline["scenes"])

    return outline
