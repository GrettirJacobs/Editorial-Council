"""World Inventor Clerk state manager — SQLite with event sourcing.

Tracks the evolving worldbuilding state: what's declared, what's implied,
what questions remain open. Handles mid-conversation pivots gracefully.

Follows the scaffold_state.py pattern from the Plot Generator Clerk.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone

DB_DIR = os.path.expanduser("clerks/world-inventor-clerk")


def _db_path(project_id: str) -> str:
    d = os.path.join(DB_DIR, "projects", project_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "inventor.db")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _init_db(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS inventor_state (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS world_declarations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            uid TEXT DEFAULT NULL,
            source_type TEXT NOT NULL DEFAULT 'explicit',
            status TEXT NOT NULL DEFAULT 'active',
            added_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS implications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            implication_type TEXT NOT NULL,
            description TEXT NOT NULL,
            entity_uid TEXT DEFAULT NULL,
            severity TEXT NOT NULL DEFAULT 'medium',
            status TEXT NOT NULL DEFAULT 'open',
            added_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS open_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            domain TEXT DEFAULT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            added_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS conversation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS rejected_ideas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            idea TEXT NOT NULL,
            reason TEXT DEFAULT NULL,
            rejected_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );
    """)


def _log_event(conn, event_type, payload):
    conn.execute(
        "INSERT INTO events (event_type, payload_json, timestamp) VALUES (?, ?, ?)",
        (event_type, json.dumps(payload), _now()),
    )


# Worldbuilding checklist — what a complete fictional world typically defines.
CHECKLIST = {
    "genre": {"priority": "high", "label": "Genre / subgenre"},
    "setting_era": {"priority": "high", "label": "Setting era / time period"},
    "geography_scope": {"priority": "high", "label": "Geographic scope"},
    "magic_system": {"priority": "medium", "label": "Magic / technology system"},
    "political_structure": {"priority": "medium", "label": "Political structure"},
    "cultures": {"priority": "medium", "label": "Cultures / peoples"},
    "economic_basis": {"priority": "low", "label": "Economic basis"},
    "cosmology": {"priority": "low", "label": "Cosmology / metaphysics"},
    "languages": {"priority": "low", "label": "Languages / communication"},
    "history_depth": {"priority": "low", "label": "Historical depth"},
}


class InventorState:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.conn = sqlite3.connect(_db_path(project_id))
        self.conn.row_factory = sqlite3.Row
        _init_db(self.conn)

    def close(self):
        self.conn.close()

    # -- State get/set -------------------------------------------------

    def get(self, key: str) -> dict | str | None:
        row = self.conn.execute(
            "SELECT value_json FROM inventor_state WHERE key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        return json.loads(row["value_json"])

    def set(self, key: str, value):
        old = self.get(key)
        now = _now()
        self.conn.execute(
            "INSERT INTO inventor_state (key, value_json, updated_at) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json = ?, updated_at = ?",
            (key, json.dumps(value), now, json.dumps(value), now),
        )
        _log_event(self.conn, "state_changed", {
            "key": key, "old": old, "new": value,
        })
        self.conn.commit()

    def get_all_state(self) -> dict:
        rows = self.conn.execute("SELECT key, value_json FROM inventor_state").fetchall()
        return {r["key"]: json.loads(r["value_json"]) for r in rows}

    # -- Checklist -----------------------------------------------------

    def checklist_status(self) -> list[dict]:
        state = self.get_all_state()
        result = []
        for key, info in CHECKLIST.items():
            value = state.get(key)
            filled = value is not None and value != "" and value != {}
            result.append({
                "key": key,
                "label": info["label"],
                "priority": info["priority"],
                "filled": filled,
                "value": value,
            })
        return result

    def missing_items(self, priority: str | None = None) -> list[dict]:
        items = self.checklist_status()
        missing = [i for i in items if not i["filled"]]
        if priority:
            missing = [i for i in missing if i["priority"] == priority]
        return missing

    # -- World Declarations --------------------------------------------

    def add_declaration(self, entity_type: str, name: str,
                        description: str = "", uid: str | None = None,
                        source_type: str = "explicit") -> int:
        now = _now()
        cur = self.conn.execute(
            "INSERT INTO world_declarations "
            "(entity_type, name, description, uid, source_type, added_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (entity_type, name, description, uid, source_type, now),
        )
        did = cur.lastrowid
        _log_event(self.conn, "declaration_made", {
            "id": did, "entity_type": entity_type,
            "name": name, "uid": uid,
        })
        self.conn.commit()
        return did

    def list_declarations(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM world_declarations WHERE status = 'active' ORDER BY id"
        ).fetchall()
        return [
            {"id": r["id"], "entity_type": r["entity_type"],
             "name": r["name"], "description": r["description"],
             "uid": r["uid"], "source_type": r["source_type"]}
            for r in rows
        ]

    # -- Implications --------------------------------------------------

    def add_implication(self, implication_type: str, description: str,
                        entity_uid: str | None = None,
                        severity: str = "medium") -> int:
        now = _now()
        cur = self.conn.execute(
            "INSERT INTO implications "
            "(implication_type, description, entity_uid, severity, added_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (implication_type, description, entity_uid, severity, now),
        )
        iid = cur.lastrowid
        _log_event(self.conn, "implication_discovered", {
            "id": iid, "type": implication_type, "description": description,
        })
        self.conn.commit()
        return iid

    def list_open_implications(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM implications WHERE status = 'open' ORDER BY id"
        ).fetchall()
        return [
            {"id": r["id"], "type": r["implication_type"],
             "description": r["description"],
             "entity_uid": r["entity_uid"], "severity": r["severity"]}
            for r in rows
        ]

    def resolve_implication(self, impl_id: int):
        self.conn.execute(
            "UPDATE implications SET status = 'resolved' WHERE id = ?",
            (impl_id,),
        )
        self.conn.commit()

    # -- Open Questions ------------------------------------------------

    def add_question(self, question: str, domain: str | None = None) -> int:
        now = _now()
        cur = self.conn.execute(
            "INSERT INTO open_questions (question, domain, added_at) "
            "VALUES (?, ?, ?)",
            (question, domain, now),
        )
        qid = cur.lastrowid
        _log_event(self.conn, "question_surfaced", {
            "id": qid, "question": question, "domain": domain,
        })
        self.conn.commit()
        return qid

    def list_open_questions(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM open_questions WHERE status = 'open' ORDER BY id"
        ).fetchall()
        return [
            {"id": r["id"], "question": r["question"], "domain": r["domain"]}
            for r in rows
        ]

    def resolve_question(self, question_id: int):
        self.conn.execute(
            "UPDATE open_questions SET status = 'resolved' WHERE id = ?",
            (question_id,),
        )
        self.conn.commit()

    # -- Conversation Log ----------------------------------------------

    def log_message(self, role: str, content: str):
        self.conn.execute(
            "INSERT INTO conversation_log (role, content, timestamp) VALUES (?, ?, ?)",
            (role, content, _now()),
        )
        self.conn.commit()

    def recent_conversation(self, turns: int = 4) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content FROM conversation_log ORDER BY id DESC LIMIT ?",
            (turns,),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def conversation_turn_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM conversation_log").fetchone()[0]

    # -- Rejected Ideas ------------------------------------------------

    def add_rejected_idea(self, idea: str, reason: str = ""):
        self.conn.execute(
            "INSERT INTO rejected_ideas (idea, reason, rejected_at) VALUES (?, ?, ?)",
            (idea, reason, _now()),
        )
        self.conn.commit()

    def list_rejected_ideas(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM rejected_ideas ORDER BY id"
        ).fetchall()
        return [
            {"id": r["id"], "idea": r["idea"], "reason": r["reason"]}
            for r in rows
        ]

    # -- State Summary (for LLM context injection) ---------------------

    def state_summary(self) -> str:
        """Generate a natural-language summary of the current world state."""
        state = self.get_all_state()
        declarations = self.list_declarations()
        implications = self.list_open_implications()
        questions = self.list_open_questions()
        missing = self.missing_items()

        parts = []

        # What's established
        established = []
        for key in CHECKLIST:
            val = state.get(key)
            if val:
                label = CHECKLIST[key]["label"]
                if isinstance(val, dict):
                    val = val.get("description", val.get("name", str(val)))
                established.append(f"{label}: {val}")
        if established:
            parts.append("Established: " + "; ".join(established) + ".")

        if declarations:
            by_type: dict[str, int] = {}
            for d in declarations:
                by_type[d["entity_type"]] = by_type.get(d["entity_type"], 0) + 1
            type_summary = ", ".join(f"{c} {t}s" for t, c in sorted(by_type.items()))
            parts.append(f"World declarations: {len(declarations)} ({type_summary}).")

        if implications:
            parts.append(f"Open implications: {len(implications)}.")

        if questions:
            parts.append(f"Open questions: {len(questions)}.")

        if missing:
            missing_labels = [m["label"] for m in missing if m["priority"] in ("high", "medium")]
            if missing_labels:
                parts.append(f"Still undefined: {', '.join(missing_labels)}.")

        return " ".join(parts) if parts else "No world development state yet."

    # -- Stats ---------------------------------------------------------

    def stats(self) -> dict:
        state = self.get_all_state()
        filled = sum(1 for k in CHECKLIST if state.get(k))
        return {
            "checklist_filled": filled,
            "checklist_total": len(CHECKLIST),
            "declarations": self.conn.execute(
                "SELECT COUNT(*) FROM world_declarations WHERE status='active'"
            ).fetchone()[0],
            "open_implications": self.conn.execute(
                "SELECT COUNT(*) FROM implications WHERE status='open'"
            ).fetchone()[0],
            "open_questions": self.conn.execute(
                "SELECT COUNT(*) FROM open_questions WHERE status='open'"
            ).fetchone()[0],
            "conversation_turns": self.conversation_turn_count(),
            "rejected_ideas": self.conn.execute(
                "SELECT COUNT(*) FROM rejected_ideas"
            ).fetchone()[0],
            "events": self.conn.execute(
                "SELECT COUNT(*) FROM events"
            ).fetchone()[0],
        }
