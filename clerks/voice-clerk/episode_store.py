#!/usr/bin/env python3
"""Episode store for the Voice Clerk — stdlib SQLite.

Stores human feedback episodes: (passage, flag_reason, verdict, comment).
These are the ground truth for voice learning. Never locked into any framework.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS voice_episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    manuscript_id TEXT NOT NULL,
    chapter TEXT,
    passage TEXT NOT NULL,
    passage_location TEXT,
    flag_reason TEXT,
    statistical_features TEXT,
    human_verdict TEXT,
    human_comment TEXT,
    pov_character TEXT,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ep_ms ON voice_episodes (manuscript_id);
CREATE INDEX IF NOT EXISTS idx_ep_verdict ON voice_episodes (manuscript_id, human_verdict);
CREATE INDEX IF NOT EXISTS idx_ep_pov ON voice_episodes (manuscript_id, pov_character);
"""


class EpisodeStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def add_episode(self, manuscript_id: str, passage: str,
                    chapter: str | None = None,
                    passage_location: str | None = None,
                    flag_reason: str | None = None,
                    statistical_features: dict | None = None,
                    human_verdict: str | None = None,
                    human_comment: str | None = None,
                    pov_character: str | None = None) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        cur = self._conn.execute(
            "INSERT INTO voice_episodes "
            "(manuscript_id, chapter, passage, passage_location, flag_reason, "
            "statistical_features, human_verdict, human_comment, pov_character, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (manuscript_id, chapter, passage, passage_location, flag_reason,
             json.dumps(statistical_features) if statistical_features else None,
             human_verdict, human_comment, pov_character, ts),
        )
        self._conn.commit()
        return cur.lastrowid

    def add_flag(self, manuscript_id: str, chapter: str, passage: str,
                 flag_reason: str, features: dict | None = None,
                 pov_character: str | None = None,
                 passage_location: str | None = None) -> int:
        """Add a flagged passage awaiting human review."""
        return self.add_episode(
            manuscript_id, passage, chapter=chapter,
            passage_location=passage_location,
            flag_reason=flag_reason, statistical_features=features,
            pov_character=pov_character)

    def record_verdict(self, episode_id: int, verdict: str,
                       comment: str | None = None) -> None:
        self._conn.execute(
            "UPDATE voice_episodes SET human_verdict = ?, human_comment = ? "
            "WHERE id = ?",
            (verdict, comment, episode_id),
        )
        self._conn.commit()

    def episodes(self, manuscript_id: str,
                 verdict: str | None = None,
                 pov: str | None = None,
                 chapter: str | None = None,
                 limit: int | None = None) -> list[dict]:
        sql = ("SELECT id, manuscript_id, chapter, passage, passage_location, "
               "flag_reason, statistical_features, human_verdict, "
               "human_comment, pov_character, ts "
               "FROM voice_episodes WHERE manuscript_id = ?")
        params: list = [manuscript_id]
        if verdict:
            sql += " AND human_verdict = ?"
            params.append(verdict)
        if pov:
            sql += " AND pov_character = ?"
            params.append(pov)
        if chapter:
            sql += " AND chapter = ?"
            params.append(chapter)
        sql += " ORDER BY id ASC"
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": r[0], "manuscript_id": r[1], "chapter": r[2],
                "passage": r[3], "passage_location": r[4],
                "flag_reason": r[5],
                "statistical_features": json.loads(r[6]) if r[6] else None,
                "human_verdict": r[7], "human_comment": r[8],
                "pov_character": r[9], "ts": r[10],
            }
            for r in rows
        ]

    def pending_review(self, manuscript_id: str) -> list[dict]:
        """Episodes flagged but not yet reviewed."""
        return self.episodes(manuscript_id, verdict=None)

    def reviewed(self, manuscript_id: str) -> list[dict]:
        """All episodes with a human verdict."""
        sql = ("SELECT id, manuscript_id, chapter, passage, passage_location, "
               "flag_reason, statistical_features, human_verdict, "
               "human_comment, pov_character, ts "
               "FROM voice_episodes WHERE manuscript_id = ? "
               "AND human_verdict IS NOT NULL ORDER BY id ASC")
        rows = self._conn.execute(sql, (manuscript_id,)).fetchall()
        return [
            {
                "id": r[0], "manuscript_id": r[1], "chapter": r[2],
                "passage": r[3], "passage_location": r[4],
                "flag_reason": r[5],
                "statistical_features": json.loads(r[6]) if r[6] else None,
                "human_verdict": r[7], "human_comment": r[8],
                "pov_character": r[9], "ts": r[10],
            }
            for r in rows
        ]

    def count(self, manuscript_id: str,
              verdict: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM voice_episodes WHERE manuscript_id = ?"
        params: list = [manuscript_id]
        if verdict:
            sql += " AND human_verdict = ?"
            params.append(verdict)
        return self._conn.execute(sql, params).fetchone()[0]

    def fewshot_context(self, manuscript_id: str,
                        pov: str | None = None,
                        limit: int = 10) -> str:
        """Build few-shot context from reviewed episodes for LLM injection."""
        reviewed = self.reviewed(manuscript_id)
        if pov:
            reviewed = [e for e in reviewed if e.get("pov_character") == pov]
        # Take the most recent N.
        recent = reviewed[-limit:]
        if not recent:
            return ""
        parts = ["VOICE FEEDBACK FROM HUMAN REVIEW:"]
        for ep in recent:
            verdict = ep["human_verdict"]
            comment = ep.get("human_comment", "")
            passage = ep["passage"][:200]
            chapter = ep.get("chapter", "?")
            line = f"  {chapter}: \"{passage}...\" → {verdict}"
            if comment:
                line += f" ({comment})"
            parts.append(line)
        return "\n".join(parts)
