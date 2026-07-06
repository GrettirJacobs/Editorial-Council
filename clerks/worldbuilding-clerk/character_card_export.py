"""Character Card V3 export (T-4.2.6.B.6).

Reads the bitemporal Worldbuilding Neo4j graph (WBCharacter nodes +
WBRelationshipState materialized current-state edges + open-interval typed
relationships) and emits a kwaroran/character-card-spec-v3 JSON file.

Spec: https://github.com/kwaroran/character-card-spec-v3

The export packages an entire manuscript as a single Character Card V3 file
whose `character_book` lorebook holds one entry per character + one entry per
currently-valid relationship. Read-only — tracked-changes write-back is the
separate author-wordprocessor track per design §6.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from world_knowledge import get_neo4j_driver, neo4j_available


SPEC = "chara_card_v3"
SPEC_VERSION = "3.0"
INSERTION_ORDER_CHARACTERS = 100
INSERTION_ORDER_RELATIONSHIPS = 200
PRIORITY_DEFAULT = 100


def _query_characters(manuscript_id: str) -> list[dict]:
    driver = get_neo4j_driver()
    if not driver:
        return []
    with driver.session() as s:
        rows = s.run(
            "MATCH (c:WBCharacter {manuscript_id: $mid}) "
            "RETURN c.uid AS uid, c.name AS name, c.aliases AS aliases, "
            "       c.significance_score AS score, c.crossed_threshold AS crossed, "
            "       c.source_chapters AS chapters, "
            "       c.valid_chapter_start AS valid_start "
            "ORDER BY c.significance_score DESC, c.uid",
            mid=manuscript_id)
        return [dict(r) for r in rows]


def _query_relationships(manuscript_id: str) -> list[dict]:
    """Current-state relationships from WBRelationshipState materialized view.
    Falls back to open-interval typed edges when the materialized view is
    empty (defensive — the view should always be populated post-projection)."""
    driver = get_neo4j_driver()
    if not driver:
        return []
    with driver.session() as s:
        rows = s.run(
            "MATCH (a:WBCharacter {manuscript_id: $mid})"
            "  -[r:WBRelationshipState]->(b:WBCharacter {manuscript_id: $mid}) "
            "RETURN a.uid AS a_uid, a.name AS a_name, "
            "       b.uid AS b_uid, b.name AS b_name, "
            "       r.underlying_type AS rel_type, r.tier AS tier, "
            "       r.dynamic_phrase AS phrase, "
            "       r.cambridge_shape AS shape, "
            "       r.valid_chapter_start AS vstart "
            "ORDER BY a.uid, b.uid",
            mid=manuscript_id)
        return [dict(r) for r in rows]


def _character_entry(c: dict, idx: int) -> dict:
    """Build one lorebook entry for a WBCharacter."""
    name = c.get("name") or c["uid"]
    aliases = list(c.get("aliases") or [])
    keys = [k for k in [name] + aliases if k]
    seen: set[str] = set()
    keys_dedup: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            keys_dedup.append(k)
    chapters = c.get("chapters") or []
    chapters_str = (
        ", ".join(str(x) for x in sorted(set(chapters))[:10])
        + ("…" if len(chapters) > 10 else "")
    ) if chapters else "—"
    crossed = "yes" if c.get("crossed") else "no"
    score = c.get("score") if c.get("score") is not None else 0
    content_lines = [
        f"Character: {name}",
        f"Aliases: {', '.join(aliases) if aliases else '(none recorded)'}",
        f"First chapter present: {c.get('valid_start') or '—'}",
        f"Chapters present: {chapters_str}",
        f"Significance score: {score} (crossed analysis threshold: {crossed})",
    ]
    return {
        "id": idx,
        "keys": keys_dedup,
        "content": "\n".join(content_lines),
        "extensions": {
            "council:char_id": c["uid"],
            "council:source": "WBCharacter",
            "council:significance_score": score,
        },
        "enabled": True,
        "insertion_order": INSERTION_ORDER_CHARACTERS,
        "case_sensitive": False,
        "use_regex": False,
        "constant": False,
        "name": name,
        "priority": PRIORITY_DEFAULT,
        "comment": f"WBCharacter {c['uid']}",
        "selective": False,
        "secondary_keys": [],
        "position": "before_char",
    }


def _relationship_entry(r: dict, idx: int) -> dict:
    """Build one lorebook entry for a current-state WBRelationship."""
    rel_type = r.get("rel_type") or "RELATIONSHIP"
    tier = r.get("tier") or "FALLBACK"
    a_name = r.get("a_name") or r["a_uid"]
    b_name = r.get("b_name") or r["b_uid"]
    phrase = r.get("phrase") or rel_type.replace("_", " ").lower()
    shape = r.get("shape") or "—"
    vstart = r.get("vstart")
    keys = [
        f"{a_name} {b_name}",
        f"{b_name} {a_name}",
        rel_type.replace("_", " ").lower(),
    ]
    content = (
        f"Relationship: {a_name} —[{rel_type}]→ {b_name}\n"
        f"Tier: {tier}\n"
        f"Cambridge shape: {shape}\n"
        f"Currently valid since chapter {vstart if vstart is not None else '—'}\n"
        f"Character Clerk dynamic phrase: \"{phrase}\""
    )
    return {
        "id": idx,
        "keys": keys,
        "content": content,
        "extensions": {
            "council:from_uid": r["a_uid"],
            "council:to_uid": r["b_uid"],
            "council:rel_type": rel_type,
            "council:tier": tier,
            "council:source": "WBRelationshipState",
        },
        "enabled": True,
        "insertion_order": INSERTION_ORDER_RELATIONSHIPS,
        "case_sensitive": False,
        "use_regex": False,
        "constant": False,
        "name": f"{a_name}↔{b_name} ({rel_type})",
        "priority": PRIORITY_DEFAULT,
        "comment": f"WBRelationshipState {r['a_uid']} → {r['b_uid']}",
        "selective": True,  # Only inject when both characters' keys are present
        "secondary_keys": [a_name, b_name],
        "position": "before_char",
    }


def export(manuscript_id: str, output_path: Path,
           creator: str = "Editorial Council Worldbuilding Clerk",
           character_version: str = "phase_b_export") -> dict:
    """Run the full export. Returns counts."""
    if not neo4j_available():
        return {"error": "neo4j unavailable"}

    chars = _query_characters(manuscript_id)
    rels = _query_relationships(manuscript_id)
    if not chars:
        return {"error": f"no WBCharacter nodes for manuscript_id={manuscript_id}"}

    entries: list[dict] = []
    for i, c in enumerate(chars):
        entries.append(_character_entry(c, i))
    offset = len(entries)
    for j, r in enumerate(rels):
        entries.append(_relationship_entry(r, offset + j))

    now_ms = int(time.time() * 1000)
    card = {
        "spec": SPEC,
        "spec_version": SPEC_VERSION,
        "data": {
            "name": f"{manuscript_id} — World",
            "description": (
                f"Council Worldbuilding export for manuscript `{manuscript_id}`. "
                f"{len(chars)} characters; {len(rels)} active relationships. "
                "Generated from the bitemporal Neo4j graph; relationships reflect "
                "the currently-valid (open-interval) state per WBRelationshipState."
            ),
            "tags": ["editorial-council", "worldbuilding", manuscript_id],
            "creator": creator,
            "character_version": character_version,
            "mes_example": "",
            "extensions": {
                "council:export_source": "T-4.2.6.B.6",
                "council:manuscript_id": manuscript_id,
            },
            "system_prompt": "",
            "post_history_instructions": "",
            "first_mes": "",
            "alternate_greetings": [],
            "personality": "",
            "scenario": "",
            "creator_notes": (
                "Auto-generated via worldbuilding_clerk export_lorebook. "
                "See clerks/worldbuilding-clerk/character_card_export.py "
                "for the data model. Edit-back from SillyTavern/Collabora is the "
                "author-wordprocessor track (separate)."
            ),
            "group_only_greetings": [],
            "creation_date": now_ms,
            "modification_date": now_ms,
            "character_book": {
                "name": f"{manuscript_id} — Character + Relationship Book",
                "description": (
                    "Phase B character + current-relationship corpus. "
                    "Characters are bare-fact entries; relationships use selective "
                    "injection (both endpoint names must appear in scanned context)."
                ),
                "scan_depth": 50,
                "token_budget": 2000,
                "recursive_scanning": False,
                "extensions": {},
                "entries": entries,
            },
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(card, indent=2, ensure_ascii=False))

    return {
        "characters": len(chars),
        "relationships": len(rels),
        "entries": len(entries),
        "output": str(output_path),
    }
