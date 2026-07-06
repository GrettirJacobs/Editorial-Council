"""Cumulative reference layer — reader-experience model.

Tracks what the reader knows about each character at each chapter boundary.
Updated alongside Pass 1 extraction. Provides significance threshold for
determining which characters get full Pass 2 arc analysis.
"""
from __future__ import annotations

import json
from pathlib import Path

from schema import (
    SIGNIFICANCE_THRESHOLD, MAX_FULL_ANALYSIS,
    SIG_WEIGHT_CHAPTERS, SIG_WEIGHT_STATE_CHANGES,
    SIG_WEIGHT_RELATIONSHIPS, SIG_WEIGHT_ACTIONS,
)


def empty_cumulative() -> dict:
    return {
        "last_updated": "",
        "last_chapter_processed": 0,
        "characters": {},
        "relationship_pairs": {},
    }


def load_cumulative(characters_dir: Path) -> dict:
    p = characters_dir / "cumulative.json"
    if p.exists():
        return json.loads(p.read_text())
    return empty_cumulative()


def save_cumulative(characters_dir: Path, cumulative: dict) -> None:
    p = characters_dir / "cumulative.json"
    p.write_text(json.dumps(cumulative, indent=2, ensure_ascii=False))


def update_cumulative(cumulative: dict, extraction: dict,
                      chapter_index: int, ts: str) -> dict:
    """Update cumulative model with one chapter's extraction. Deterministic."""
    cumulative["last_updated"] = ts
    cumulative["last_chapter_processed"] = chapter_index

    for char_data in extraction.get("characters") or []:
        if not isinstance(char_data, dict):
            continue
        cid = char_data.get("char_id", "")
        if not cid:
            continue

        entry = cumulative["characters"].setdefault(cid, {
            "reader_knows": {
                "emotional_baseline": "",
                "key_relationships": [],
                "unresolved_tensions": [],
                "established_patterns": [],
                "revelations": [],
            },
            "state_trajectory": [],
            "chapters_with_state": [],
            "significance_score": 0.0,
            "crossed_threshold": False,
        })

        # Append state trajectory
        es = char_data.get("emotional_state") or {}
        ic = char_data.get("internal_change") or {}
        entry["state_trajectory"].append({
            "chapter": chapter_index,
            "valence": es.get("valence", 0.0),
            "arousal": es.get("arousal", 0.0),
            "direction": ic.get("direction", "static"),
        })
        if chapter_index not in entry["chapters_with_state"]:
            entry["chapters_with_state"].append(chapter_index)

        # Update reader_knows
        rk = entry["reader_knows"]
        if es.get("primary"):
            rk["emotional_baseline"] = f"{es['primary']}"
            if es.get("secondary"):
                rk["emotional_baseline"] += f" / {es['secondary']}"

        for rel in char_data.get("relationships_active") or []:
            rel_str = f"{rel.get('with', '?')} ({rel.get('dynamic', '?')})"
            if rel_str not in rk["key_relationships"]:
                rk["key_relationships"].append(rel_str)

        for driver in char_data.get("psychological_drivers") or []:
            if driver not in rk["unresolved_tensions"]:
                rk["unresolved_tensions"].append(driver)

        for action in char_data.get("actions_under_pressure") or []:
            pattern = action.get("reveals", "")
            if pattern and pattern not in rk["established_patterns"]:
                rk["established_patterns"].append(pattern)

        if ic.get("direction") in ("ascending", "descending", "pivot", "crisis"):
            rk["revelations"].append({
                "chapter": chapter_index,
                "revelation": ic.get("mechanism", ic.get("to_state", "")),
            })

        # Update relationship pairs
        for rel in char_data.get("relationships_active") or []:
            other = rel.get("with", "")
            if not other:
                continue
            pair_key = "::".join(sorted([cid, other]))
            pair = cumulative["relationship_pairs"].setdefault(pair_key, {
                "trajectory": [],
            })
            pair["trajectory"].append({
                "chapter": chapter_index,
                "dynamic": rel.get("dynamic", ""),
                "power_balance": rel.get("power_balance", "equal"),
            })

    # Recalculate significance scores
    _recalculate_significance(cumulative)
    return cumulative


def _recalculate_significance(cumulative: dict) -> None:
    """Recalculate significance scores for all characters."""
    for cid, entry in cumulative["characters"].items():
        chapters = len(entry.get("chapters_with_state", []))
        traj = entry.get("state_trajectory", [])
        state_changes = sum(
            1 for t in traj if t.get("direction") not in ("static", "flat", "")
        )
        # Count relationship pairs involving this character
        rel_count = sum(
            1 for pk in cumulative.get("relationship_pairs", {})
            if cid in pk.split("::")
        )
        # Count actions across all trajectory entries (approximation)
        actions = len(entry.get("reader_knows", {}).get("established_patterns", []))

        score = (
            chapters * SIG_WEIGHT_CHAPTERS
            + state_changes * SIG_WEIGHT_STATE_CHANGES
            + rel_count * SIG_WEIGHT_RELATIONSHIPS
            + actions * SIG_WEIGHT_ACTIONS
        )
        entry["significance_score"] = round(score, 1)
        entry["crossed_threshold"] = score >= SIGNIFICANCE_THRESHOLD


def select_for_analysis(cumulative: dict) -> tuple[list[str], list[str]]:
    """Select characters for full analysis vs brief mention.

    Returns (full_analysis_char_ids, brief_mention_char_ids).
    """
    candidates = [
        (cid, entry["significance_score"])
        for cid, entry in cumulative.get("characters", {}).items()
        if entry.get("crossed_threshold", False)
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)

    full = [cid for cid, _ in candidates[:MAX_FULL_ANALYSIS]]
    brief = [cid for cid, _ in candidates[MAX_FULL_ANALYSIS:]]

    # Characters that didn't cross threshold are omitted entirely
    return full, brief
