"""Character Clerk → Worldbuilding Neo4j projector (T-4.2.6.B.2 + B.4).

Reads Character Clerk's analyzed-pair trajectories from
`manuscripts/<mid>/characters/{relationships.json, cumulative.json}` and
emits a bitemporal projection into the Worldbuilding Neo4j graph:

  - WBCharacter nodes (one per `char_id`; aliases from Continuity Clerk)
  - WBRelationship typed edges (one per pair_key × phase, type via
    `schema.coerce_relationship_type` against the phase's `dynamic` phrase)
  - WBEvent nodes for power_shifts and trajectory_snapshots
    (event_kind property + multi-label WBPowerShift / WBTrajectorySnapshot)
  - PARTICIPATE_IN edges (Character → Event, role qualifier)
  - WBRelationshipState materialized current-state edges (B.4)

The projector is idempotent at the (run_id, key) level — re-running with the
same run_id is a no-op for relationship edges (MERGE semantics) and refreshes
WBRelationshipState wholesale for the pair set in the current run.

Phase B's responsibility is *projection*, not *extraction* — Worldbuilding
Clerk's extraction prompt does not extract Characters (that stays Continuity's
job), so this module never touches the LLM pipeline.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from schema import (
    RELATIONSHIP_TYPES, coerce_relationship_type, relationship_tier,
)
from world_knowledge import (
    get_neo4j_driver, init_neo4j_schema, neo4j_available,
    upsert_entity, create_relationship,
)
# graph_guard is importable here because world_knowledge (above) adds
# clerks/shared to sys.path at import time.
from graph_guard import GraphGuardRejection, safe_rel_type  # noqa: E402


# ---------------------------------------------------------------------------
# Identity / alias derivation
# ---------------------------------------------------------------------------

_NORMALIZE = re.compile(r"[^a-z0-9]+")


def _normalize_name(s: str) -> str:
    """Match Character Clerk's char_id normalization conventions."""
    if not s:
        return ""
    return _NORMALIZE.sub("_", s.lower()).strip("_")


def _aliases_from_continuity(char_id: str, inventory: dict) -> list[str]:
    """Best-effort alias derivation from Continuity inventory.

    Continuity inventory is keyed by display name (e.g., "Bastian De Vries"),
    NOT by char_id. We match by normalizing the display name and comparing
    against the suffix of `char_id` (which is `char_<normalized>`).

    Returns the display-name string as a single-element alias list when
    matched; empty when no match. The `aliases` field in Continuity does
    not currently exist as a discrete schema field — see
    `feedback_continuity_clerk_role_prompt_injection.md` for why we don't
    propose extending Continuity.
    """
    if not char_id.startswith("char_"):
        return []
    suffix = char_id[5:]  # strip "char_"
    chars = inventory.get("characters", {}) or {}
    for display_name in chars:
        if _normalize_name(display_name) == suffix:
            return [display_name]
    return []


# ---------------------------------------------------------------------------
# Power-balance role mapping
# ---------------------------------------------------------------------------

def _power_shift_roles(from_balance: str, to_balance: str) -> tuple[str, str]:
    """Map a power-shift's from/to balances to PARTICIPATE_IN role qualifiers
    for (cid_a, cid_b) per the cumulative.json pair-key ordering.

    Convention: cid_a is alphabetically first (it's how `pair_key` is built).
    A "dominant" balance refers to cid_a; "subordinate" → cid_b.
    """
    # Normalize Character Clerk's emitted vocabulary.
    fb = (from_balance or "").lower().strip()
    tb = (to_balance or "").lower().strip()
    # When the shift moves toward a's dominance, treat a as initiator;
    # symmetrically for b. Equal-to-skewed = whichever side gained.
    if tb == "dominant" or tb == "a_dominant":
        return ("initiator", "responder")
    if tb == "subordinate" or tb == "b_dominant":
        return ("responder", "initiator")
    return ("agent", "subject")


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def _pair_uid(pair_key: str) -> str:
    """Sanitize a pair_key (uses `::`) into a Neo4j-friendly substring."""
    return pair_key.replace("::", "__")


def _generate_run_id() -> str:
    return "phase_b_project_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _txn_props(run_id: str, manuscript_id: str | None = None) -> dict:
    """Bitemporal transaction stamps — set on all writes for this run.
    `manuscript_id` is included when supplied so consumers (B.6 export, future
    cross-manuscript audits) can scope queries to a single manuscript."""
    out = {
        "transaction_run_id": run_id,
        "transaction_at": datetime.now(timezone.utc).isoformat(),
    }
    if manuscript_id is not None:
        out["manuscript_id"] = manuscript_id
    return out


def project_characters(manuscripts_root: Path, manuscript_id: str,
                       run_id: str | None = None,
                       refresh_state: bool = True) -> dict:
    """Run the full character → Neo4j projection.

    Returns counts:
        {characters_written, relationship_edges_written,
         power_shift_events_written, trajectory_events_written,
         participate_in_edges_written, state_edges_written, run_id}

    `refresh_state` (default True): wipe existing WBRelationshipState edges
    for this manuscript's character set before re-emitting them. Required
    for idempotent state-of-now snapshots — without it, stale state edges
    from prior projections accumulate.
    """
    if not neo4j_available():
        return {"error": "neo4j unavailable"}
    init_neo4j_schema()

    if not run_id:
        run_id = _generate_run_id()

    char_dir = manuscripts_root / manuscript_id / "characters"
    cum_path = char_dir / "cumulative.json"
    rels_path = char_dir / "relationships.json"
    cont_path = manuscripts_root / manuscript_id / "continuity" / "inventory.json"

    if not cum_path.exists():
        return {"error": f"missing {cum_path}"}
    if not rels_path.exists():
        return {"error": f"missing {rels_path}"}

    cumulative = json.loads(cum_path.read_text())
    rels_data = json.loads(rels_path.read_text())
    inventory = (
        json.loads(cont_path.read_text()) if cont_path.exists() else {}
    )

    counts = {
        "characters_written": 0,
        "relationship_edges_written": 0,
        "power_shift_events_written": 0,
        "trajectory_events_written": 0,
        "participate_in_edges_written": 0,
        "state_edges_written": 0,
        "run_id": run_id,
        "manuscript_id": manuscript_id,
    }

    # ---- 1. Characters ----
    chars_in_pairs: set[str] = set()
    for pair_key in cumulative.get("relationship_pairs", {}):
        for cid in pair_key.split("::"):
            chars_in_pairs.add(cid)
    chars_with_state = set(cumulative.get("characters", {}).keys())
    all_char_ids = chars_in_pairs | chars_with_state

    for cid in sorted(all_char_ids):
        entry = cumulative.get("characters", {}).get(cid, {})
        chapters = entry.get("chapters_with_state") or []
        valid_start = min(chapters) if chapters else None
        aliases = _aliases_from_continuity(cid, inventory)
        # Display name: prefer Continuity alias, else humanize the cid.
        if aliases:
            name = aliases[0]
        else:
            name = cid[5:].replace("_", " ").title() if cid.startswith("char_") else cid
        props = {
            "name": name,
            "char_id": cid,
            "aliases": aliases,
            "significance_score": entry.get("significance_score", 0.0),
            "crossed_threshold": entry.get("crossed_threshold", False),
            "source_chapters": chapters,
            "valid_chapter_start": valid_start,
            "valid_chapter_end": None,
            **_txn_props(run_id, manuscript_id),
        }
        if upsert_entity("Character", cid, props):
            counts["characters_written"] += 1

    # Wipe phase-run edges from prior projections (per-phase-run CREATE
    # semantics require this; WBRelationshipState handled by refresh_state
    # later in this function).
    cleared_phase = _clear_character_phase_edges(all_char_ids)
    if cleared_phase:
        counts["prior_phase_edges_cleared"] = cleared_phase

    # ---- 2. Relationship edges (typed, per pair × rel_type, bitemporal) ----
    # Phases are coalesced by mapped rel_type before emission. Cypher MERGE on
    # (a, b, rel_type) collapses phases that share a rel_type into a single
    # edge, so we coalesce in Python first to compute the correct interval
    # (vs = first emergence chapter; ve = last range end, NULL only when this
    # rel_type is the LAST distinct rel_type in the pair's progression — i.e.,
    # currently valid). This matches the design §3 supersession rule:
    # *"Marilyn SPOUSE_OF John from Ch3 and ESTRANGED_FROM John from Ch7 —
    #  both stay; the SPOUSE_OF edge gets valid_chapter_end=6"*.
    for pair_key, pair in rels_data.get("relationships", {}).items():
        parts = pair_key.split("::")
        if len(parts) != 2:
            continue
        cid_a, cid_b = parts
        if cid_a not in all_char_ids or cid_b not in all_char_ids:
            continue
        cambridge_shape = pair.get("cambridge_shape", "")
        phases = pair.get("phases", []) or []

        # Walk phases sequentially, tracking the run of consecutive same-typed
        # phases. When the type changes (or we reach the end), close out the
        # accumulated run and start a new one.
        runs: list[dict] = []  # each: {rel_type, dynamic, vstart, vend, phase_indices}
        current_run: dict | None = None
        for i, ph in enumerate(phases):
            dynamic = (ph.get("dynamic") or "").strip()
            chap_range = ph.get("chapter_range") or []
            if len(chap_range) != 2 or not dynamic:
                continue
            rel_type = coerce_relationship_type(dynamic)
            if current_run and current_run["rel_type"] == rel_type:
                current_run["vend"] = max(current_run["vend"], chap_range[1])
                current_run["phase_indices"].append(i)
                # Carry forward the most recent dynamic phrase (it's a new
                # phase emission even though the mapped type didn't change).
                current_run["dynamic"] = dynamic
            else:
                if current_run:
                    runs.append(current_run)
                current_run = {
                    "rel_type": rel_type,
                    "dynamic": dynamic,
                    "vstart": chap_range[0],
                    "vend": chap_range[1],
                    "phase_indices": [i],
                }
        if current_run:
            runs.append(current_run)

        # Emit one edge per distinct same-typed run via direct CREATE (the
        # wipe step above ensures we don't accumulate duplicates across
        # re-projections). Each run carries its own bitemporal validity
        # interval — supersession is modeled as separate edges, not as
        # mutation of a single edge.
        last_run_idx = len(runs) - 1
        for run_idx, run in enumerate(runs):
            tier = relationship_tier(run["rel_type"]) or "FALLBACK"
            ve = None if run_idx == last_run_idx else run["vend"]
            edge_props = {
                "dynamic_phrase": run["dynamic"],
                "phase_indices": run["phase_indices"],
                "phase_run_index": run_idx,
                "cambridge_shape": cambridge_shape,
                "tier": tier,
                "evidence": run["dynamic"],
                "source_chapter": run["vstart"],
                "valid_chapter_start": run["vstart"],
                "valid_chapter_end": ve,
                **_txn_props(run_id, manuscript_id),
            }
            if _create_phase_edge(cid_a, run["rel_type"], cid_b, edge_props):
                counts["relationship_edges_written"] += 1

    # ---- 3. Power-shift Events + PARTICIPATE_IN edges ----
    for pair_key, pair in rels_data.get("relationships", {}).items():
        parts = pair_key.split("::")
        if len(parts) != 2:
            continue
        cid_a, cid_b = parts
        if cid_a not in all_char_ids or cid_b not in all_char_ids:
            continue
        for i, shift in enumerate(pair.get("power_shifts", []) or []):
            ch = shift.get("chapter")
            if ch is None:
                continue
            event_uid = f"wbevt_pwrshift_{_pair_uid(pair_key)}_ch{ch}_{i}"
            event_name = f"Power shift: {pair_key} (ch{ch} {shift.get('from','?')}→{shift.get('to','?')})"
            props = {
                "name": event_name,
                "event_kind": "power_shift",
                "narrative_status": "narrated",
                "anchor_chapter": ch,
                "from_balance": shift.get("from"),
                "to_balance": shift.get("to"),
                "reason": shift.get("reason", ""),
                "pair_key": pair_key,
                "source_chapters": [ch],
                "valid_chapter_start": ch,
                "valid_chapter_end": None,
                **_txn_props(run_id, manuscript_id),
            }
            if upsert_entity("Event", event_uid, props,
                             extra_labels=["WBPowerShift"]):
                counts["power_shift_events_written"] += 1
                role_a, role_b = _power_shift_roles(
                    shift.get("from", ""), shift.get("to", ""))
                edge_a_props = {
                    "role": role_a,
                    "source_chapter": ch,
                    "valid_chapter_start": ch,
                    "valid_chapter_end": ch,
                    **_txn_props(run_id, manuscript_id),
                }
                edge_b_props = {
                    "role": role_b,
                    "source_chapter": ch,
                    "valid_chapter_start": ch,
                    "valid_chapter_end": ch,
                    **_txn_props(run_id, manuscript_id),
                }
                if create_relationship("Character", cid_a, "PARTICIPATE_IN",
                                       "Event", event_uid, edge_a_props):
                    counts["participate_in_edges_written"] += 1
                if create_relationship("Character", cid_b, "PARTICIPATE_IN",
                                       "Event", event_uid, edge_b_props):
                    counts["participate_in_edges_written"] += 1

    # ---- 4. Trajectory snapshots ----
    for pair_key, pair in cumulative.get("relationship_pairs", {}).items():
        parts = pair_key.split("::")
        if len(parts) != 2:
            continue
        cid_a, cid_b = parts
        if cid_a not in all_char_ids or cid_b not in all_char_ids:
            continue
        for i, snap in enumerate(pair.get("trajectory", []) or []):
            ch = snap.get("chapter")
            if ch is None:
                continue
            dynamic = (snap.get("dynamic") or "").strip()
            event_uid = f"wbevt_trajsnap_{_pair_uid(pair_key)}_ch{ch}_{i}"
            event_name = f"Trajectory snapshot: {pair_key} ch{ch}"
            props = {
                "name": event_name,
                "event_kind": "trajectory_snapshot",
                "narrative_status": "narrated",
                "anchor_chapter": ch,
                "dynamic_phrase": dynamic,
                "power_balance": snap.get("power_balance", "equal"),
                "pair_key": pair_key,
                "source_chapters": [ch],
                "valid_chapter_start": ch,
                "valid_chapter_end": None,
                **_txn_props(run_id, manuscript_id),
            }
            if upsert_entity("Event", event_uid, props,
                             extra_labels=["WBTrajectorySnapshot"]):
                counts["trajectory_events_written"] += 1
                role_props = {
                    "role": "participant",
                    "source_chapter": ch,
                    "valid_chapter_start": ch,
                    "valid_chapter_end": ch,
                    **_txn_props(run_id, manuscript_id),
                }
                if create_relationship("Character", cid_a, "PARTICIPATE_IN",
                                       "Event", event_uid, role_props):
                    counts["participate_in_edges_written"] += 1
                if create_relationship("Character", cid_b, "PARTICIPATE_IN",
                                       "Event", event_uid, role_props):
                    counts["participate_in_edges_written"] += 1

    # ---- 5. WBRelationshipState materialized view (B.4) ----
    # Wipe pair-scoped state edges from prior runs, then re-emit one per pair
    # mirroring the open-interval (last) phase.
    # Note: `_clear_character_phase_edges` runs *before* phase emission above
    # but after node upserts — see the call earlier in this function.
    if refresh_state:
        _clear_state_edges(all_char_ids)

    for pair_key, pair in rels_data.get("relationships", {}).items():
        parts = pair_key.split("::")
        if len(parts) != 2:
            continue
        cid_a, cid_b = parts
        if cid_a not in all_char_ids or cid_b not in all_char_ids:
            continue
        phases = pair.get("phases", []) or []
        if not phases:
            continue
        last = phases[-1]
        chap_range = last.get("chapter_range") or []
        if len(chap_range) != 2:
            continue
        dynamic = (last.get("dynamic") or "").strip()
        underlying = coerce_relationship_type(dynamic)
        state_props = {
            "underlying_type": underlying,
            "tier": relationship_tier(underlying) or "FALLBACK",
            "dynamic_phrase": dynamic,
            "cambridge_shape": pair.get("cambridge_shape", ""),
            "valid_chapter_start": chap_range[0],
            "valid_chapter_end": None,
            "source_chapter": chap_range[0],
            **_txn_props(run_id, manuscript_id),
        }
        if create_relationship("Character", cid_a, "WBRelationshipState",
                               "Character", cid_b, state_props):
            counts["state_edges_written"] += 1

    return counts


def _clear_state_edges(char_ids: set[str]) -> int:
    """Detach WBRelationshipState edges between any pair of WBCharacter
    nodes in the given char_id set (refresh-on-projection per design B.4)."""
    if not char_ids:
        return 0
    driver = get_neo4j_driver()
    if not driver:
        return 0
    try:
        with driver.session() as session:
            r = session.run(
                "MATCH (a:WBCharacter)-[s:WBRelationshipState]->(b:WBCharacter) "
                "WHERE a.uid IN $ids AND b.uid IN $ids "
                "WITH s, count(s) AS _ DELETE s RETURN count(_) AS n",
                ids=list(char_ids)).single()
            return r["n"] if r else 0
    except Exception:
        return 0


def _clear_character_phase_edges(char_ids: set[str]) -> int:
    """Detach all typed Character→Character edges (PARENT_OF, ALLY_OF, …)
    between WBCharacter nodes in the given set. Excludes WBRelationshipState
    (handled by _clear_state_edges) and PARTICIPATE_IN (Character→Event,
    not Character→Character).

    Required because phase-run emission uses CREATE (not MERGE) — the design's
    supersession rule allows multiple edges of the same type between a pair
    when the relationship type recurs across non-consecutive phases. Without
    this wipe, re-projection accumulates duplicates.
    """
    if not char_ids:
        return 0
    driver = get_neo4j_driver()
    if not driver:
        return 0
    try:
        with driver.session() as session:
            r = session.run(
                "MATCH (a:WBCharacter)-[r]->(b:WBCharacter) "
                "WHERE a.uid IN $ids AND b.uid IN $ids "
                "  AND type(r) <> 'WBRelationshipState' "
                "WITH r, count(r) AS _ DELETE r RETURN count(_) AS n",
                ids=list(char_ids)).single()
            return r["n"] if r else 0
    except Exception:
        return 0


def _create_phase_edge(cid_a: str, rel_type: str, cid_b: str,
                       properties: dict) -> bool:
    """Direct CREATE (no MERGE) of one WBCharacter→WBCharacter typed edge.

    Used for phase-run emission so each supersession-distinct run produces
    its own edge. Idempotency at the run level is guaranteed by the wipe
    step (`_clear_character_phase_edges`) at the start of each projection.
    """
    # SF-17 defense-in-depth: rel_type arrives via coerce_relationship_type
    # (already vocabulary-constrained) — whitelist anyway before the f-string.
    # Validated before the driver fetch so rejects log even when Neo4j is down.
    try:
        rel_type = safe_rel_type(rel_type, RELATIONSHIP_TYPES)
    except GraphGuardRejection:
        return False
    driver = get_neo4j_driver()
    if not driver:
        return False
    try:
        with driver.session() as session:
            session.run(
                "MATCH (a:WBCharacter {uid: $a}), (b:WBCharacter {uid: $b}) "
                f"CREATE (a)-[r:{rel_type}]->(b) "
                "SET r += $props, "
                "    r.first_seen = datetime(), "
                "    r.transaction_at = "
                "        CASE WHEN $props.transaction_at IS NULL THEN datetime() "
                "             ELSE datetime($props.transaction_at) END",
                a=cid_a, b=cid_b, props=properties)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Convenience report
# ---------------------------------------------------------------------------

def render_summary(counts: dict) -> str:
    if "error" in counts:
        return f"Projection failed: {counts['error']}"
    lines = [
        f"Run ID: {counts['run_id']}",
        f"Manuscript: {counts['manuscript_id']}",
        f"Characters written:           {counts['characters_written']}",
        f"Relationship edges:           {counts['relationship_edges_written']}",
        f"Power-shift events:           {counts['power_shift_events_written']}",
        f"Trajectory snapshots:         {counts['trajectory_events_written']}",
        f"PARTICIPATE_IN edges:         {counts['participate_in_edges_written']}",
        f"WBRelationshipState edges:    {counts['state_edges_written']}",
    ]
    return "\n".join(lines)
