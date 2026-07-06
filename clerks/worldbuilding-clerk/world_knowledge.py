"""Shared world knowledge interface — Neo4j + wiki + lorebook.

This module is the single access point for reading and writing world data.
Both the Worldbuilding Clerk (#10) and the future World Inventor Clerk (#85)
import this module. Neither owns the data; both contribute.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

from events import EventStore
from schema import RELATIONSHIP_TYPES

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from graph_guard import (  # noqa: E402
    GraphGuardRejection, require_manuscript_scope, safe_label, safe_rel_type,
)

# Labels this module is allowed to interpolate into Cypher (SF-17 whitelist).
# Canonical set = SCHEMA_CYPHER below; extras = the projector's multi-labels.
# NOTE: callers pass bare names ("Event"); WB-prefixing happens here.
WB_NODE_LABELS = frozenset({
    "WBLocation", "WBFaction", "WBEvent", "WBRule", "WBCulture",
    "WBConcept", "WBItem", "WBOffice", "WBCharacter",
})
WB_EXTRA_LABELS = frozenset({"WBPowerShift", "WBTrajectorySnapshot"})

# Load shared credentials (stdlib-only — no python-dotenv dependency)
_creds_path = Path.home() / ".config" / "openclaw" / "credentials.env"
if _creds_path.exists():
    for _line in _creds_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

# Suppress Neo4j driver deprecation warnings (GqlStatusObject etc.)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="neo4j")
warnings.filterwarnings("ignore", message=".*GqlStatusObject.*")
warnings.filterwarnings("ignore", message=".*notification.*", module="neo4j")

# ---------------------------------------------------------------------------
# Neo4j connection
# ---------------------------------------------------------------------------

_neo4j_driver = None
_neo4j_checked = False


def get_neo4j_driver():
    global _neo4j_driver, _neo4j_checked
    if _neo4j_checked:
        return _neo4j_driver
    _neo4j_checked = True
    try:
        import neo4j
        _neo4j_driver = neo4j.GraphDatabase.driver(
            "bolt://localhost:7687", auth=("neo4j", os.getenv("NEO4J_PASSWORD")))
        _neo4j_driver.verify_connectivity()
    except Exception as e:
        import sys
        print(f"  Warning: Neo4j unavailable: {e}", file=sys.stderr)
        _neo4j_driver = None
    return _neo4j_driver


def neo4j_available() -> bool:
    return get_neo4j_driver() is not None


# ---------------------------------------------------------------------------
# Neo4j schema initialization
# ---------------------------------------------------------------------------

SCHEMA_CYPHER = """
CREATE CONSTRAINT IF NOT EXISTS FOR (l:WBLocation) REQUIRE l.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (f:WBFaction) REQUIRE f.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (e:WBEvent) REQUIRE e.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (r:WBRule) REQUIRE r.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (cu:WBCulture) REQUIRE cu.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (co:WBConcept) REQUIRE co.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (i:WBItem) REQUIRE i.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (o:WBOffice) REQUIRE o.uid IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (c:WBCharacter) REQUIRE c.uid IS UNIQUE;
CREATE INDEX wb_event_narrative_status IF NOT EXISTS FOR (e:WBEvent) ON (e.narrative_status);
"""


def init_neo4j_schema():
    """Create constraints and indexes for worldbuilding nodes."""
    driver = get_neo4j_driver()
    if not driver:
        return False
    try:
        with driver.session() as session:
            for stmt in SCHEMA_CYPHER.strip().split(";"):
                stmt = stmt.strip()
                if stmt:
                    session.run(stmt)
        return True
    except Exception as e:
        import sys
        print(f"  Warning: Schema init failed: {e}", file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# Neo4j write operations
# ---------------------------------------------------------------------------

def upsert_entity(label: str, uid: str, properties: dict,
                  extra_labels: list[str] | None = None) -> bool:
    """Create or update a worldbuilding entity in Neo4j.

    Bitemporal stamps (T-4.2.6.B Phase B):
    - `valid_chapter_start` / `valid_chapter_end` set on CREATE; protected
      on MATCH (a node's first-appearance interval doesn't drift on replay).
    - `transaction_run_id` / `transaction_at` set on CREATE and refreshed on
      MATCH when a non-null run_id is supplied. Pre-bitemporal callers that
      omit these from `properties` leave the stamps untouched on match.

    `extra_labels` lets the projector multi-label nodes (e.g.,
    WBEvent + WBPowerShift). Each label in the list is prefixed with `WB`
    if not already.
    """
    # Prefix labels to avoid collision with Plot Clerk nodes.
    # SF-17: `label` can be LLM-derived (e.g. World Inventor state updates) —
    # whitelist before any f-string interpolation; reject = skip the write.
    # Validated before the driver fetch so rejects log even when Neo4j is down.
    try:
        neo_label = safe_label(f"WB{label}", WB_NODE_LABELS)
    except GraphGuardRejection:
        return False
    driver = get_neo4j_driver()
    if not driver:
        return False
    props = {k: v for k, v in properties.items() if v is not None}
    # Pull bitemporal stamps out of generic props for ON CREATE / ON MATCH split.
    valid_start = props.pop("valid_chapter_start", None)
    valid_end = props.pop("valid_chapter_end", None)
    txn_run_id = props.pop("transaction_run_id", None)
    txn_at = props.pop("transaction_at", None)
    # Build optional secondary labels clause (whitelisted, SF-17)
    label_set = ""
    if extra_labels:
        for el in extra_labels:
            full = el if el.startswith("WB") else f"WB{el}"
            try:
                label_set += f", n:{safe_label(full, WB_EXTRA_LABELS)}"
            except GraphGuardRejection:
                return False
    try:
        with driver.session() as session:
            session.run(
                f"MERGE (n:{neo_label} {{uid: $uid}}) "
                f"ON CREATE SET n += $props{label_set}, "
                f"             n.valid_chapter_start = $valid_start, "
                f"             n.valid_chapter_end = $valid_end, "
                f"             n.transaction_run_id = $txn_run_id, "
                f"             n.transaction_at = "
                f"                 CASE WHEN $txn_at IS NULL THEN datetime() "
                f"                      ELSE datetime($txn_at) END "
                f"ON MATCH SET n += $props{label_set}, "
                f"            n.transaction_run_id = "
                f"                 CASE WHEN $txn_run_id IS NULL THEN n.transaction_run_id "
                f"                      ELSE $txn_run_id END, "
                f"            n.transaction_at = "
                f"                 CASE WHEN $txn_run_id IS NULL THEN n.transaction_at "
                f"                      WHEN $txn_at IS NULL THEN datetime() "
                f"                      ELSE datetime($txn_at) END",
                uid=uid, props=props,
                valid_start=valid_start, valid_end=valid_end,
                txn_run_id=txn_run_id, txn_at=txn_at)
        return True
    except Exception as e:
        print(f"  Warning: upsert_entity({neo_label}, {uid}) failed: {e}",
              file=sys.stderr)
        return False


def create_relationship(from_label: str, from_uid: str,
                        rel_type: str,
                        to_label: str, to_uid: str,
                        properties: dict | None = None) -> bool:
    """Create or update a worldbuilding relationship.

    Property semantics (T-4.2.6.A.1 follow-up, 2026-04-30):
    - `evidence` (str) and `source_chapter` (int) are aggregated into
      `evidences` and `source_chapters` arrays — duplicate values are
      deduplicated, so replays are idempotent. Preserves chapter-level
      provenance across cached re-replays (was being overwritten in prior
      MERGE-with-`r += $props` semantics).
    - All other properties (e.g., `travel_time`, `method` for ROUTE_TO)
      continue to overwrite on match — they describe the edge itself,
      not its origin.
    - `first_seen` is set on create; `last_seen` is updated on match.

    Bitemporal stamps (T-4.2.6.B Phase B, 2026-04-30):
    - `valid_chapter_start` / `valid_chapter_end` are set ON CREATE and
      protected on MATCH (supersession is modeled as a NEW edge with a
      new validity interval, not as mutation of the existing edge).
    - `transaction_run_id` / `transaction_at` are refreshed on every match
      so they reflect the latest extraction run that touched the edge.
    - Pass these fields through `properties` to opt in. Edges from the
      legacy extraction pipeline (no bitemporal stamps in props) are
      backfilled by `backfill_bitemporal_stamps()`.
    """
    # SF-17: labels + rel_type reach this function from LLM extraction output
    # (live or cached chapter_*_rels.json) — whitelist before interpolation.
    # Validated before the driver fetch so rejects log even when Neo4j is down.
    try:
        from_l = safe_label(f"WB{from_label}", WB_NODE_LABELS)
        to_l = safe_label(f"WB{to_label}", WB_NODE_LABELS)
        rel_type = safe_rel_type(rel_type, RELATIONSHIP_TYPES)
    except GraphGuardRejection:
        return False
    driver = get_neo4j_driver()
    if not driver:
        return False
    # Separate provenance fields from descriptive props.
    props = dict(properties) if properties else {}
    evidence = props.pop("evidence", None)
    source_chapter = props.pop("source_chapter", None)
    new_evidences = [evidence] if evidence else []
    new_chapters = [source_chapter] if source_chapter is not None else []
    # Bitemporal stamps are protected from MATCH-overwrite (valid_chapter_*)
    # or refreshed on MATCH (transaction_*); pull them out of $props so the
    # generic `r += $props` doesn't reapply them with stale values.
    valid_start = props.pop("valid_chapter_start", None)
    valid_end = props.pop("valid_chapter_end", None)
    txn_run_id = props.pop("transaction_run_id", None)
    txn_at = props.pop("transaction_at", None)
    try:
        with driver.session() as session:
            session.run(
                f"MATCH (a:{from_l} {{uid: $from_uid}}), (b:{to_l} {{uid: $to_uid}}) "
                f"MERGE (a)-[r:{rel_type}]->(b) "
                f"ON CREATE SET r += $props, r.first_seen = datetime(), "
                f"             r.evidences = $new_evidences, "
                f"             r.source_chapters = $new_chapters, "
                f"             r.valid_chapter_start = $valid_start, "
                f"             r.valid_chapter_end = $valid_end, "
                f"             r.transaction_run_id = $txn_run_id, "
                f"             r.transaction_at = "
                f"                 CASE WHEN $txn_at IS NULL THEN datetime() "
                f"                      ELSE datetime($txn_at) END "
                f"ON MATCH SET r += $props, r.last_seen = datetime(), "
                f"            r.evidences = coalesce(r.evidences, []) + "
                f"                [x IN $new_evidences WHERE NOT x IN coalesce(r.evidences, [])], "
                f"            r.source_chapters = coalesce(r.source_chapters, []) + "
                f"                [x IN $new_chapters WHERE NOT x IN coalesce(r.source_chapters, [])], "
                f"            r.transaction_run_id = "
                f"                 CASE WHEN $txn_run_id IS NULL THEN r.transaction_run_id "
                f"                      ELSE $txn_run_id END, "
                f"            r.transaction_at = "
                f"                 CASE WHEN $txn_run_id IS NULL THEN r.transaction_at "
                f"                      WHEN $txn_at IS NULL THEN datetime() "
                f"                      ELSE datetime($txn_at) END",
                from_uid=from_uid, to_uid=to_uid, props=props,
                new_evidences=new_evidences, new_chapters=new_chapters,
                valid_start=valid_start, valid_end=valid_end,
                txn_run_id=txn_run_id, txn_at=txn_at)
        return True
    except Exception as e:
        print(f"  Warning: create_relationship({from_l})-[{rel_type}]->"
              f"({to_l}) failed: {e}", file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# Neo4j read operations
# ---------------------------------------------------------------------------

def get_world_summary(manuscript_id: str) -> dict:
    """Get a summary of the world model from Neo4j for LLM context injection.

    Scoped by `manuscript_id` (T-4.2.7, 2026-04-30): returns only WB nodes
    stamped with the given manuscript_id, preventing cross-manuscript prompt
    pollution when multiple manuscripts coexist in the graph. Pre-Phase-B
    nodes were backfilled by `scripts/backfill_manuscript_id.py`.
    """
    if not manuscript_id:
        raise ValueError("get_world_summary requires a non-empty manuscript_id")
    driver = get_neo4j_driver()
    if not driver:
        return {}
    try:
        summary = {}
        with driver.session() as session:
            for label in ["WBLocation", "WBFaction", "WBEvent", "WBRule",
                          "WBCulture", "WBConcept", "WBItem", "WBOffice"]:
                result = session.run(
                    f"MATCH (n:{label}) WHERE n.manuscript_id = $mid "
                    f"RETURN n.name AS name, n.uid AS uid",
                    mid=manuscript_id)
                items = [{"name": r["name"], "uid": r["uid"]} for r in result]
                short_label = label.replace("WB", "").lower()
                summary[short_label] = items
        return summary
    except Exception:
        return {}


def get_world_model_context(manuscript_id: str, max_chars: int = 2000) -> str:
    """Generate a compact text summary of the world model for LLM prompts.

    Scoped by `manuscript_id` (T-4.2.7, 2026-04-30) — see `get_world_summary`.
    """
    if not manuscript_id:
        raise ValueError("get_world_model_context requires a non-empty manuscript_id")
    summary = get_world_summary(manuscript_id)
    if not summary:
        return ""
    lines = []
    for category, items in summary.items():
        if items:
            names = ", ".join(i["name"] for i in items[:15])
            lines.append(f"{category.upper()}: [{names}]")
    text = "\n".join(lines)
    return text[:max_chars]


def get_relationship_counts(manuscript_id: str | None = None) -> dict[str, int]:
    """Get counts of WB-domain relationships by type from Neo4j.

    Filters to relationships where at least one endpoint is a WB* node so
    plot/theme clerk relationship types (HAS_STAGE etc.) don't bleed in.

    F27 fix (2026-05-02): when `manuscript_id` is given, also requires
    that the matched endpoint(s) carry that manuscript_id. Prior to this
    fix the function returned a global count across all manuscripts, which
    `worldbuilding_clerk` then stamped into per-manuscript `world_model.json`
    files — inflating a 466-rel one manuscript total to a 7,861 cross-manuscript
    total. Existing call sites pass `mid` to scope correctly. Callers
    without a manuscript context (none in-tree at fix time) still get the
    legacy global behavior via `manuscript_id=None`.
    """
    driver = get_neo4j_driver()
    if not driver:
        return {}
    try:
        with driver.session() as session:
            if manuscript_id:
                cypher = (
                    "MATCH (a)-[r]->(b) "
                    "WHERE type(r) <> 'RELATED_TO' "
                    "AND ((any(l IN labels(a) WHERE l STARTS WITH 'WB') "
                    "      AND a.manuscript_id = $mid) "
                    "  OR (any(l IN labels(b) WHERE l STARTS WITH 'WB') "
                    "      AND b.manuscript_id = $mid)) "
                    "RETURN type(r) AS rel_type, count(r) AS cnt "
                    "ORDER BY cnt DESC")
                result = session.run(cypher, mid=manuscript_id)
            else:
                result = session.run(
                    "MATCH (a)-[r]->(b) "
                    "WHERE type(r) <> 'RELATED_TO' "
                    "AND (any(l IN labels(a) WHERE l STARTS WITH 'WB') "
                    "  OR any(l IN labels(b) WHERE l STARTS WITH 'WB')) "
                    "RETURN type(r) AS rel_type, count(r) AS cnt "
                    "ORDER BY cnt DESC")
            return {r["rel_type"]: r["cnt"] for r in result}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Relationship audit + heal (T-4.2.6.A.1, 2026-04-30)
# ---------------------------------------------------------------------------

def _load_cached_rel_keys(per_chapter_dir: Path,
                           valid_uids: set[str]) -> tuple[set, dict, dict]:
    """Walk per_chapter/chapter_*_rels.json files and compute the canonical
    set of unique (from_label, from_uid, rel_type, to_label, to_uid) keys.

    Returns:
        unique_keys: set of canonical key tuples (post-MERGE-dedup)
        excess_by_type: dict[rel_type, int] — duplicate-call excess across chapters
        prop_variation_by_key: dict[key, int] — number of distinct properties payloads per key
    """
    import glob
    from collections import Counter
    keys = []
    payloads_by_key: dict = {}
    for rel_path in sorted(per_chapter_dir.glob("chapter_*_rels.json")):
        data = json.loads(rel_path.read_text())
        for r in data.get("relationships", []) or []:
            if r.get("from_uid") not in valid_uids or r.get("to_uid") not in valid_uids:
                continue
            key = (r["from_label"], r["from_uid"], r["rel_type"],
                   r["to_label"], r["to_uid"])
            keys.append(key)
            payload = json.dumps(r.get("properties") or {}, sort_keys=True)
            payloads_by_key.setdefault(key, set()).add(payload)
    counter = Counter(keys)
    excess_by_type: dict = {}
    for k, c in counter.items():
        if c > 1:
            excess_by_type[k[2]] = excess_by_type.get(k[2], 0) + (c - 1)
    prop_variation = {k: len(v) for k, v in payloads_by_key.items() if len(v) > 1}
    return set(counter), excess_by_type, prop_variation


def _live_rel_keys_scoped(valid_uids: set[str]) -> set:
    """Return the set of (from_label, from_uid, rel_type, to_label, to_uid)
    keys for live WB-scoped relationships whose endpoints are both in valid_uids."""
    driver = get_neo4j_driver()
    if not driver:
        return set()
    try:
        with driver.session() as session:
            result = session.run(
                "MATCH (a)-[r]->(b) "
                "WHERE a.uid IN $uids AND b.uid IN $uids "
                "  AND type(r) <> 'RELATED_TO' "
                "  AND any(l IN labels(a) WHERE l STARTS WITH 'WB') "
                "  AND any(l IN labels(b) WHERE l STARTS WITH 'WB') "
                "RETURN labels(a)[0] AS from_label, a.uid AS from_uid, "
                "       type(r) AS rel_type, "
                "       labels(b)[0] AS to_label, b.uid AS to_uid",
                uids=list(valid_uids))
            return {(row["from_label"].replace("WB", "", 1),
                     row["from_uid"],
                     row["rel_type"],
                     row["to_label"].replace("WB", "", 1),
                     row["to_uid"]) for row in result}
    except Exception as e:
        import sys
        print(f"  Warning: live rel query failed: {e}", file=sys.stderr)
        return set()


def audit_relationships(per_chapter_dir: Path, valid_uids: set[str]) -> dict:
    """Read-only relationship-graph audit.

    Compares the canonical key set derived from cached chapter_*_rels.json
    files against the live Neo4j WB graph (scoped to valid_uids endpoints).
    Returns counts + diffs for triage.
    """
    cache_keys, excess_by_type, prop_variation = _load_cached_rel_keys(
        per_chapter_dir, valid_uids)
    live_keys = _live_rel_keys_scoped(valid_uids)
    cache_only = cache_keys - live_keys
    live_only = live_keys - cache_keys
    return {
        "cache_unique_keys": len(cache_keys),
        "live_keys_scoped": len(live_keys),
        "cache_only": sorted(cache_only)[:20],
        "cache_only_count": len(cache_only),
        "live_only": sorted(live_keys - cache_keys)[:20],
        "live_only_count": len(live_only),
        "duplicate_call_excess_by_type": dict(sorted(excess_by_type.items())),
        "duplicate_call_excess_total": sum(excess_by_type.values()),
        "keys_with_property_variation": len(prop_variation),
    }


def heal_stale_relationships(per_chapter_dir: Path,
                              valid_uids: set[str]) -> dict:
    """Delete live WB relationships whose key is not in the cached canonical set.

    Returns count of edges deleted by type. Endpoints must both be in valid_uids
    (we don't touch edges with orphan endpoints — that's purge_orphan_neo4j_nodes'
    responsibility).
    """
    cache_keys, _, _ = _load_cached_rel_keys(per_chapter_dir, valid_uids)
    live_keys = _live_rel_keys_scoped(valid_uids)
    stale = live_keys - cache_keys
    if not stale:
        return {"deleted_by_type": {}, "total_deleted": 0}

    driver = get_neo4j_driver()
    if not driver:
        return {"deleted_by_type": {}, "total_deleted": 0, "error": "no driver"}

    deleted_by_type: dict = {}
    try:
        with driver.session() as session:
            for from_label, from_uid, rel_type, to_label, to_uid in stale:
                # SF-17: key parts originate outside this process — whitelist
                # before interpolation; reject = skip this edge, keep healing.
                try:
                    from_l = safe_label(f"WB{from_label}", WB_NODE_LABELS)
                    to_l = safe_label(f"WB{to_label}", WB_NODE_LABELS)
                    rel_type = safe_rel_type(rel_type, RELATIONSHIP_TYPES)
                except GraphGuardRejection:
                    continue
                session.run(
                    f"MATCH (a:{from_l} {{uid: $from_uid}})-[r:{rel_type}]->"
                    f"(b:{to_l} {{uid: $to_uid}}) DELETE r",
                    from_uid=from_uid, to_uid=to_uid)
                deleted_by_type[rel_type] = deleted_by_type.get(rel_type, 0) + 1
        return {"deleted_by_type": deleted_by_type,
                "total_deleted": sum(deleted_by_type.values())}
    except Exception as e:
        import sys
        print(f"  Warning: heal failed: {e}", file=sys.stderr)
        return {"deleted_by_type": deleted_by_type,
                "total_deleted": sum(deleted_by_type.values()),
                "error": str(e)}


# ---------------------------------------------------------------------------
# Bitemporal stamps — T-4.2.6.B Phase B (2026-04-30)
# ---------------------------------------------------------------------------

def backfill_bitemporal_stamps(run_id: str) -> dict:
    """Retrofit valid_chapter_start/end + transaction_run_id/at onto WB nodes
    and edges that pre-date the bitemporal write path.

    For edges: `valid_chapter_start = min(source_chapters)` when the array
    is populated; falls back to 1 (chapter-1 conservative) when neither
    `source_chapters` nor `source_chapter` is set. `valid_chapter_end` is
    left NULL (open interval — current).

    For nodes: same `source_chapters` lookup, falling back to NULL
    `valid_chapter_start` when no provenance is available.

    Idempotent — only touches rows where `transaction_run_id IS NULL`.
    """
    driver = get_neo4j_driver()
    if not driver:
        return {"edges_backfilled": 0, "nodes_backfilled": 0, "error": "no driver"}
    edges_n = 0
    nodes_n = 0
    try:
        with driver.session() as session:
            edge_result = session.run(
                "MATCH (a)-[r]->(b) "
                "WHERE r.transaction_run_id IS NULL "
                "  AND any(la IN labels(a) WHERE la STARTS WITH 'WB') "
                "  AND any(lb IN labels(b) WHERE lb STARTS WITH 'WB') "
                "  AND type(r) <> 'RELATED_TO' "
                "WITH r, "
                "     CASE WHEN r.source_chapters IS NOT NULL "
                "               AND size(r.source_chapters) > 0 "
                "          THEN reduce(m = head(r.source_chapters), "
                "                      x IN tail(r.source_chapters) | "
                "                      CASE WHEN x < m THEN x ELSE m END) "
                "          WHEN r.source_chapter IS NOT NULL THEN r.source_chapter "
                "          ELSE 1 END AS vstart "
                "SET r.valid_chapter_start = vstart, "
                "    r.valid_chapter_end = null, "
                "    r.transaction_run_id = $rid, "
                "    r.transaction_at = datetime() "
                "RETURN count(r) AS n",
                rid=run_id).single()
            edges_n = edge_result["n"] if edge_result else 0

            node_result = session.run(
                "MATCH (n) "
                "WHERE n.transaction_run_id IS NULL "
                "  AND any(l IN labels(n) WHERE l STARTS WITH 'WB') "
                "WITH n, "
                "     CASE WHEN n.source_chapters IS NOT NULL "
                "               AND size(n.source_chapters) > 0 "
                "          THEN reduce(m = head(n.source_chapters), "
                "                      x IN tail(n.source_chapters) | "
                "                      CASE WHEN x < m THEN x ELSE m END) "
                "          ELSE null END AS vstart "
                "SET n.valid_chapter_start = vstart, "
                "    n.valid_chapter_end = null, "
                "    n.transaction_run_id = $rid, "
                "    n.transaction_at = datetime() "
                "RETURN count(n) AS n",
                rid=run_id).single()
            nodes_n = node_result["n"] if node_result else 0
        return {"edges_backfilled": edges_n, "nodes_backfilled": nodes_n,
                "run_id": run_id}
    except Exception as e:
        import sys
        print(f"  Warning: bitemporal backfill failed: {e}", file=sys.stderr)
        return {"edges_backfilled": edges_n, "nodes_backfilled": nodes_n,
                "error": str(e)}


def audit_bitemporal(detail_limit: int = 10) -> dict:
    """Read-only check that all WB-scoped nodes + edges carry bitemporal stamps.

    Returns counts of missing stamps + sample identifiers for triage.
    """
    driver = get_neo4j_driver()
    if not driver:
        return {"error": "no driver"}
    report: dict = {}
    try:
        with driver.session() as session:
            # Edges
            r1 = session.run(
                "MATCH (a)-[r]->(b) "
                "WHERE any(la IN labels(a) WHERE la STARTS WITH 'WB') "
                "  AND any(lb IN labels(b) WHERE lb STARTS WITH 'WB') "
                "  AND type(r) <> 'RELATED_TO' "
                "RETURN count(r) AS total, "
                "       sum(CASE WHEN r.valid_chapter_start IS NULL THEN 1 ELSE 0 END) AS no_valid_start, "
                "       sum(CASE WHEN r.transaction_run_id IS NULL THEN 1 ELSE 0 END) AS no_txn_run "
                ).single()
            report["edges_total"] = r1["total"]
            report["edges_missing_valid_start"] = r1["no_valid_start"]
            report["edges_missing_transaction_run_id"] = r1["no_txn_run"]

            # Nodes
            r2 = session.run(
                "MATCH (n) "
                "WHERE any(l IN labels(n) WHERE l STARTS WITH 'WB') "
                "RETURN count(n) AS total, "
                "       sum(CASE WHEN n.valid_chapter_start IS NULL THEN 1 ELSE 0 END) AS no_valid_start, "
                "       sum(CASE WHEN n.transaction_run_id IS NULL THEN 1 ELSE 0 END) AS no_txn_run "
                ).single()
            report["nodes_total"] = r2["total"]
            report["nodes_missing_valid_start"] = r2["no_valid_start"]
            report["nodes_missing_transaction_run_id"] = r2["no_txn_run"]

            # Sample of run_ids in use (helps spot the backfill stamp + projector stamps)
            r3 = session.run(
                "MATCH (a)-[r]->(b) "
                "WHERE any(la IN labels(a) WHERE la STARTS WITH 'WB') "
                "  AND any(lb IN labels(b) WHERE lb STARTS WITH 'WB') "
                "  AND r.transaction_run_id IS NOT NULL "
                "RETURN r.transaction_run_id AS run_id, count(r) AS cnt "
                "ORDER BY cnt DESC LIMIT $lim",
                lim=detail_limit)
            report["edge_run_id_distribution"] = {
                row["run_id"]: row["cnt"] for row in r3}
        report["passes"] = (report["edges_missing_valid_start"] == 0
                            and report["edges_missing_transaction_run_id"] == 0
                            and report["nodes_missing_transaction_run_id"] == 0)
        return report
    except Exception as e:
        import sys
        print(f"  Warning: bitemporal audit failed: {e}", file=sys.stderr)
        return {"error": str(e)}


def clear_wb_relationships(manuscript_id: str) -> int:
    """Delete WB-scoped relationships (both endpoints labeled WB*) belonging
    to ONE manuscript (SF-15 — was unscoped: cleared every manuscript's edges).

    Used by audit --rebuild before replaying cached rel files. Does NOT touch
    nodes, non-WB edges, or other manuscripts' edges.
    """
    require_manuscript_scope(manuscript_id)
    driver = get_neo4j_driver()
    if not driver:
        return 0
    try:
        with driver.session() as session:
            result = session.run(
                "MATCH (a)-[r]->(b) "
                "WHERE any(la IN labels(a) WHERE la STARTS WITH 'WB') "
                "  AND any(lb IN labels(b) WHERE lb STARTS WITH 'WB') "
                "  AND a.manuscript_id = $mid AND b.manuscript_id = $mid "
                "  AND type(r) <> 'RELATED_TO' "
                "WITH r, count(r) AS _ DELETE r RETURN count(_) AS n",
                mid=manuscript_id).single()
            return result["n"] if result else 0
    except Exception as e:
        import sys
        print(f"  Warning: clear failed: {e}", file=sys.stderr)
        return 0


def purge_orphan_neo4j_nodes(current_uids: set[str],
                             manuscript_id: str) -> dict:
    """Delete WB* nodes of ONE manuscript whose uid is not in the current set
    (SF-15 — was unscoped: purged every manuscript's orphans at once).

    Nodes without a manuscript_id stamp are never matched (conservative —
    `scripts/backfill_manuscript_id.py` is the stamping path). Returns counts
    of nodes deleted by label; DETACH DELETE drops attached relationships.
    """
    require_manuscript_scope(manuscript_id)
    driver = get_neo4j_driver()
    if not driver:
        return {"deleted_by_label": {}, "total_deleted": 0}
    deleted_by_label: dict[str, int] = {}
    try:
        with driver.session() as session:
            # First count what we're about to delete, by label
            count_result = session.run(
                "MATCH (n) "
                "WHERE any(l IN labels(n) WHERE l STARTS WITH 'WB') "
                "AND n.manuscript_id = $mid "
                "AND NOT n.uid IN $uids "
                "RETURN labels(n)[0] AS label, count(n) AS cnt",
                uids=list(current_uids), mid=manuscript_id)
            for r in count_result:
                deleted_by_label[r["label"]] = r["cnt"]

            session.run(
                "MATCH (n) "
                "WHERE any(l IN labels(n) WHERE l STARTS WITH 'WB') "
                "AND n.manuscript_id = $mid "
                "AND NOT n.uid IN $uids "
                "DETACH DELETE n",
                uids=list(current_uids), mid=manuscript_id)
        return {
            "deleted_by_label": deleted_by_label,
            "total_deleted": sum(deleted_by_label.values()),
        }
    except Exception as e:
        import sys
        print(f"  Warning: Neo4j purge failed: {e}", file=sys.stderr)
        return {"deleted_by_label": {}, "total_deleted": 0, "error": str(e)}


def purge_orphan_wiki_pages(current_uids: set[str], wiki_root: Path,
                            manuscript_id: str) -> dict:
    """Delete THIS manuscript's wiki pages whose neo4j_uid is not in the
    current set (SF-15 / T-4.2.11 — was unscoped: one manuscript's purge
    deleted every manuscript's pages; root cause of the dorian
    wiki-pollution cleanup).

    Walks wiki_root/worldbuilding/<Type>/*.md, parses YAML frontmatter.
    Pages with no neo4j_uid are presumed hand-authored and skipped. Pages
    with a neo4j_uid but no manuscript_id stamp pre-date the stamping path
    and are skipped conservatively (counted as skipped_unstamped) — they
    get stamped on the next build's re-projection.
    """
    import yaml
    require_manuscript_scope(manuscript_id)
    wb_dir = wiki_root / "worldbuilding"
    if not wb_dir.exists():
        return {"deleted_by_type": {}, "total_deleted": 0,
                "skipped_no_uid": 0, "skipped_unstamped": 0,
                "skipped_other_manuscript": 0}

    deleted_by_type: dict[str, int] = {}
    skipped_no_uid = 0
    skipped_unstamped = 0
    skipped_other_manuscript = 0
    for type_dir in wb_dir.iterdir():
        if not type_dir.is_dir():
            continue
        for page in type_dir.glob("*.md"):
            text = page.read_text()
            if not text.startswith("---\n"):
                skipped_no_uid += 1
                continue
            end = text.find("\n---\n", 4)
            if end == -1:
                skipped_no_uid += 1
                continue
            try:
                fm = yaml.safe_load(text[4:end]) or {}
            except yaml.YAMLError:
                skipped_no_uid += 1
                continue
            uid = fm.get("neo4j_uid")
            if not uid:
                skipped_no_uid += 1
                continue
            page_mid = fm.get("manuscript_id")
            if not page_mid:
                skipped_unstamped += 1
                continue
            if page_mid != manuscript_id:
                skipped_other_manuscript += 1
                continue
            if uid not in current_uids:
                page.unlink()
                deleted_by_type[type_dir.name] = deleted_by_type.get(type_dir.name, 0) + 1

    return {
        "deleted_by_type": deleted_by_type,
        "total_deleted": sum(deleted_by_type.values()),
        "skipped_no_uid": skipped_no_uid,
        "skipped_unstamped": skipped_unstamped,
        "skipped_other_manuscript": skipped_other_manuscript,
    }


def run_consistency_query(query_name: str, query: str,
                          params: dict | None = None) -> list[dict]:
    """Run a Cypher consistency check query."""
    driver = get_neo4j_driver()
    if not driver:
        return []
    try:
        with driver.session() as session:
            result = session.run(query, **(params or {}))
            return [dict(r) for r in result]
    except Exception as e:
        import sys
        print(f"  Consistency query '{query_name}' failed: {e}", file=sys.stderr)
        return []


# ---------------------------------------------------------------------------
# Wiki projection
# ---------------------------------------------------------------------------

AUTO_START = "<!-- AUTO-START: Machine-generated. Do not edit above this line -->"
AUTO_END = "<!-- AUTO-END -->"

_MAX_FILENAME_STEM = 120  # keep "{stem}.md" well under the 255-byte filesystem limit


def _safe_page_stem(uid: str) -> str:
    """Filesystem-safe filename stem for a wiki page.

    A mis-extracted entity uid can be a run-on sentence (: a ~280-char
    'Faction' uid → OSError 36 crashed the whole worldbuilding stage here). The
    FULL uid is preserved in the page's `neo4j_uid` frontmatter — which is what
    purge_orphan_wiki_pages matches on — so truncating only the on-disk filename
    with a stable hash suffix is safe and collision-resistant. Short uids are
    returned unchanged (byte-identical filenames, no churn on existing pages)."""
    if len(uid) <= _MAX_FILENAME_STEM:
        return uid
    import hashlib
    digest = hashlib.sha1(uid.encode("utf-8")).hexdigest()[:8]
    return f"{uid[:_MAX_FILENAME_STEM]}_{digest}"


def project_wiki_page(entity: dict, wiki_root: Path,
                      manuscript_id: str | None = None) -> Path:
    """Generate or update a wiki page from a world entity.

    `manuscript_id` is stamped into the frontmatter so purge_orphan_wiki_pages
    can scope deletions per manuscript (SF-15 / T-4.2.11).
    """
    import yaml

    entity_type = entity.get("type", "unknown")
    uid = entity.get("uid", "unnamed")
    page_dir = wiki_root / "worldbuilding" / entity_type
    page_dir.mkdir(parents=True, exist_ok=True)
    page_path = page_dir / f"{_safe_page_stem(uid)}.md"

    # Build frontmatter
    frontmatter = {
        "title": entity.get("name", uid),
        "type": entity_type,
        "category": "worldbuilding",
        "neo4j_uid": uid,
        "confidence": entity.get("confidence", "mentioned"),
        "sources": entity.get("source_chapters", []),
        "updated": time.strftime("%Y-%m-%d"),
    }
    if manuscript_id:
        frontmatter["manuscript_id"] = manuscript_id
    # Add type-specific fields
    for key in ("subtype", "culture", "within", "domain", "inspired_by",
                "naming_pattern", "statement", "leader"):
        if entity.get(key):
            frontmatter[key] = entity[key]

    # Build auto-generated body
    auto_body = entity.get("description", "")
    if entity.get("details"):
        auto_body += "\n\n" + "\n".join(f"- {d}" for d in entity["details"])

    # Preserve human content if page exists
    human_content = ""
    if page_path.exists():
        existing = page_path.read_text()
        end_idx = existing.find(AUTO_END)
        if end_idx != -1:
            human_content = existing[end_idx + len(AUTO_END):]

    # Write page
    fm_str = yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True)
    content = f"---\n{fm_str}---\n\n{AUTO_START}\n{auto_body}\n{AUTO_END}\n{human_content}"
    if not human_content.strip():
        content += "\n## Notes\n\n(Add your notes here — this section is preserved across syncs)\n"

    page_path.write_text(content)
    return page_path


# ---------------------------------------------------------------------------
# Lorebook projection
# ---------------------------------------------------------------------------

def generate_lorebook_entry(entity: dict) -> dict:
    """Generate a lorebook entry from a world entity."""
    name = entity.get("name", "")
    uid = entity.get("uid", "")
    entity_type = entity.get("type", "unknown")

    # Build keywords from name and aliases
    keywords = [name]
    if entity.get("aliases"):
        keywords.extend(entity["aliases"])

    # Build content from available data
    parts = [entity.get("description", "")]
    if entity.get("details"):
        parts.extend(entity["details"][:5])
    content = " ".join(p for p in parts if p)

    # Priority based on entity type and confidence
    base_priority = {
        "rule": 800, "culture": 700, "office": 650, "location": 600,
        "faction": 600, "concept": 500, "event": 400, "item": 300,
    }.get(entity_type, 500)

    confidence_bonus = {
        "established": 100, "mentioned": 50, "implied": 0, "uncertain": -100,
    }.get(entity.get("confidence", "mentioned"), 0)

    # Approximate token cost (4 chars per token)
    token_cost = max(1, len(content) // 4)

    return {
        "uid": uid,
        "display_name": name,
        "keywords": keywords,
        "text": content[:500],  # Cap at ~125 tokens
        "priority": min(1000, base_priority + confidence_bonus),
        "token_cost": token_cost,
        "enabled": True,
        "always_on": entity_type == "rule" and entity.get("confidence") == "established",
        "category": entity_type,
        "source_chapters": entity.get("source_chapters", []),
    }


def save_lorebook(entries: list[dict], output_path: Path) -> None:
    """Save lorebook entries to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_entries": len(entries),
        "entries": entries,
    }
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
