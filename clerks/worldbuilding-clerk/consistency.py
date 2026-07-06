"""Consistency checking — Cypher queries against the Neo4j world graph."""
from __future__ import annotations

import time
from world_knowledge import run_consistency_query


# ---------------------------------------------------------------------------
# Consistency check queries
# ---------------------------------------------------------------------------

# Per-author/per-manuscript segregation (Phase 1 Task 3 sub-step 4 finding,
# 2026-05-01): all consistency queries filter on `manuscript_id` so findings
# never pool across coexisting manuscripts in the WB graph (T-4.2.7 stamps
# manuscript_id on every WB* node). Without this filter, a same-named entity
# in two manuscripts could trigger a cross-manuscript false positive.
CHECKS = {
    "travel_time_contradiction": {
        "description": "Same route with different travel times",
        "severity": "medium",
        "query": """
            MATCH (a:WBLocation)-[r1:ROUTE_TO]->(b:WBLocation),
                  (a)-[r2:ROUTE_TO]->(b)
            WHERE r1 <> r2 AND r1.travel_time <> r2.travel_time
                  AND coalesce(r1.method, 'default') = coalesce(r2.method, 'default')
                  AND a.manuscript_id = $mid AND b.manuscript_id = $mid
            RETURN a.name AS from_loc, b.name AS to_loc,
                   r1.travel_time AS time_1, r1.source_chapter AS ch_1,
                   r2.travel_time AS time_2, r2.source_chapter AS ch_2
        """,
    },
    "timeline_contradiction": {
        "description": "Cyclic temporal ordering (A before B and B before A)",
        "severity": "high",
        "query": """
            MATCH (e1:WBEvent)-[:BEFORE]->(e2:WBEvent)-[:BEFORE]->(e1)
            WHERE id(e1) < id(e2)
                  AND e1.manuscript_id = $mid AND e2.manuscript_id = $mid
            RETURN e1.name AS event_1, e1.chapter AS ch_1,
                   e2.name AS event_2, e2.chapter AS ch_2
        """,
    },
    "rule_violations": {
        "description": "Events that violate established world rules",
        "severity": "high",
        "query": """
            MATCH (r:WBRule)-[:VIOLATED_BY]->(e:WBEvent)
            WHERE r.manuscript_id = $mid AND e.manuscript_id = $mid
            RETURN r.statement AS rule, r.domain AS domain,
                   e.name AS violating_event, e.chapter AS chapter
        """,
    },
}


def run_all_checks(manuscript_id: str) -> dict:
    """Run all consistency checks. Returns consistency.json structure."""
    findings = []
    checks_run = 0
    checks_passed = 0

    for check_name, check in CHECKS.items():
        results = run_consistency_query(check_name, check["query"],
                                        params={"mid": manuscript_id})
        checks_run += 1

        if results:
            for r in results:
                findings.append({
                    "check": check_name,
                    "description": check["description"],
                    "severity": check["severity"],
                    "details": r,
                })
        else:
            checks_passed += 1

    # Count entities for summary (T-4.2.7: scoped by manuscript_id)
    from world_knowledge import get_world_summary
    summary = get_world_summary(manuscript_id)
    entity_counts = {k: len(v) for k, v in summary.items()} if summary else {}

    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks_run": checks_run,
        "checks_passed": checks_passed,
        "total_findings": len(findings),
        "entity_counts": entity_counts,
        "findings": findings,
    }
