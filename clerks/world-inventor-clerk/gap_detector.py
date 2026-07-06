"""Gap detector — identifies missing world infrastructure.

Combines world graph analysis with reference graph queries to find
what a fictional world is missing. For example: "Your world has a
feudal kingdom but no religion, currency system, or legal code."

Uses deterministic graph queries, no LLM.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "worldbuilding-clerk")))
from world_knowledge import neo4j_available, get_neo4j_driver  # noqa: E402


# Expected relationships: if entity type X exists, type Y should too.
EXPECTED_INFRASTRUCTURE = {
    "Faction": [
        ("Location", "GOVERNS or LOCATED_AT",
         "has no associated location — where is it based?"),
        ("Culture", "BELONGS_TO_CULTURE",
         "has no cultural affiliation — what traditions shape it?"),
    ],
    "Location": [
        ("Faction", "GOVERNS (incoming)",
         "has no governing authority — who controls it?"),
    ],
    "Culture": [
        ("Location", "ORIGINATES_FROM",
         "has no homeland — where did it develop?"),
        ("Rule", "CONSTRAINS (incoming)",
         "has no governing rules — what social norms exist?"),
    ],
}

# Minimum entity counts for a "complete" world at different depths.
WORLD_COMPLETENESS = {
    "minimal": {
        "Location": 1, "Faction": 1, "Culture": 1, "Rule": 1,
    },
    "basic": {
        "Location": 3, "Faction": 2, "Culture": 2, "Rule": 3,
        "Event": 1, "Concept": 1,
    },
    "developed": {
        "Location": 8, "Faction": 4, "Culture": 3, "Rule": 8,
        "Event": 3, "Concept": 3, "Item": 1,
    },
}


def detect_gaps(depth: str = "basic") -> list[dict]:
    """Detect gaps in the world model.

    Returns a list of gap descriptions with severity.
    """
    if not neo4j_available():
        return []

    gaps = []
    driver = get_neo4j_driver()
    if not driver:
        return gaps

    # Check entity count thresholds
    thresholds = WORLD_COMPLETENESS.get(depth, WORLD_COMPLETENESS["basic"])
    with driver.session() as session:
        for entity_type, min_count in thresholds.items():
            label = f"WB{entity_type}"
            result = session.run(
                f"MATCH (n:{label}) RETURN count(n) AS cnt")
            count = result.single()["cnt"]
            if count < min_count:
                gaps.append({
                    "type": "missing_entity_type",
                    "description": (
                        f"World has {count} {entity_type}(s) but a {depth} "
                        f"world typically needs at least {min_count}"),
                    "entity_type": entity_type,
                    "severity": "high" if count == 0 else "medium",
                    "current": count,
                    "expected": min_count,
                })

    # Check for disconnected entities (no relationships at all)
    with driver.session() as session:
        result = session.run(
            "MATCH (n) "
            "WHERE any(lbl IN labels(n) WHERE lbl STARTS WITH 'WB') "
            "AND NOT (n)-[]-() "
            "RETURN labels(n) AS labels, n.name AS name, n.uid AS uid "
            "LIMIT 20")
        for r in result:
            name = r["name"] or r["uid"]
            labels = [l.replace("WB", "") for l in r["labels"] if l.startswith("WB")]
            label = labels[0] if labels else "Entity"
            gaps.append({
                "type": "isolated_entity",
                "description": f"{label} \"{name}\" has no connections to any other entity",
                "entity_type": label,
                "severity": "low",
            })

    return gaps


def gap_summary(depth: str = "basic") -> str:
    """Generate a human-readable gap analysis summary."""
    gaps = detect_gaps(depth)
    if not gaps:
        return f"No gaps detected at {depth} depth."

    lines = [f"World gaps ({len(gaps)} found at {depth} depth):"]
    for g in sorted(gaps, key=lambda x: {"high": 0, "medium": 1, "low": 2}.get(x["severity"], 3)):
        sev = g["severity"].upper()
        lines.append(f"  [{sev}] {g['description']}")

    return "\n".join(lines)
