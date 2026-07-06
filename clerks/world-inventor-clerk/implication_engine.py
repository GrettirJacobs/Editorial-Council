"""Implication engine — deterministic Neo4j traversal for worldbuilding.

After each author declaration that creates or updates an entity,
traverse the graph 1-2 hops to surface implications, gaps, and
potential conflicts. Pure Cypher, no LLM.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "worldbuilding-clerk")))
from world_knowledge import neo4j_available, get_neo4j_driver  # noqa: E402


def discover_implications(entity_uid: str, entity_label: str) -> list[dict]:
    """Discover implications from a newly created or updated entity.

    Returns a list of structured implications:
    [{"type": str, "description": str, "entity_uid": str, "severity": str}]
    """
    if not neo4j_available():
        return []

    implications = []
    label = f"WB{entity_label}"

    if entity_label == "Location":
        implications.extend(_location_implications(entity_uid, label))
    elif entity_label == "Faction":
        implications.extend(_faction_implications(entity_uid, label))
    elif entity_label == "Culture":
        implications.extend(_culture_implications(entity_uid, label))
    elif entity_label == "Rule":
        implications.extend(_rule_implications(entity_uid, label))
    elif entity_label == "Concept":
        implications.extend(_concept_implications(entity_uid, label))

    return implications


def _run_query(query: str, params: dict) -> list[dict]:
    driver = get_neo4j_driver()
    if not driver:
        return []
    try:
        with driver.session() as session:
            result = session.run(query, params)
            return [dict(r) for r in result]
    except Exception:
        return []


def _get_entity_name(uid: str) -> str:
    """Get the name of an entity by UID."""
    rows = _run_query(
        "MATCH (n {uid: $uid}) RETURN n.name AS name LIMIT 1",
        {"uid": uid})
    return rows[0]["name"] if rows else uid


# -- Location implications --------------------------------------------

def _location_implications(uid: str, label: str) -> list[dict]:
    implications = []
    name = _get_entity_name(uid)

    # No governing faction
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT ()-[:GOVERNS]->(n) "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "missing_governance",
            "description": f"Location \"{name}\" has no governing faction — who controls it?",
            "entity_uid": uid,
            "severity": "medium",
        })

    # Not within any larger region
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:WITHIN]->() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "orphan_location",
            "description": f"Location \"{name}\" isn't within any larger region — where is it geographically?",
            "entity_uid": uid,
            "severity": "low",
        })

    # No route connections
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:ROUTE_TO]-() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "isolated_location",
            "description": f"Location \"{name}\" has no travel routes — how do people get there?",
            "entity_uid": uid,
            "severity": "low",
        })

    # No associated culture
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT ()-[:ORIGINATES_FROM]->(n) AND NOT ()-[:LOCATED_AT]->(n) "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "cultureless_location",
            "description": f"Location \"{name}\" has no associated culture or inhabitants — who lives there?",
            "entity_uid": uid,
            "severity": "medium",
        })

    return implications


# -- Faction implications ----------------------------------------------

def _faction_implications(uid: str, label: str) -> list[dict]:
    implications = []
    name = _get_entity_name(uid)

    # No location
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:LOCATED_AT]->() AND NOT (n)-[:GOVERNS]->() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "homeless_faction",
            "description": f"Faction \"{name}\" has no location — where are they based?",
            "entity_uid": uid,
            "severity": "medium",
        })

    # No cultural affiliation
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:BELONGS_TO_CULTURE]->() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "cultureless_faction",
            "description": f"Faction \"{name}\" has no cultural affiliation — what culture shaped it?",
            "entity_uid": uid,
            "severity": "low",
        })

    return implications


# -- Culture implications ----------------------------------------------

def _culture_implications(uid: str, label: str) -> list[dict]:
    implications = []
    name = _get_entity_name(uid)

    # No origin location
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:ORIGINATES_FROM]->() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "rootless_culture",
            "description": f"Culture \"{name}\" has no origin location — where did it develop?",
            "entity_uid": uid,
            "severity": "low",
        })

    # No constraining rules
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT ()-[:CONSTRAINS]->(n) "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "unconstrained_culture",
            "description": f"Culture \"{name}\" has no governing rules or taboos — what constrains behavior within it?",
            "entity_uid": uid,
            "severity": "low",
        })

    return implications


# -- Rule implications -------------------------------------------------

def _rule_implications(uid: str, label: str) -> list[dict]:
    implications = []
    name = _get_entity_name(uid)

    # Not constraining anything
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:CONSTRAINS]->() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "floating_rule",
            "description": f"Rule \"{name}\" doesn't constrain any entity — what does it actually affect?",
            "entity_uid": uid,
            "severity": "medium",
        })

    # Check for potential conflicts with other rules in same domain
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}), (other:{label}) "
        "WHERE other.uid <> $uid AND other.domain = n.domain "
        "RETURN other.name AS other_name, other.uid AS other_uid, "
        "other.domain AS domain LIMIT 5",
        {"uid": uid})
    if rows:
        for r in rows:
            implications.append({
                "type": "potential_rule_interaction",
                "description": f"Rule \"{name}\" shares domain \"{r['domain']}\" with \"{r['other_name']}\" — do they interact or conflict?",
                "entity_uid": uid,
                "severity": "low",
            })

    return implications


# -- Concept implications ----------------------------------------------

def _concept_implications(uid: str, label: str) -> list[dict]:
    implications = []
    name = _get_entity_name(uid)

    # No origin location
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT (n)-[:ORIGINATES_FROM]->() "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "rootless_concept",
            "description": f"Concept \"{name}\" has no origin — where or how did it develop?",
            "entity_uid": uid,
            "severity": "low",
        })

    # No constraining rules
    rows = _run_query(
        f"MATCH (n:{label} {{uid: $uid}}) "
        "WHERE NOT ()-[:CONSTRAINS]->(n) "
        "RETURN n.uid AS uid",
        {"uid": uid})
    if rows:
        implications.append({
            "type": "unconstrained_concept",
            "description": f"Concept \"{name}\" has no rules governing it — what are its limits or costs?",
            "entity_uid": uid,
            "severity": "medium",
        })

    return implications
