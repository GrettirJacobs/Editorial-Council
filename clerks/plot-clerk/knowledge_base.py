"""Neo4j knowledge base query interface for the Plot Clerk."""
import os
from pathlib import Path

from neo4j import GraphDatabase

# Load shared credentials (stdlib-only — no python-dotenv dependency)
_creds_path = Path.home() / ".config" / "openclaw" / "credentials.env"
if _creds_path.exists():
    for _line in _creds_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", os.getenv("NEO4J_PASSWORD"))


def get_driver():
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    driver.verify_connectivity()
    return driver


def try_get_driver():
    """Return a connected driver, or None if Neo4j is unavailable.

    Graceful counterpart to get_driver() for pipeline stages (plot detect) that
    should degrade with a "graph store not configured" note rather than crash on
    a stranger/no-Neo4j machine (EG-3; mirrors worldbuilding-clerk's
    neo4j_available()). Operator commands (query/stats) keep get_driver()'s hard
    fail — they have no meaningful degraded mode.
    """
    import sys
    try:
        return get_driver()
    except Exception as e:  # AuthError, ServiceUnavailable, etc.
        print(f"  Warning: Neo4j unavailable: {e}", file=sys.stderr)
        return None


def list_frameworks(driver):
    """Return all frameworks with their tradition and stage count."""
    with driver.session() as s:
        return [
            dict(r)
            for r in s.run(
                "MATCH (f:Framework) "
                "RETURN f.name AS name, f.tradition AS tradition, "
                "f.source_author AS author, f.source_year AS year, "
                "f.description AS description, f.stage_count AS stages "
                "ORDER BY f.tradition, f.name"
            )
        ]


def get_framework_stages(driver, framework_name):
    """Return ordered stages for a given framework."""
    with driver.session() as s:
        return [
            dict(r)
            for r in s.run(
                "MATCH (f:Framework {name: $name})-[h:HAS_STAGE]->(st:Stage) "
                "RETURN st.name AS name, st.position_start AS position_start, "
                "st.position_end AS position_end, st.description AS description "
                "ORDER BY h.sequence",
                name=framework_name,
            )
        ]


def list_devices(driver, category=None):
    """Return plot devices, optionally filtered by category."""
    query = "MATCH (d:PlotDevice) "
    params = {}
    if category:
        query += "WHERE d.category = $cat "
        params["cat"] = category
    query += (
        "RETURN d.name AS name, d.category AS category, "
        "d.definition AS definition, d.examples AS examples "
        "ORDER BY d.category, d.name"
    )
    with driver.session() as s:
        return [dict(r) for r in s.run(query, **params)]


def list_archetypes(driver, source=None):
    """Return archetypes, optionally filtered by source."""
    query = "MATCH (a:Archetype) "
    params = {}
    if source:
        query += "WHERE a.source = $src "
        params["src"] = source
    query += (
        "RETURN a.name AS name, a.source AS source, "
        "a.description AS description, a.emotional_arc AS arc "
        "ORDER BY a.source, a.name"
    )
    with driver.session() as s:
        return [dict(r) for r in s.run(query, **params)]


def list_genres(driver):
    """Return all genres."""
    with driver.session() as s:
        return [
            dict(r)
            for r in s.run(
                "MATCH (g:Genre) "
                "RETURN g.name AS name, g.description AS description, "
                "g.reader_contract AS reader_contract, "
                "g.structural_norms AS structural_norms, "
                "g.common_subversions AS subversions "
                "ORDER BY g.name"
            )
        ]


def get_genre_profile(driver, genre_name):
    """Return a genre with its expected devices and conventional frameworks."""
    with driver.session() as s:
        genre = s.run(
            "MATCH (g:Genre {name: $name}) "
            "RETURN g.name AS name, g.description AS description, "
            "g.reader_contract AS reader_contract, "
            "g.structural_norms AS structural_norms",
            name=genre_name,
        ).single()
        if not genre:
            return None
        profile = dict(genre)
        profile["devices"] = [
            dict(r)
            for r in s.run(
                "MATCH (g:Genre {name: $name})-[e:EXPECTS]->(d:PlotDevice) "
                "RETURN d.name AS device, e.obligation AS obligation, "
                "d.definition AS definition "
                "ORDER BY e.obligation",
                name=genre_name,
            )
        ]
        profile["frameworks"] = [
            dict(r)
            for r in s.run(
                "MATCH (g:Genre {name: $name})-[c:CONVENTIONS]->(f:Framework) "
                "RETURN f.name AS framework, c.fit AS fit "
                "ORDER BY c.fit",
                name=genre_name,
            )
        ]
        return profile


def get_propp_functions(driver):
    """Return Propp's 31 functions in order."""
    with driver.session() as s:
        return [
            dict(r)
            for r in s.run(
                "MATCH (f:ProppFunction) "
                "RETURN f.number AS number, f.name AS name, "
                "f.symbol AS symbol, f.description AS description, "
                "f.character_role AS role "
                "ORDER BY f.number"
            )
        ]


def get_polti_situations(driver):
    """Return Polti's 36 dramatic situations."""
    with driver.session() as s:
        return [
            dict(r)
            for r in s.run(
                "MATCH (p:PoltiSituation) "
                "RETURN p.number AS number, p.name AS name, "
                "p.description AS description, p.elements AS elements "
                "ORDER BY p.number"
            )
        ]


def search_by_theme(driver, keywords):
    """Search across all node types for names or descriptions matching keywords."""
    pattern = "(?i).*(" + "|".join(keywords) + ").*"
    with driver.session() as s:
        results = []
        for label in [
            "Framework", "PlotDevice", "Archetype", "Genre",
            "CharacterRole", "ProppFunction", "PoltiSituation",
        ]:
            for r in s.run(
                f"MATCH (n:{label}) "
                f"WHERE n.name =~ $pattern OR n.description =~ $pattern "
                f"RETURN labels(n)[0] AS type, n.name AS name, "
                f"n.description AS description",
                pattern=pattern,
            ):
                results.append(dict(r))
        return results


def get_archetype_profile(driver, archetype_name):
    """Return an archetype with its framework mappings and device usage."""
    with driver.session() as s:
        arch = s.run(
            "MATCH (a:Archetype {name: $name}) "
            "RETURN a.name AS name, a.source AS source, "
            "a.description AS description, a.emotional_arc AS arc",
            name=archetype_name,
        ).single()
        if not arch:
            return None
        profile = dict(arch)
        profile["frameworks"] = [
            dict(r)
            for r in s.run(
                "MATCH (a:Archetype {name: $name})-[m:MAPS_TO]->(f:Framework) "
                "RETURN f.name AS framework, m.strength AS strength",
                name=archetype_name,
            )
        ]
        profile["devices"] = [
            dict(r)
            for r in s.run(
                "MATCH (a:Archetype {name: $name})-[u:USES]->(d:PlotDevice) "
                "RETURN d.name AS device, u.frequency AS frequency",
                name=archetype_name,
            )
        ]
        return profile


def stats(driver):
    """Return node and relationship counts."""
    with driver.session() as s:
        nodes = {}
        for r in s.run(
            "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count "
            "ORDER BY count DESC"
        ):
            nodes[r["label"]] = r["count"]
        rels = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        return {"nodes": nodes, "total_nodes": sum(nodes.values()), "relationships": rels}
