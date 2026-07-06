"""Knowledge base interface — JSON definitions + classification criteria.

Serves theme definitions, tension pairs, and genre→theme expectations from the
JSON verification store under ``data/``.

Note (SF-12, F hygiene pass): a Neo4j "relational spine" formerly sat alongside
this JSON store, querying ``(:Genre)-[:EXPECTS_THEME]->(:Theme)`` /
``(:Archetype)-[:EMBODIES_THEME]->(:Theme)``. Nothing ever populated those
nodes, so every query fell through to JSON (or returned empty), and the path had
no callers. It was retired; JSON is the sole source. To restore relational
context, build Theme-node population first, then reintroduce the query layer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# Load shared credentials (stdlib-only — no python-dotenv dependency)
_creds_path = Path.home() / ".config" / "openclaw" / "credentials.env"
if _creds_path.exists():
    for _line in _creds_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

DATA_DIR = Path(__file__).resolve().parent / "data"

# ---------------------------------------------------------------------------
# JSON verification store (always available)
# ---------------------------------------------------------------------------

_theme_defs: dict | None = None
_tension_pairs: list | None = None
_genre_map: dict | None = None


def load_theme_definitions() -> dict:
    global _theme_defs
    if _theme_defs is None:
        p = DATA_DIR / "theme_definitions.json"
        _theme_defs = json.loads(p.read_text()) if p.exists() else {}
    return _theme_defs


def load_tension_pairs() -> list[dict]:
    global _tension_pairs
    if _tension_pairs is None:
        p = DATA_DIR / "tension_pairs.json"
        data = json.loads(p.read_text()) if p.exists() else {"tensions": []}
        _tension_pairs = data.get("tensions", [])
    return _tension_pairs


def load_genre_map() -> dict:
    global _genre_map
    if _genre_map is None:
        p = DATA_DIR / "genre_theme_map.json"
        _genre_map = json.loads(p.read_text()) if p.exists() else {}
    return _genre_map


def verify_theme(theme_id: str) -> dict | None:
    """Check if a theme ID matches a known definition. Returns definition or None."""
    defs = load_theme_definitions()
    return defs.get(theme_id)


def find_tension_pair(theme_a: str, theme_b: str) -> dict | None:
    """Check if two themes form a recognized tension pair."""
    pairs = load_tension_pairs()
    for tp in pairs:
        pair = set(tp.get("pair", []))
        if theme_a in pair and theme_b in pair:
            return tp
    return None


def get_genre_expectations(genre: str) -> dict:
    """Get thematic expectations for a genre."""
    gmap = load_genre_map()
    # Try exact match, then normalized
    if genre in gmap:
        return gmap[genre]
    normalized = genre.lower().replace(" ", "_").replace("-", "_")
    return gmap.get(normalized, {})


def get_motif_signals(theme_id: str) -> list[str]:
    """Get known motif signals for a theme from the definitions store."""
    defn = verify_theme(theme_id)
    if defn:
        return defn.get("common_motifs", [])
    return []
