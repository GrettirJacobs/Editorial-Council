#!/usr/bin/env python3
"""Content contracts — minimum-content predicate gates for pipeline artifacts.

PC(3) / CV-10: replaces the key-presence-only `_JSON_CONTRACTS` dict in
pipeline.py with predicate callables that also enforce cardinality floors, so a
parseable-but-empty artifact ("ran, produced nothing") fails the gate instead
of passing it. The audit's framing: exit code attests execution; only the goal
predicate attests completion.

Floors built to the research spec (RESEARCH_SYNTHESIS.md Package C item 5 /
build-list 2):
  - characters/arcs.json ........ >=1 arc
  - outline/outline.json ........ >=1 chapter AND scenes >= chapters
  - evaluate stage .............. parsing, content-valid evaluation.json count
                                  >= ceil(0.8 x manifest chapters)
  - the three formerly-empty contracts (plot detection, style guide, voice
    profile) gain minimal content predicates.

Stdlib-only. SUPERSEDED on the per-artifact pipeline path (2026-06-12, PD(1)):
pipeline.py now validates artifacts through shared/contracts.py (Pydantic
models; the floors live on the models, message-parity tested in
test_contracts.py). This module remains the stdlib fallback and the source of
the evaluate-stage floor helpers (evaluation_valid / evaluation_floor), which
pipeline.py still imports.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Per-artifact predicates
# ---------------------------------------------------------------------------
# Each contract is fn(data: dict, ctx: dict) -> list[str] of issue strings
# (empty list = passes). `ctx` carries cross-artifact facts the orchestrator
# knows (currently {"chapter_count": int|None}); most predicates don't need it
# but the signature is uniform so PD's fold-in is mechanical.


def _require_keys(data: dict, keys: list[str]) -> list[str]:
    return [f"missing key: {k}" for k in keys if k not in data]


def _continuity_inventory(data: dict, ctx: dict) -> list[str]:
    return _require_keys(data, ["characters"])


def _outline(data: dict, ctx: dict) -> list[str]:
    issues = _require_keys(data, ["metadata", "chapters", "scenes"])
    if issues:
        return issues
    n_chapters = len(data["chapters"])
    n_scenes = len(data["scenes"])
    if n_chapters < 1:
        issues.append("cardinality: 0 chapters (floor: >=1)")
    elif n_scenes < n_chapters:
        issues.append(f"cardinality: {n_scenes} scenes < {n_chapters} "
                      f"chapters (floor: scenes >= chapters)")
    return issues


def _character_arcs(data: dict, ctx: dict) -> list[str]:
    issues = _require_keys(data, ["metadata", "arcs"])
    if not issues and len(data["arcs"]) < 1:
        issues.append("cardinality: 0 arcs (floor: >=1)")
    return issues


def _character_health(data: dict, ctx: dict) -> list[str]:
    return _require_keys(data, ["overall_health", "findings"])


def _themes(data: dict, ctx: dict) -> list[str]:
    return _require_keys(data, ["metadata", "thematic_threads"])


def _subtext(data: dict, ctx: dict) -> list[str]:
    return _require_keys(data, ["summary", "findings"])


def _plot_detection(data: dict, ctx: dict) -> list[str]:
    # EG-3: a graceful-Neo4j marker ({graph_store: not_configured}) is
    # a legitimate degraded artifact, not a zero-yield run — accept it. Keeps
    # parity with contracts.py PlotDetection.floor_issues.
    if data.get("graph_store") == "not_configured":
        return []
    # Structure varies downstream of primary_framework, but a detection with no
    # primary framework is a zero-yield run (also the F-B crash key).
    issues = _require_keys(data, ["primary_framework"])
    if not issues and not data["primary_framework"]:
        issues.append("empty primary_framework (zero-yield detection)")
    return issues


def _style_guide(data: dict, ctx: dict) -> list[str]:
    issues = _require_keys(data, ["manuscript_voice", "settled_decisions"])
    if not issues and len(data["settled_decisions"]) < 1:
        issues.append("cardinality: 0 settled_decisions (floor: >=1)")
    return issues


def _voice_profile(data: dict, ctx: dict) -> list[str]:
    issues = _require_keys(data, ["voice_observations", "chapters_analyzed"])
    if issues:
        return issues
    if len(data["voice_observations"]) < 1:
        issues.append("cardinality: 0 voice_observations (floor: >=1)")
    if not data["chapters_analyzed"]:
        issues.append("cardinality: 0 chapters_analyzed (floor: >=1)")
    return issues


# Artifact rel-path (under MANUSCRIPTS_ROOT/<id>/) -> predicate.
CONTRACTS: dict[str, callable] = {
    "continuity/inventory.json": _continuity_inventory,
    "outline/outline.json": _outline,
    "characters/arcs.json": _character_arcs,
    "characters/health.json": _character_health,
    "themes/themes.json": _themes,
    "themes/subtext.json": _subtext,
    "plot/detection.json": _plot_detection,
    "style/style_guide.json": _style_guide,
    "voice/voice_profile.json": _voice_profile,
}


def validate_artifact(rel_path: str, data: dict, ctx: dict | None = None) -> list[str]:
    """Run the content contract for one artifact. Empty list = passes.

    Unknown rel_paths pass (no contract registered) — the orchestrator's
    existence/parse checks still apply to them.
    """
    fn = CONTRACTS.get(rel_path)
    if fn is None:
        return []
    return fn(data, ctx or {})


# ---------------------------------------------------------------------------
# Evaluate-stage floor (directory-shaped, not a single artifact)
# ---------------------------------------------------------------------------

def evaluation_valid(data) -> bool:
    """Content-valid evaluation.json: a dict carrying the parsed response."""
    return isinstance(data, dict) and "response" in data


def evaluation_floor(n_valid: int, n_chapters: int) -> list[str]:
    """Floor: parsing, content-valid evaluations >= ceil(0.8 x chapters)."""
    if n_chapters < 1:
        return []  # no manifest count available — existence checks still apply
    floor = math.ceil(0.8 * n_chapters)
    if n_valid < floor:
        return [f"cardinality: {n_valid} valid chapter evaluations < floor "
                f"{floor} (ceil(0.8 x {n_chapters} chapters))"]
    return []
