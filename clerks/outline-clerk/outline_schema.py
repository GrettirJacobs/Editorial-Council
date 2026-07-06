#!/usr/bin/env python3
"""Schema definitions for the Outline Clerk.

TypedDicts for the outline.json structure.  Used for validation and
documentation — the actual data flows as plain dicts so we stay
stdlib-only with no runtime dependency on third-party libraries.
"""
from __future__ import annotations

from typing import TypedDict


# ---------------------------------------------------------------------------
# Leaf types
# ---------------------------------------------------------------------------

class SceneData(TypedDict, total=False):
    chapter: str                    # "ch_NN"
    sequence: int                   # 1-based within chapter
    location: str | None
    time_marker: str | None
    characters_present: list[str]   # char slugs
    plot_threads: list[str]         # pt_slug
    themes: list[str]               # th_slug
    continuity_refs: list[str]      # fact_NNN / event_NNN
    seeds_planted: list[str]        # seed_slug
    seeds_paid: list[str]           # seed_slug
    tension: str                    # rising|falling|static|climactic|resolution
    summary: str


class ChapterData(TypedDict, total=False):
    title: str
    word_count: int
    pov: str | None
    scenes: list[str]               # sc_NN_MM ids
    summary: str


class PlotThreadData(TypedDict, total=False):
    name: str
    type: str                       # main_plot|subplot|backstory|framing
    introduced: str                 # sc_NN_MM
    resolved: str | None
    chapters_active: list[str]
    dependencies: list[str]         # other pt_slugs
    summary: str


class ThemeData(TypedDict, total=False):
    name: str
    introduced: str                 # ch_NN
    chapters_active: list[str]
    plot_threads: list[str]
    summary: str


class SeedData(TypedDict, total=False):
    type: str   # foreshadowing|chekhov_gun|callback|setup_payoff|red_herring
    planted: str                    # sc_NN_MM
    paid: str | None                # sc_NN_MM or null
    plot_thread: str | None
    description: str


class ArcBeat(TypedDict, total=False):
    scene: str                      # sc_NN_MM
    position: str                   # static|ascending|descending|pivot|crisis|resolution
    note: str


class CharacterArcData(TypedDict, total=False):
    continuity_id: str
    arc_type: str                   # transformation|growth|fall|flat|testing
    arc_summary: str
    beats: list[ArcBeat]


class OutlineMetadata(TypedDict, total=False):
    manuscript_id: str
    generated: str
    source_chapters: int
    total_scenes: int
    continuity_version: str | None
    outline_clerk_version: str


class OutlineData(TypedDict, total=False):
    metadata: OutlineMetadata
    chapters: dict[str, ChapterData]
    scenes: dict[str, SceneData]
    plot_threads: dict[str, PlotThreadData]
    themes: dict[str, ThemeData]
    seeds: dict[str, SeedData]
    character_arcs: dict[str, CharacterArcData]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

VALID_TENSION = {"rising", "falling", "static", "climactic", "resolution"}
VALID_THREAD_TYPE = {"main_plot", "subplot", "backstory", "framing"}
VALID_SEED_TYPE = {"foreshadowing", "chekhov_gun", "callback",
                   "setup_payoff", "red_herring"}
VALID_ARC_TYPE = {"transformation", "growth", "fall", "flat", "testing"}
VALID_ARC_POSITION = {"static", "ascending", "descending", "pivot",
                      "crisis", "resolution"}


def validate_outline(data: dict) -> list[str]:
    """Return a list of validation problems (empty = valid)."""
    problems: list[str] = []

    if "metadata" not in data:
        problems.append("missing top-level 'metadata'")
    for key in ("chapters", "scenes", "plot_threads", "themes", "seeds",
                "character_arcs"):
        if key not in data:
            problems.append(f"missing top-level '{key}'")

    # Validate scenes reference existing chapters.
    chapters = data.get("chapters", {})
    scenes = data.get("scenes", {})
    for sc_id, sc in scenes.items():
        ch = sc.get("chapter")
        if ch and ch not in chapters:
            problems.append(f"{sc_id}: references unknown chapter '{ch}'")
        tension = sc.get("tension", "")
        if tension and tension not in VALID_TENSION:
            problems.append(f"{sc_id}: invalid tension '{tension}'")

    # Validate chapters list real scene IDs.
    for ch_id, ch in chapters.items():
        for sc_ref in ch.get("scenes", []):
            if sc_ref not in scenes:
                problems.append(f"{ch_id}: lists unknown scene '{sc_ref}'")

    # Validate plot threads.
    for pt_id, pt in data.get("plot_threads", {}).items():
        if pt.get("type") and pt["type"] not in VALID_THREAD_TYPE:
            problems.append(f"{pt_id}: invalid thread type '{pt['type']}'")

    # Validate seeds.
    for seed_id, seed in data.get("seeds", {}).items():
        if seed.get("type") and seed["type"] not in VALID_SEED_TYPE:
            problems.append(f"{seed_id}: invalid seed type '{seed['type']}'")

    # Validate character arcs.
    for arc_id, arc in data.get("character_arcs", {}).items():
        if arc.get("arc_type") and arc["arc_type"] not in VALID_ARC_TYPE:
            problems.append(f"{arc_id}: invalid arc type '{arc['arc_type']}'")
        for i, beat in enumerate(arc.get("beats", [])):
            pos = beat.get("position", "")
            if pos and pos not in VALID_ARC_POSITION:
                problems.append(
                    f"{arc_id}.beats[{i}]: invalid position '{pos}'")

    return problems
