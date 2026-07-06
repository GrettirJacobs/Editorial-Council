"""Misalignment registry — configurable cross-dimensional pattern definitions.

Each pattern defines:
- What cross-dimensional gap it detects
- What data it needs (which clerk output)
- How to detect it (strategy description for the LLM)
- Severity model

The registry is a reference library, not a constraint solver.
Patterns are grouped by category matching the taxonomy
The user defined during brainstorming.
"""

MISALIGNMENT_PATTERNS = [
    # ── Character-Plot ────────────────────────────────────────────
    {
        "id": "cp_01",
        "category": "character_plot",
        "name": "Arc without plot pressure",
        "description": "A character 'changes' across their arc but no plot event forces or catalyzes the change. Growth appears spontaneous rather than earned.",
        "detection": "For each character arc beat, check whether a corresponding plot event exists in the same or preceding scene. Arc inflections without proximate plot events are flagged.",
        "data_sources": ["outline.character_arcs", "outline.scenes"],
        "severity": "moderate",
        "phase": 1,
    },
    {
        "id": "cp_02",
        "category": "character_plot",
        "name": "Event without character consequence",
        "description": "A significant plot event occurs but no character's arc, emotional state, or knowledge changes as a result. The event is structurally inert.",
        "detection": "Identify high-tension scenes with plot thread advancement. Check whether any character arc beat occurs in the same or subsequent scene. Events with no character-level response are flagged.",
        "data_sources": ["outline.scenes", "outline.character_arcs", "outline.plot_threads"],
        "severity": "moderate",
        "phase": 1,
    },
    {
        "id": "cp_03",
        "category": "character_plot",
        "name": "Character serving plot",
        "description": "A character takes an action inconsistent with their established motivation or personality because the plot requires it. The character becomes a plot device.",
        "detection": "Cross-reference character actions in scene summaries against established character traits in the continuity inventory. Flag actions that contradict known character attributes without a motivating scene.",
        "data_sources": ["outline.scenes", "continuity.characters", "outline.character_arcs"],
        "severity": "critical",
        "phase": 1,
    },

    # ── Theme-Plot ────────────────────────────────────────────────
    {
        "id": "tp_01",
        "category": "theme_plot",
        "name": "Theme stated not dramatized",
        "description": "The theme is asserted in narration or dialogue but never embodied through character action or plot consequence. The story tells rather than shows its meaning.",
        "detection": "Identify themes from the outline. For each theme, check whether scenes tagged with that theme contain character actions or plot events that embody it, or merely reference it in summary/dialogue.",
        "data_sources": ["outline.themes", "outline.scenes"],
        "severity": "moderate",
        "phase": 1,
    },
    {
        "id": "tp_02",
        "category": "theme_plot",
        "name": "Thematic contradiction",
        "description": "Two plot events or character actions send opposing thematic messages without the tension being intentional or productive.",
        "detection": "Identify scenes assigned to the same theme. Compare their scene summaries for contradictory implications. Flag contradictions that lack a reconciliation scene.",
        "data_sources": ["outline.themes", "outline.scenes"],
        "severity": "minor",
        "phase": 1,
    },

    # ── Setup/Payoff ──────────────────────────────────────────────
    {
        "id": "sp_01",
        "category": "setup_payoff",
        "name": "Orphaned setup",
        "description": "A detail, skill, or object is foregrounded with narrative weight but never pays off. Inverse Chekhov's gun.",
        "detection": "Seeds with planted scene but null paid scene. High-weight seeds (marked 'intentional') with no payoff are highest priority.",
        "data_sources": ["outline.seeds"],
        "severity": "moderate",
        "phase": 1,
    },
    {
        "id": "sp_02",
        "category": "setup_payoff",
        "name": "Unearned payoff",
        "description": "A resolution lands without prior setup. A character suddenly has a skill, an ally suddenly appears, a weakness is suddenly revealed.",
        "detection": "Seeds with paid scene but null planted scene. Also check for scene summaries referencing character abilities or knowledge not established in prior scenes.",
        "data_sources": ["outline.seeds", "outline.scenes", "continuity.established_facts"],
        "severity": "critical",
        "phase": 1,
    },
    {
        "id": "sp_03",
        "category": "setup_payoff",
        "name": "Payoff at wrong scale",
        "description": "Setup promises a reckoning but payoff delivers a shrug — or vice versa: minor setup, apocalyptic payoff.",
        "detection": "Compare the narrative weight of planted seeds against their payoff scenes. Seeds planted across multiple chapters with single-paragraph payoff, or one-line setup with climactic payoff, are flagged.",
        "data_sources": ["outline.seeds", "outline.scenes"],
        "severity": "minor",
        "phase": 2,
    },

    # ── Stakes ────────────────────────────────────────────────────
    {
        "id": "st_01",
        "category": "stakes",
        "name": "Stakes inflation without escalation",
        "description": "Narration asserts things are more dangerous or important, but actual obstacles, costs, and consequences haven't risen.",
        "detection": "Track tension field across scenes. Identify sequences where tension is marked 'rising' but scene summaries show no new obstacles or costs.",
        "data_sources": ["outline.scenes"],
        "severity": "moderate",
        "phase": 1,
    },
    {
        "id": "st_02",
        "category": "stakes",
        "name": "Consequence amnesia",
        "description": "An earlier event established a cost or wound, and later scenes proceed as if it never happened.",
        "detection": "Cross-reference continuity established_facts against scene summaries. Facts tagged as wounds, losses, or costs that are never referenced again after establishment.",
        "data_sources": ["continuity.established_facts", "outline.scenes"],
        "severity": "moderate",
        "phase": 1,
    },

    # ── Causality ─────────────────────────────────────────────────
    {
        "id": "ca_01",
        "category": "causality",
        "name": "Coincidence load-bearing",
        "description": "The plot pivots on chance rather than character choice at a moment that should be character-driven.",
        "detection": "Identify plot thread turning points. Check whether the pivoting scene involves character agency (decision, action) or external coincidence (arrival, discovery, accident).",
        "data_sources": ["outline.scenes", "outline.plot_threads"],
        "severity": "moderate",
        "phase": 1,
    },
    {
        "id": "ca_02",
        "category": "causality",
        "name": "Information asymmetry violation",
        "description": "A character acts on information they don't have, or fails to act on information they do.",
        "detection": "Cross-reference character_knows facts from the evolution fact registry (if populated) or continuity inventory against character actions in scene summaries.",
        "data_sources": ["continuity.established_facts", "outline.scenes", "continuity.characters"],
        "severity": "critical",
        "phase": 1,
    },

    # ── Pacing/Weight ─────────────────────────────────────────────
    {
        "id": "pw_01",
        "category": "pacing_weight",
        "name": "Structural weight mismatch",
        "description": "A climactic event gets three paragraphs; a transitional scene gets twenty pages.",
        "detection": "Compare chapter word_count against scene tension and plot_thread density. High-tension scenes in short chapters, or low-tension scenes in very long chapters, are flagged.",
        "data_sources": ["outline.chapters", "outline.scenes"],
        "severity": "minor",
        "phase": 1,
    },
    {
        "id": "pw_02",
        "category": "pacing_weight",
        "name": "Repetition without variation",
        "description": "The same beat (argument, revelation, reversal) recurs without the second instance deepening or complicating the first.",
        "detection": "Identify recurring scene summary patterns across the manuscript. Flag sequences where similar beats appear without escalation or new dimension.",
        "data_sources": ["outline.scenes"],
        "severity": "minor",
        "phase": 2,
    },

    # ── World/Tone ────────────────────────────────────────────────
    {
        "id": "wt_01",
        "category": "world_tone",
        "name": "Rule violation",
        "description": "The story's established physics, magic, politics, or social logic is broken for plot convenience.",
        "detection": "Cross-reference continuity established_facts (especially world-state facts) against scene summaries. Flag scenes where established rules are contradicted.",
        "data_sources": ["continuity.established_facts", "outline.scenes"],
        "severity": "critical",
        "phase": 1,
    },

    # ── Voice ─────────────────────────────────────────────────────
    {
        "id": "vo_01",
        "category": "voice",
        "name": "POV leakage",
        "description": "The narrator knows, notices, or phrases things the POV character wouldn't.",
        "detection": "For limited-POV scenes, check whether scene summaries reference information or perspectives outside the POV character's knowledge.",
        "data_sources": ["outline.scenes", "outline.chapters", "continuity.characters"],
        "severity": "moderate",
        "phase": 2,
    },
]


def get_phase1_patterns() -> list[dict]:
    """Return patterns detectable from current data (Phase 1)."""
    return [p for p in MISALIGNMENT_PATTERNS if p["phase"] == 1]


def get_all_patterns() -> list[dict]:
    return MISALIGNMENT_PATTERNS


def get_patterns_by_category(category: str) -> list[dict]:
    return [p for p in MISALIGNMENT_PATTERNS if p["category"] == category]


CATEGORIES = {
    "character_plot": "Character-Plot misalignments",
    "theme_plot": "Theme-Plot misalignments",
    "setup_payoff": "Setup/Payoff misalignments",
    "stakes": "Stakes misalignments",
    "causality": "Causality misalignments",
    "pacing_weight": "Pacing/Weight misalignments",
    "world_tone": "World/Tone misalignments",
    "voice": "Voice misalignments",
}
