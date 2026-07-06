"""Character Clerk schema — TypedDicts, enums, and validation constants."""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Arc position values (normalized from outline clerk's noisy enrichment data)
# ---------------------------------------------------------------------------

VALID_ARC_POSITIONS = {
    "static", "ascending", "descending", "pivot", "crisis", "resolution", "flat",
}

# ---------------------------------------------------------------------------
# Weiland arc types
# ---------------------------------------------------------------------------

WEILAND_TYPES = {
    "positive_change",  # Lie → Truth
    "negative_change",  # Truth → Lie
    "flat",             # Holds truth, changes world
}

WEILAND_SUBTYPES = {
    "positive_change": ["lie_to_truth", "weakness_to_strength"],
    "negative_change": ["truth_to_lie", "corruption", "disillusionment"],
    "flat": ["steadfast", "catalyst"],
}

# ---------------------------------------------------------------------------
# Reagan emotional arc shapes
# ---------------------------------------------------------------------------

REAGAN_SHAPES = {
    "rags_to_riches",   # Monotonic rise
    "tragedy",          # Monotonic fall
    "man_in_a_hole",    # Fall then rise
    "icarus",           # Rise then fall
    "cinderella",       # Rise, fall, rise
    "oedipus",          # Fall, rise, fall
    "complex",          # >3 inflections
}

# ---------------------------------------------------------------------------
# Cambridge relational arc shapes
# ---------------------------------------------------------------------------

CAMBRIDGE_SHAPES = {
    "rise",         # Monotonic improvement
    "decline",      # Monotonic deterioration
    "u_shape",      # Good → bad → good
    "oscillating",  # Repeated cycles
}

# ---------------------------------------------------------------------------
# Hauge structural windows (percentage of total chapters)
# ---------------------------------------------------------------------------

HAUGE_WINDOWS = {
    "setup":          (0.00, 0.10),
    "new_situation":  (0.10, 0.25),
    "progress":       (0.25, 0.50),
    "complications":  (0.50, 0.75),
    "final_push":     (0.75, 1.00),
}

HAUGE_ASSESSMENTS = {"well_aligned", "front_loaded", "back_loaded", "misaligned"}

# ---------------------------------------------------------------------------
# Health check types and severities
# ---------------------------------------------------------------------------

HEALTH_TYPES = {
    "orphaned_arc",
    "unearned_arc",
    "contradictory_arc",
    "arc_oscillation",   # L2 #2: intentional close-in reversal (info, not error)
    "arc_pivot",         # L2 #2: reversal at a marked pivot/crisis beat (info)
    "stalled_arc",
    "proportionality",
    "disappearance_gap",
    "scene_crowding",
    "mckee_gap_deficit",
}

SEVERITIES = {"error", "warning", "info"}

# ---------------------------------------------------------------------------
# Significance threshold
# ---------------------------------------------------------------------------

SIGNIFICANCE_THRESHOLD = 10.0
MAX_FULL_ANALYSIS = 30

# Weights for significance score
SIG_WEIGHT_CHAPTERS = 1.0
SIG_WEIGHT_STATE_CHANGES = 2.0
SIG_WEIGHT_RELATIONSHIPS = 3.0
SIG_WEIGHT_ACTIONS = 2.5

# ---------------------------------------------------------------------------
# Narrative weight levels
# ---------------------------------------------------------------------------

NARRATIVE_WEIGHTS = {"primary", "secondary", "tertiary", "minor"}

# ---------------------------------------------------------------------------
# Power balance values
# ---------------------------------------------------------------------------

POWER_BALANCES = {"equal", "dominant", "subordinate"}

# ---------------------------------------------------------------------------
# Internal change directions
# ---------------------------------------------------------------------------

CHANGE_DIRECTIONS = {"ascending", "descending", "static", "pivot", "crisis", "resolution"}


def normalize_outline_arc_type(raw_type: str) -> str:
    """Extract clean arc position from outline clerk's enrichment-contaminated values.

    'ascending (was: not specified)' → 'ascending'
    'pivot (was: ascending)' → 'pivot'
    """
    if not raw_type:
        return "flat"
    clean = raw_type.split("(")[0].strip().split()[0].lower()
    return clean if clean in VALID_ARC_POSITIONS else "flat"
