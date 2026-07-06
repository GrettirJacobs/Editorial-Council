"""Theme Clerk schema — TypedDicts, enums, and validation constants."""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Confidence tiers (from design doc §3.4)
# ---------------------------------------------------------------------------

CONFIDENCE_TIERS = [
    "motif",            # Highest — observable recurrence
    "pattern",          # Structural relationship between elements
    "thematic_thread",  # Abstracted pattern with textual grounding
    "thematic_reading", # Interpretive claim with evidence
    "thematic_question",# High-level interpretive synthesis (lowest)
]

# ---------------------------------------------------------------------------
# Thematic development directions
# ---------------------------------------------------------------------------

DEVELOPMENT_DIRECTIONS = {
    "emerging",   # First appearances
    "building",   # Growing stronger
    "sustained",  # Consistent presence
    "receding",   # Fading
    "absent",     # Not present in this section
    "returning",  # Reappearing after absence
}

# ---------------------------------------------------------------------------
# Theme delivery mechanisms (how theme manifests)
# ---------------------------------------------------------------------------

MECHANISMS = {
    "character_choice",   # Choices under pressure
    "plot_outcome",       # What the story rewards/punishes
    "imagery",            # Recurring images accumulating meaning
    "dialogue",           # What characters argue about
    "juxtaposition",      # Parallel scenes, foils
    "subtext",            # Gap between said and meant
    "absence",            # What the author chooses not to show
    "setting",            # World/environment encoding theme
}

# ---------------------------------------------------------------------------
# McKee controlling idea types
# ---------------------------------------------------------------------------

MCKEE_TYPES = {"idealistic", "pessimistic", "ironic"}

# ---------------------------------------------------------------------------
# On-the-nose detection patterns
# ---------------------------------------------------------------------------

ON_THE_NOSE_PATTERNS = [
    r"\bI feel\b",
    r"\bI realize[d]? that\b",
    r"\bthe truth is\b",
    r"\bwhat I really want\b",
    r"\bthe lesson (?:is|was)\b",
    r"\bthe moral (?:is|was)\b",
    r"\bit (?:taught|showed) (?:me|him|her|them|us)\b",
    r"\bnow I understand\b",
    r"\bhe finally (?:understood|realized|saw)\b",
    r"\bshe finally (?:understood|realized|saw)\b",
    r"\bin that moment[,]? (?:he|she|they) (?:knew|understood|realized)\b",
]

# ---------------------------------------------------------------------------
# On-the-nose severity
# ---------------------------------------------------------------------------

OTN_SEVERITIES = {
    "narrator_theme_statement": "moderate",   # Narrator explicitly states theme
    "character_self_aware":    "minor",       # Character explicitly states own motivation
    "dialogue_theme_debate":   "info",        # Characters debate theme directly (can be intentional)
}

# ---------------------------------------------------------------------------
# Subtext detection thresholds
# ---------------------------------------------------------------------------

SENTIMENT_MISMATCH_THRESHOLD = 0.4  # VADER compound score difference
SUBTEXT_MIN_DIALOGUE_LENGTH = 20    # Minimum chars to analyze

# ---------------------------------------------------------------------------
# Motif detection thresholds
# ---------------------------------------------------------------------------

MOTIF_MIN_OCCURRENCES = 3          # Minimum chapters to qualify as motif
MOTIF_MIN_CHAPTERS = 3             # Must appear in at least this many chapters
