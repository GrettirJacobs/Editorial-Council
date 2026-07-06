"""Worldbuilding Clerk schema — node types, relationship types, constants."""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Neo4j node labels
# ---------------------------------------------------------------------------

NODE_TYPES = {
    "Location", "Faction", "Event", "Rule",
    "Culture", "Concept", "Item", "Character", "Office",
}

LOCATION_SUBTYPES = {
    "continent", "country", "region", "city", "town", "village",
    "building", "room", "landmark", "body_of_water", "mountain", "forest",
}

FACTION_SUBTYPES = {
    "kingdom", "council", "guild", "family", "religion", "military",
    "school", "tribe", "government", "organization",
}

CONCEPT_SUBTYPES = {
    "magic_system", "technology", "language", "religion", "custom",
    "law", "economy", "species",
}

OFFICE_SUBTYPES = {
    "political_position",      # House Chair, Council Seat, Guild Chair
    "leadership_role",         # Family Patriarch, Council Chair
    "hereditary_position",     # Maternal Chair, Family Chair (inherited)
    "council_seat",            # specific seat in a deliberative body
    "succession_principle",    # Birthright, lineage rules
    "formal_status",           # Special Dispensation, sanctuary, exile
}

ITEM_SUBTYPES = {
    "document",     # transcripts, letters, reports, contracts
    "artifact",     # named objects, McGuffins, heirlooms
    "weapon",       # firearms, blades, explosives
    "tool",         # equipment, instruments, gear
    "vehicle",      # named cars, planes, trains, ships
    "currency",     # money, payment instruments
    "possession",   # catch-all for personal effects with significance
}

RULE_DOMAINS = {
    "magic", "social", "physical", "political", "economic", "religious",
}


def coerce_concept_subtype(s: str | None) -> str:
    """Map a freeform LLM-emitted Concept subtype to the allowed set; default 'custom'."""
    if not s:
        return "custom"
    s = s.strip().lower().replace(" ", "_").replace("-", "_")
    if s in CONCEPT_SUBTYPES:
        return s
    # Substring keyword match — order matters (more specific keywords first).
    keyword_map = [
        ("magic", "magic_system"), ("supernatural", "magic_system"),
        ("psychic", "magic_system"), ("empathic", "magic_system"),
        ("technolog", "technology"), ("tech", "technology"),
        ("religion", "religion"), ("religious", "religion"),
        ("language", "language"), ("dialect", "language"), ("tongue", "language"),
        ("law", "law"), ("legal", "law"),
        ("econom", "economy"), ("currency", "economy"), ("trade", "economy"),
        ("species", "species"), ("race", "species"), ("creature", "species"),
        ("custom", "custom"), ("tradition", "custom"), ("ritual", "custom"),
    ]
    for kw, target in keyword_map:
        if kw in s:
            return target
    return "custom"


def coerce_office_subtype(s: str | None) -> str:
    """Map a freeform LLM-emitted Office subtype to the allowed set; default 'political_position'."""
    if not s:
        return "political_position"
    s = s.strip().lower().replace(" ", "_").replace("-", "_")
    if s in OFFICE_SUBTYPES:
        return s
    if "hereditary" in s or "inherit" in s:
        return "hereditary_position"
    if "succession" in s or "lineage" in s:
        return "succession_principle"
    if "seat" in s:
        return "council_seat"
    if "leader" in s or "chair" in s or "head" in s:
        return "leadership_role"
    if "status" in s or "exemption" in s or "dispensation" in s:
        return "formal_status"
    return "political_position"


def coerce_item_subtype(s: str | None) -> str:
    """Map a freeform LLM-emitted Item subtype to the allowed set; default 'possession'."""
    if not s:
        return "possession"
    s = s.strip().lower().replace(" ", "_").replace("-", "_")
    if s in ITEM_SUBTYPES:
        return s
    keyword_map = [
        ("document", "document"), ("transcript", "document"), ("letter", "document"),
        ("report", "document"), ("contract", "document"), ("file", "document"),
        ("paper", "document"), ("manuscript", "document"), ("memo", "document"),
        ("artifact", "artifact"), ("relic", "artifact"), ("heirloom", "artifact"),
        ("totem", "artifact"), ("idol", "artifact"),
        ("weapon", "weapon"), ("gun", "weapon"), ("rifle", "weapon"), ("knife", "weapon"),
        ("blade", "weapon"), ("sword", "weapon"), ("explosive", "weapon"), ("bomb", "weapon"),
        ("tool", "tool"), ("instrument", "tool"), ("equipment", "tool"), ("device", "tool"),
        ("gear", "tool"),
        ("vehicle", "vehicle"), ("car", "vehicle"), ("ship", "vehicle"), ("plane", "vehicle"),
        ("train", "vehicle"), ("boat", "vehicle"),
        ("currency", "currency"), ("money", "currency"), ("coin", "currency"),
        ("cash", "currency"), ("credit", "currency"),
        ("possession", "possession"), ("personal", "possession"),
    ]
    for kw, target in keyword_map:
        if kw in s:
            return target
    return "possession"


def coerce_faction_subtype(s: str | None) -> str:
    """Map a freeform LLM-emitted Faction subtype to the allowed set; default 'organization'."""
    if not s:
        return "organization"
    s = s.strip().lower().replace(" ", "_").replace("-", "_")
    if s in FACTION_SUBTYPES:
        return s
    keyword_map = [
        ("government", "government"), ("agency", "government"), ("federal", "government"),
        ("kingdom", "kingdom"), ("empire", "kingdom"), ("monarchy", "kingdom"),
        ("council", "council"), ("senate", "council"), ("parliament", "council"),
        ("guild", "guild"), ("cooperative", "guild"),
        ("family", "family"), ("clan", "family"), ("house", "family"), ("dynasty", "family"),
        ("religion", "religion"), ("religiou", "religion"), ("church", "religion"),
        ("faith", "religion"), ("temple", "religion"), ("cult", "religion"),
        ("military", "military"), ("army", "military"), ("legion", "military"),
        ("paramilitary", "military"), ("squadron", "military"),
        ("school", "school"), ("academy", "school"), ("university", "school"),
        ("tribe", "tribe"), ("nation", "tribe"),
        ("political", "government"), ("party", "government"), ("administration", "government"),
        ("organization", "organization"), ("corporation", "organization"), ("company", "organization"),
        ("group", "organization"), ("society", "organization"),
    ]
    for kw, target in keyword_map:
        if kw in s:
            return target
    return "organization"

# ---------------------------------------------------------------------------
# Relationship types
# ---------------------------------------------------------------------------

RELATIONSHIP_TYPES = {
    "WITHIN",            # Location hierarchy
    "ROUTE_TO",          # Travel route with time
    "LOCATED_AT",        # Character/Faction at location (temporal)
    "MEMBER_OF",         # Character in faction (temporal)
    "BELONGS_TO_CULTURE",# Character cultural affiliation
    "GOVERNS",           # Faction governs location
    "CONSTRAINS",        # Rule constrains concept/character/faction
    "VIOLATED_BY",       # Rule violated by event
    "BEFORE",            # Temporal ordering of events
    "CAUSES",            # Causal chain between events
    "OCCURS_AT",         # Event at location
    "ORIGINATES_FROM",   # Culture from location
    "KNOWS_ABOUT",       # Character knowledge (temporal)
    "POSSESSES",         # Character/Faction owns item (temporal)
    "HOLDS_OFFICE",      # Character → Office (temporal: start_chapter, end_chapter)
    "OFFICE_OF",         # Office → Faction (the collective the office belongs to)
    # T-4.2.6.A: First-class typed edge with temporal bounds + quality.
    # Registered for Phase B emission; not emitted by current extraction prompt.
    "RELATIONSHIP",      # Character ↔ Character (or other) with temporal bounds + quality
    # T-4.2.6.B Phase B: bitemporal character-relationship projection.
    # KINSHIP — biological/legal family ties.
    "PARENT_OF", "CHILD_OF", "SIBLING_OF", "SPOUSE_OF", "RELATIVE_OF",
    # AFFINITY — chosen affective bonds.
    "ALLY_OF", "FRIEND_OF", "RIVAL_OF", "ENEMY_OF", "ESTRANGED_FROM",
    "ROMANTIC_PARTNER_OF",
    # ROLE — asymmetric structural roles.
    "MENTOR_OF", "EMPLOYS", "SERVES", "OWES", "PROTECTS",
    "INVESTIGATES", "DEPENDS_ON",
    # SITUATIONAL — temporary co-presence / co-action.
    "COHABITS_WITH", "TRAVELS_WITH", "CONFLICTS_WITH", "PURSUES",
    "COLLABORATES_WITH",
    # Phase B participation + materialized state.
    "PARTICIPATE_IN",        # Character → Event with role qualifier
    "WBRelationshipState",   # Character → Character open-interval current-state edge (B.4)
}

# ---------------------------------------------------------------------------
# T-4.2.6.B Phase B — character-relationship vocabulary (four-tier seed)
# ---------------------------------------------------------------------------

CHARACTER_RELATIONSHIP_TYPES = {
    "KINSHIP":    {"PARENT_OF", "CHILD_OF", "SIBLING_OF", "SPOUSE_OF", "RELATIVE_OF"},
    "AFFINITY":   {"ALLY_OF", "FRIEND_OF", "RIVAL_OF", "ENEMY_OF",
                   "ESTRANGED_FROM", "ROMANTIC_PARTNER_OF"},
    "ROLE":       {"MENTOR_OF", "EMPLOYS", "SERVES", "OWES", "PROTECTS",
                   "INVESTIGATES", "DEPENDS_ON"},
    "SITUATIONAL":{"COHABITS_WITH", "TRAVELS_WITH", "CONFLICTS_WITH",
                   "PURSUES", "COLLABORATES_WITH"},
}

ALL_CHARACTER_RELATIONSHIP_TYPES = {
    t for tier in CHARACTER_RELATIONSHIP_TYPES.values() for t in tier
}

# Properties allowed on a character-relationship edge.
RELATIONSHIP_QUALIFIERS = {
    "type",           # one of ALL_CHARACTER_RELATIONSHIP_TYPES (also stored as edge label)
    "valence",        # affectionate / hostile / neutral / ambivalent
    "power_balance",  # equal / a_dominant / b_dominant
    "dynamic_phrase", # raw Character-Clerk phrase for traceability
    "phase_index",    # ordinal of the source phase in relationships.json
    "cambridge_shape",# rise / decline / u_shape / oscillating (from Character Clerk)
}

# Roles a character can play in a participation edge.
PARTICIPATION_ROLES = {
    "initiator",      # the actor who drove the event
    "responder",      # the target / reactor
    "witness",        # present but not an actor
    "subject",        # the event happened to them
    "agent",          # the event was caused by them
    "participant",    # generic fallback when role can't be classified
}

# Sub-categorization of WBEvent nodes emitted by the Phase B projector.
EVENT_KINDS = {
    "power_shift",          # WBPowerShift in design — power-balance change between characters
    "trajectory_snapshot",  # WBTrajectorySnapshot — per-chapter relationship state snapshot
    "extracted",            # default for Phase A extraction-time Events (existing data)
}


def coerce_relationship_type(s: str | None) -> str:
    """Map a freeform LLM- or Character-Clerk-emitted dynamic phrase to the
    four-tier seed vocabulary. Default RELATIONSHIP (the generic fallback).

    Keyword matching uses word-boundary regex (`\\bword`) to avoid the
    substring false positives ("son" in "lia**son**" → CHILD_OF, "kin" in
    "brea**king**" → RELATIVE_OF, "ally" in "actu**ally**" → ALLY_OF) found
    in the 2026-04-30 vocab audit on private_manuscript_v2.

    Order is meaningful: more specific keywords first (ROMANTIC before FRIEND
    before COLLABORATES), so phrases like "deepening romantic partnership"
    land in ROMANTIC_PARTNER_OF, not COLLABORATES_WITH or FRIEND_OF.
    """
    if not s:
        return "RELATIONSHIP"
    s_norm = s.strip().lower()
    if not s_norm:
        return "RELATIONSHIP"
    # Direct match (downstream feeds already-mapped types back through).
    upper = s_norm.upper().replace(" ", "_").replace("-", "_")
    if upper in ALL_CHARACTER_RELATIONSHIP_TYPES:
        return upper
    # Compiled-once keyword map (see _RELATIONSHIP_KEYWORD_PATTERNS below).
    for pattern, target in _RELATIONSHIP_KEYWORD_PATTERNS:
        if pattern.search(s_norm):
            return target
    return "RELATIONSHIP"


# Keyword keys checked in declaration order; more specific patterns first.
# Each entry: (raw_keyword, target_type). The compiled regex is
# `\b{re.escape(keyword)}` — start-of-word anchor with no end-anchor, so
# "father" matches "fathered" but not "godfather" wouldn't (which is fine —
# either reading is plausibly kinship-adjacent).
_RELATIONSHIP_KEYWORD_RAW: list[tuple[str, str]] = [
    # ---- KINSHIP (concrete familial roles) ----
    ("parent", "PARENT_OF"), ("father", "PARENT_OF"),
    ("mother", "PARENT_OF"), ("paternal", "PARENT_OF"),
    ("maternal", "PARENT_OF"), ("dad", "PARENT_OF"),
    ("mom", "PARENT_OF"), ("papa", "PARENT_OF"), ("mama", "PARENT_OF"),
    ("daughter", "CHILD_OF"), ("son", "CHILD_OF"),
    ("child", "CHILD_OF"), ("offspring", "CHILD_OF"),
    ("brother", "SIBLING_OF"), ("sister", "SIBLING_OF"),
    ("sibling", "SIBLING_OF"), ("twin", "SIBLING_OF"),
    ("husband", "SPOUSE_OF"), ("wife", "SPOUSE_OF"),
    ("spouse", "SPOUSE_OF"), ("married", "SPOUSE_OF"),
    ("marriage", "SPOUSE_OF"), ("matrimon", "SPOUSE_OF"),
    ("widow", "SPOUSE_OF"),
    ("uncle", "RELATIVE_OF"), ("aunt", "RELATIVE_OF"),
    ("niece", "RELATIVE_OF"), ("nephew", "RELATIVE_OF"),
    ("cousin", "RELATIVE_OF"), ("kinship", "RELATIVE_OF"),
    ("relative", "RELATIVE_OF"), ("relation", "RELATIVE_OF"),
    ("familial", "RELATIVE_OF"), ("family", "RELATIVE_OF"),
    # ---- AFFINITY: ROMANTIC first (catches "romantic partnership"
    # before generic "partnership" → COLLABORATES_WITH) ----
    ("romantic", "ROMANTIC_PARTNER_OF"), ("romance", "ROMANTIC_PARTNER_OF"),
    ("lover", "ROMANTIC_PARTNER_OF"), ("loved one", "ROMANTIC_PARTNER_OF"),
    ("beloved", "ROMANTIC_PARTNER_OF"), ("intimate", "ROMANTIC_PARTNER_OF"),
    ("intimacy", "ROMANTIC_PARTNER_OF"), ("infatuat", "ROMANTIC_PARTNER_OF"),
    ("amorous", "ROMANTIC_PARTNER_OF"),
    ("fianc", "ROMANTIC_PARTNER_OF"),  # fiancé / fiancée (UTF-8 safe lower)
    ("paramour", "ROMANTIC_PARTNER_OF"), ("courting", "ROMANTIC_PARTNER_OF"),
    ("flirtation", "ROMANTIC_PARTNER_OF"),
    # AFFINITY: hostility/severance
    ("estranged", "ESTRANGED_FROM"), ("alienated", "ESTRANGED_FROM"),
    ("severed", "ESTRANGED_FROM"),
    ("enemy", "ENEMY_OF"), ("enemies", "ENEMY_OF"),
    ("hostile", "ENEMY_OF"), ("hostility", "ENEMY_OF"),
    ("hatred", "ENEMY_OF"), ("hated", "ENEMY_OF"),
    ("loathing", "ENEMY_OF"), ("contempt", "ENEMY_OF"),
    ("rival", "RIVAL_OF"), ("antagonist", "RIVAL_OF"),
    ("adversar", "RIVAL_OF"), ("competit", "RIVAL_OF"),
    # AFFINITY: friendship / alliance
    ("friend", "FRIEND_OF"), ("comrade", "FRIEND_OF"),
    ("companion", "FRIEND_OF"), ("camarader", "FRIEND_OF"),
    ("buddy", "FRIEND_OF"),
    ("ally", "ALLY_OF"), ("allies", "ALLY_OF"),
    ("allied", "ALLY_OF"), ("alliance", "ALLY_OF"),
    # ---- ROLE: investigator/captor/legal asymmetry ----
    ("investigat", "INVESTIGATES"), ("interrogat", "INVESTIGATES"),
    ("informant", "INVESTIGATES"), ("witness", "INVESTIGATES"),
    ("suspect", "INVESTIGATES"), ("captor", "INVESTIGATES"),
    ("captive", "INVESTIGATES"), ("captured", "INVESTIGATES"),
    ("accuser", "INVESTIGATES"), ("accused", "INVESTIGATES"),
    ("prosecut", "INVESTIGATES"), ("surveill", "INVESTIGATES"),
    # ROLE: mentor/student
    ("mentor", "MENTOR_OF"), ("apprentice", "MENTOR_OF"),
    ("teacher", "MENTOR_OF"), ("tutor", "MENTOR_OF"),
    ("instructor", "MENTOR_OF"), ("mentee", "MENTOR_OF"),
    ("student", "MENTOR_OF"), ("disciple", "MENTOR_OF"),
    ("guide", "MENTOR_OF"),
    # ROLE: employment
    ("employ", "EMPLOYS"), ("boss", "EMPLOYS"),
    ("supervisor", "EMPLOYS"), ("manager", "EMPLOYS"),
    ("subordinate", "EMPLOYS"), ("foreman", "EMPLOYS"),
    ("hired", "EMPLOYS"),
    # ROLE: service
    ("servant", "SERVES"), ("retainer", "SERVES"),
    ("attendant", "SERVES"), ("master-servant", "SERVES"),
    ("serve", "SERVES"),
    # ROLE: debt/obligation
    ("indebt", "OWES"), ("debt", "OWES"),
    ("beholden", "OWES"), ("owes", "OWES"),
    # ROLE: protection
    ("protect", "PROTECTS"), ("guardian", "PROTECTS"),
    ("defender", "PROTECTS"), ("defends", "PROTECTS"),
    ("shield", "PROTECTS"), ("safeguard", "PROTECTS"),
    # ROLE: dependency / care / rescue
    ("rescuer", "DEPENDS_ON"), ("rescued", "DEPENDS_ON"),
    ("rescue", "DEPENDS_ON"), ("benefactor", "DEPENDS_ON"),
    ("dependent", "DEPENDS_ON"), ("dependency", "DEPENDS_ON"),
    ("reliant", "DEPENDS_ON"), ("supplicant", "DEPENDS_ON"),
    ("caregiver", "DEPENDS_ON"), ("redeem", "DEPENDS_ON"),
    ("savior", "DEPENDS_ON"),
    # ---- SITUATIONAL ----
    ("cohabit", "COHABITS_WITH"), ("housemate", "COHABITS_WITH"),
    ("roommate", "COHABITS_WITH"),
    ("travel", "TRAVELS_WITH"), ("journey", "TRAVELS_WITH"),
    ("voyage", "TRAVELS_WITH"),
    ("conflict", "CONFLICTS_WITH"), ("strained", "CONFLICTS_WITH"),
    ("clash", "CONFLICTS_WITH"), ("friction", "CONFLICTS_WITH"),
    ("tension", "CONFLICTS_WITH"),
    ("pursu", "PURSUES"), ("hunt", "PURSUES"),
    ("chase", "PURSUES"), ("stalker", "PURSUES"),
    ("stalk", "PURSUES"),
    # SITUATIONAL: collaboration (last so romantic/affinity got first crack)
    ("collaborat", "COLLABORATES_WITH"), ("collegial", "COLLABORATES_WITH"),
    ("colleagu", "COLLABORATES_WITH"), ("cooperative", "COLLABORATES_WITH"),
    ("cooperation", "COLLABORATES_WITH"),
    ("partnership", "COLLABORATES_WITH"), ("partner", "COLLABORATES_WITH"),
    ("teammate", "COLLABORATES_WITH"), ("teamwork", "COLLABORATES_WITH"),
    ("coordinat", "COLLABORATES_WITH"), ("co-conspirator", "COLLABORATES_WITH"),
    ("conspirator", "COLLABORATES_WITH"), ("co-investigator", "COLLABORATES_WITH"),
    ("alliance with", "COLLABORATES_WITH"),
]

import re as _re  # noqa: E402

_RELATIONSHIP_KEYWORD_PATTERNS: list[tuple] = [
    (_re.compile(rf"\b{_re.escape(kw)}", _re.IGNORECASE), target)
    for kw, target in _RELATIONSHIP_KEYWORD_RAW
]


def relationship_tier(rel_type: str) -> str | None:
    """Return the tier name (KINSHIP / AFFINITY / ROLE / SITUATIONAL) for a
    rel_type, or None if not in the four-tier seed."""
    for tier, types in CHARACTER_RELATIONSHIP_TYPES.items():
        if rel_type in types:
            return tier
    return None

# ---------------------------------------------------------------------------
# T-4.2.6.B Phase B — bitemporal stamps
# ---------------------------------------------------------------------------

# Per Graphiti (arxiv 2501.13956): every fact carries two temporal stamps.
#   valid_chapter_start / valid_chapter_end — when the fact is true in the story
#   transaction_run_id  / transaction_at    — when this extraction run produced it
BITEMPORAL_FIELDS = {
    "valid_chapter_start", "valid_chapter_end",
    "transaction_run_id", "transaction_at",
}

# Stamp used by the one-shot backfill that retrofits these stamps onto edges
# created in Phase A (T-4.2.6.A) before the bitemporal write path existed.
BITEMPORAL_BACKFILL_RUN_ID = "phase_a_2026_04_30_backfill"

# ---------------------------------------------------------------------------
# Chronology capability (T-4.2.6 Phase A) — additive event metadata
# ---------------------------------------------------------------------------

# narrative_status: where the Event sits in the manuscript's reveal economy.
NARRATIVE_STATUS_VALUES = {
    "narrated",              # On-page, fully dramatized in the prose
    "implied",               # On-page in effect but not directly shown
    "off_page_canonical",    # Off-page backstory or off-screen event treated as real
    "cut",                   # Was once narrated; removed in revision (kept for tracking)
    "under_consideration",   # Author/editor candidate event, not yet committed
}

# reveal_schedule.kind: how the Event surfaces to the reader.
REVEAL_KIND_VALUES = {
    "explicit",  # Stated outright
    "hinted",    # Foreshadowed, suggested
    "exposed",   # Revealed after a deliberate concealment
}


def coerce_narrative_status(s: str | None,
                            default: str = "off_page_canonical") -> str:
    """Map a freeform LLM-emitted narrative_status to the allowed set.

    Default is 'off_page_canonical' because the existing world_history
    extraction emits backstory events (is_backstory=True) — they are by
    definition off the page.
    """
    if not s:
        return default
    s = s.strip().lower().replace(" ", "_").replace("-", "_")
    if s in NARRATIVE_STATUS_VALUES:
        return s
    if "narrat" in s or "on_page" in s or "on-page" in s:
        return "narrated"
    if "imply" in s or "implie" in s:
        return "implied"
    if "off" in s or "backstory" in s or "canonical" in s:
        return "off_page_canonical"
    if "cut" in s or "removed" in s or "deleted" in s:
        return "cut"
    if "consider" in s or "candidate" in s or "proposed" in s:
        return "under_consideration"
    return default


def coerce_reveal_kind(s: str | None) -> str | None:
    """Map a freeform LLM-emitted reveal_schedule.kind to the allowed set; None if unmappable."""
    if not s:
        return None
    s = s.strip().lower().replace(" ", "_").replace("-", "_")
    if s in REVEAL_KIND_VALUES:
        return s
    if "explicit" in s or "stated" in s or "direct" in s:
        return "explicit"
    if "hint" in s or "foreshadow" in s or "suggest" in s:
        return "hinted"
    if "expose" in s or "reveal" in s:
        return "exposed"
    return None

# ---------------------------------------------------------------------------
# Confidence levels
# ---------------------------------------------------------------------------

CONFIDENCE_LEVELS = {
    "established": 3,  # Stated multiple times or explicitly defined
    "mentioned": 2,    # Stated once clearly
    "implied": 1,      # Inferred from context
    "uncertain": 0,    # Contradictory evidence
}

SOURCE_TYPES = {"explicit", "implicit", "uncertain"}

# ---------------------------------------------------------------------------
# Extraction categories
# ---------------------------------------------------------------------------

EXTRACTION_CATEGORIES = [
    "political_structures",
    "cultural_systems",
    "world_rules",
    "world_history",
    "economic_structures",
    "geographic_relationships",
    "languages_communication",
    "rule_violations_observed",
]

# ---------------------------------------------------------------------------
# Consistency check types
# ---------------------------------------------------------------------------

CONSISTENCY_CHECKS = {
    "dead_entity_appearance",
    "location_conflict",
    "travel_time_contradiction",
    "rule_violation",
    "knowledge_violation",
    "timeline_contradiction",
    "cultural_inconsistency",
}

CONSISTENCY_SEVERITIES = {"critical", "high", "medium", "low", "info"}

# ---------------------------------------------------------------------------
# Lorebook constants
# ---------------------------------------------------------------------------

LOREBOOK_MAX_PRIORITY = 1000
LOREBOOK_DEFAULT_PRIORITY = 500
LOREBOOK_ALWAYS_ON_PRIORITY = 1000
