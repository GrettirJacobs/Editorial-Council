"""A11 Inc-1 — (form & scale)-adaptive analysis profiles.

ONE selector that maps a manuscript's manifest to a ``Profile`` = the set of
pipeline stages that should run for that work's FORM and SCALE. A fable is
analyzed on its own terms (no multi-chapter pacing / plot-thread machinery that
would manufacture "degraded" brief sections on a tiny text); a novel runs the
full stage set exactly as before.

This is a selector-EXTENSION of the existing pipeline, NOT a new engine
(design: ``design-docs/Phase3_Assessment_2026_06_23/REPORT_4_Flexibility_Research.md``).
The ``novel`` profile is the full current stage set, so any work that selects it
behaves byte-identically to pre-A11 — the zero-regression anchor.

PROVISIONAL — confirm/tune, do NOT treat as frozen truth (REPORT_4 §5/§6):
  * the per-form STAGE MEMBERSHIP below (REPORT_4 §6, "stage membership per form
    — confirm which dimensions each form runs on its own terms");
  * the SCALE word thresholds (REPORT_4 §5, "scale thresholds are guesses —
    MEASURE on the real corpus before locking"; the project guidelines8 test-before-redesign).
Both are plain constants here, editable in seconds. The tests pin the MECHANISM
(a profile's stage-omission is honored end-to-end), not these specific numbers.
``select_profile`` defaults to ``novel`` and only routes DOWN on a clear small-
word signal, so the entire live corpus (smallest extant manifest ~20k words)
stays ``novel`` until a genuinely short work is ingested — no drain regression.

The manifest carries no explicit FORM field yet (the ``mio`` ``form`` field is the
later precision upgrade, REPORT_4 §6), so Inc-1 infers form from SCALE alone;
``drama`` / ``short_story`` / ``fable`` are additionally reachable explicitly via
the pipeline ``--profile`` override (for force/inspect and the kill-criterion test).
"""

from __future__ import annotations

from dataclasses import dataclass


# The full novel stage set = every stage in ``pipeline.STAGES``. Kept as a literal
# here (NOT imported from pipeline) so profiles.py carries no import cycle with
# pipeline.py. The "novel == full STAGES" invariant is asserted by a TEST against
# pipeline.STAGES, not silently coupled: if a stage is added to pipeline.STAGES
# the test fails loudly and this tuple is updated deliberately.
_NOVEL_STAGES = (
    "ingest", "evaluate", "continuity", "outline", "style_guide", "voice",
    "plot_detect", "plot_integrity", "plot_integration", "character", "theme",
    "worldbuilding", "pacing", "briefing", "annotation",
)


@dataclass(frozen=True)
class Profile:
    """An immutable (form/scale) -> stage-set selection.

    ``stages`` is the set of pipeline stage names this form runs. ``assess_breadth``
    judges breadth against THIS set: a dimension a profile omits is not part of the
    work's breadth contract — it is "breadth-complete", not "degraded".

    (A future ``stage_models`` field — per-profile backend overrides, e.g. the
    novel_giant continuity backend, REPORT_4 §6 — folds in at Inc-3/A6; Inc-1
    keeps the dataclass minimal.)
    """

    name: str
    stages: frozenset


def _p(name: str, stages) -> Profile:
    return Profile(name=name, stages=frozenset(stages))


# --- Profiles (PROVISIONAL memberships — REPORT_4 §6) -----------------------
# novel       : the full set -> zero-regression anchor (== pipeline.STAGES keys).
# short_story : a complete small narrative minus the multi-thread-plot
#               (plot_detect/plot_integration) + worldbuilding enrichment + docx
#               annotation machinery that is overkill on a short piece.
# fable       : moral/theme + structure + prose only — no continuity / character-
#               arc / pacing / plot-thread analysis (a <~1.5k parable has none).
# drama       : dialogue + character + theme + act/scene structure; drop chapter-
#               based pacing, the novel plot-thread machinery, worldbuilding, and
#               docx annotation.
PROFILES: dict[str, Profile] = {
    "novel": _p("novel", _NOVEL_STAGES),
    "short_story": _p("short_story", {
        "ingest", "evaluate", "continuity", "outline", "style_guide", "voice",
        "character", "theme", "plot_integrity", "pacing", "briefing",
    }),
    "fable": _p("fable", {
        "ingest", "evaluate", "outline", "style_guide", "voice", "theme",
        "briefing",
    }),
    "drama": _p("drama", {
        "ingest", "evaluate", "continuity", "outline", "style_guide", "voice",
        "character", "theme", "briefing",
    }),
}

# SCALE thresholds in words (PROVISIONAL — REPORT_4 §5; MEASURE before locking).
FABLE_MAX_WORDS = 1_500
SHORT_MAX_WORDS = 7_500

# FORM axis — the mio ``form`` manifest field -> a profile. Only NON-novel
# forms route by FORM; a "novel"/absent/unknown form falls through to SCALE so the
# whole pre-form corpus (no ``form`` field) stays on the byte-identical scale path
# (zero-regression). ``mio.form_detect`` currently emits only "drama"/"novel", so
# drama-routing is the live effect; the fable/short_story rows are forward-compatible
# for when mio emits them.
_FORM_TO_PROFILE = {
    "drama": "drama", "play": "drama", "screenplay": "drama",  # screenplay->drama until Inc-2
    "fable": "fable",
    "short_story": "short_story", "short-story": "short_story",
    "novel": "novel", "novella": "novel",
}


def select_profile(manifest: dict, override: str | None = None) -> Profile:
    """Pick the analysis profile for a work from its manifest.

    Precedence: explicit ``override`` > the manifest ``form`` field (FORM axis) > ``total_word_count`` (SCALE axis). Conservative by design: a
    "novel"/absent/unknown form falls through to SCALE, which itself defaults to
    ``novel`` and only routes DOWN on a clear small-word signal — so a manifest
    with no ``form`` field behaves byte-identically to pre- (zero-regression).

    ``override`` (the pipeline ``--profile`` value) wins; an unknown override raises
    ``ValueError`` (fail-loud, not silent-novel). An unrecognised ``form`` does NOT
    raise (mio is the writer, not a human) — it falls through to SCALE.
    """
    if override is not None:
        if override not in PROFILES:
            raise ValueError(
                f"unknown profile {override!r}; choose from {sorted(PROFILES)}")
        return PROFILES[override]
    form = (manifest.get("form") or "").strip().lower()
    mapped = _FORM_TO_PROFILE.get(form)
    if mapped and mapped != "novel":
        return PROFILES[mapped]
    wc = manifest.get("total_word_count") or 0
    if 0 < wc < FABLE_MAX_WORDS:
        return PROFILES["fable"]
    if 0 < wc < SHORT_MAX_WORDS:
        return PROFILES["short_story"]
    return PROFILES["novel"]
