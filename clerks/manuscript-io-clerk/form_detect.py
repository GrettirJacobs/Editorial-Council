"""Deterministic FORM detection for the manuscript-io clerk (A11 Inc-2).

The debate loop scored Congreve's *The Way of the World* — a stage play — with
prose-fiction metrics (psychic distance, filtering verbs, show-vs-tell), because
the pipeline had no FORM signal and treated every work as a novel. This module
writes a deterministic ``form`` into the manifest so ``profiles.select_profile``
can route a play to the ``drama`` profile (which drops the chapter-prose machinery).

Scope (deliberately narrow, the project guidelines4): distinguish a STAGE PLAY ("drama") from
prose ("novel"). Fable / short_story are routed by SCALE (word count) in
``profiles.select_profile`` already, so prose defaults to "novel" — the
zero-regression anchor. $0, stdlib-only, hermetically testable.

PROVISIONAL thresholds (§8 — measure on a real short/drama corpus before locking);
the tests pin the MECHANISM (a play routes to drama, prose stays novel), not the
exact cutoffs.
"""
from __future__ import annotations

import re

# A play is reliably marked by (1) a high density of SPEAKER CUES — a short speaker
# name at line start ending in '.'/':' then the spoken line — AND (2) the act/scene
# + stage-direction scaffolding prose never has. Requiring BOTH (a double-gate)
# makes a false "drama" on prose very unlikely; we default to "novel" otherwise.
_SPEAKER_CUE_RE = re.compile(r"^\s{0,6}[A-Z][A-Za-z][A-Za-z.'\- ]{0,26}[.:]\s+\S")
_ACT_SCENE_RE = re.compile(
    r"^\s*(ACT|SCENE)\b[ .]*([IVXLC0-9]|THE\b|ONE\b|TWO\b|THREE\b|FIRST\b|SECOND\b|THIRD\b)",
    re.IGNORECASE)
_STAGE_DIR_RE = re.compile(r"^\s*(\[.+\]\s*$|\(.+\)\s*$|(Enter|Exeunt|Exit|Re-enter)\b)")

_DRAMA_CUE_RATIO = 0.18      # PROVISIONAL (§8): strong speaker-cue density
_MIN_STRUCTURAL = 2          # >=2 act/scene headers or stage directions
_MIN_LINES = 20              # too little structure below this to call a play
_SCAN_CHAR_CAP = 400_000     # form is uniform; bound cost on giants


def detect_form(text: str) -> str:
    """Return a deterministic FORM label for the manifest: ``"drama"`` for a stage
    play, else ``"novel"`` (prose; SCALE then routes fable/short_story downstream).
    Conservative double-gate — speaker-cue density AND act/scene/stage-direction
    structure — so prose never false-positives into ``drama``."""
    if not text or not text.strip():
        return "novel"
    lines = [ln for ln in text[:_SCAN_CHAR_CAP].splitlines() if ln.strip()]
    if len(lines) < _MIN_LINES:
        return "novel"
    cues = sum(1 for ln in lines if _SPEAKER_CUE_RE.match(ln))
    cue_ratio = cues / len(lines)
    structural = sum(1 for ln in lines
                     if _ACT_SCENE_RE.match(ln) or _STAGE_DIR_RE.match(ln))
    if cue_ratio >= _DRAMA_CUE_RATIO and structural >= _MIN_STRUCTURAL:
        return "drama"
    return "novel"
