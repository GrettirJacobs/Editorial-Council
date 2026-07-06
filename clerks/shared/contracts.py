#!/usr/bin/env python3
"""Schema contracts — Pydantic v2 models for pipeline artifacts (PD(1) / CV-9).

The contracts keystone (RESEARCH_SYNTHESIS.md Package D item 1): one model per
exchanged artifact, validated at write (the orchestrator's post-stage check in
pipeline.py `_validate_json_output`) AND at read (briefing_clerk `_load_json`).
Replaces the predicate internals of shared/content_contracts.py (PC(3)) on the
pipeline path — the floor predicates now live ON the models as `floor_issues`
classmethods, message-identical to the PC(3) gates (parity-tested in
test_contracts.py).

Design decisions (2026-06-12 build):
  - Required fields are typed `Any` — presence semantics, exactly matching the
    PC(3) `_require_keys` gates. Types tighten additively in later versions
    once the corpus-wide sweep (`--sweep`) proves them stable (evolution
    discipline: additive-only within a version; removal/retype => version
    bump + dual-read window).
  - `schema_version` defaults to "1.0": real artifacts do not yet carry it;
    the default keeps reads additive. Writers adopt emitting it over time.
  - extra='ignore' in prod; extra='forbid' when COUNCIL_CONTRACTS_STRICT=1 is
    set (CI/strict mode — catches unmodeled-key drift against the goldens).
    Strictness is fixed at import time; run strict checks in a subprocess.
  - The pinned JSON Schemas live in contracts_schema_pin.json (regenerate in
    NON-strict mode via `python3 contracts.py --pin`); test_contracts.py
    diffs current schemas against the pin so silent model drift fails CI.
  - CV-8 reader contract: integrity `seed_audit` carries `orphaned_setups`
    (NOT `orphaned`); pipeline pacing_analysis.json carries `chapters[]` /
    `anomalies[]` (NOT the off-DAG `chapter_summaries` / `findings`).

CLI:
  python3 contracts.py --pin    # regenerate the schema pin file
  python3 contracts.py --sweep  # validate every contracted artifact under
                                # the manuscripts root (no-surprise pass)
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

STRICT = bool(os.environ.get("COUNCIL_CONTRACTS_STRICT"))
_EXTRA = "forbid" if STRICT else "ignore"

# Repo-relative (E / CV-6): honor MANUSCRIPTS_ROOT, else compute from this
# file's location (clerks/shared/contracts.py -> parents[2] is the repo root).
# Resolved inline (not via shared.paths) — this module is imported both as
# ``shared.contracts`` and as bare ``contracts``, so a cross-import is fragile.
_mr = os.environ.get("MANUSCRIPTS_ROOT")
MANUSCRIPTS_ROOT = (Path(_mr).expanduser() if _mr
                    else Path(__file__).resolve().parents[2] / "manuscripts")


class ArtifactModel(BaseModel):
    """Base for all artifact contracts: extra-key policy + version metadata."""
    model_config = ConfigDict(extra=_EXTRA)

    schema_version: str = "1.0"

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        """Minimum-content floor predicate. Empty list = passes.

        Runs only after shape validation passes (same early-return semantics
        as the PC(3) predicates). Override per artifact.
        """
        return []


# ---------------------------------------------------------------------------
# Grounding vocabulary (Package D item 3 — the brief/grounding stack builds
# against this; defined here so sweep and brief share one vocabulary)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# A3 clean-room provenance contract (S1)
#
# The STRUCTURAL answer to the verbatim-leak problem (vs the ever-growing
# VERBATIM_FIELDS denylist, whose `cstart/cend` rot at proved the list
# grows): every offset into a source is paired with a SOURCE IDENTITY carrying a
# rights tier, and the release-safe reference form (SpanRef) holds NO inline
# source text. The four offset vocabularies (char_*/offset_*/g*/c*) converge onto
# SpanRef. A release-tier (public) artifact may carry SpanRefs to PD sources only,
# and no registered verbatim field — enforced by assert_release_safe() below.
# Additive + declarative pre-fork (like verbatim_fields_present): the generation-
# side per-clerk re-prompt + the public materializer are the follow-on increments.
#
# The pure rights/source_id VOCABULARY (PD/IC, combine_rights, make_source_id,
# source_tier) lives in provenance.py — stdlib-only, so clerks WITHOUT pydantic
# can import it (: contracts.py pulls pydantic, which not every clerk venv
# has). contracts owns only the pydantic MODELS + the gate built on that vocab.
# ---------------------------------------------------------------------------

try:
    from provenance import (IC, PD, RIGHTS_TIERS, combine_rights,  # noqa: F401
                            make_source_id, source_tier)
except ImportError:  # pragma: no cover - exercised via the shared.* import path
    from shared.provenance import (IC, PD, RIGHTS_TIERS, combine_rights,  # type: ignore # noqa: F401
                                   make_source_id, source_tier)


class SpanRef(BaseModel):
    """Release-safe reference to a source span — offsets + source identity, with
    NO inline source text. The unified form the four offset vocabularies converge
    onto. Distributable iff its source is PD (``is_distributable``)."""
    model_config = ConfigDict(extra=_EXTRA)

    source_id: str          # "pd:<hash>" | "ic:<hash>"
    char_start: int
    char_end: int
    chapter_id: str | None = None

    @property
    def rights_tier(self) -> str:
        return source_tier(self.source_id)

    @property
    def is_distributable(self) -> bool:
        return self.rights_tier == PD


class Anchor(BaseModel):
    """A verbatim source span backing a claim (<=50-word quote).

    A3 (S1): optionally carries ``source_id`` so the span can be reduced
    to a release-safe ``SpanRef`` (offsets + identity, no quote) for a public
    build. ``quote`` is the tier-gated field — kept in internal/NFSR artifacts,
    dropped from release-tier ones via ``to_span_ref()``. ``source_id`` is
    additive/optional so every existing emitter keeps validating unchanged."""
    model_config = ConfigDict(extra=_EXTRA)

    quote: str
    char_start: int
    char_end: int
    chapter_id: str
    source_id: str | None = None   # A3: PD/IC-tagged source identity (additive)

    def to_span_ref(self) -> SpanRef:
        """The release-safe form: offsets + identity, NO quote. An untagged span
        falls closed to IC (an unprovenanced span is never distributable)."""
        return SpanRef(
            source_id=self.source_id or make_source_id("unknown", IC),
            char_start=self.char_start, char_end=self.char_end,
            chapter_id=self.chapter_id)


# ---------------------------------------------------------------------------
# Verbatim-bearing field registry (S2 — DECLARATIVE ONLY)
#
# The single source-of-truth list of artifact fields that reproduce source
# *expression* — verbatim quotes or character offsets into a manuscript. It is
# the data-plane complement to the fork-boundary doctrine (see
# design-docs/Phase3_Research_2026_06_14/Fork_Boundary_PD_Metadata_and_TierP_ACLs
# §3 bypass table + §2 denylist). At fork day the OSR (public) build's
# release-tier write gate consumes this set to REFUSE any artifact field that
# carries source expression (Decision #7: fail-closed).
#
# NOT enforced today, by design: no "release-tier" concept exists pre-fork, and
# every one of these fields is legitimate inside the internal/NFSR pipeline.
# This block only DECLARES the surface (cheap-now insurance against the list
# rotting as clerks evolve) and ships a non-raising detector. Wiring the gate is
# Phase-3 work once the release-tier exists (S2-enforcement scope, deferred per
# the build decision). Keep this in sync with the research §3 table.
# ---------------------------------------------------------------------------

VERBATIM_FIELDS: frozenset[str] = frozenset({
    "quote",                        # Anchor / gold-bank evidence_spans
    "char_start", "char_end",       # Anchor offsets (grounding path)
    "offset_start", "offset_end",   # gold-bank evidence_spans offsets
    "cstart", "cend",               # plot-clerk relation/spatial offsets ( rot)
    "evidence_spans",               # gold-bank container
    "gstart", "gend",               # plot-clerk diff GoldSpan offsets
    "claim_text", "input_claim_text",  # silver corpus / claim embeddings
    "scene_text",                   # scene-embeddings sidecar (parquet)
    "extraction_text",              # worldbuilding LangExtract verbatim substring ( rot)
    "quoted_text",                  # editorial_findings
    "dialogue_excerpt",             # theme subtext
    "passage",                      # voice flagged_passages[] verbatim quote ( rot)
    "examples",                     # style settled_decisions[].examples[]
    "evidence",                     # theme/style inlined-quote fields
    "observation",                  # voice_profile observations (verbatim phrases)
})


# The copyrightable-EXPRESSION subset of VERBATIM_FIELDS: fields that inline
# actual source TEXT. The release gate rejects these. The complementary fields
# (offsets char_*/offset_*/c*/g*, the evidence_spans container) are position
# METADATA — not copyrightable alone — and ARE the release-safe SpanRef form when
# paired with a PD source_id; they're governed by nonpd_source_ids, not banned.
# Must stay a subset of VERBATIM_FIELDS (asserted in test_contracts).
VERBATIM_TEXT_FIELDS: frozenset[str] = frozenset({
    "quote", "claim_text", "input_claim_text", "scene_text", "extraction_text",
    "quoted_text", "dialogue_excerpt", "passage", "examples", "evidence", "observation",
})


def verbatim_text_present(data: Any, _path: tuple[str, ...] = ()) -> list[str]:
    """Dotted paths of any VERBATIM_TEXT_FIELDS (inline source expression) in
    `data`. The release-gate complement to verbatim_fields_present: it flags only
    copyrightable text, not the release-safe SpanRef offsets. Never raises."""
    found: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            here = _path + (str(k),)
            if k in VERBATIM_TEXT_FIELDS:
                found.append(".".join(here))
            found.extend(verbatim_text_present(v, here))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            found.extend(verbatim_text_present(v, _path + (f"[{i}]",)))
    return found


def verbatim_fields_present(data: Any, _path: tuple[str, ...] = ()) -> list[str]:
    """Dotted paths of any VERBATIM_FIELDS occurring in `data` (recursive).

    Declarative detector — never raises. The fork-day release gate will refuse
    on a non-empty result; pre-fork it documents/locates the verbatim surface
    in an artifact. Returns [] for non-container input.
    """
    found: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            here = _path + (str(k),)
            if k in VERBATIM_FIELDS:
                found.append(".".join(here))
            found.extend(verbatim_fields_present(v, here))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            found.extend(verbatim_fields_present(v, _path + (f"[{i}]",)))
    return found


def nonpd_source_ids(data: Any, _path: tuple[str, ...] = ()) -> list[str]:
    """Dotted paths of any ``source_id`` pointing at a non-PD (IC/unknown)
    source. The provenance complement to verbatim_fields_present: even a
    quote-free SpanRef must not ship if it dereferences a non-PD source. Never
    raises; fail-closed (a malformed source_id reads as IC)."""
    found: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            here = _path + (str(k),)
            if k == "source_id" and isinstance(v, str) and source_tier(v) != PD:
                found.append(".".join(here))
            found.extend(nonpd_source_ids(v, here))
    elif isinstance(data, list):
        for i, v in enumerate(data):
            found.extend(nonpd_source_ids(v, _path + (f"[{i}]",)))
    return found


class ReleaseTierViolation(Exception):
    """A release-tier (public) artifact carries source expression or non-PD
    provenance — the fork-day fail-closed condition."""


def assert_release_safe(data: Any) -> None:
    """Fail-closed release-tier write gate (A3 S1). Refuse to emit an artifact
    into a PUBLIC build if it carries ANY inline source-TEXT field
    (VERBATIM_TEXT_FIELDS) OR ANY ``source_id`` pointing at a non-PD source. Bare
    offsets / SpanRefs to PD sources PASS — they are the release-safe reference
    form (no copyrightable text). The Phase-4 public materializer calls this on
    every shippable artifact; raises ``ReleaseTierViolation`` on violation.
    Pre-fork nothing calls it — additive, like the detectors above (the
    release-tier concept arrives with the fork). This is the first concrete,
    testable EC-cleanroom (exit-ladder rung 2) check."""
    text = verbatim_text_present(data)
    nonpd = nonpd_source_ids(data)
    if text or nonpd:
        raise ReleaseTierViolation(
            f"release-tier artifact carries source expression {text} "
            f"and/or non-PD provenance {nonpd}")


def _strip_text_fields(data: Any) -> Any:
    """Deep copy of ``data`` with every VERBATIM_TEXT_FIELDS key dropped, leaving
    the release-safe SpanRef form (offsets + ``source_id``). Containers are
    rebuilt; scalars pass through. Pure — does not mutate the input."""
    if isinstance(data, dict):
        return {k: _strip_text_fields(v) for k, v in data.items()
                if k not in VERBATIM_TEXT_FIELDS}
    if isinstance(data, list):
        return [_strip_text_fields(v) for v in data]
    return data


def reduce_to_release_safe(data: Any) -> Any:
    """Reduce an internal artifact to its release-safe projection — the public
    materializer's core transform (A3 S1, the A4 gate consumer).

    Drops every inline source-TEXT field (``VERBATIM_TEXT_FIELDS`` — the
    copyrightable expression) while KEEPING the release-safe SpanRef form (offsets
    + ``source_id``). So an ``Anchor`` ``{quote, char_start, char_end, source_id}``
    becomes ``{char_start, char_end, source_id}``. Then ``assert_release_safe`` is
    run on the result: for a PD-sourced (or untagged-offset) artifact it passes by
    construction; a remaining **non-PD** ``source_id`` raises ``ReleaseTierViolation``
    — that span dereferences encumbered source and the work does not belong in a
    public build (fail-closed, not silently dropped). Pure; returns a new object."""
    reduced = _strip_text_fields(data)
    assert_release_safe(reduced)
    return reduced


# ---------------------------------------------------------------------------
# Content-overlap tripwire (A3 / — the by-CONTENT complement to the
# by-NAME denylist gate above)
#
# The audit (design-docs/Phase3_Audit_2026_06_20 D2) found the verbatim leak is a
# CLASS, not a list: an unregistered generic text key (themes on_the_nose `text`,
# worldbuilding `description` / lorebook `text`, relations `raw`, …) reproduces
# verbatim source yet is invisible to VERBATIM_TEXT_FIELDS — so reduce_to_release_safe
# ships it and assert_release_safe still reports clean. A name-list can NEVER close
# this (a bare "text" key is indistinguishable from legitimate metadata). The only
# catch-all is by CONTENT: after reduction, no surviving string may reproduce a
# verbatim run of the work's OWN source.
#
# Method = the community-standard near-duplicate primitive: k-word shingle
# CONTAINMENT (not whole-doc Jaccard). Normalize source + candidate identically,
# then flag any candidate string sharing an exact k-consecutive-word run with the
# source. k=8 catches a leaked sentence fragment (the proven on_the_nose leak is 9
# words) while a coincidental 8-word verbatim run of legitimate analytical metadata
# is vanishingly rare. k is the one tunable knob (the precision/recall posture);
# lower it for more recall, raise it for fewer false positives.
# ---------------------------------------------------------------------------

SOURCE_OVERLAP_SHINGLE_K = 8   # min consecutive verbatim source words flagged

_WORD_SPLIT_RE = re.compile(r"[\W_]+", re.UNICODE)
# The complement of _WORD_SPLIT_RE: one token = a maximal run of word chars (minus
# underscore), i.e. exactly what _normalize_words yields, but WITH char offsets so a
# verbatim run can be redacted in place inside prose. Same class on both sides keeps
# the prose path's word boundaries identical to the shingle path's.
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _normalize_words(text: str) -> list[str]:
    """Lowercase, fold every run of non-word chars to a boundary, split to words.
    Applied identically to source and candidate so a verbatim run matches across
    whitespace/punctuation/accent-adjacent differences."""
    return _WORD_SPLIT_RE.sub(" ", text.lower()).split()


def _shingles(words: list[str], k: int) -> set[str]:
    """The set of k-consecutive-word shingles of `words` (empty if < k words)."""
    if len(words) < k:
        return set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


class SourceMatcher:
    """A work's source text as a k-word-shingle set for verbatim-overlap tests.

    Built ONCE per work (the public materializer's per-work setup); each candidate
    string is then an O(words) membership check. ``overlap(text)`` returns the first
    shared k-word shingle (the leaked run) or None. Shingles are stored as strings
    (NOT process-randomized hashes) so a CI flag is reproducible across runs."""

    def __init__(self, source_text: str, k: int = SOURCE_OVERLAP_SHINGLE_K):
        self.k = k
        self._shingles = _shingles(_normalize_words(source_text), k)

    def overlap(self, text: str) -> str | None:
        if not isinstance(text, str) or not self._shingles:
            return None
        for sh in _shingles(_normalize_words(text), self.k):
            if sh in self._shingles:
                return sh
        return None


def source_overlap_paths(data: Any, matcher: SourceMatcher,
                         _path: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """``(dotted_path, leaked_shingle)`` for every string value in ``data`` that
    reproduces a verbatim k-word run of the source — the by-content catch-all that
    closes the unregistered-text-key class the name denylist cannot. Runs on the
    REDUCED artifact (post reduce_to_release_safe), so it flags only text that would
    actually SHIP. Never raises; returns [] for a degenerate (sub-k) source."""
    if isinstance(data, str):
        hit = matcher.overlap(data)
        return [(".".join(_path) or "<root>", hit)] if hit else []
    if isinstance(data, dict):
        out: list[tuple[str, str]] = []
        for k, v in data.items():
            out.extend(source_overlap_paths(v, matcher, _path + (str(k),)))
        return out
    if isinstance(data, list):
        out = []
        for i, v in enumerate(data):
            out.extend(source_overlap_paths(v, matcher, _path + (f"[{i}]",)))
        return out
    return []


def redact_source_overlap(data: Any, matcher: SourceMatcher) -> Any:
    """Deep copy of ``data`` with every string that reproduces a verbatim k-word
    source run replaced by a deterministic placeholder ``[redacted-pd-span:<hash>]``
    — the by-CONTENT complement to ``_strip_text_fields`` (which drops by name). The
    public materializer's redaction step (, Hybrid): it makes the public
    projection clean for the unregistered-text class the name denylist misses,
    WITHOUT re-running the work.

    Deterministic (same input string -> same placeholder), so referential links
    between identifier fields survive redaction — a lorebook ``uid`` and a
    relationship ``from_uid`` that both encode the same quote map to the same
    placeholder, while two distinct quotes stay distinct. Pure; does not mutate the
    input. Idempotent by construction: a placeholder normalizes to < k words, so it
    shares no shingle with the source — ``source_overlap_paths`` of the result is
    empty (the materializer self-asserts this). For fields where the reference has
    value, the separate fix-at-source track replaces this with a proper SpanRef."""
    if isinstance(data, str):
        if matcher.overlap(data):
            digest = hashlib.sha1(data.encode("utf-8")).hexdigest()[:8]
            return f"[redacted-pd-span:{digest}]"
        return data
    if isinstance(data, dict):
        return {k: redact_source_overlap(v, matcher) for k, v in data.items()}
    if isinstance(data, list):
        return [redact_source_overlap(v, matcher) for v in data]
    return data


# ---------------------------------------------------------------------------
# Prose text-scrub (A4) — the .md-deliverable analog of the JSON path
# above. The public materializer ships analytical PROSE too (editorial_brief.md is
# the primary OSR deliverable; the per-clerk reports embed excerpts more heavily —
# style_guide.md ran ~46% verbatim on one work). The JSON path is whole-value
# (a field is atomic); prose must be SPAN-level so a leaked quote inside an
# analytical sentence is redacted while the surrounding analysis survives.
#
# `source.txt`-equivalent prose (the rendered manuscript working_copy.md, raw
# chapter dumps) is NOT a deliverable and is excluded by the materializer, not
# scrubbed — span-redacting an 85%-verbatim file yields a useless husk.
# ---------------------------------------------------------------------------

def _verbatim_word_spans(text: str, matcher: SourceMatcher) -> list[tuple[int, int]]:
    """``(char_start, char_end)`` of every MAXIMAL run of ≥k consecutive words in
    ``text`` that reproduces the source verbatim (k = the matcher's shingle width).

    A word is tainted if it falls in ANY matching k-window; adjacent tainted words
    coalesce into one maximal run (so a leaked quote longer than k is redacted as a
    single span, not k-word fragments). Offsets index the ORIGINAL ``text`` so the
    redactor can splice without disturbing surrounding punctuation. ``[]`` if the
    source is degenerate (sub-k) or nothing overlaps."""
    if not isinstance(text, str) or not matcher._shingles:
        return []
    toks = list(_WORD_TOKEN_RE.finditer(text))
    words = [t.group(0).lower() for t in toks]
    k = matcher.k
    if len(words) < k:
        return []
    tainted = [False] * len(words)
    for i in range(len(words) - k + 1):
        if " ".join(words[i:i + k]) in matcher._shingles:
            for j in range(i, i + k):
                tainted[j] = True
    spans: list[tuple[int, int]] = []
    j = 0
    while j < len(words):
        if tainted[j]:
            start = j
            while j < len(words) and tainted[j]:
                j += 1
            spans.append((toks[start].start(), toks[j - 1].end()))
        else:
            j += 1
    return spans


def prose_overlap_runs(text: str, matcher: SourceMatcher) -> list[tuple[int, str]]:
    """``(line_no, run_excerpt)`` for each maximal verbatim source run in prose —
    the .md analog of ``source_overlap_paths`` for the materializer's strict
    ``--verify`` detector. ``line_no`` is 1-based; ``run_excerpt`` is the leaked
    text (truncated). Never raises; ``[]`` for clean prose."""
    out: list[tuple[int, str]] = []
    for cs, ce in _verbatim_word_spans(text, matcher):
        line_no = text.count("\n", 0, cs) + 1
        run = text[cs:ce]
        out.append((line_no, run[:80] + ("…" if len(run) > 80 else "")))
    return out


def redact_prose_overlap(text: str, matcher: SourceMatcher) -> str:
    """``text`` with every maximal verbatim source run replaced by the deterministic
    ``[redacted-pd-span:<hash>]`` placeholder — the span-level, prose complement of
    ``redact_source_overlap``. Surrounding non-verbatim analysis is preserved. Pure;
    deterministic (same run → same placeholder). Idempotent: a placeholder
    normalizes to < k words so it shares no shingle with the source —
    ``prose_overlap_runs`` of the result is empty (the materializer self-asserts)."""
    spans = _verbatim_word_spans(text, matcher)
    if not spans:
        return text
    parts: list[str] = []
    prev = 0
    for cs, ce in spans:
        digest = hashlib.sha1(text[cs:ce].encode("utf-8")).hexdigest()[:8]
        parts.append(text[prev:cs])
        parts.append(f"[redacted-pd-span:{digest}]")
        prev = ce
    parts.append(text[prev:])
    return "".join(parts)


# ---------------------------------------------------------------------------
# Per-artifact models (field order mirrors the PC(3) _require_keys order so
# missing-key issue ordering is identical)
# ---------------------------------------------------------------------------

class ContinuityInventory(ArtifactModel):
    characters: Any
    timeline: Any = None
    settings: Any = None
    established_facts: Any = None
    chapter_summaries: Any = None
    last_updated: Any = None


class Outline(ArtifactModel):
    metadata: Any
    chapters: Any
    scenes: Any
    plot_threads: Any = None
    themes: Any = None
    seeds: Any = None
    character_arcs: Any = None

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        issues: list[str] = []
        n_chapters = len(data["chapters"])
        n_scenes = len(data["scenes"])
        if n_chapters < 1:
            issues.append("cardinality: 0 chapters (floor: >=1)")
        elif n_scenes < n_chapters:
            issues.append(f"cardinality: {n_scenes} scenes < {n_chapters} "
                          f"chapters (floor: scenes >= chapters)")
        return issues


class CharacterArcs(ArtifactModel):
    metadata: Any
    arcs: Any
    brief_mentions: Any = None

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        if len(data["arcs"]) < 1:
            return ["cardinality: 0 arcs (floor: >=1)"]
        return []


class CharacterHealth(ArtifactModel):
    overall_health: Any
    findings: Any
    scene_crowding: Any = None


class Themes(ArtifactModel):
    metadata: Any
    thematic_threads: Any
    tension_pairs: Any = None
    character_theme_map: Any = None
    controlling_idea_candidates: Any = None
    directness_assessment: Any = None
    genre_thematic_alignment: Any = None


class Subtext(ArtifactModel):
    summary: Any
    findings: Any
    metadata: Any = None


class PlotDetection(ArtifactModel):
    # primary_framework is required for a real detection, but optional at the
    # shape layer so the EG-3 graceful-Neo4j marker ({graph_store:
    # not_configured}) validates as a legitimate degraded artifact rather than a
    # contract violation. The presence floor below still guards the
    # normal (graph-connected) case.
    primary_framework: Any = None
    secondary_frameworks: Any = None
    archetypes: Any = None
    devices_detected: Any = None
    structural_divergences: Any = None
    emotional_arc: Any = None
    summary: Any = None
    # EG-3: graceful-Neo4j marker fields (mirrors worldbuilding's
    # graph_store); declared so STRICT extra='forbid' accepts the marker.
    graph_store: Any = None
    note: Any = None

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        # A "not_configured" marker is a valid degraded artifact (Neo4j absent).
        if data.get("graph_store") == "not_configured":
            return []
        # primary_framework is shape-optional (so the marker validates), so the
        # missing-vs-empty distinction lives here — mirrors content_contracts'
        # _require_keys + empty-check, preserving cross-system parity.
        if "primary_framework" not in data:
            return ["missing key: primary_framework"]
        if not data["primary_framework"]:
            return ["empty primary_framework (zero-yield detection)"]
        return []


class StyleGuide(ArtifactModel):
    manuscript_voice: Any
    settled_decisions: Any
    craft_patterns: Any = None
    deliberate_choices: Any = None
    craft_concerns: Any = None
    trade_offs: Any = None
    vale_summary: Any = None
    chapters_analyzed: Any = None
    manuscript_id: Any = None
    generated: Any = None

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        if len(data["settled_decisions"]) < 1:
            return ["cardinality: 0 settled_decisions (floor: >=1)"]
        return []


class VoiceProfile(ArtifactModel):
    voice_observations: Any
    chapters_analyzed: Any
    manuscript_id: Any = None
    generated: Any = None
    version: Any = None
    assessment_distribution: Any = None
    rolling_delta_summary: Any = None
    dspy_status: Any = None

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        issues: list[str] = []
        if len(data["voice_observations"]) < 1:
            issues.append("cardinality: 0 voice_observations (floor: >=1)")
        if not data["chapters_analyzed"]:
            issues.append("cardinality: 0 chapters_analyzed (floor: >=1)")
        return issues


class PacingAnalysis(ArtifactModel):
    """Pipeline pacing artifact (pacing-clerk). Previously uncontracted —
    the CV-8 vestigial schema (`chapter_summaries`/`findings`) is NOT this."""
    chapters: Any
    anomalies: Any = None
    manuscript_id: Any = None
    total_chapters: Any = None
    total_words: Any = None
    avg_chapter_length: Any = None
    chapter_length_variance: Any = None
    overall_dialogue_ratio: Any = None
    model_used: Any = None

    @classmethod
    def floor_issues(cls, data: dict) -> list[str]:
        if len(data["chapters"]) < 1:
            return ["cardinality: 0 pacing chapters (floor: >=1)"]
        return []


class IntegrityAnalysis(ArtifactModel):
    """Plot-integrity artifact. Previously uncontracted. CV-8 reader
    contract: seed_audit carries `orphaned_setups` (entries carry `seed_id`)."""
    seed_audit: Any
    manuscript_id: Any = None
    subplot_weaving: Any = None
    causality: Any = None


# Artifact rel-path (under MANUSCRIPTS_ROOT/<id>/) -> model.
MODELS: dict[str, type[ArtifactModel]] = {
    "continuity/inventory.json": ContinuityInventory,
    "outline/outline.json": Outline,
    "characters/arcs.json": CharacterArcs,
    "characters/health.json": CharacterHealth,
    "themes/themes.json": Themes,
    "themes/subtext.json": Subtext,
    "plot/detection.json": PlotDetection,
    "style/style_guide.json": StyleGuide,
    "voice/voice_profile.json": VoiceProfile,
    "pacing/pacing_analysis.json": PacingAnalysis,
    "integrity/analysis.json": IntegrityAnalysis,
}


# ---------------------------------------------------------------------------
# Validation API (call surface identical to content_contracts.validate_artifact)
# ---------------------------------------------------------------------------

def _shape_issues(exc: ValidationError) -> list[str]:
    """Convert pydantic errors to PC(3)-style issue strings."""
    issues = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        if err["type"] == "missing":
            issues.append(f"missing key: {loc}")
        elif err["type"] == "extra_forbidden":
            issues.append(f"unexpected key: {loc} (strict mode)")
        else:
            issues.append(f"{loc}: {err['msg']}")
    return issues


def validate_artifact(rel_path: str, data: dict, ctx: dict | None = None) -> list[str]:
    """Run the schema contract for one artifact. Empty list = passes.

    Unknown rel_paths pass (no contract registered) — the orchestrator's
    existence/parse checks still apply to them. `ctx` is accepted for call-
    surface parity with content_contracts (currently unused).
    """
    model = MODELS.get(rel_path)
    if model is None:
        return []
    try:
        model.model_validate(data)
    except ValidationError as e:
        return _shape_issues(e)
    return model.floor_issues(data)


def validate_known(path: Path, data: Any) -> list[str]:
    """Reader-side hook: validate `data` if `path`'s last two components
    match a registered contract; non-dict or unregistered paths pass."""
    if not isinstance(data, dict) or len(path.parts) < 2:
        return []
    rel = "/".join(path.parts[-2:])
    return validate_artifact(rel, data)


# ---------------------------------------------------------------------------
# CLI: schema pin + corpus-wide no-surprise sweep
# ---------------------------------------------------------------------------

_PIN_PATH = Path(__file__).resolve().parent / "contracts_schema_pin.json"


def current_schemas() -> dict[str, dict]:
    return {rel: model.model_json_schema() for rel, model in sorted(MODELS.items())}


def _main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", action="store_true",
                    help="regenerate contracts_schema_pin.json")
    ap.add_argument("--sweep", action="store_true",
                    help="validate every contracted artifact under --root")
    ap.add_argument("--root", default=str(MANUSCRIPTS_ROOT))
    args = ap.parse_args()

    if args.pin:
        if STRICT:
            print("refusing: regenerate the pin in NON-strict mode "
                  "(unset COUNCIL_CONTRACTS_STRICT)")
            return 2
        _PIN_PATH.write_text(json.dumps(current_schemas(), indent=2,
                                        sort_keys=True) + "\n")
        print(f"pinned {len(MODELS)} schemas -> {_PIN_PATH}")
        return 0

    if args.sweep:
        root = Path(args.root)
        n_checked = n_failed = 0
        for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
            for rel in MODELS:
                p = mdir / rel
                if not p.exists():
                    continue
                n_checked += 1
                try:
                    data = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError) as e:
                    n_failed += 1
                    print(f"FAIL {mdir.name}/{rel}: unparseable ({e})")
                    continue
                issues = validate_artifact(rel, data)
                if issues:
                    n_failed += 1
                    print(f"FAIL {mdir.name}/{rel}: {'; '.join(issues)}")
        print(f"sweep: {n_checked} artifacts checked, {n_failed} failed"
              + (" (STRICT)" if STRICT else ""))
        return 1 if n_failed else 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
