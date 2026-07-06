#!/usr/bin/env python3
"""Grounding stack — verify quote-bearing claims against source text (PD(4)).

RESEARCH_SYNTHESIS.md Package D item 3: every claim carries a source span (the
``Anchor`` model in contracts); verification is write-time exact-substring match
-> fuzzy realignment on miss -> optional small-NLI entailment for paraphrased
claims. Unsupported claims are **flagged, not deleted** (audit, not censor). The
per-dimension anchor-coverage metric shares one vocabulary with the sweep's
ungrounded-predicate health check (item 5) — sweep and brief report grounding in
the same terms.

Dependency posture ($0-first, graceful degradation — a fresh clone works with
zero downloads; absence lowers fidelity, never function):
  - exact match + coverage aggregation: stdlib only.
  - fuzzy realignment: RapidFuzz (MIT) when importable, else stdlib ``difflib``.
  - entailment scoring: HHEM-2.1-Open (Apache-2.0, ~0.1B, CPU, $0/run) when
    ``transformers`` + the weights are present, else skipped (returns None).

The entailment seam (``score_entailment``) is wired but dormant until the weights
are downloaded (a §14.1 the user gate); ``ground_claim`` works fully without it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

# Anchor vocabulary lives in contracts (defined there so sweep + brief share it).
# Dual-import safe: this module is imported both as ``shared.grounding`` and as
# bare ``grounding`` (the shared/ dir is on sys.path for the clerks).
#
# pydantic-decouple (A3 lesson): ``contracts`` pulls pydantic, which some
# bare-quote clerk venvs LACK (e.g. theme-clerk). The full grounding stack
# (``ground_claim`` -> pydantic ``Anchor``) is used only where pydantic exists
# (briefing); the lightweight ``anchor_for_quote`` seam below is pydantic-FREE so
# a pydantic-less clerk can still import this module and anchor its quotes. Guard
# the import so module load never fails on its absence (``Anchor`` annotations are
# strings under ``from __future__ import annotations``, so None is safe).
try:  # pragma: no cover - import shim
    from contracts import Anchor
except ImportError:  # pragma: no cover
    try:
        from shared.contracts import Anchor  # type: ignore
    except ImportError:
        Anchor = None  # type: ignore  # pydantic-less env: anchor_for_quote still works

# Optional fuzzy backend. RapidFuzz gives true partial-alignment with source
# offsets; the stdlib difflib fallback approximates it (longest contiguous block).
try:  # pragma: no cover - optional dep
    from rapidfuzz import fuzz as _rf_fuzz
    _HAS_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    _rf_fuzz = None
    _HAS_RAPIDFUZZ = False

# Fuzzy match threshold (0-100). At/above this a near-match counts as grounded.
# 90 per the research spec (RapidFuzz realignment threshold ≈ 90).
THRESHOLD = 90.0

# Two-span recovery (debate-backlog #3). An LLM sometimes quotes verbatim but
# concatenates two adjacent source spans, dropping a middle narration clause
# (e.g. '"it was the worst of times," he said. "it was the age of foolishness"'
# emitted as 'it was the worst of times, it was the age of foolishness'). The
# whole-quote partial_ratio then scores <THRESHOLD and a genuine verbatim quote
# is mislabeled UNSUPPORTED. We recover ONLY when BOTH halves match the source
# near-exactly (HALF_THRESHOLD, kept strictly above THRESHOLD so paraphrase
# halves are still rejected — the anti-Goodhart guard) and the located halves
# are ordered + separated by no more than MAX_GAP_CHARS (one dropped clause, not
# an arbitrary stitch). These three constants are the precision/recall knobs —
# the user to sign off (the project guidelines1/§14.2); reversible.
HALF_THRESHOLD = 95.0      # per-half bar (> THRESHOLD): rejects paraphrase halves
MIN_HALF_CHARS = 12        # don't try to ground tiny fragments
MAX_GAP_CHARS = 200        # max dropped-clause length between the two halves

# Verdict statuses.
SUPPORTED = "supported"      # exact (or whitespace-trimmed exact) substring hit
FUZZY = "fuzzy"              # realigned at/above THRESHOLD
UNSUPPORTED = "unsupported"  # CLAIMED a verbatim quote, no span at/above THRESHOLD
# Non-penalizing tier (theme-clerk evidence is "a brief quote OR scene
# description"; phase2_extract.py:31). Scene-description / interpretive evidence
# never claims a verbatim quote, so a grounding miss is EXPECTED, not a defect:
# it is neither grounded nor "unsupported" and is held out of the coverage
# denominator (audit, not penalty). UNSUPPORTED stays reserved for the real
# fault — a CLAIMED quote that does not appear in the source (a misquote).
INTERPRETIVE = "interpretive"
# Thread-level roll-up (debate-backlog #3b). A thread whose evidence each grounds
# but is spread across >=2 distinct chapters: the supporting spans are real, just
# distributed — counts as grounded (never emitted unless every contributing
# sample independently grounds, so it can't whitewash an unsupported claim).
DISTRIBUTED = "distributed-evidence"


@dataclass
class Alignment:
    """A located span in the source text."""
    char_start: int
    char_end: int
    ratio: float   # 0-100
    method: str    # "exact" | "fuzzy_rapidfuzz" | "fuzzy_difflib"


@dataclass
class GroundingResult:
    """The verdict for one quote-bearing claim."""
    claim_id: str
    dimension: str
    quote: str
    status: str
    ratio: float
    method: str                          # "exact" | "fuzzy_*" | "miss"
    anchor: Optional[Anchor] = None
    entailment: Optional[str] = None     # "entailment"|"contradiction"|"neutral"|None
    entailment_score: Optional[float] = None

    @property
    def grounded(self) -> bool:
        return self.status in (SUPPORTED, FUZZY, DISTRIBUTED)

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "dimension": self.dimension,
            "quote": self.quote,
            "status": self.status,
            "ratio": round(self.ratio, 1),
            "method": self.method,
            "anchor": self.anchor.model_dump() if self.anchor is not None else None,
            "entailment": self.entailment,
            "entailment_score": self.entailment_score,
        }


# ---------------------------------------------------------------------------
# Alignment: exact -> fuzzy
# ---------------------------------------------------------------------------

def _locate_span(needle: str, source: str, threshold: float):
    """Locate ``needle`` in ``source`` at/above ``threshold``. Returns
    (start, end, score) or None. Backend-aware (rapidfuzz, else difflib) so the
    two-span recovery works in every clerk venv. Exact substring short-circuits."""
    idx = source.find(needle)
    if idx != -1:
        return (idx, idx + len(needle), 100.0)
    if _HAS_RAPIDFUZZ:
        al = _rf_fuzz.partial_ratio_alignment(needle, source, score_cutoff=threshold)
        if al is not None and al.score >= threshold:
            return (al.dest_start, al.dest_end, float(al.score))
        return None
    sm = SequenceMatcher(None, needle, source, autojunk=False)
    m = sm.find_longest_match(0, len(needle), 0, len(source))
    if m.size:
        start = max(0, m.b - m.a)
        end = min(len(source), start + len(needle))
        ratio = SequenceMatcher(None, needle, source[start:end],
                                autojunk=False).ratio() * 100.0
        if ratio >= threshold:
            return (start, end, ratio)
    return None


_SPLIT_RE = re.compile(r"[.!?,;:]\s+")


def _two_span_recover(q: str, source: str) -> Optional[Alignment]:
    """Recover a verbatim quote the LLM concatenated from two adjacent source
    spans (dropping a middle clause). Each half must match near-exactly
    (HALF_THRESHOLD) and the located halves must be ordered + within MAX_GAP_CHARS
    — so a real paraphrase (whose halves miss the high bar) is never recovered."""
    # Candidate split points: after internal sentence/clause punctuation.
    cuts = [m.end() for m in _SPLIT_RE.finditer(q)]
    for cut in cuts:
        left, right = q[:cut].strip(), q[cut:].strip()
        if len(left) < MIN_HALF_CHARS or len(right) < MIN_HALF_CHARS:
            continue
        lspan = _locate_span(left, source, HALF_THRESHOLD)
        if not lspan:
            continue
        rspan = _locate_span(right, source, HALF_THRESHOLD)
        if not rspan:
            continue
        # Ordered + adjacent (right starts after left, gap is one dropped clause).
        gap = rspan[0] - lspan[1]
        if rspan[0] < lspan[0] or gap < 0 or gap > MAX_GAP_CHARS:
            continue
        method = "fuzzy_rapidfuzz" if _HAS_RAPIDFUZZ else "fuzzy_difflib"
        return Alignment(lspan[0], rspan[1], min(lspan[2], rspan[2]), method)
    return None


def align_quote(quote: str, source: str) -> Optional[Alignment]:
    """Locate ``quote`` within ``source``. Exact substring first (raw, then
    whitespace-trimmed), then fuzzy realignment, then a two-span recovery for
    quotes concatenated across adjacent spans. Returns None on a miss
    (no span at/above THRESHOLD)."""
    if not quote or not source:
        return None

    # 1. exact (raw)
    idx = source.find(quote)
    if idx != -1:
        return Alignment(idx, idx + len(quote), 100.0, "exact")

    # 2. exact (whitespace-trimmed quote)
    q = quote.strip()
    if q and q != quote:
        idx = source.find(q)
        if idx != -1:
            return Alignment(idx, idx + len(q), 100.0, "exact")
    if not q:
        return None

    # 3. fuzzy realignment
    if _HAS_RAPIDFUZZ:
        # partial_ratio_alignment(s1, s2): src_* index into s1 (the query q),
        # dest_* index into s2 (the source) — the source span is dest_*.
        al = _rf_fuzz.partial_ratio_alignment(q, source, score_cutoff=THRESHOLD)
        if al is not None and al.score >= THRESHOLD:
            return Alignment(al.dest_start, al.dest_end, float(al.score),
                             "fuzzy_rapidfuzz")
        return _two_span_recover(q, source)

    # difflib fallback: the longest contiguous common block only *locates* the
    # candidate region (it underestimates similarity when a typo splits the
    # quote mid-span); score the real similarity of the quote against that
    # window with SequenceMatcher.ratio() and threshold on that.
    sm = SequenceMatcher(None, q, source, autojunk=False)
    m = sm.find_longest_match(0, len(q), 0, len(source))
    if m.size:
        start = max(0, m.b - m.a)
        end = min(len(source), start + len(q))
        window = source[start:end]
        ratio = SequenceMatcher(None, q, window, autojunk=False).ratio() * 100.0
        if ratio >= THRESHOLD:
            return Alignment(start, end, ratio, "fuzzy_difflib")
    return _two_span_recover(q, source)


# ---------------------------------------------------------------------------
# Entailment overlay (optional, dormant until HHEM weights are present)
# ---------------------------------------------------------------------------

_HHEM = None          # cached model, loaded once
_HHEM_TRIED = False   # avoid retrying a failed/absent load every call


def entailment_available() -> bool:
    """True only if the HHEM weights + transformers are actually loadable."""
    return _load_hhem() is not None


def _load_hhem():
    """Lazy, best-effort HHEM-2.1-Open loader. Returns the model or None.

    Stays dormant on a fresh clone (no transformers / no weights) — never
    downloads implicitly (HF cache only; the weight pull is a §14.1 gate).
    """
    global _HHEM, _HHEM_TRIED
    if _HHEM_TRIED:
        return _HHEM
    _HHEM_TRIED = True
    try:  # pragma: no cover - exercised only once weights exist
        import os
        from transformers import AutoModelForSequenceClassification
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach for the network
        _HHEM = AutoModelForSequenceClassification.from_pretrained(
            "vectara/hallucination_evaluation_model", trust_remote_code=True)
    except Exception:
        _HHEM = None
    return _HHEM


def score_entailment(premise: str, claim: str) -> Optional[float]:
    """HHEM consistency score in [0,1] (1 = source entails claim), or None when
    the model is unavailable. Pure overlay — ``ground_claim`` works without it."""
    model = _load_hhem()
    if model is None:
        return None
    try:  # pragma: no cover - exercised only once weights exist
        return float(model.predict([(premise, claim)])[0])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Grounding one claim
# ---------------------------------------------------------------------------

def ground_claim(claim_id: str, dimension: str, quote: str, source: str,
                 chapter_id: str = "", claim_text: Optional[str] = None,
                 use_entailment: bool = False,
                 source_id: Optional[str] = None) -> GroundingResult:
    """Verify one quote-bearing claim against its source chapter text.

    ``quote`` is the verbatim span the clerk reported; ``source`` is the
    chapter's text. ``claim_text`` (optional) is the clerk's paraphrased claim
    for the entailment overlay; falls back to ``quote``.

    ``source_id`` (A3, S1) is the chapter's fail-closed provenance identity
    (``provenance.chapter_source_id`` / the manifest field) — stamped onto the
    ``Anchor`` so the span reduces to a release-safe ``SpanRef`` for a public
    build. Optional/additive: an untagged Anchor falls closed to IC."""
    al = align_quote(quote, source)
    if al is None:
        return GroundingResult(claim_id, dimension, quote, UNSUPPORTED, 0.0, "miss")

    status = SUPPORTED if al.method == "exact" else FUZZY
    matched = source[al.char_start:al.char_end]
    anchor = Anchor(quote=matched, char_start=al.char_start,
                    char_end=al.char_end, chapter_id=chapter_id,
                    source_id=source_id)
    res = GroundingResult(claim_id, dimension, quote, status, al.ratio,
                          al.method, anchor=anchor)

    if use_entailment:
        score = score_entailment(matched, claim_text or quote)
        if score is not None:
            res.entailment_score = score
            res.entailment = "entailment" if score >= 0.5 else "neutral"
    return res


# ---------------------------------------------------------------------------
# A3 (S1) route-through-grounding seam for BARE-QUOTE clerks
# ---------------------------------------------------------------------------

def anchor_for_quote(quote: str, source: str, chapter_id: str = "",
                     source_id: Optional[str] = None) -> tuple[Optional[dict], str]:
    """Convert a clerk's BARE verbatim quote into a release-reducible anchor dict.

    The bare-quote clerks (voice ``passage``, theme ``evidence`` /
    ``dialogue_excerpt``, style ``evidence`` / ``examples``, editorial
    ``quoted_text``) emit raw source text with NO offsets — so the public
    materializer's ``reduce_to_release_safe`` would DROP the field outright,
    losing the citation. Aligning the quote against its source chapter yields an
    anchor whose release-safe ``SpanRef`` projection (offsets + ``source_id``, no
    text) SURVIVES that drop — turning an unreferenced quote into a citable PD
    reference. This is the route-through-grounding half of the hybrid:
    offset-bearing emitters direct-stamp; bare-quote emitters align here.

    **pydantic-free by construction:** builds the dict straight from the stdlib
    ``align_quote`` (NOT through ``ground_claim``'s pydantic ``Anchor``) so a
    clerk whose venv lacks pydantic (theme-clerk) can still anchor its quotes.
    The dict shape is identical to ``Anchor.model_dump()`` — the same five keys —
    so the release gate / materializer treat it exactly like a stamped Anchor.

    Returns ``(anchor_dict | None, status)``. ``None`` on a grounding miss — an
    ungroundable quote cannot be safely referenced, so it rightly carries no
    SpanRef and the gate drops its text with nothing left behind (this is also
    the per-clerk grounding-rate signal: a miss means the clerk quoted something
    not in the source)."""
    al = align_quote(quote, source)
    if al is None:
        return None, UNSUPPORTED
    status = SUPPORTED if al.method == "exact" else FUZZY
    anchor = {
        "quote": source[al.char_start:al.char_end],
        "char_start": al.char_start,
        "char_end": al.char_end,
        "chapter_id": chapter_id,
        "source_id": source_id,
    }
    return anchor, status


# ---------------------------------------------------------------------------
# Coverage aggregation (one vocabulary with the sweep's ungrounded predicate)
# ---------------------------------------------------------------------------

@dataclass
class DimensionCoverage:
    dimension: str
    total: int = 0            # quote-bearing claims only (the coverage denominator)
    grounded: int = 0
    unsupported_ids: list = field(default_factory=list)
    interpretive: int = 0     # scene-description evidence — held out of the denom

    @property
    def ratio(self) -> float:
        return self.grounded / self.total if self.total else 1.0


def coverage_by_dimension(results: list[GroundingResult]) -> dict[str, DimensionCoverage]:
    """Aggregate grounding verdicts into per-dimension coverage.

    INTERPRETIVE results (scene-description evidence that claims no verbatim
    quote) are counted separately and held OUT of ``total`` — coverage measures
    quote-bearing claims, so a paraphrase miss neither helps nor hurts the rate
    (it would otherwise inflate the unsupported count and make correct analysis
    look untrustworthy)."""
    cov: dict[str, DimensionCoverage] = {}
    for r in results:
        c = cov.setdefault(r.dimension, DimensionCoverage(r.dimension))
        if r.status == INTERPRETIVE:
            c.interpretive += 1
            continue
        c.total += 1
        if r.grounded:
            c.grounded += 1
        else:
            c.unsupported_ids.append(r.claim_id)
    return cov


def coverage_table_md(cov: dict[str, DimensionCoverage]) -> list[str]:
    """Render per-dimension coverage as markdown lines for the brief header."""
    if not cov:
        return ["_No quote-bearing claims to ground._"]
    lines = ["| Dimension | Grounded | Total | Coverage |",
             "|---|---|---|---|"]
    total_g = total_n = 0
    for dim in sorted(cov):
        c = cov[dim]
        total_g += c.grounded
        total_n += c.total
        lines.append(f"| {dim} | {c.grounded} | {c.total} | {c.ratio*100:.0f}% |")
    overall = (total_g / total_n * 100.0) if total_n else 100.0
    lines.append(f"| **All** | **{total_g}** | **{total_n}** | **{overall:.0f}%** |")
    return lines
