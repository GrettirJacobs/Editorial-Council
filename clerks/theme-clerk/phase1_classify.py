"""Phase 1 — Deterministic thematic classification.

No LLM. Detects motifs, on-the-nose instances, and sentiment mismatches.
Runs on every pass, independent of model choice.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from provenance import chapter_source_id  # noqa: E402 — A3 (S1) clean-room source identity
from grounding import anchor_for_quote    # noqa: E402 — A3 (S1) bare-quote -> release-safe SpanRef

from schema import (
    ON_THE_NOSE_PATTERNS, OTN_SEVERITIES,
    SENTIMENT_MISMATCH_THRESHOLD, SUBTEXT_MIN_DIALOGUE_LENGTH,
    MOTIF_MIN_OCCURRENCES, MOTIF_MIN_CHAPTERS,
)
from knowledge_base import load_theme_definitions

# VADER — loaded from venv
VADER_AVAILABLE = False
_vader = None


def _init_vader():
    global VADER_AVAILABLE, _vader
    if _vader is not None or VADER_AVAILABLE:
        return
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
        VADER_AVAILABLE = True
    except ImportError:
        VADER_AVAILABLE = False


def vader_score(text: str) -> float:
    """Return VADER compound sentiment score (-1 to 1). Returns 0 if unavailable."""
    _init_vader()
    if _vader and text.strip():
        return _vader.polarity_scores(text)["compound"]
    return 0.0


# ---------------------------------------------------------------------------
# Compiled on-the-nose patterns
# ---------------------------------------------------------------------------

_OTN_COMPILED = [re.compile(p, re.IGNORECASE) for p in ON_THE_NOSE_PATTERNS]


# ---------------------------------------------------------------------------
# Dialogue extraction (simple heuristic)
# ---------------------------------------------------------------------------

_DIALOGUE_RE = re.compile(
    r'["\u201c]([^"\u201d]{20,})["\u201d]',  # Quoted text, 20+ chars
)


def extract_dialogue_blocks(text: str) -> list[dict]:
    """Extract dialogue blocks with surrounding narrative context."""
    blocks = []
    for m in _DIALOGUE_RE.finditer(text):
        dialogue = m.group(1)
        start = max(0, m.start() - 200)
        end = min(len(text), m.end() + 200)
        context = text[start:end]
        blocks.append({
            "dialogue": dialogue,
            "context": context,
            "position": m.start(),
        })
    return blocks


# ---------------------------------------------------------------------------
# Phase 1 operations
# ---------------------------------------------------------------------------

def detect_motifs(chapters: list[dict], manuscripts_root: Path,
                  mid: str) -> dict:
    """Detect recurring images, phrases, and semantic fields across chapters.

    Returns motif_map.json structure.
    """
    defs = load_theme_definitions()
    # Build a motif signal index from theme definitions
    motif_signals: dict[str, list[str]] = {}
    for tid, tdef in defs.items():
        for motif in tdef.get("common_motifs", []):
            motif_signals.setdefault(motif.lower(), []).append(tid)

    # Scan chapters for motif signals
    motif_hits: dict[str, dict] = defaultdict(
        lambda: {"occurrences": 0, "chapters": set(), "examples": [], "themes": set()})

    for ch in chapters:
        ch_idx = ch["index"]
        text_path = manuscripts_root / mid / "chapters" / ch["slug"] / "text.txt"
        if not text_path.exists():
            continue
        text = text_path.read_text(encoding="utf-8").lower()

        for signal, theme_ids in motif_signals.items():
            # Simple word/phrase search
            count = text.count(signal)
            if count > 0:
                motif_hits[signal]["occurrences"] += count
                motif_hits[signal]["chapters"].add(ch_idx)
                motif_hits[signal]["themes"].update(theme_ids)
                # Grab one example
                idx = text.find(signal)
                if idx != -1 and len(motif_hits[signal]["examples"]) < 3:
                    start = max(0, idx - 30)
                    end = min(len(text), idx + len(signal) + 30)
                    motif_hits[signal]["examples"].append(
                        text[start:end].strip().replace("\n", " "))

    # Filter to significant motifs
    motifs = {}
    for signal, data in motif_hits.items():
        chapters_set = data["chapters"]
        if (data["occurrences"] >= MOTIF_MIN_OCCURRENCES and
                len(chapters_set) >= MOTIF_MIN_CHAPTERS):
            total = len(chapters)
            if len(chapters_set) > total * 0.6:
                dist = "pervasive"
            elif max(chapters_set) - min(chapters_set) < total * 0.3:
                dist = "front_loaded" if min(chapters_set) < total * 0.3 else "back_loaded"
            else:
                dist = "even"

            motifs[signal] = {
                "type": "image",
                "occurrences": data["occurrences"],
                "chapters": sorted(chapters_set),
                "examples": data["examples"][:3],
                "distribution": dist,
                "possible_thematic_association": sorted(data["themes"]),
            }

    return {"metadata": {"manuscript_id": mid}, "motifs": motifs}


def detect_on_the_nose(chapters: list[dict], manuscripts_root: Path,
                       mid: str) -> dict:
    """Detect explicit theme/emotion statements in dialogue and narration."""
    findings = []

    for ch in chapters:
        ch_idx = ch["index"]
        text_path = manuscripts_root / mid / "chapters" / ch["slug"] / "text.txt"
        if not text_path.exists():
            continue
        text = text_path.read_text(encoding="utf-8")
        # A3 (S1): per-chapter source identity for anchoring the on-the-nose slice.
        source_id = chapter_source_id(text, mid)

        for i, pattern in enumerate(_OTN_COMPILED):
            for m in pattern.finditer(text):
                # Determine if it's in dialogue or narration
                pos = m.start()
                context_start = max(0, pos - 100)
                context_end = min(len(text), pos + 100)
                context = text[context_start:context_end]
                in_dialogue = bool(_DIALOGUE_RE.search(context))

                otn_type = "character_self_aware" if in_dialogue else "narrator_theme_statement"
                severity = OTN_SEVERITIES.get(otn_type, "info")

                # A3 (S1) route-through-grounding + name-droppable: the flagged slice
                # is verbatim source, so (a) it anchors to a release-safe SpanRef
                # (offsets + source_id) that survives reduce_to_release_safe, and
                # (b) it is emitted under the registered `quote` key (NOT a generic
                # `text` key, which the name-based gate can't drop —) so the
                # reduction strips it structurally rather than via content-redaction.
                excerpt = text[max(0, pos - 20):pos + len(m.group()) + 20].strip()
                anchor, gstatus = anchor_for_quote(
                    excerpt, text, chapter_id=f"ch_{ch_idx:02d}", source_id=source_id)
                findings.append({
                    "chapter": ch_idx,
                    "quote": excerpt,
                    "anchor": anchor,
                    "grounding_status": gstatus,
                    "pattern_matched": ON_THE_NOSE_PATTERNS[i],
                    "type": otn_type,
                    "severity": severity,
                    "in_dialogue": in_dialogue,
                })

    return {"findings": findings, "total": len(findings)}


def detect_sentiment_mismatches(chapters: list[dict], manuscripts_root: Path,
                                mid: str) -> dict:
    """Detect dialogue-vs-context sentiment mismatches (subtext Tier 1)."""
    _init_vader()
    if not VADER_AVAILABLE:
        return {"findings": [], "total": 0, "note": "VADER not available"}

    findings = []

    for ch in chapters:
        ch_idx = ch["index"]
        text_path = manuscripts_root / mid / "chapters" / ch["slug"] / "text.txt"
        if not text_path.exists():
            continue
        text = text_path.read_text(encoding="utf-8")
        # A3 (S1): per-chapter source identity for anchoring dialogue excerpts.
        source_id = chapter_source_id(text, mid)
        blocks = extract_dialogue_blocks(text)

        for block in blocks:
            if len(block["dialogue"]) < SUBTEXT_MIN_DIALOGUE_LENGTH:
                continue
            d_score = vader_score(block["dialogue"])
            c_score = vader_score(block["context"])
            diff = abs(d_score - c_score)

            if diff >= SENTIMENT_MISMATCH_THRESHOLD:
                excerpt = block["dialogue"][:100]
                # A3 (S1) route-through-grounding: the excerpt is a verbatim slice
                # of the chapter, so it anchors to a release-safe SpanRef.
                anchor, gstatus = anchor_for_quote(
                    excerpt, text, chapter_id=f"ch_{ch_idx:02d}",
                    source_id=source_id)
                findings.append({
                    "chapter": ch_idx,
                    "dialogue_excerpt": excerpt,
                    "anchor": anchor,
                    "grounding_status": gstatus,
                    "dialogue_sentiment": round(d_score, 3),
                    "context_sentiment": round(c_score, 3),
                    "mismatch": round(diff, 3),
                    "position": block["position"],
                })

    return {"findings": findings, "total": len(findings)}


def run_phase1(mid: str, manuscripts_root: Path, chapters: list[dict]) -> dict:
    """Run all Phase 1 operations. Returns dict of all Phase 1 outputs."""
    print("  Phase 1: deterministic classification...")

    motifs = detect_motifs(chapters, manuscripts_root, mid)
    print(f"    Motifs: {len(motifs.get('motifs', {}))} significant motifs detected")

    otn = detect_on_the_nose(chapters, manuscripts_root, mid)
    print(f"    On-the-nose: {otn['total']} instances detected")

    mismatches = detect_sentiment_mismatches(chapters, manuscripts_root, mid)
    print(f"    Sentiment mismatches: {mismatches['total']} detected")

    return {
        "motif_map": motifs,
        "on_the_nose": otn,
        "sentiment_mismatches": mismatches,
    }
