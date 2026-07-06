"""Subtext detection — Tier 1 (deterministic) + Tier 2 (LLM pragmatic decomposition).

Tier 1: Sentiment mismatch flagging (from phase1_classify.py).
Tier 2: PMP-inspired two-pass LLM analysis for flagged scenes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence, get_backend  # noqa: E402

SUBTEXT_SYSTEM = """\
You are a literary subtext analyst. You identify the gap between what \
characters say and what they mean — the unsaid beneath the said.

For each dialogue exchange provided, analyze using Robert McKee's framework:
1. What is the surface meaning — restated in YOUR OWN WORDS? (do not quote)
2. What tactic are they using? (what action is the dialogue performing?)
3. What do they likely actually want, given their psychological state?
4. Is there a gap between said and meant? How large?
5. What thematic content is transmitted through the subtext?

Return a JSON object (inside a ```json code fence) with:
- "has_subtext": boolean
- "confidence": "high"|"moderate"|"low"
- "literal_meaning": string — a PARAPHRASE of the surface meaning in your own \
words. Do NOT reproduce the source dialogue verbatim; the exact line is recorded \
separately. Summarize what is literally being said, do not quote it.
- "surface_intent": string
- "inferred_intent": string (what they actually want)
- "tactic": string (what action the dialogue performs)
- "thematic_function": string (what thematic content is carried)
- "gap_size": "large"|"moderate"|"small"|"none"

If there is genuinely no subtext (the character means exactly what they say), \
set has_subtext to false and gap_size to "none". Not all dialogue has subtext.
"""


def analyze_subtext_tier2(mismatches: list[dict], chapters: list[dict],
                          manuscripts_root: Path, mid: str,
                          character_data: dict) -> list[dict]:
    """Tier 2: LLM pragmatic decomposition for sentiment-flagged scenes.

    Takes Tier 1 mismatch findings and runs PMP-style analysis.
    """
    if not mismatches:
        return []

    findings = []
    # Limit to top 40 mismatches by magnitude to control cost
    sorted_mismatches = sorted(mismatches, key=lambda x: x.get("mismatch", 0), reverse=True)[:40]

    for mm in sorted_mismatches:
        ch_idx = mm["chapter"]
        dialogue = mm.get("dialogue_excerpt", "")
        if not dialogue:
            continue

        # Build character context if available
        char_ctx = ""
        if character_data:
            arcs = character_data.get("arcs", {})
            for cid, arc in arcs.items():
                char_ctx += f"- {cid}: {arc.get('arc_classification', {}).get('weiland_type', '?')}, "
                char_ctx += f"weight={arc.get('narrative_weight', '?')}\n"

        prompt = (
            f"Chapter {ch_idx} — dialogue with sentiment mismatch detected.\n\n"
            f"Dialogue: \"{dialogue}\"\n"
            f"Dialogue sentiment: {mm.get('dialogue_sentiment', 0):.2f}\n"
            f"Surrounding narrative sentiment: {mm.get('context_sentiment', 0):.2f}\n"
            f"Mismatch magnitude: {mm.get('mismatch', 0):.2f}\n"
        )
        if char_ctx:
            prompt += f"\nCharacter context:\n{char_ctx}\n"
        prompt += "\nAnalyze this exchange for subtext."

        raw = call_llm(prompt, system=SUBTEXT_SYSTEM)
        if not raw:
            continue

        parsed = parse_json_fence(raw)
        if not parsed:
            continue

        if parsed.get("has_subtext", False):
            findings.append({
                "chapter": ch_idx,
                "dialogue_excerpt": dialogue,
                # A3 (S1): carry the phase1 anchor so the tier-2 subtext finding
                # reduces to a release-safe SpanRef (bare dialogue_excerpt drops).
                "anchor": mm.get("anchor"),
                "grounding_status": mm.get("grounding_status"),
                "detection_method": "sentiment_mismatch + llm_pragmatic",
                "has_subtext": True,
                "confidence": parsed.get("confidence", "moderate"),
                "literal_meaning": parsed.get("literal_meaning", ""),
                "surface_intent": parsed.get("surface_intent", ""),
                "inferred_intent": parsed.get("inferred_intent", ""),
                "tactic": parsed.get("tactic", ""),
                "thematic_function": parsed.get("thematic_function", ""),
                "gap_size": parsed.get("gap_size", "moderate"),
            })

    return findings


def compile_subtext_report(tier1_mismatches: dict,
                           tier2_findings: list[dict]) -> dict:
    """Compile subtext analysis into final report."""
    t1_total = tier1_mismatches.get("total", 0)
    t2_confirmed = len([f for f in tier2_findings if f.get("has_subtext")])

    # Assess density
    if t2_confirmed > 20:
        density = "high"
    elif t2_confirmed > 10:
        density = "moderate"
    elif t2_confirmed > 3:
        density = "low"
    else:
        density = "minimal"

    return {
        "metadata": {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        "summary": {
            "tier1_mismatches_detected": t1_total,
            "tier2_analyzed": len(tier2_findings),
            "subtext_confirmed": t2_confirmed,
            "subtext_density": density,
        },
        "findings": tier2_findings,
    }
