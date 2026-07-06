"""Pass 2 — cross-chapter arc synthesis.

Reads all Pass 1 extractions + cumulative model. Classifies arcs using
Weiland, Reagan, and Hauge frameworks. Mostly deterministic; McKee gaps
and Truby web use LLM.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from schema import (
    WEILAND_TYPES, REAGAN_SHAPES, HAUGE_WINDOWS,
    normalize_outline_arc_type,
)
from cumulative import select_for_analysis

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence, get_backend  # noqa: E402


def synthesize_arcs(mid: str, manuscripts_root: Path,
                    cumulative: dict, outline: dict,
                    continuity: dict, total_chapters: int) -> dict:
    """Run Pass 2 synthesis. Returns arcs.json structure."""
    full_ids, brief_ids = select_for_analysis(cumulative)
    print(f"  Full analysis: {len(full_ids)} characters")
    print(f"  Brief mentions: {len(brief_ids)} characters")

    arcs = {}
    for cid in full_ids:
        entry = cumulative["characters"].get(cid, {})
        arc = _classify_arc(cid, entry, total_chapters)
        # Add LLM-assisted McKee gaps
        gaps = _detect_mckee_gaps(cid, entry, continuity)
        if gaps:
            arc["mckee_gaps"] = gaps
        arcs[cid] = arc

    brief_mentions = {}
    for cid in brief_ids:
        entry = cumulative["characters"].get(cid, {})
        brief_mentions[cid] = _brief_mention(cid, entry)

    # Also generate brief mentions for characters in outline arcs not in full
    for cid in cumulative.get("characters", {}):
        if cid not in arcs and cid not in brief_mentions:
            entry = cumulative["characters"][cid]
            if entry.get("chapters_with_state"):
                brief_mentions[cid] = _brief_mention(cid, entry)

    return {
        "metadata": {
            "manuscript_id": mid,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "character_clerk_version": "1.0.0",
            "total_characters_analyzed": len(arcs),
            "total_characters_mentioned": len(arcs) + len(brief_mentions),
            "agents": [get_backend()],
        },
        "arcs": arcs,
        "brief_mentions": brief_mentions,
    }


def _classify_arc(cid: str, entry: dict, total_chapters: int) -> dict:
    """Classify one character's arc. Mostly deterministic."""
    traj = entry.get("state_trajectory", [])
    rk = entry.get("reader_knows", {})
    chapters = entry.get("chapters_with_state", [])

    if not traj:
        return {"arc_classification": {"weiland_type": "flat", "reagan_shape": None}, "arc_summary": "Insufficient data."}

    # --- Weiland classification ---
    # valence may be explicitly null in model output (LLM-output-shape fragility,
    #) — coalesce None→0.0 so the comparisons below and _classify_reagan's
    # smoothing math don't hit `None + float`.
    valences = [0.0 if t.get("valence") is None else t.get("valence") for t in traj]
    start_v = valences[0] if valences else 0.0
    end_v = valences[-1] if valences else 0.0
    directions = [t.get("direction", "static") for t in traj]

    if end_v > start_v + 0.3 and any(d in ("ascending", "resolution") for d in directions):
        weiland = "positive_change"
    elif end_v < start_v - 0.3 and any(d in ("descending", "crisis") for d in directions):
        weiland = "negative_change"
    else:
        weiland = "flat"

    # --- Reagan shape ---
    reagan = _classify_reagan(valences)

    # --- Hauge alignment ---
    hauge = _check_hauge(traj, total_chapters)

    # --- Starting and ending state ---
    first = traj[0]
    last = traj[-1]

    arc = {
        "arc_classification": {
            "weiland_type": weiland,
            "reagan_shape": reagan,
            "hauge_alignment": hauge,
        },
        "arc_summary": "",  # Filled by LLM below
        "starting_state": {
            "chapter": first["chapter"],
            "emotional": rk.get("emotional_baseline", ""),
            "psychological": ", ".join(rk.get("unresolved_tensions", [])[:3]),
        },
        "ending_state": {
            "chapter": last["chapter"],
            "emotional": "",
            "psychological": "",
        },
        "trajectory": _build_trajectory_phases(traj, total_chapters),
        "mckee_gaps": [],
        "beat_count": len(traj),
        "scene_presence_count": len(chapters),
        "narrative_weight": "primary" if len(chapters) > total_chapters * 0.4 else (
            "secondary" if len(chapters) > total_chapters * 0.15 else "tertiary"
        ),
    }

    # Quick LLM call for arc summary
    summary = _generate_arc_summary(cid, arc, rk)
    if summary:
        arc["arc_summary"] = summary

    return arc


def _classify_reagan(valences: list[float]) -> str:
    """Classify emotional arc shape from valence series."""
    if len(valences) < 3:
        return "complex"

    # Defense-in-depth: a None valence (LLM emitted null) crashes the
    # smoothing sum below; coalesce here too so the function is safe for any caller.
    valences = [0.0 if v is None else v for v in valences]

    # 3-point moving average smoothing
    smoothed = []
    for i in range(len(valences)):
        window = valences[max(0, i - 1):i + 2]
        smoothed.append(sum(window) / len(window))

    # Find inflection points (sign changes in first derivative)
    diffs = [smoothed[i + 1] - smoothed[i] for i in range(len(smoothed) - 1)]
    inflections = []
    for i in range(1, len(diffs)):
        if diffs[i - 1] * diffs[i] < 0:  # Sign change
            inflections.append(i)

    n_inflections = len(inflections)
    overall_trend = smoothed[-1] - smoothed[0]

    if n_inflections == 0:
        return "rags_to_riches" if overall_trend > 0.1 else ("tragedy" if overall_trend < -0.1 else "complex")
    elif n_inflections == 1:
        mid_val = smoothed[inflections[0]]
        if mid_val < smoothed[0] and smoothed[-1] > mid_val:
            return "man_in_a_hole"
        elif mid_val > smoothed[0] and smoothed[-1] < mid_val:
            return "icarus"
        return "complex"
    elif n_inflections == 2:
        mid1 = smoothed[inflections[0]]
        mid2 = smoothed[inflections[1]]
        if mid1 > smoothed[0] and mid2 < mid1 and smoothed[-1] > mid2:
            return "cinderella"
        elif mid1 < smoothed[0] and mid2 > mid1 and smoothed[-1] < mid2:
            return "oedipus"
        return "complex"
    else:
        return "complex"


def _check_hauge(traj: list[dict], total_chapters: int) -> dict:
    """Check arc progression against Hauge's structural windows."""
    result = {}
    if not traj or total_chapters == 0:
        return {"assessment": "insufficient_data"}

    # Find the first beat of each significant direction change
    for t in traj:
        pct = t["chapter"] / total_chapters
        direction = t.get("direction", "static")

        if direction in ("ascending", "descending") and "new_situation_pct" not in result:
            result["new_situation_pct"] = round(pct, 2)
        if direction == "pivot" and "complications_pct" not in result:
            result["complications_pct"] = round(pct, 2)
        if direction == "crisis" and "final_push_pct" not in result:
            result["final_push_pct"] = round(pct, 2)
        if direction == "resolution":
            result["resolution_pct"] = round(pct, 2)

    # Assess alignment
    misaligned = 0
    for key, (lo, hi) in HAUGE_WINDOWS.items():
        pct_key = f"{key}_pct"
        if pct_key in result:
            if result[pct_key] < lo - 0.1 or result[pct_key] > hi + 0.1:
                misaligned += 1

    if misaligned == 0:
        result["assessment"] = "well_aligned"
    elif result.get("new_situation_pct", 0.5) < 0.1:
        result["assessment"] = "front_loaded"
    elif result.get("resolution_pct", 0.5) > 0.95:
        result["assessment"] = "back_loaded"
    else:
        result["assessment"] = "misaligned"

    return result


def _build_trajectory_phases(traj: list[dict], total_chapters: int) -> list[dict]:
    """Group trajectory beats into narrative phases."""
    if not traj:
        return []

    phases = []
    current_phase = {"chapter_range": [traj[0]["chapter"], traj[0]["chapter"]],
                     "directions": [traj[0].get("direction", "static")]}

    for t in traj[1:]:
        d = t.get("direction", "static")
        prev_d = current_phase["directions"][-1]
        # Start new phase on direction change
        if d != prev_d and d not in ("static", ""):
            phases.append(_finalize_phase(current_phase))
            current_phase = {"chapter_range": [t["chapter"], t["chapter"]], "directions": [d]}
        else:
            current_phase["chapter_range"][1] = t["chapter"]
            current_phase["directions"].append(d)

    phases.append(_finalize_phase(current_phase))
    return phases


def _finalize_phase(phase: dict) -> dict:
    """Convert raw phase data to output format."""
    dominant = max(set(phase["directions"]), key=phase["directions"].count)
    return {
        "chapter_range": phase["chapter_range"],
        "phase": dominant,
        "description": "",  # Could be LLM-filled in future enrichment
        "valence_trend": dominant,
    }


def _generate_arc_summary(cid: str, arc: dict, reader_knows: dict) -> str:
    """Quick LLM call to generate a 1-2 sentence arc summary."""
    weiland = arc["arc_classification"]["weiland_type"]
    reagan = arc["arc_classification"]["reagan_shape"]
    beats = arc.get("beat_count", 0)
    start = arc.get("starting_state", {})
    end = arc.get("ending_state", {})
    tensions = ", ".join(reader_knows.get("unresolved_tensions", [])[:3])

    prompt = (
        f"In 1-2 sentences, summarize the character arc for {cid}.\n"
        f"Arc type: {weiland} ({reagan}). {beats} beats across the manuscript.\n"
        f"Starting emotional state: {start.get('emotional', '?')}, psychological: {start.get('psychological', '?')}.\n"
        f"Key tensions: {tensions}.\n"
        f"Write a concise editorial summary, not a plot synopsis."
    )
    return call_llm(prompt, system="You are a literary analyst. Be concise.") or ""


def _detect_mckee_gaps(cid: str, entry: dict, continuity: dict) -> list[dict]:
    """LLM-assisted: identify moments where reality contradicts character expectation."""
    traj = entry.get("state_trajectory", [])
    rk = entry.get("reader_knows", {})

    if len(traj) < 5:
        return []

    # Build a compact trajectory summary for the LLM
    traj_summary = "; ".join(
        f"ch{t['chapter']}: {t.get('direction', '?')} (valence {t.get('valence', 0):.1f})"
        for t in traj
    )
    tensions = ", ".join(rk.get("unresolved_tensions", [])[:5])
    patterns = ", ".join(rk.get("established_patterns", [])[:5])

    prompt = (
        f"Character: {cid}\n"
        f"Trajectory: {traj_summary}\n"
        f"Psychological tensions: {tensions}\n"
        f"Established patterns: {patterns}\n\n"
        f"Identify 1-5 'McKee gaps' — moments where the character's expectation was contradicted by reality, "
        f"forcing a response that reveals true character. Return a JSON array inside a ```json fence:\n"
        f'[{{"chapter": N, "expectation": "...", "reality": "...", "consequence": "..."}}]\n'
        f"If none are detectable from this data, return an empty array []."
    )

    raw = call_llm(prompt, system="You are a literary analyst using Robert McKee's character theory. Be concise.")
    if not raw:
        return []

    parsed = parse_json_fence(raw)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict) and "gaps" in parsed:
        return parsed["gaps"]
    # Try parsing as array directly
    try:
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end > start:
            return json.loads(raw[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        pass
    return []


def _brief_mention(cid: str, entry: dict) -> dict:
    """Generate a brief mention for a sub-threshold character."""
    chapters = entry.get("chapters_with_state", [])
    traj = entry.get("state_trajectory", [])

    # Simple Weiland classification
    valences = [t.get("valence", 0.0) for t in traj]
    if valences:
        diff = valences[-1] - valences[0]
        weiland = "positive_change" if diff > 0.3 else ("negative_change" if diff < -0.3 else "flat")
    else:
        weiland = "flat"

    return {
        "chapters_seen": sorted(chapters),
        "role": "",
        "arc_note": f"{'Static presence' if weiland == 'flat' else f'{weiland} arc'}. Below full analysis threshold.",
        "arc_classification": {"weiland_type": weiland, "reagan_shape": None},
    }
