"""Phase 3 — Cross-chapter thematic synthesis.

Reads all Phase 2 extractions + Phase 1 motif map + character arcs + genre.
Produces themes.json with thread inventory, controlling idea candidates,
Truby web analysis, directness assessment, and development trajectories.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from schema import CONFIDENCE_TIERS, DEVELOPMENT_DIRECTIONS, MCKEE_TYPES
from genre_calibration import calibrate_directness, check_genre_alignment
from knowledge_base import verify_theme, find_tension_pair, load_theme_definitions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence, get_backend  # noqa: E402


def synthesize_themes(mid: str, manuscripts_root: Path,
                      per_chapter_extractions: list[dict],
                      motif_map: dict, on_the_nose: dict,
                      character_data: dict, outline: dict,
                      genre: str, total_chapters: int) -> dict:
    """Run Phase 3 synthesis. Returns themes.json structure."""
    print("  Phase 3: synthesizing themes...")

    # 1. Aggregate thematic threads across chapters
    thread_inventory = _aggregate_threads(per_chapter_extractions, total_chapters)
    print(f"    Threads aggregated: {len(thread_inventory)}")

    # 2. Classify confidence tiers
    for tid, thread in thread_inventory.items():
        thread["confidence_tier"] = _classify_confidence(thread)

    # 3. Build development trajectories
    for tid, thread in thread_inventory.items():
        thread["development_trajectory"] = _build_trajectory(
            thread, total_chapters)

    # 4. Match against known themes (verification store)
    for tid, thread in thread_inventory.items():
        verified = verify_theme(tid.replace("th_", ""))
        thread["verified"] = verified is not None
        if verified:
            thread["lto_match"] = verified.get("lto_path", "")

    # 5. Detect tension pairs
    tension_pairs = _detect_tensions(thread_inventory)

    # 6. Character-theme mapping (from Character Clerk's Truby web)
    character_theme_map = _map_characters_to_themes(
        thread_inventory, character_data)

    # 7. Controlling idea candidates (LLM)
    controlling_ideas = _identify_controlling_ideas(
        thread_inventory, character_data, outline, genre)
    print(f"    Controlling idea candidates: {len(controlling_ideas)}")

    # 8. Possible readings per thread (LLM)
    for tid, thread in list(thread_inventory.items())[:10]:  # Top 10 threads
        if thread["confidence_tier"] in ("thematic_thread", "thematic_reading"):
            readings = _generate_readings(tid, thread, character_data)
            if readings:
                thread["possible_readings"] = readings

    # 9. Directness assessment
    directness = calibrate_directness(
        genre, on_the_nose.get("total", 0), total_chapters)

    # 10. Genre alignment
    detected_names = [t.get("name", tid) for tid, t in thread_inventory.items()]
    alignment = check_genre_alignment(genre, detected_names)

    # 11. Thematic question for each significant thread
    for tid, thread in thread_inventory.items():
        if thread.get("chapters_active") and len(thread["chapters_active"]) > total_chapters * 0.1:
            thread["thematic_question"] = _generate_thematic_question(
                tid, thread)

    # Determine mode
    outline_themes = outline.get("themes", {})
    mode = "declared" if outline_themes else "discovery"

    return {
        "metadata": {
            "manuscript_id": mid,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "theme_clerk_version": "1.0.0",
            "genre_context": genre,
            "agents": [get_backend()],
            "mode": mode,
            "total_threads": len(thread_inventory),
        },
        "thematic_threads": thread_inventory,
        "tension_pairs": tension_pairs,
        "character_theme_map": character_theme_map,
        "controlling_idea_candidates": controlling_ideas,
        "directness_assessment": directness,
        "genre_thematic_alignment": alignment,
    }


def _normalize_thread_id(tid: str) -> str:
    """Normalize thread IDs to merge LLM slug variants.

    'th_social_hierarchy_and_prejudice' → 'th_social_hierarchy_prejudice'
    'th_cultural_identity_and_belonging' → 'th_cultural_identity_belonging'
    """
    # Strip common filler words that cause variant slugs
    fillers = {"_and_", "_as_", "_vs_", "_of_", "_the_", "_in_", "_for_"}
    normalized = tid.lower()
    for f in fillers:
        normalized = normalized.replace(f, "_")
    # Collapse multiple underscores
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def _aggregate_threads(extractions: list[dict], total_chapters: int) -> dict:
    """Aggregate per-chapter thread mentions into manuscript-level inventory."""
    threads: dict[str, dict] = {}
    # Map normalized IDs to canonical IDs (first seen wins)
    norm_to_canonical: dict[str, str] = {}

    for ext in extractions:
        ch_idx = ext.get("chapter_index", 0)
        for tt in (ext.get("thematic_threads") or []):
            if not isinstance(tt, dict):
                continue
            tid = tt.get("thread_id", "")
            if not tid:
                continue

            # Normalize to merge variants
            norm = _normalize_thread_id(tid)
            if norm in norm_to_canonical:
                tid = norm_to_canonical[norm]
            else:
                norm_to_canonical[norm] = tid

            if tid not in threads:
                threads[tid] = {
                    "name": tt.get("name", tid),
                    "chapters_active": [],
                    "chapter_developments": [],
                    "mechanisms": set(),
                    "characters_involved": set(),
                    "evidence_samples": [],
                }

            t = threads[tid]
            if ch_idx not in t["chapters_active"]:
                t["chapters_active"].append(ch_idx)
            t["chapter_developments"].append({
                "chapter": ch_idx,
                "development": tt.get("development", "sustained"),
            })
            if tt.get("mechanism"):
                t["mechanisms"].add(tt["mechanism"])
            for c in (tt.get("characters_involved") or []):
                t["characters_involved"].add(c)
            if tt.get("evidence") and len(t["evidence_samples"]) < 5:
                t["evidence_samples"].append({
                    "chapter": ch_idx,
                    "evidence": tt["evidence"],
                    # A3 (S1): carry the phase2 anchor so the aggregated themes.json
                    # reduces to a release-safe SpanRef (bare evidence drops).
                    "anchor": tt.get("anchor"),
                    "grounding_status": tt.get("grounding_status"),
                })

    # Convert sets to sorted lists for JSON
    for t in threads.values():
        t["mechanisms"] = sorted(t["mechanisms"])
        t["characters_involved"] = sorted(t["characters_involved"])
        t["chapters_active"] = sorted(t["chapters_active"])

    # Sort by prevalence
    return dict(sorted(threads.items(),
                       key=lambda x: len(x[1]["chapters_active"]),
                       reverse=True))


def _classify_confidence(thread: dict) -> str:
    """Assign confidence tier based on evidence strength."""
    chapters = len(thread.get("chapters_active", []))
    mechanisms = len(thread.get("mechanisms", []))
    characters = len(thread.get("characters_involved", []))

    if chapters >= 10 and mechanisms >= 2:
        return "thematic_thread"
    elif chapters >= 5:
        return "pattern"
    elif chapters >= 3:
        return "motif"
    else:
        return "thematic_reading"


def _build_trajectory(thread: dict, total_chapters: int) -> list[dict]:
    """Build development trajectory from chapter-level developments."""
    devs = thread.get("chapter_developments", [])
    if not devs:
        return []

    # Group into phases by development direction
    phases = []
    current = {"chapter_range": [devs[0]["chapter"], devs[0]["chapter"]],
               "direction": devs[0]["development"]}

    for d in devs[1:]:
        if d["development"] != current["direction"]:
            phases.append({
                "chapter_range": current["chapter_range"],
                "direction": current["direction"],
                "intensity": "strong" if current["chapter_range"][1] - current["chapter_range"][0] > 10 else "moderate",
            })
            current = {"chapter_range": [d["chapter"], d["chapter"]],
                       "direction": d["development"]}
        else:
            current["chapter_range"][1] = d["chapter"]

    phases.append({
        "chapter_range": current["chapter_range"],
        "direction": current["direction"],
        "intensity": "strong" if current["chapter_range"][1] - current["chapter_range"][0] > 10 else "moderate",
    })
    return phases


def _detect_tensions(threads: dict) -> list[dict]:
    """Detect tension pairs among active thematic threads."""
    tensions = []
    thread_ids = list(threads.keys())

    for i in range(len(thread_ids)):
        for j in range(i + 1, len(thread_ids)):
            a = thread_ids[i].replace("th_", "")
            b = thread_ids[j].replace("th_", "")
            pair = find_tension_pair(a, b)
            if pair:
                tensions.append({
                    "themes": [thread_ids[i], thread_ids[j]],
                    "description": pair.get("description", ""),
                    "both_active": bool(
                        set(threads[thread_ids[i]].get("chapters_active", [])) &
                        set(threads[thread_ids[j]].get("chapters_active", []))
                    ),
                })
    return tensions


def _map_characters_to_themes(threads: dict, character_data: dict) -> dict:
    """Map characters to their thematic roles using Truby web data."""
    arcs = character_data.get("arcs", {})
    mapping = {}

    for cid, arc in arcs.items():
        web_role = arc.get("truby_web_role", "")
        moral = arc.get("truby_moral_problem", "")
        themes = []
        for tid, thread in threads.items():
            if cid in thread.get("characters_involved", []):
                themes.append(tid)
        if themes:
            mapping[cid] = {
                "truby_web_role": web_role,
                "truby_moral_problem": moral,
                "associated_themes": themes,
                "weiland_type": arc.get("arc_classification", {}).get("weiland_type", ""),
            }
    return mapping


def _identify_controlling_ideas(threads: dict, character_data: dict,
                                outline: dict, genre: str) -> list[dict]:
    """LLM-assisted: identify controlling idea candidates."""
    # Build a compact summary for the LLM
    top_threads = list(threads.items())[:8]
    thread_summary = "\n".join(
        f"- {tid}: {t.get('name', '')} (active in {len(t.get('chapters_active', []))} chapters, "
        f"mechanisms: {', '.join(t.get('mechanisms', []))})"
        for tid, t in top_threads
    )

    arcs = character_data.get("arcs", {})
    arc_summary = "\n".join(
        f"- {cid}: {a.get('arc_classification', {}).get('weiland_type', '?')} arc, "
        f"weight={a.get('narrative_weight', '?')}"
        for cid, a in sorted(arcs.items(),
                              key=lambda x: x[1].get("beat_count", 0),
                              reverse=True)[:5]
    )

    prompt = (
        f"Genre: {genre}\n\n"
        f"Top thematic threads:\n{thread_summary}\n\n"
        f"Primary character arcs:\n{arc_summary}\n\n"
        f"Using Robert McKee's Controlling Idea framework (Value + Cause), "
        f"propose 1-3 controlling idea candidates for this manuscript.\n\n"
        f"Return a JSON array inside a ```json fence. Each candidate:\n"
        f'{{"mckee_type": "idealistic"|"pessimistic"|"ironic", '
        f'"statement": "the controlling idea", '
        f'"value": "positive or negative final state", '
        f'"cause": "why that state emerged", '
        f'"supporting_threads": ["thread_ids"], '
        f'"confidence": "high"|"moderate"|"low"}}\n\n'
        f"Remember: you are an attentive reader, not an authority. "
        f"Frame as 'The text appears to argue...' if confidence is low. "
        f"State the MORAL ENGINE, not merely the plot outcome."
    )

    raw = call_llm(prompt, system="You are a literary analyst using Robert McKee's controlling idea framework. Be concise.")
    if not raw:
        return []

    parsed = parse_json_fence(raw)
    if isinstance(parsed, list):
        candidates = parsed
        return _ground_controlling_ideas(candidates, threads, k=1)
    if isinstance(parsed, dict) and "candidates" in parsed:
        candidates = parsed.get("candidates") or []
        return _ground_controlling_ideas(candidates, threads, k=1)
    # Try array parse
    try:
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end > start:
            candidates = json.loads(raw[start:end + 1])
            return _ground_controlling_ideas(candidates, threads, k=1)
    except (json.JSONDecodeError, ValueError):
        pass
    return []


_GROUNDING_STOPWORDS = {"and", "the", "for", "with", "that", "this", "into", "from"}


def _ground_controlling_ideas(candidates, threads, character_theme_map=None, k=1):
    """Deterministic post-LLM grounding filter for controlling idea candidates.

    Drops candidates that are grounded by NEITHER (a) lexical overlap with the
    extracted thread inventory's vocabulary, NOR (b) a real supporting thread
    (the Revenge-hallucination tripwire). Surviving candidates are stamped with
    a `grounding` record; threads-only support demotes confidence to "low".
    """
    # Build grounded vocabulary from the thread inventory (ids + names).
    vocab: set[str] = set()
    for tid, t in (threads or {}).items():
        name = t.get("name", "") if isinstance(t, dict) else ""
        for s in (tid, name):
            for tok in re.findall(r"[a-z]+", str(s).lower()):
                if len(tok) > 3 and tok not in _GROUNDING_STOPWORDS:
                    vocab.add(tok)

    kept = []
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        text = f"{candidate.get('value', '')} {candidate.get('statement', '')}"
        concept_toks = {t for t in re.findall(r"[a-z]+", text.lower()) if len(t) > 3}
        grounded_hits = concept_toks & vocab
        valid_support = [
            s for s in (candidate.get("supporting_threads") or []) if s in threads
        ]
        if len(grounded_hits) >= k or valid_support:
            candidate["grounding"] = {
                "concept_hits": sorted(grounded_hits),
                "valid_supporting_threads": valid_support,
            }
            if not grounded_hits and valid_support:
                candidate["confidence"] = "low"
            kept.append(candidate)

    kept.sort(
        key=lambda c: len(c["grounding"]["concept_hits"])
        + len(c["grounding"]["valid_supporting_threads"]),
        reverse=True,
    )
    return kept


def _generate_readings(tid: str, thread: dict, character_data: dict) -> list[dict]:
    """LLM-assisted: generate multiple possible thematic readings."""
    evidence = "; ".join(
        e.get("evidence", "") for e in (thread.get("evidence_samples") or [])[:3]
    )
    chars = ", ".join((thread.get("characters_involved") or [])[:5])

    prompt = (
        f"Thematic thread: {thread.get('name', tid)}\n"
        f"Evidence: {evidence}\n"
        f"Characters involved: {chars}\n\n"
        f"Propose 2-3 possible readings of this thematic thread. "
        f"Each reading is one sentence stating what the text might be saying.\n"
        f"Return a JSON array: "
        f'[{{"reading": "...", "evidence": "brief supporting evidence", "strength": "strong"|"moderate"|"speculative"}}]'
    )

    raw = call_llm(prompt, system="You are a literary analyst. Present multiple interpretations.")
    if not raw:
        return []
    try:
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end > start:
            return json.loads(raw[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        pass
    parsed = parse_json_fence(raw)
    if isinstance(parsed, list):
        return parsed
    return []


def _generate_thematic_question(tid: str, thread: dict) -> str:
    """Generate a thematic question for a significant thread."""
    name = thread.get("name", tid)
    chars = ", ".join((thread.get("characters_involved") or [])[:3])
    mechs = ", ".join(thread.get("mechanisms", [])[:3])

    prompt = (
        f"Thematic thread: {name}\n"
        f"Characters: {chars}\n"
        f"Delivered through: {mechs}\n\n"
        f"In one sentence, frame the thematic question this thread appears to pose. "
        f"Use the form 'Can/Does/Is/Must...' — an open question, not a statement."
    )
    raw = call_llm(prompt, system="You are a literary analyst. One sentence only.")
    return raw.strip().strip('"') if raw else ""
