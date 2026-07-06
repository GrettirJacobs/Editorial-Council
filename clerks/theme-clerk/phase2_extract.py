"""Phase 2 — Per-chapter thematic extraction via LLM.

Extracts thematic threads, development direction, and theme-character
interaction for each chapter. Consumes Phase 1 findings + upstream clerk data.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence, get_backend  # noqa: E402
from provenance import chapter_source_id  # noqa: E402 — A3 (S1) clean-room source identity
from grounding import anchor_for_quote    # noqa: E402 — A3 (S1) bare-quote -> release-safe SpanRef

SYSTEM_PROMPT = """\
You are a literary theme analyst reading a novel chapter by chapter. For this \
chapter, identify thematic threads and how they develop.

You speak as an attentive reader, not an authority on meaning. Use language \
like "the text suggests" or "this scene appears to explore" — never \
"the theme is" or "the author means."

Return a JSON object (inside a ```json code fence) with:
- "thematic_threads": array of objects, each with:
  - "thread_id": lowercase slug (e.g., "th_belonging", "th_power_corruption")
  - "name": human-readable name
  - "development": "emerging"|"building"|"sustained"|"receding"|"absent"|"returning"
  - "evidence": one specific textual reference (a brief quote or scene description)
  - "characters_involved": array of char_id slugs
  - "mechanism": how theme manifests — one of: "character_choice", "plot_outcome", \
"imagery", "dialogue", "juxtaposition", "subtext", "absence", "setting"

Focus on 1-5 threads per chapter. Not every chapter carries every theme. \
If a chapter is primarily action or transition with minimal thematic content, \
return fewer threads. Do not force thematic readings where none exist.
"""


def build_chapter_prompt(chapter_text: str, ch_idx: int, ch_title: str,
                         outline_themes: list[str],
                         motif_context: str,
                         character_context: str,
                         genre_context: str,
                         commentary_block: str | None = None) -> str:
    """Build the user prompt for Phase 2 extraction."""
    parts = [f"Chapter {ch_idx}: \"{ch_title}\"\n"]

    if outline_themes:
        parts.append(f"--- Themes previously identified (from Outline Clerk) ---\n"
                     f"{', '.join(outline_themes)}\n")
    if genre_context:
        parts.append(f"--- Genre context ---\n{genre_context}\n")
    if character_context:
        parts.append(f"--- Key character arcs ---\n{character_context}\n")
    if motif_context:
        parts.append(f"--- Significant motifs detected ---\n{motif_context}\n")

    if commentary_block:
        parts.append(commentary_block.rstrip())

    parts.append(f"--- Chapter text ---\n{chapter_text[:15000]}")
    return "\n".join(parts)


def extract_chapter(mid: str, chapter: dict, manuscripts_root: Path,
                    outline: dict, character_data: dict,
                    motif_map: dict, genre_context: str,
                    commentary_block: str | None = None) -> dict | None:
    """Extract thematic threads from one chapter via LLM."""
    ch_idx = chapter["index"]
    slug = chapter["slug"]
    text_path = manuscripts_root / mid / "chapters" / slug / "text.txt"

    if not text_path.exists():
        return None
    chapter_text = text_path.read_text(encoding="utf-8")
    if not chapter_text.strip():
        return None

    # Build context strings
    outline_themes = _get_outline_themes(outline)
    motif_ctx = _motif_context(motif_map)
    char_ctx = _character_context(character_data)

    prompt = build_chapter_prompt(
        chapter_text, ch_idx, chapter.get("title", slug),
        outline_themes, motif_ctx, char_ctx, genre_context,
        commentary_block=commentary_block,
    )

    for attempt in range(3):
        raw = call_llm(prompt, system=SYSTEM_PROMPT)
        if not raw:
            time.sleep(2 * (attempt + 1))
            continue

        parsed = parse_json_fence(raw)
        if parsed and "thematic_threads" in parsed:
            return {
                "chapter_index": ch_idx,
                "chapter_title": chapter.get("title", slug),
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "agent": get_backend(),
                "thematic_threads": _anchor_threads(
                    parsed.get("thematic_threads") or [], chapter_text, mid, ch_idx),
            }
        time.sleep(2 * (attempt + 1))

    print(f"  [ch {ch_idx}] Failed after 3 attempts", file=sys.stderr)
    return None


def _anchor_threads(threads: list[dict], chapter_text: str, mid: str,
                    ch_idx: int) -> list[dict]:
    """A3 (S1) route-through-grounding for the theme clerk's bare ``evidence`` field.

    Each thematic thread's ``evidence`` is a brief quote OR scene description; the
    quotes ground to a release-safe SpanRef, the descriptions miss (anchor=None) —
    which IS the per-clerk grounding-rate signal the council flagged (theme
    evidence often paraphrases rather than quotes). Stamps ``anchor`` +
    ``grounding_status`` in place; phase3 aggregation carries them forward."""
    source_id = chapter_source_id(chapter_text, mid)
    for tt in threads:
        if not isinstance(tt, dict):
            continue
        evidence = tt.get("evidence", "")
        if evidence:
            tt["anchor"], tt["grounding_status"] = anchor_for_quote(
                evidence, chapter_text, chapter_id=f"ch_{ch_idx:02d}",
                source_id=source_id)
    return threads


def _get_outline_themes(outline: dict) -> list[str]:
    """Get theme names from outline data."""
    themes = outline.get("themes") or {}
    return [t.get("name", tid) for tid, t in themes.items()][:20]


def _motif_context(motif_map: dict, max_chars: int = 500) -> str:
    """Compact motif context for LLM injection."""
    motifs = motif_map.get("motifs", {})
    if not motifs:
        return ""
    lines = []
    for name, data in sorted(motifs.items(),
                              key=lambda x: x[1].get("occurrences", 0),
                              reverse=True)[:10]:
        themes = ", ".join(str(x) for x in (data.get("possible_thematic_association") or []))
        lines.append(f"- {name} ({data.get('occurrences', 0)}x, {data.get('distribution', '?')}): {themes}")
    text = "\n".join(lines)
    return text[:max_chars]


def _character_context(character_data: dict, max_chars: int = 600) -> str:
    """Compact character arc context for LLM injection."""
    arcs = character_data.get("arcs", {})
    if not arcs:
        return ""
    lines = []
    for cid, arc in sorted(arcs.items(),
                            key=lambda x: x[1].get("beat_count", 0),
                            reverse=True)[:10]:
        cls = arc.get("arc_classification", {})
        web = arc.get("truby_web_role", "")
        moral = arc.get("truby_moral_problem", "")
        lines.append(f"- {cid}: {cls.get('weiland_type', '?')} arc"
                     + (f", web role: {web}" if web else "")
                     + (f", moral problem: {moral}" if moral else ""))
    text = "\n".join(lines)
    return text[:max_chars]
