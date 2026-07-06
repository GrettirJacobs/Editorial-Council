"""Pass 1 — per-chapter character state extraction.

Extracts emotional state, psychological drivers, actions under pressure,
relationship dynamics, and internal change direction from each chapter.
Follows the Continuity Clerk's incremental pattern.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Add shared backends to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence, get_backend  # noqa: E402

SYSTEM_PROMPT = """\
You are a character analyst for a novel manuscript. For each named character \
who appears in this chapter, extract their emotional and psychological state.

Return a JSON object (inside a ```json code fence) with one field:
- "characters": array of character objects

Each character object must have:
- "char_id": lowercase slug (e.g., "char_kai", "char_ara")
- "emotional_state": {"primary": str, "secondary": str or null, "valence": float -1 to 1, "arousal": float 0 to 1}
- "psychological_drivers": array of 1-3 short strings (what motivates them this chapter)
- "actions_under_pressure": array of objects {"pressure": str, "action": str, "reveals": str} (may be empty if no pressure scenes)
- "relationships_active": array of objects {"with": "char_slug", "dynamic": str, "power_balance": "equal"|"dominant"|"subordinate", "evidence": str}
- "internal_change": {"direction": "ascending"|"descending"|"static"|"pivot"|"crisis"|"resolution", "from_state": str, "to_state": str, "mechanism": str}
- "narrative_weight": "high"|"medium"|"low"

Valence: -1 = deeply negative, 0 = neutral, 1 = deeply positive.
Arousal: 0 = calm/passive, 1 = intense/active.
Extract ONLY from the text. Do not infer backstory not present in this chapter.
Focus on characters with meaningful presence — skip walk-ons with only a line or two.
"""


def build_extraction_prompt(chapter_text: str, chapter_index: int,
                            chapter_title: str,
                            continuity_context: str,
                            outline_context: str,
                            cumulative_context: str,
                            commentary_block: str | None = None) -> str:
    """Build the user prompt for Pass 1 extraction."""
    parts = [f"Chapter {chapter_index}: \"{chapter_title}\"\n"]

    if continuity_context:
        parts.append(f"--- Known characters and facts (from Continuity Clerk) ---\n{continuity_context}\n")
    if outline_context:
        parts.append(f"--- Scene structure and arc beats (from Outline Clerk) ---\n{outline_context}\n")
    if cumulative_context:
        parts.append(f"--- What the reader knows so far (cumulative model) ---\n{cumulative_context}\n")

    if commentary_block:
        parts.append(commentary_block.rstrip())

    parts.append(f"--- Chapter text ---\n{chapter_text[:15000]}")
    return "\n".join(parts)


def extract_chapter(mid: str, chapter: dict, manuscripts_root: Path,
                    continuity: dict, outline: dict,
                    cumulative: dict,
                    commentary_block: str | None = None) -> dict | None:
    """Extract character states from one chapter via LLM.

    Returns per-chapter extraction dict or None on failure.
    """
    ch_idx = chapter["index"]
    slug = chapter["slug"]
    ch_dir = manuscripts_root / mid / "chapters" / slug
    text_path = ch_dir / "text.txt"

    if not text_path.exists():
        print(f"  [ch {ch_idx}] No text file, skipping", file=sys.stderr)
        return None

    chapter_text = text_path.read_text(encoding="utf-8")
    if not chapter_text.strip():
        return None

    # Build context strings
    cont_ctx = _continuity_context(continuity, ch_idx)
    outline_ctx = _outline_context(outline, ch_idx)
    cumul_ctx = _cumulative_context(cumulative, ch_idx)

    prompt = build_extraction_prompt(
        chapter_text, ch_idx, chapter.get("title", slug),
        cont_ctx, outline_ctx, cumul_ctx,
        commentary_block=commentary_block,
    )

    # LLM call with retry
    for attempt in range(3):
        raw = call_llm(prompt, system=SYSTEM_PROMPT)
        if not raw:
            print(f"  [ch {ch_idx}] LLM returned nothing (attempt {attempt + 1})",
                  file=sys.stderr)
            time.sleep(2 * (attempt + 1))
            continue

        parsed = parse_json_fence(raw)
        if parsed and "characters" in parsed:
            # Normalize char_ids. The model may emit `characters` as null or with
            # non-dict elements / non-str char_id; coerce so `.lower()` and the
            # return list never crash on natural output-shape variance.
            chars = parsed.get("characters") or []
            for c in chars:
                if not isinstance(c, dict):
                    continue
                cid = c.get("char_id", "")
                if not isinstance(cid, str):
                    cid = str(cid)
                if cid and not cid.startswith("char_"):
                    c["char_id"] = "char_" + cid.lower().replace(" ", "_")
            return {
                "chapter_index": ch_idx,
                "chapter_title": chapter.get("title", slug),
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "agent": get_backend(),
                "characters": [c for c in chars if isinstance(c, dict)],
            }

        print(f"  [ch {ch_idx}] Bad JSON (attempt {attempt + 1})", file=sys.stderr)
        time.sleep(2 * (attempt + 1))

    print(f"  [ch {ch_idx}] Failed after 3 attempts", file=sys.stderr)
    return None


def _continuity_context(continuity: dict, ch_idx: int, max_chars: int = 1500) -> str:
    """Compact context from continuity inventory for characters seen up to this chapter."""
    chars = continuity.get("characters", {})
    relevant = []
    for name, data in chars.items():
        seen = data.get("chapters_seen", [])
        if any(s <= ch_idx for s in seen):
            details = "; ".join(str(d) for d in (data.get("details") or [])[:5])
            rels = "; ".join(
                # Continuity emits relationship dicts keyed by `target` (the other
                # character) + `type`; older/alt formats may use `name`. Read both
                # defensively — a hard r['name'] KeyError here crashed Pass-1
                # extraction on every work whose continuity found dict-shaped
                # relationships, silently dropping the character dimension.
                (f"{r.get('name') or r.get('target', '?')} ({r.get('type', '')})"
                 if isinstance(r, dict) else str(r))
                for r in (data.get("relationships") or [])[:3]
            )
            relevant.append(f"- {name}: {details}. Rels: {rels}")

    text = "\n".join(relevant)
    return text[:max_chars] if text else ""


def _outline_context(outline: dict, ch_idx: int, max_chars: int = 1000) -> str:
    """Extract scene beats and character arcs for this chapter from outline."""
    ch_key = f"ch_{ch_idx:02d}"
    lines = []

    # Scenes in this chapter
    for sc_id, sc in outline.get("scenes", {}).items():
        if sc.get("chapter") == ch_key:
            chars = ", ".join(str(x) for x in (sc.get("characters_present") or []))
            tension = sc.get("tension", "?")
            lines.append(f"  Scene {sc_id}: chars=[{chars}], tension={tension}")

    # Character arc beats for this chapter
    for char_id, arc in outline.get("character_arcs", {}).items():
        for beat in arc.get("beats", []):
            sc = beat.get("scene", "")
            if sc.startswith(f"sc_{ch_idx:02d}_"):
                pos = beat.get("position", "?")
                note = beat.get("note", "")
                lines.append(f"  Arc beat: {char_id} = {pos} — {note}")

    text = "\n".join(lines)
    return text[:max_chars] if text else ""


def _cumulative_context(cumulative: dict, ch_idx: int, max_chars: int = 1200) -> str:
    """What the reader knows about key characters up to this chapter."""
    lines = []
    chars = cumulative.get("characters", {})
    # Sort by significance, take top 15
    sorted_chars = sorted(
        chars.items(), key=lambda x: x[1].get("significance_score", 0), reverse=True
    )[:15]

    for cid, entry in sorted_chars:
        rk = entry.get("reader_knows", {})
        baseline = rk.get("emotional_baseline", "?")
        patterns = ", ".join(rk.get("established_patterns", [])[:3])
        tensions = ", ".join(rk.get("unresolved_tensions", [])[:3])
        lines.append(f"- {cid}: baseline={baseline}; patterns=[{patterns}]; tensions=[{tensions}]")

    text = "\n".join(lines)
    return text[:max_chars] if text else ""
