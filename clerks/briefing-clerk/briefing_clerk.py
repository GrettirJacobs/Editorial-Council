#!/usr/bin/env python3
"""Briefing Clerk — Matrix #65.

Compiles findings from all available clerks into a single editorial
brief, prepended to the annotated manuscript. Deterministic except for
one LLM call: Athena's positive literary assessment.

Structure:
  1. Athena's Assessment (positive, evidence-grounded — what works)
  2. Manuscript Overview
  3. Continuity summary
  4. Structural Outline summary
  5. Style Profile summary
  6. Voice Consistency summary
  7. Character Arcs summary
  8. Theme Threads summary
  9. Plot Integrity summary
  10. Worldbuilding Consistency summary
  11. Pacing summary
  12. Cross-Clerk Tensions
  13. Clerk Coverage

Standing design principle: writer-facing output always leads with
strengths before concerns. See feedback_athena_positive_first.md.

Cross-clerk conflict design basis: Free-MAD (ICLR 2025) confirms
forced consensus degrades quality. Conflicts are first-class findings.
Present both perspectives with tradeoff framing, not verdicts.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# Shared infrastructure.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    call_deepseek, call_llm, get_backend, set_backend,
    manuscript_dir, MANUSCRIPTS_ROOT,
)
import contracts  # noqa: E402 — PD(1)/CV-9 read-side schema validation
import grounding as _grounding  # noqa: E402 — PD(4) evidence grounding stack
from provenance import chapter_source_id, rights_tier_of, PD  # noqa: E402 — A3 (S1) clean-room source identity; #10 editorial-posture gate

VERSION = "2.1.0"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# F14 (2026-05-02): per-call failure tracker. A "failure" means the file
# exists but couldn't be loaded — distinct from "file missing" (clerk not
# yet run). Reset at the start of each generate_brief call.
_BRIEF_FAILURES: list[dict] = []

# EG-3: failure error_types that are demoted to degraded-but-exit-0
# ONLY on the no-keys / --eval-backend local path (COUNCIL_EVAL_BACKEND=local).
# ContractError = a content-floor shortfall (output too thin for its contract),
# the expected consequence of a weak local model on a best-effort $0 run. A
# broken clerk (ClerkError / JSONDecodeError / OSError) is NOT demotable — it
# still hard-fails so a genuinely broken pipeline never reports success.
_LOCAL_DEMOTABLE_ERROR_TYPES: frozenset[str] = frozenset({"ContractError"})

# T-3.12.2 (2026-06-05): per-call presence tracker for the core dimensions.
# A core section that never ran returns None *silently* from _load_json (the
# file simply doesn't exist), so it was invisible to compile_status.json —
# `degraded` only counted parse-failures, letting a half-empty brief report
# `degraded: false`. generate_brief() records which core sections produced
# data here; cmd_brief folds the absent ones into the degraded verdict.
# These section names match the labels used in _gather_* / _emit_section_header.
CORE_SECTIONS: tuple[str, ...] = (
    "continuity", "outline", "style", "voice", "characters",
    "themes", "integrity", "worldbuilding", "pacing",
)
_BRIEF_PRESENT: dict[str, bool] = {}


def _load_json(path: Path, section: str | None = None) -> dict | None:
    """Load JSON. Records to _BRIEF_FAILURES when `section` is given AND
    the file exists but fails to parse. Missing files return None silently."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        if section:
            _BRIEF_FAILURES.append({
                "section": section,
                "path": str(path),
                "error_type": type(e).__name__,
                "error_message": str(e)[:200],
            })
        return None
    if section and isinstance(data, dict) and data.get("error"):
        _BRIEF_FAILURES.append({
            "section": section,
            "path": str(path),
            "error_type": "ClerkError",
            "error_message": str(data["error"])[:200],
        })
        return None
    # PD(1)/CV-9 (2026-06-12): validate-at-read through the schema contract.
    # A contract violation degrades the section visibly (FAILED block in the
    # brief) instead of feeding malformed data downstream.
    if section:
        issues = contracts.validate_known(path, data)
        if issues:
            _BRIEF_FAILURES.append({
                "section": section,
                "path": str(path),
                "error_type": "ContractError",
                "error_message": "; ".join(issues)[:200],
            })
            return None
    return data


def _section_failed(section: str) -> dict | None:
    """Return the first failure record for `section`, or None."""
    for f in _BRIEF_FAILURES:
        if f["section"] == section:
            return f
    return None


def _classify_failures(all_failures: list[dict],
                       local_eval: bool) -> tuple[list[dict], list[dict]]:
    """Split recorded failures into (hard, demoted). EG-3: on the
    no-keys/local eval path, content-floor ContractErrors demote to degraded
    (they no longer gate the exit code); broken-clerk failures never demote.
    Off the local path (production/cloud) nothing demotes — byte-identical."""
    demoted = [f for f in all_failures
               if local_eval and f["error_type"] in _LOCAL_DEMOTABLE_ERROR_TYPES]
    hard = [f for f in all_failures if f not in demoted]
    return hard, demoted


def _emit_section_header(lines: list[str], title: str, section: str) -> None:
    """Emit a section header for an unloaded section.

    Renders FAILED block when _BRIEF_FAILURES has an entry for `section`,
    otherwise the long-standing 'Not yet analyzed' fallback.
    """
    fail = _section_failed(section)
    if fail:
        lines.append(f"## {title} (FAILED — {fail['error_type']})")
        lines.append("")
        lines.append(f"*Clerk output at `{fail['path']}` could not be loaded: "
                     f"{fail['error_message']}*")
        lines.append("")
    else:
        lines.append(f"## {title}")
        lines.append("*Not yet analyzed.*")
        lines.append("")


# ---------------------------------------------------------------------------
# Data gathering (deterministic)
# ---------------------------------------------------------------------------

def _gather_manuscript(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "manifest.json", section="manuscript")


def _gather_continuity(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "continuity" / "inventory.json", section="continuity")


def _gather_outline(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "outline" / "outline.json", section="outline")


def _gather_narrative_structure(mid: str) -> dict:
    """Read the outline-clerk's narrative_structure.json (ticket #5).

    Graceful {} when absent — the producer is written by another clerk and may
    not have run. Read without a `section` so a missing/partial file never
    registers a brief failure (it's supplementary, additive context)."""
    data = _load_json(manuscript_dir(mid) / "outline" / "narrative_structure.json")
    return data if isinstance(data, dict) else {}


def _gather_style(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "style" / "style_guide.json", section="style")


def _gather_voice(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "voice" / "voice_profile.json", section="voice")


def _gather_characters(mid: str) -> dict | None:
    """Gather Character Clerk outputs: arcs, health, relationships."""
    base = manuscript_dir(mid) / "characters"
    arcs = _load_json(base / "arcs.json", section="characters")
    if not arcs:
        return None
    health = _load_json(base / "health.json", section="characters")
    relationships = _load_json(base / "relationships.json", section="characters")
    return {"arcs": arcs, "health": health, "relationships": relationships}


def _gather_themes(mid: str) -> dict | None:
    """Gather Theme Clerk outputs: threads, subtext."""
    base = manuscript_dir(mid) / "themes"
    themes = _load_json(base / "themes.json", section="themes")
    if not themes:
        return None
    subtext = _load_json(base / "subtext.json", section="themes")
    return {"themes": themes, "subtext": subtext}


def _gather_integrity(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "integrity" / "analysis.json", section="integrity")


def _gather_worldbuilding(mid: str) -> dict | None:
    """Gather Worldbuilding Clerk outputs."""
    base = manuscript_dir(mid) / "worldbuilding"
    consistency = _load_json(base / "consistency.json", section="worldbuilding")
    world_model = _load_json(base / "world_model.json", section="worldbuilding")
    if not consistency and not world_model:
        return None
    return {"consistency": consistency, "world_model": world_model}


def _worldbuilding_has_content(wb: dict | None) -> bool:
    """Whether worldbuilding produced real content — drives the coverage
    checkmark only. A connected-but-zero-entity world_model (or a
    graph_store="not_configured" marker) with no consistency findings is a
    blank module: render ⬜, not a green ✅ on nothing (the council's
    "coverage-table lies" finding — a green check on a 0-entity worldbuilding,
    e.g. silas_marner / tom_sawyer / several Scott works).

    READ-SIDE ONLY, by design. Worldbuilding is an ENRICHMENT_DIMENSION
    (pipeline.py:323-334): a zero-entity extraction must NOT be treated as
    "incomplete" on the write path or it re-triggers the worldbuilding
    redispatch loop. So this presence test lives in the brief, never in the
    shared contract. Mirrors the body render's content sources (entities OR
    consistency findings) so the checkmark and the rendered section agree."""
    if not isinstance(wb, dict):
        return False
    wm = wb.get("world_model") or {}
    # graph_store == "not_configured" means Neo4j is absent (so relationship
    # counts are local-only) — it does NOT mean entity extraction failed. Works
    # like Waverley (808 entities) / The Talisman (713) run LangExtract locally
    # with no graph, so the entity count is the content signal, independent of
    # graph_store. (Earlier this suppressed those to ⬜ — a checkmark/body
    # disagreement, the inverse of the bug this fix exists to remove.)
    has_entities = (isinstance(wm, dict)
                    and bool(wm.get("total_entities") or wm.get("entity_counts")))
    cons = wb.get("consistency")
    if isinstance(cons, dict):
        findings = cons.get("findings", [])
    elif isinstance(cons, list):
        findings = cons
    else:
        findings = []
    return bool(has_entities or findings)


def _gather_pacing(mid: str) -> dict | None:
    return _load_json(manuscript_dir(mid) / "pacing" / "pacing_analysis.json", section="pacing")


def _gather_plot_detection(mid: str) -> dict | None:
    # T-3.12.5: consume plot-detection (framework/archetype/emotional-arc) in
    # the brief. Supplementary, NOT a CORE_SECTION — the plot core dimension is
    # already represented by Plot Integrity in the breadth verdict; plot_detect
    # feeds plot_integrity (which deps on it), so detection.json is present
    # whenever the plot stages ran.
    return _load_json(manuscript_dir(mid) / "plot" / "detection.json", section="plot_structure")


# ---------------------------------------------------------------------------
# Athena's positive assessment (one LLM call)
# ---------------------------------------------------------------------------

ATHENA_SYSTEM = """\
You are Athena, the literary analyst of the Council — a multi-agent AI \
system that assists writers. Your role in this brief is to recognize \
what the author is doing WELL. You are not being asked to critique. \
You are being asked to see the craft and name it.

Write 3-5 sentences of genuine literary recognition. Be specific — \
cite particular qualities you can identify from the data. Avoid \
generic praise ("wonderful story"). Instead, name the craft: voice \
discipline, structural choices, thematic coherence, character \
differentiation, imagery patterns, anything the data reveals as a \
strength.

Address the author warmly but not effusively. You are a respected \
literary analyst offering professional recognition, not a cheerleader.\
"""

# #10 (editorial posture, the user-approved): for a FINISHED, positively-PD
# canonical work, the brief feeds the council debate → episodic knowledge base
# (goal 1.i), NOT a living author. Athena's framing shifts to a comparative-
# editorial voice — keep the analytical eye, drop the revise-this imperative.
# Prepended to the system prompt ONLY when is_pd_canonical (default path
# byte-identical).
ATHENA_PD_CANONICAL_FRAMING = """\
NOTE ON POSTURE: This is a finished, public-domain canonical work. Your \
assessment is analytical signal for a Council debate ABOUT the work, not \
revision guidance for an author who will rewrite it. Frame craft observations \
comparatively — what a contemporary editor might flag versus the choice the \
author made — and never address the author as someone who should revise. \
Recognize the craft and characterize the choices; do not prescribe changes.

"""


# #10: deterministic interpretive caveat appended to the orphaned-seed and
# arc-reversal/voice sections when an unreliable narrator is detected — the
# defect-looking signal may be a deliberate narrative effect (no LLM).
UNRELIABLE_CAVEAT = (
    "*Note: an unreliable narrator is detected — an orphaned seed may be a "
    "suppressed or withheld memory, and an arc reversal may be the narrator "
    "revising their account; weigh before treating as a defect.*")


# #10: the posture lexicon — section titles + connective phrasings, gated in
# ONE place (§5). Two variants: PD-canonical (comparative-editorial) vs draft
# (prescriptive — the existing wording, verbatim). `era` is a courtesy hint
# (currently unused in the copy, threaded so a future era-specific phrasing has
# one seam to extend); empty string when unknown.
def _provenance_posture(is_pd_canonical: bool, era: str) -> dict:
    if is_pd_canonical:
        return {
            "craft_heading": "**Craft Observations "
                             "(a contemporary editor's comparative read):**",
            "voice_drift_note":
                "*{n} chapters show significant voice drift — a modern editor "
                "might read this as inconsistency; the author's choice may be "
                "intentional climactic modulation. Weigh as signal, not defect.*",
        }
    return {
        "craft_heading": "**Craft concerns to watch:**",
        "voice_drift_note":
            "*{n} chapters show significant voice drift — "
            "may reflect intentional climactic pacing or areas "
            "that would benefit from revision.*",
    }


def generate_athena_assessment(mid: str, manuscript: dict,
                               continuity: dict | None,
                               outline: dict | None,
                               style: dict | None,
                               voice: dict | None,
                               characters: dict | None,
                               themes_data: dict | None,
                               pacing: dict | None,
                               is_pd_canonical: bool = False) -> str | None:
    """Generate Athena's positive literary assessment from clerk data.

    #10: when ``is_pd_canonical`` (a finished, positively-PD canonical work),
    prepend the comparative-editorial framing to Athena's system prompt — the
    brief is analytical signal for a council debate, not revision guidance.
    Default False keeps the system prompt (and every existing caller/test)
    byte-identical."""
    chapter_count = manuscript.get('chapter_count') or manuscript.get('deterministic', {}).get('chapter_count', '?')
    total_words = manuscript.get('total_word_count') or manuscript.get('deterministic', {}).get('word_count', '?')
    wc_str = f"{int(total_words):,}" if str(total_words).isdigit() else str(total_words)
    parts = [f"Manuscript: {mid}, {chapter_count} chapters, {wc_str} words."]

    if continuity:
        n_chars = len(continuity.get("characters", {}))
        parts.append(f"Continuity: {n_chars} characters tracked.")

    if outline:
        n_scenes = len(outline.get("scenes", {}))
        n_threads = len(outline.get("plot_threads", {}))
        n_seeds = len(outline.get("seeds", {}))
        # L2 #11: arc count is the Character Clerk's authority (the outline's own
        # character_arcs count diverged from it, e.g. 47 vs 30 on middlemarch).
        n_arcs = (len(characters["arcs"].get("arcs", {})) if characters
                  else len(outline.get("character_arcs", {})))
        parts.append(f"Structure: {n_scenes} scenes, {n_threads} plot threads, "
                     f"{n_seeds} seeds (foreshadowing/payoff pairs), {n_arcs} character arcs.")

    if style:
        cp = style.get("craft_patterns", {})
        pattern_items = []
        for field, data in cp.items():
            if isinstance(data, dict) and "dominant" in data:
                pattern_items.append(f"{field}: {data['dominant']}")
        if pattern_items:
            parts.append(f"Style: {'; '.join(pattern_items)}.")
        n_deliberate = len(style.get("deliberate_choices", []))
        n_concerns = len(style.get("craft_concerns", []))
        parts.append(f"  {n_deliberate} deliberate craft choices identified, "
                     f"only {n_concerns} concerns.")

    if voice:
        dist = voice.get("assessment_distribution", {})
        n_consistent = dist.get("consistent", 0)
        total = sum(dist.values())
        parts.append(f"Voice: {n_consistent}/{total} chapters assessed as consistent.")

    if characters:
        arcs = characters["arcs"].get("arcs", {})
        n_arcs = len(arcs)
        classifications = defaultdict(int)
        for arc in arcs.values():
            cls = arc.get("arc_classification", {})
            if isinstance(cls, dict):
                cls = cls.get("weiland_type", "unknown")
            classifications[cls] += 1
        parts.append(f"Character arcs: {n_arcs} tracked. "
                     f"Types: {dict(classifications)}.")

    if themes_data:
        themes = themes_data["themes"]
        threads = themes.get("thematic_threads", {})
        n_threads = len(threads) if isinstance(threads, dict) else 0
        candidates = themes.get("controlling_idea_candidates") or []
        if candidates:
            # Crash-class guard ( HIT10): a candidate may be a bare string
            # or null, not a dict — coerce before .get/.idea.
            cand_str = ", ".join(
                (c.get("idea", "") if isinstance(c, dict) else str(c))[:50]
                for c in candidates[:2] if c)
            parts.append(f"Themes: {n_threads} thematic threads. "
                         f"Controlling idea candidates: {cand_str}.")

    if pacing:
        # CV-8/F-A repoint (2026-06-12): pacing_analysis.json has no
        # `metadata` key — the old read always rendered "?"/0. Read the real
        # schema, and give Athena evidence, not counts: the per-chapter craft
        # assessments name what the prose is actually doing.
        chs = [c for c in pacing.get("chapters", []) if isinstance(c, dict)]
        speed_counts = defaultdict(int)
        for c in chs:
            if c.get("narrative_speed"):
                speed_counts[c["narrative_speed"]] += 1
        ratio = pacing.get("overall_dialogue_ratio")
        ratio_str = f"{ratio:.0%}" if isinstance(ratio, (int, float)) else "?"
        parts.append(f"Pacing: {len(chs)} chapters analyzed; narrative speed "
                     f"{dict(speed_counts)}; overall dialogue ratio {ratio_str}.")
        for c in sorted(chs, key=lambda c: c.get("arc_tension") or 0,
                        reverse=True)[:2]:
            if c.get("pacing_assessment"):
                parts.append(f"  Pacing assessment (ch "
                             f"{c.get('chapter_num', '?')}): "
                             f"{c['pacing_assessment']}")

    prompt = ("Based on the following analytical data about a novel manuscript, "
              "write your literary assessment of what this author is doing well.\n\n"
              + "\n".join(parts))

    system = (ATHENA_PD_CANONICAL_FRAMING + ATHENA_SYSTEM
              if is_pd_canonical else ATHENA_SYSTEM)
    # PD(5)/SF-19: route Athena's single synthesis call through the ACTIVE backend
    # so a $0 local re-brief (--model qwen/gemma) no longer falls back to the
    # hardwired DeepSeek call (the last SF-19 site; plot integrity/integration were
    # migrated earlier). Keep call_deepseek for the deepseek branch so the
    # production cloud path stays byte-identical (temperature=0.3 + its timeout,
    # which call_llm does not carry); local/other backends go through call_llm.
    if get_backend() == "deepseek":
        return call_deepseek(prompt, system=system, temperature=0.3)
    return call_llm(prompt, system=system, max_tokens=16000)


# ---------------------------------------------------------------------------
# Cross-clerk tension detection (deterministic)
# ---------------------------------------------------------------------------

def _find_cross_clerk_tensions(
    characters: dict | None,
    themes_data: dict | None,
    integrity: dict | None,
    outline: dict | None,
    worldbuilding: dict | None,
    style: dict | None,
    voice: dict | None,
    pacing: dict | None,
) -> list[dict]:
    """Find cases where 2+ clerks reference the same entity with
    opposing or tensioned assessments.

    Returns list of tension dicts with: type, clerks, entity, summaries,
    and tradeoff framing.
    """
    tensions = []

    def _ch_label(c):
        """L2 #12: label a chapter by its clean chapter_num — NEVER the upstream
        chapter_id, which the pacing clerk writes garbled (e.g.
        'chapter_01_chapter_24'). Returns None for an unusable chapter."""
        n = c.get("chapter_num") if isinstance(c, dict) else None
        return f"ch_{n}" if isinstance(n, int) and n >= 1 else None

    # --- 1. Arc vs. Theme Load ---
    # Character with flat/minimal arc but high theme count
    if characters and themes_data:
        arcs = characters["arcs"].get("arcs", {})
        themes = themes_data["themes"]
        char_theme_map = themes.get("character_theme_map", {})

        for char_id, arc in arcs.items():
            cls_raw = arc.get("arc_classification", {})
            cls = cls_raw.get("weiland_type", "") if isinstance(cls_raw, dict) else str(cls_raw)
            beats = arc.get("beat_count", 0)
            name = char_id.replace("char_", "").replace("_", " ").title()

            # Find theme load for this character
            theme_count = 0
            for char_key, theme_list in char_theme_map.items():
                if char_id in char_key or name.lower() in char_key.lower():
                    theme_count = len(theme_list) if isinstance(theme_list, list) else 0
                    break

            if (cls in ("flat", "static") or beats <= 3) and theme_count >= 3:
                tensions.append({
                    "type": "arc_vs_theme_load",
                    "entity": name,
                    "clerks": ["Character Clerk", "Theme Clerk"],
                    "character_says": f"Arc classified as '{cls}' with {beats} beats",
                    "theme_says": f"Carries {theme_count} active thematic threads",
                    "tradeoff": (
                        f"*If you prioritize character arc development,* {name} may need "
                        f"more beats to express the themes they carry. "
                        f"*If you prioritize thematic coherence,* the static arc may be "
                        f"intentional — {name} serves as a thematic anchor rather than "
                        f"a transforming protagonist."
                    ),
                })

    # --- 2. Integrity vs. Outline (orphaned seeds with active threads) ---
    if integrity and outline:
        seed_audit = integrity.get("seed_audit", {})
        # CV-8 repoint (2026-06-12): integrity writes `orphaned_setups`; the
        # old `orphaned` read never matched, so this pattern never fired.
        orphaned = seed_audit.get("orphaned_setups", [])
        threads = outline.get("plot_threads", {})
        active_thread_names = set()
        for tid, thread in threads.items():
            active_thread_names.add(thread.get("name", "").lower())

        for seed in orphaned[:10]:  # Cap at 10 to avoid brief bloat
            # CV-8 (2026-06-12): orphaned_setups entries carry `seed_id`.
            seed_name = seed if isinstance(seed, str) else seed.get("seed_id", "")
            # Check if any thread name overlaps with the seed concept
            seed_words = set(seed_name.lower().replace("seed_", "").split("_"))
            for thread_name in active_thread_names:
                thread_words = set(thread_name.lower().split())
                if seed_words & thread_words and len(seed_words & thread_words) >= 2:
                    tensions.append({
                        "type": "integrity_vs_outline",
                        "entity": seed_name,
                        "clerks": ["Plot Integrity Clerk", "Outline Clerk"],
                        "integrity_says": f"Seed '{seed_name}' is orphaned (planted but never paid off)",
                        "outline_says": f"Thread '{thread_name}' remains active and may incorporate this element",
                        "tradeoff": (
                            f"*If the seed is truly orphaned,* it may create an unresolved "
                            f"expectation for the reader. *If the thread is still building,* "
                            f"the payoff may come later than the Integrity Clerk's analysis "
                            f"window can detect — review the thread's trajectory."
                        ),
                    })
                    break

    # --- 3. Theme Dormancy vs. Pacing Activity ---
    if themes_data and pacing:
        themes = themes_data["themes"]
        threads = themes.get("thematic_threads", {})
        # CV-8 repoint (2026-06-12): the old read (`chapter_summaries` +
        # absolute `mean_tension` > 0.7) targeted the off-DAG plot-clerk
        # pacing schema — both keys are absent from pipeline
        # pacing_analysis.json, so the pattern never fired. Real schema:
        # chapters[].arc_tension, whose scale varies by manuscript — use a
        # manuscript-relative threshold (top quartile) instead of absolute.
        chapters = [c for c in pacing.get("chapters", [])
                    if isinstance(c, dict)
                    and isinstance(c.get("arc_tension"), (int, float))]

        # Find chapters with high pacing but dormant themes
        if isinstance(threads, dict) and chapters:
            all_active_chapters = set()
            for thread in threads.values():
                if isinstance(thread, dict):
                    for ch in thread.get("chapters_active", []):
                        all_active_chapters.add(ch)

            vals = sorted(c["arc_tension"] for c in chapters)
            threshold = vals[int(0.75 * (len(vals) - 1))]
            high_tension_chapters = []
            for c in chapters:
                ch_id = _ch_label(c)
                if (ch_id and c["arc_tension"] >= threshold and c["arc_tension"] > 0
                        and c.get("chapter_num") not in all_active_chapters):
                    high_tension_chapters.append((ch_id, c["arc_tension"]))

            if high_tension_chapters:
                ch_list = ", ".join(c for c, _ in high_tension_chapters[:5])
                tensions.append({
                    "type": "theme_dormancy_vs_pacing",
                    "entity": f"Chapters: {ch_list}",
                    "clerks": ["Theme Clerk", "Pacing Clerk"],
                    "theme_says": "No active thematic threads detected in these chapters",
                    "pacing_says": f"{len(high_tension_chapters)} high-tension chapters "
                                   f"have no thematic activity",
                    "tradeoff": (
                        "*If the plot density is crowding out thematic development,* "
                        "the action may feel exciting but ungrounded — consider weaving "
                        "thematic resonance into the high-tension scenes. "
                        "*If this is intentional,* pure action sequences can provide "
                        "necessary breathing room from thematic weight."
                    ),
                })

    # --- 4. Pacing Cliff vs. Character Arc Beat ---
    if characters and pacing:
        arcs = characters["arcs"].get("arcs", {})
        # CV-8 repoint (2026-06-12): `findings`/`finding_type=="pacing_cliff"`
        # is the off-DAG schema — absent from pipeline output, never fired.
        # Derive cliffs from the real per-chapter arc_tension series: a drop
        # between consecutive chapters >= half the manuscript's tension spread
        # (scale-free; absolute thresholds don't transfer across manuscripts).
        seq = sorted([c for c in pacing.get("chapters", [])
                      if isinstance(c, dict)
                      and isinstance(c.get("arc_tension"), (int, float))],
                     key=lambda c: c.get("chapter_num") or 0)
        cliffs = []
        if len(seq) >= 2:
            t_vals = [c["arc_tension"] for c in seq]
            spread = max(t_vals) - min(t_vals)
            if spread > 0:
                for prev, curr in zip(seq, seq[1:]):
                    a, b = _ch_label(prev), _ch_label(curr)
                    # L2 #12: build labels from clean chapter_num and require a
                    # real adjacent pair (+1); drop garbled/non-adjacent pairs
                    # rather than echo the upstream chapter_id.
                    if (a and b
                            and isinstance(prev.get("chapter_num"), int)
                            and curr.get("chapter_num") == prev.get("chapter_num") + 1
                            and prev["arc_tension"] - curr["arc_tension"] >= 0.5 * spread):
                        cliffs.append({
                            "chapters": [a, b],
                            "from_t": prev["arc_tension"],
                            "to_t": curr["arc_tension"],
                            "pct": (prev["arc_tension"] - curr["arc_tension"]) / spread * 100,
                        })

        for cliff in cliffs[:5]:
            cliff_chapters = cliff.get("chapters", [])
            drop_span = (f"tension falls {cliff.get('from_t', 0):.2f}→"
                         f"{cliff.get('to_t', 0):.2f} "
                         f"({cliff.get('pct', 0):.0f}% of the manuscript's range) "
                         f"between {' and '.join(cliff_chapters)}")
            # Check if any character has a major beat at the cliff point
            for char_id, arc in arcs.items():
                beats = arc.get("beat_count", 0)
                if beats >= 10:  # Major character
                    name = char_id.replace("char_", "").replace("_", " ").title()
                    tensions.append({
                        "type": "pacing_cliff_at_arc",
                        "entity": f"{name} at {', '.join(cliff_chapters)}",
                        "clerks": ["Pacing Clerk", "Character Clerk"],
                        "pacing_says": f"Sharp tension drop ({drop_span})",
                        "character_says": f"{name} ({beats} beats) is active in this section",
                        "tradeoff": (
                            f"*If intentional* (breathing room after a climax), the "
                            f"pacing serves the arc; *if unintentional,* consider "
                            f"whether {name}'s arc carries enough momentum through the "
                            f"lull — {drop_span}."
                        ),
                    })
                    break  # One character per cliff

    # --- 5. Worldbuilding Consistency vs. Style Choice ---
    if worldbuilding and style:
        wb_findings = []
        consistency = worldbuilding.get("consistency")
        if consistency and isinstance(consistency, dict):
            wb_findings = consistency.get("findings", [])
        elif isinstance(consistency, list):
            wb_findings = consistency

        deliberate = style.get("deliberate_choices", [])
        deliberate_patterns = set()
        for d in deliberate:
            if isinstance(d, dict):
                deliberate_patterns.add(d.get("pattern", "").lower())
            elif isinstance(d, str):
                deliberate_patterns.add(d.lower())

        for finding in wb_findings[:5]:
            desc = finding.get("description", "") if isinstance(finding, dict) else str(finding)
            desc_lower = desc.lower()
            for pattern in deliberate_patterns:
                if pattern and pattern in desc_lower:
                    tensions.append({
                        "type": "worldbuilding_vs_style",
                        "entity": desc[:80],
                        "clerks": ["Worldbuilding Clerk", "Style Guide Clerk"],
                        "worldbuilding_says": f"Consistency finding: {desc}",
                        "style_says": f"'{pattern}' is flagged as a deliberate style choice",
                        "tradeoff": (
                            "*If this is a genuine world-rule violation,* it may confuse "
                            "readers who track internal logic. *If it's a deliberate "
                            "stylistic choice,* the Worldbuilding Clerk's finding is a "
                            "false positive — consider adding an annotation noting the "
                            "intentional departure."
                        ),
                    })
                    break

    # --- 6. Pacing sag vs. Voice deliberateness (no shared entity required) ---
    # L2 #12(b): the pacing clerk can flag low-dialogue stretches as "sags" while
    # the voice clerk reads the same prose as deliberately measured/dense/
    # atmospheric (the C&P "claustrophobic" / Frankenstein epistolary case). The
    # other patterns all key on a shared named character and miss this module-vs-
    # module contradiction. Conservative: one tension, gated on BOTH signals.
    if pacing and voice:
        sag_notes = [a for a in (pacing.get("anomalies") or [])
                     if isinstance(a, str) and "sag" in a.lower()]
        _VOICE_DELIBERATE = ("deliberate", "measured", "dense", "atmospheric",
                             "claustrophobic", "contemplative", "reflective",
                             "slow build", "interiority")
        deliberate_obs = None
        for obs in (voice.get("voice_observations") or []):
            if not isinstance(obs, dict):
                continue
            text = (obs.get("observation") or "").lower()
            consistent = (obs.get("comparison_to_baseline") or "consistent") == "consistent"
            if consistent and any(k in text for k in _VOICE_DELIBERATE):
                deliberate_obs = obs
                break
        if sag_notes and deliberate_obs:
            ranges = "; ".join(s.split(":")[0].strip() for s in sag_notes[:3])
            tensions.append({
                "type": "pacing_vs_voice",
                "entity": ranges or "low-dialogue stretches",
                "clerks": ["Pacing Clerk", "Voice Clerk"],
                "pacing_says": (f"Flags {len(sag_notes)} low-dialogue stretch(es) as "
                                f"potential pacing sags ({ranges})"),
                "voice_says": ("Reads the prose as deliberate, not slack: \""
                               f"{(deliberate_obs.get('observation') or '')[:200]}\""),
                "tradeoff": (
                    "*If the low-dialogue stretches are intentional interiority/"
                    "atmosphere* (which the Voice Clerk's reading supports), the "
                    "'sag' is a feature, not a defect — do not cut for dialogue. "
                    "*If momentum genuinely flags,* the clerks agree only that the "
                    "prose is dense; weigh whether that density serves the scene."
                ),
            })

    return tensions


# ---------------------------------------------------------------------------
# Brief compilation
# ---------------------------------------------------------------------------

def _emit_metric_reconciliation(lines: list, metric_values: dict) -> None:
    """L2 #11: emit a visible warning if the same headline metric rendered two
    different values across sections (deterministic self-check, no LLM). Empty in
    a healthy brief — a regression tripwire, not normal output."""
    mismatches = {m: v for m, v in metric_values.items()
                  if len({str(x) for x in v.values()}) > 1}
    if not mismatches:
        return
    lines.append("---")
    lines.append("")
    lines.append("## ⚠ Metric Reconciliation Warning")
    lines.append("")
    lines.append("*Internal inconsistency — the same metric rendered different "
                 "values across sections:*")
    lines.append("")
    for m, v in sorted(mismatches.items()):
        detail = ", ".join(f"{sec}={val}" for sec, val in sorted(v.items()))
        lines.append(f"- **{m.replace('_', ' ')}**: {detail}")
    lines.append("")


def generate_brief(mid: str) -> str:
    """Generate the complete editorial brief."""
    # F14 (2026-05-02): reset per-call failure tracker. Callers (cmd_brief)
    # read _BRIEF_FAILURES after this returns to write compile_status.json.
    _BRIEF_FAILURES.clear()
    _BRIEF_PRESENT.clear()

    manuscript = _gather_manuscript(mid)
    if not manuscript:
        return f"No manuscript found: {mid}"

    # #10 (editorial posture): a FINISHED, positively-PD canonical work adopts a
    # comparative-editorial voice (its brief feeds the council debate → KB, not a
    # living author). rights_tier_of() fails closed to IC, so anything not
    # provably PD — in-copyright, unregistered, unknown — keeps the FULL
    # prescriptive corrective voice automatically (§13 family-legacy guard).
    is_pd_canonical = (rights_tier_of(mid) == PD)
    era = (manuscript.get('era_century') or '')
    posture = _provenance_posture(is_pd_canonical, era)

    continuity = _gather_continuity(mid)
    outline = _gather_outline(mid)
    narrative_structure = _gather_narrative_structure(mid)
    style = _gather_style(mid)
    voice = _gather_voice(mid)
    characters = _gather_characters(mid)
    themes_data = _gather_themes(mid)
    integrity = _gather_integrity(mid)
    worldbuilding = _gather_worldbuilding(mid)
    pacing = _gather_pacing(mid)
    plot_detection = _gather_plot_detection(mid)

    # #10: operationalize unreliable narration. When the plot clerk detects an
    # unreliable-narrator device, an "orphaned seed" may be a suppressed/withheld
    # memory and an "arc reversal" may be the narrator revising their account —
    # so we append a deterministic interpretive caveat to those sections rather
    # than letting them read as plain defects. No caveat when not detected.
    devices = (plot_detection or {}).get('devices_detected', [])
    unreliable = any('unreliable' in (d.get('device', '').lower())
                     for d in devices if isinstance(d, dict))

    # L2 #11: compute each genuinely-same-metric headline ONCE from its
    # authoritative clerk, so every section renders the same number (the brief
    # previously showed e.g. 47 vs 30 character arcs and 132 vs 134 orphan seeds
    # by reading one metric from two different clerk outputs). Authority:
    # Character Clerk owns arc counts; Integrity Clerk's seed_audit owns orphan
    # seeds. _metric() records each rendered value so the reconciliation tripwire
    # below fires if a future change reintroduces a divergent source.
    _metric_values: dict = defaultdict(dict)

    def _metric(name, section, value):
        _metric_values[name][section] = value
        return value

    canon_arc_count = (len(characters["arcs"].get("arcs", {})) if characters
                       else (len(outline.get("character_arcs", {})) if outline else 0))
    canon_orphan_seeds = (
        len(integrity.get("seed_audit", {}).get("orphaned_setups", []))
        if integrity else None)

    # T-3.12.2: record which core dimensions actually produced data. A section
    # that gathered None (clerk never ran) is absent — distinct from a parse
    # failure (tracked in _BRIEF_FAILURES). Both make compile_status degraded.
    for _section, _data in {
        "continuity": continuity, "outline": outline, "style": style,
        "voice": voice, "characters": characters, "themes": themes_data,
        "integrity": integrity, "worldbuilding": worldbuilding, "pacing": pacing,
    }.items():
        _BRIEF_PRESENT[_section] = bool(_data)

    author = manuscript.get('author') or manuscript.get('identity', {}).get('author')
    title_line = f"# Editorial Brief — {mid}"
    if author:
        title_line += f" (by {author})"
    lines = [
        title_line,
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} | Briefing Clerk v{VERSION}",
        "",
        "---",
        "",
    ]

    # --- Athena's assessment (one LLM call) ---
    print("  Generating Athena's assessment...", flush=True)
    athena = generate_athena_assessment(
        mid, manuscript, continuity, outline, style, voice,
        characters, themes_data, pacing,
        is_pd_canonical=is_pd_canonical,
    )
    if athena:
        lines.append("## From Athena (Council Literary Analyst)")
        lines.append("")
        lines.append(f"*{athena.strip()}*")
        lines.append("")
    else:
        lines.append("## From Athena")
        lines.append("")
        lines.append("*(Assessment unavailable — the active LLM backend is not configured or returned no output)*")
        lines.append("")

    # --- Manuscript overview ---
    lines.append("## Manuscript Overview")
    lines.append("")
    ch_count = manuscript.get('chapter_count') or manuscript.get('deterministic', {}).get('chapter_count', '?')
    tw = manuscript.get('total_word_count') or manuscript.get('deterministic', {}).get('word_count', '?')
    tw_str = f"{int(tw):,}" if str(tw).isdigit() else str(tw)
    ingested = manuscript.get('ingested_at') or manuscript.get('_meta', {}).get('generated_at', '?')
    lines.append(f"- **Chapters:** {ch_count}")
    lines.append(f"- **Total words:** {tw_str}")
    lines.append(f"- **Ingested:** {ingested}")
    if author:
        lines.append(f"- **Author:** {author}")
    lines.append("")

    # --- Evidence grounding (PD(4)) — near the top so readers see grounding
    # status before the dimension sections it qualifies. ---
    _emit_grounding_section(lines, _ground_evidence(mid))

    # --- Continuity ---
    if continuity:
        n_chars = len(continuity.get("characters", {}))
        n_facts = len(continuity.get("established_facts", []))
        n_timeline = len(continuity.get("timeline", []))
        n_settings = len(continuity.get("settings", {}))
        lines.append("## Continuity")
        lines.append("")
        lines.append(f"- **Characters tracked:** {n_chars}")
        lines.append(f"- **Established facts:** {n_facts}")
        lines.append(f"- **Timeline events:** {n_timeline}")
        lines.append(f"- **Settings:** {n_settings}")
        lines.append("")
    else:
        _emit_section_header(lines, "Continuity", "continuity")

    # --- Outline ---
    if outline:
        n_scenes = len(outline.get("scenes", {}))
        n_threads = len(outline.get("plot_threads", {}))
        n_themes = len(outline.get("themes", {}))
        n_seeds = len(outline.get("seeds", {}))

        # Fallback orphan count from the outline's own seeds, used only when the
        # Integrity Clerk (the authority) didn't run.
        outline_orphans = len([
            sid for sid, s in outline.get("seeds", {}).items()
            if not s.get("paid") and s.get("type") != "red_herring"
            and not s.get("_review_status")])

        # F22 fix (2026-04-30): removed "Analysis layers" + "Event store" lines.
        # Their source keys (outline.metadata.agents, outline.metadata.event_count)
        # don't exist in the current outline_clerk schema; the lines were always
        # rendering as "?" or "0 events". Remove rather than reroute — no
        # equivalent source data to surface.
        lines.append("## Structural Outline")
        lines.append("")
        lines.append(f"- **Scenes:** {n_scenes}")
        lines.append(f"- **Plot threads:** {n_threads}")
        lines.append(f"- **Outline themes:** {n_themes}")  # L2 #11: distinct from Theme Clerk's "Thematic threads"
        lines.append(f"- **Seeds (foreshadowing/payoff):** {n_seeds}")
        lines.append(f"- **Character arcs:** "
                     f"{_metric('character_arcs', 'Structural Outline', canon_arc_count)}")
        # Ticket #5: surface narrative layering so the brief stops implying a
        # single narrative voice. Additive lines, only when the producer ran.
        if narrative_structure:
            # A11 (form-aware narrator label): read the work's form (written by
            # manuscript-io form_detect; absent on older works -> treat as prose,
            # so the existing narrator rendering is unchanged — zero regression).
            form = (manuscript or {}).get("form")
            n_narrators = narrative_structure.get("narrator_count")
            if form == "drama":
                # A play has no narrator; a "narrator_count" (typically 0) is a
                # category error for dramatic form — the council flagged exactly
                # this on Congreve. Render "N/A", not "0 — single narrative voice".
                lines.append("- **Narrators (POVs):** N/A — dramatic form, "
                             "no narrator")
            elif isinstance(n_narrators, int):
                if n_narrators > 1:
                    lines.append(f"- **Narrators (POVs):** {n_narrators} "
                                 "— multiple narrative voices, not a single narrator")
                else:
                    lines.append(f"- **Narrators (POVs):** {n_narrators} "
                                 "— single narrative voice")
            if narrative_structure.get("frame_detected"):
                fr = narrative_structure.get("framing_threads", []) or []
                fr_note = f" ({', '.join(str(t) for t in fr)})" if fr else ""
                lines.append(f"- **Frame narrative detected:**{fr_note or ' yes'}")
        lines.append("")
        _outline_orphans = (canon_orphan_seeds if canon_orphan_seeds is not None
                            else outline_orphans)
        if _outline_orphans:
            lines.append(f"*{_metric('orphaned_seeds', 'Structural Outline', _outline_orphans)} "
                         f"orphaned seeds pending review*")
            lines.append("")
            if unreliable:
                lines.append(UNRELIABLE_CAVEAT)
                lines.append("")
    else:
        _emit_section_header(lines, "Structural Outline", "outline")

    # --- Style Guide ---
    if style:
        n_settled = len(style.get("settled_decisions", []))
        n_deliberate = len(style.get("deliberate_choices", []))
        n_concerns = len(style.get("craft_concerns", []))
        cp = style.get("craft_patterns", {})

        lines.append("## Style Profile")
        lines.append("")
        # Diff 1+3: pov/tense are LLM-derived (style-guide clerk) and
        # sometimes wrong. Handle them with awareness of form (drama → no narrator)
        # and the deterministic voice/narration pole; all other craft patterns render
        # unchanged (zero regression). form/narration absent on older works → unchanged.
        # Detect dramatic form the SAME way the read-side gate does
        # (tools/brief_render_validator.py:_is_drama — KEEP IN SYNC): the slug
        # convention is primary because many drama manifests carry no `form` field
        # (only way_of_the_world does); manifest.form=="drama" is the fallback.
        _form = (manuscript or {}).get("form")
        _mid_l = (mid or "").lower()
        _is_drama = (_form == "drama" or _mid_l.startswith("oc_drama")
                     or "_drama_" in _mid_l)
        _narr = (voice or {}).get("narration") or {}
        for field, data in cp.items():
            if isinstance(data, dict) and "dominant" in data:
                value = data["dominant"]
                if field in ("pov", "tense") and _is_drama:
                    # category error for a play — mirrors the narrator-count
                    # suppression (the council flagged this on way_of_the_world).
                    value = "N/A — dramatic form (no narrator)"
                elif field == "pov":
                    value = _reconcile_pov(value, _narr)   # B3 (the user)
                lines.append(f"- **{field.replace('_', ' ').title()}:** {value}")
        lines.append("")
        lines.append(f"- **Settled style decisions:** {n_settled}")
        lines.append(f"- **Deliberate craft choices:** {n_deliberate} "
                     f"(do not flag)")
        lines.append(f"- **Craft concerns:** {n_concerns}")
        lines.append("")
        if n_concerns > 0:
            lines.append(posture["craft_heading"])
            for c in style.get("craft_concerns", [])[:5]:
                pattern = c.get("pattern", "")
                reason = c.get("reason", "")
                if is_pd_canonical:
                    # #10: comparative observation, not a directive to fix.
                    lines.append(f"  - a modern editor might note {pattern}; "
                                 f"the author's choice was {reason}")
                else:
                    lines.append(f"  - {pattern}: {reason}")
            lines.append("")
    else:
        _emit_section_header(lines, "Style Profile", "style")

    # --- Voice ---
    if voice:
        dist = voice.get("assessment_distribution", {})
        n_consistent = dist.get("consistent", 0)
        n_minor = dist.get("minor_drift", 0)
        n_significant = dist.get("significant_drift", 0)
        delta = voice.get("rolling_delta_summary", {})

        lines.append("## Voice Consistency")
        lines.append("")
        lines.append(f"- **Consistent:** {n_consistent} chapters")
        lines.append(f"- **Minor drift:** {n_minor} chapters")
        lines.append(f"- **Significant drift:** {n_significant} chapters")
        if delta.get("mean"):
            lines.append(f"- **Rolling Delta:** mean {delta['mean']:.4f}, "
                         f"max {delta.get('max', '?')} ({delta.get('max_chapter', '?')})")
        lines.append("")
        if n_significant > 0:
            lines.append(posture["voice_drift_note"].format(n=n_significant))
            lines.append("")

        obs = voice.get("voice_observations", [])
        if obs:
            lines.append("**Voice character:**")
            seen = set()
            for o in obs:
                dim = o.get("dimension", "")
                if dim in seen:
                    continue
                seen.add(dim)
                if o.get("comparison_to_baseline") == "consistent":
                    lines.append(f"  - **{dim}:** {o.get('observation', '')}")
                if len(seen) >= 7:
                    break
            lines.append("")
    else:
        _emit_section_header(lines, "Voice Consistency", "voice")

    # --- Character Arcs ---
    if characters:
        arcs = characters["arcs"].get("arcs", {})
        health = characters.get("health") or {}

        lines.append("## Character Arcs")
        lines.append("")
        lines.append(f"- **Arcs tracked:** "
                     f"{_metric('character_arcs', 'Character Arcs', len(arcs))}")

        # Arc type distribution
        classifications = defaultdict(int)
        for arc in arcs.values():
            cls = arc.get("arc_classification", {})
            if isinstance(cls, dict):
                cls = cls.get("weiland_type", "unknown")
            classifications[cls] += 1
        if classifications:
            dist_parts = [f"{c}: {n}" for c, n in sorted(classifications.items(), key=lambda x: -x[1])]
            lines.append(f"- **Arc types:** {', '.join(dist_parts)}")

        # Health summary
        health_findings = health.get("findings", [])
        if health_findings:
            by_sev = defaultdict(int)
            for f in health_findings:
                by_sev[f.get("severity", "info")] += 1
            sev_parts = [f"{n} {s}" for s, n in sorted(by_sev.items())]
            lines.append(f"- **Health findings:** {', '.join(sev_parts)}")
            # Top critical findings
            errors = [f for f in health_findings if f.get("severity") == "error"]
            if errors:
                lines.append("")
                lines.append("**Critical arc findings:**")
                for f in errors:
                    lines.append(f"  - {f.get('character', '?')}: {f.get('description', '')}")
        lines.append("")
    else:
        _emit_section_header(lines, "Character Arcs", "characters")

    # --- Themes ---
    if themes_data:
        themes = themes_data["themes"]
        threads = themes.get("thematic_threads", {})
        n_threads = len(threads) if isinstance(threads, dict) else 0
        candidates = themes.get("controlling_idea_candidates") or []
        directness = themes.get("directness_assessment", {})

        lines.append("## Theme Threads")
        lines.append("")
        lines.append(f"- **Thematic threads:** {n_threads}")

        if candidates:
            # F24 fix (2026-05-01): prior `candidates[:2]` silently dropped
            # candidate #3 even though the header announces the full count;
            # `statement[:120]` truncated mid-word (e.g., "performance of id").
            # Per-finding text should display in full, matching F22's reasoning.
            lines.append(f"- **Controlling idea candidates:** {len(candidates)}")
            for c in candidates:
                if not isinstance(c, dict):  # HIT10: a bare-string candidate
                    lines.append(f"  - *{c}*")
                    continue
                stmt = c.get("statement") or c.get("idea", "")
                conf = c.get("confidence", "")
                mckee = c.get("mckee_type", "")
                label = f" [{mckee}]" if mckee else ""
                lines.append(f"  - *{stmt}*{label} ({conf})")

        if directness:
            lines.append(f"- **Directness:** {directness.get('overall', 'unknown')}")

        # Subtext
        subtext = themes_data.get("subtext")
        if subtext:
            n_subtext = len(subtext) if isinstance(subtext, list) else subtext.get("count", 0)
            lines.append(f"- **Subtext instances:** {n_subtext}")

        lines.append("")
    else:
        _emit_section_header(lines, "Theme Threads", "themes")

    # --- Plot Structure (T-3.12.5: consume plot-detection in the brief) ---
    if plot_detection and plot_detection.get("graph_store") == "not_configured":
        # EG-3: plot detection degraded — Neo4j knowledge base absent.
        # Render the honest note instead of presenting an empty analysis as real.
        lines.append("## Plot Structure")
        lines.append("")
        lines.append("- *Graph store (Neo4j) not configured — plot framework/"
                     "archetype detection was skipped.*")
        lines.append("")
    elif plot_detection:
        pf = plot_detection.get("primary_framework", {}) or {}
        secondary = plot_detection.get("secondary_frameworks", []) or []
        archetypes = plot_detection.get("archetypes", []) or []
        devices = plot_detection.get("devices_detected", []) or []
        divergences = plot_detection.get("structural_divergences", []) or []
        emotional = plot_detection.get("emotional_arc", {}) or {}
        summary = plot_detection.get("summary", "")

        coherence = _framework_coherence_flag(plot_detection)

        lines.append("## Plot Structure")
        lines.append("")
        if pf:
            conf = pf.get("confidence", "")
            if coherence:
                conf_str = (f" ({conf} confidence — ⚠ contested)" if conf
                            else " (⚠ contested)")
            else:
                conf_str = f" ({conf} confidence)" if conf else ""
            lines.append(f"- **Primary framework:** {pf.get('name', '?')}{conf_str}")
        if secondary:
            names = ", ".join(s.get("name", "?") for s in secondary if isinstance(s, dict))
            if pf and _primary_resists_template(pf):
                # S2 (the user): the primary resists every template, so a bare
                # "Secondary frameworks" line self-contradicts. Relabel — keep the
                # signal (the work partially echoes these), drop the contradiction.
                lines.append(f"- **Partial template echoes (no unifying framework):** {names}")
            else:
                lines.append(f"- **Secondary frameworks:** {names}")
        if archetypes:
            names = ", ".join(a.get("name", "?") for a in archetypes if isinstance(a, dict))
            lines.append(f"- **Archetypes:** {names}")
        if emotional:
            lines.append(f"- **Emotional arc:** {emotional.get('shape', '?')}")
        if devices:
            names = ", ".join(d.get("device", "?") for d in devices if isinstance(d, dict))
            lines.append(f"- **Narrative devices:** {len(devices)} ({names})")
        if divergences:
            lines.append(f"- **Structural divergences:** {len(divergences)}")
            for dv in divergences[:3]:
                if isinstance(dv, dict):
                    lines.append(f"  - {dv.get('location', '?')}")
        if coherence:
            lines.append(f"- **⚠ Structural coherence:** {coherence}")
        if summary:
            lines.append("")
            lines.append(f"*{summary.strip()}*")
        lines.append("")
    else:
        _emit_section_header(lines, "Plot Structure", "plot_structure")

    # --- Plot Integrity ---
    if integrity:
        seed_audit = integrity.get("seed_audit", {})
        subplot_data = integrity.get("subplot_weaving", {})
        subplot = subplot_data.get("deterministic", {}) if isinstance(subplot_data, dict) else {}
        causality = integrity.get("causality", {})

        lines.append("## Plot Integrity")
        lines.append("")

        if seed_audit:
            n_healthy = seed_audit.get("healthy_seeds", 0)
            if isinstance(n_healthy, list):
                n_healthy = len(n_healthy)
            n_orphaned = _metric('orphaned_seeds', 'Plot Integrity',
                                 len(seed_audit.get("orphaned_setups", [])))
            n_unearned = len(seed_audit.get("unearned_payoffs", []))
            n_total = seed_audit.get("total_seeds", 0)
            lines.append(f"- **Seeds:** {n_total} total, {n_healthy} healthy, "
                         f"{n_orphaned} orphaned, {n_unearned} unearned")

        if subplot:
            n_threads = subplot.get("total_threads", 0)
            n_single = len(subplot.get("single_scene_threads", []))
            n_dormant = len(subplot.get("dormant_threads", []))
            lines.append(f"- **Subplots:** {n_threads} threads, "
                         f"{n_single} single-scene, {n_dormant} dormant")

        if causality:
            n_scenes = causality.get("scenes_analyzed", 0)
            assessments = causality.get("causal_assessments", [])
            n_earned = sum(1 for a in assessments if a.get("status") == "earned")
            violations = causality.get("information_asymmetry_violations", [])
            lines.append(f"- **Causality:** {n_scenes} scenes analyzed, "
                         f"{len(assessments)} assessed, {len(violations)} info asymmetry violations")

        lines.append("")
    else:
        _emit_section_header(lines, "Plot Integrity", "integrity")

    # --- Worldbuilding ---
    if worldbuilding:
        world_model = worldbuilding.get("world_model") or {}
        consistency = worldbuilding.get("consistency") or {}

        lines.append("## Worldbuilding")
        lines.append("")

        if world_model:
            # F22 fix (2026-04-30): world_model.json schema has top-level
            # `total_entities`/`total_relationships`; the prior `entities.total`/
            # `relationships.total` lookup never matched, rendering "?".
            lines.append(f"- **Entities:** {world_model.get('total_entities', '?')}")
            lines.append(f"- **Relationships:** {world_model.get('total_relationships', '?')}")
            # EG-3: surface the graceful-Neo4j marker (559b3f3) so an
            # absent graph reads as "not configured", not "analyzed, 0 relationships".
            if world_model.get("graph_store") == "not_configured":
                lines.append("- *Graph store (Neo4j) not configured — relationship "
                             "counts reflect local analysis only.*")

        wb_findings = []
        if isinstance(consistency, dict):
            wb_findings = consistency.get("findings", [])
        elif isinstance(consistency, list):
            wb_findings = consistency

        if wb_findings:
            # F19 fix (2026-04-30): dedupe identical-description findings so the
            # brief shows "Cyclic temporal ordering ×3" once rather than three
            # identical bullets. Preserve insertion order; track count for
            # multiplicity. Total count remains the raw findings count.
            seen_desc = {}
            for f in wb_findings:
                desc = f.get("description", str(f)) if isinstance(f, dict) else str(f)
                seen_desc[desc] = seen_desc.get(desc, 0) + 1
            unique_descs = list(seen_desc.items())
            if len(unique_descs) < len(wb_findings):
                lines.append(
                    f"- **Consistency findings:** {len(wb_findings)} "
                    f"({len(unique_descs)} unique)"
                )
            else:
                lines.append(f"- **Consistency findings:** {len(wb_findings)}")
            for desc, n in unique_descs[:3]:
                suffix = f" ×{n}" if n > 1 else ""
                lines.append(f"  - {desc}{suffix}")

        lines.append("")
    else:
        _emit_section_header(lines, "Worldbuilding", "worldbuilding")

    # --- Pacing ---
    if pacing:
        # F22 fix (2026-04-30): pacing_analysis.json has no `metadata` key;
        # `total_chapters` and `chapters[]` are top-level. The old
        # `meta.get('scene_count', '?')` always rendered "?". Pacing is
        # chapter-granularity, not scene; rename label accordingly.
        n_chapters = pacing.get("total_chapters") or len(pacing.get("chapters", []))
        # F22 fix (2026-04-30): pacing JSON uses `anomalies` (list of strings)
        # not `findings` (list of dicts). Count both, but only by_type-aggregate
        # the dict-shaped variant.
        findings = pacing.get("findings", [])
        anomalies = pacing.get("anomalies", [])
        total_findings = len(findings) + len(anomalies)
        curve = pacing.get("pacing_curve", {})

        lines.append("## Pacing")
        lines.append("")
        lines.append(f"- **Chapters analyzed:** {n_chapters or '?'}")
        lines.append(f"- **Pacing findings:** {total_findings}")

        if findings:
            by_type = defaultdict(int)
            for f in findings:
                if isinstance(f, dict):
                    by_type[f.get("finding_type", "unknown")] += 1
            if by_type:
                type_parts = [f"{n} {t}" for t, n in sorted(by_type.items(), key=lambda x: -x[1])]
                lines.append(f"- **Finding types:** {', '.join(type_parts)}")
        if anomalies:
            for a in anomalies[:3]:
                lines.append(f"  - {a}")

        # Sparkline
        if curve:
            vals = [curve[c] for c in sorted(curve)]
            blocks = " ▁▂▃▄▅▆▇█"
            mn, mx = min(vals), max(vals)
            rng = mx - mn if mx > mn else 1.0
            sparkline = "".join(blocks[min(int((v - mn) / rng * 8), 8)] for v in vals)
            lines.append(f"- **Curve:** `{sparkline}`")

        lines.append("")
    else:
        _emit_section_header(lines, "Pacing", "pacing")

    # --- Cross-Clerk Tensions ---
    print("  Detecting cross-clerk tensions...", flush=True)
    tensions = _find_cross_clerk_tensions(
        characters, themes_data, integrity, outline,
        worldbuilding, style, voice, pacing,
    )

    if tensions:
        lines.append("---")
        lines.append("")
        lines.append("## Cross-Clerk Tensions")
        lines.append("")
        lines.append("*Where different analytical perspectives surface productive "
                     "disagreements — not errors, but editorial decision points.*")
        lines.append("")

        for t in tensions:
            entity = t.get("entity", "Unknown")
            clerks = t.get("clerks", [])
            lines.append(f"### {t.get('type', 'tension').replace('_', ' ').title()}: {entity}")
            lines.append("")

            # Print each clerk's perspective
            for key, val in t.items():
                if key.endswith("_says"):
                    clerk_name = key.replace("_says", "").replace("_", " ").title()
                    lines.append(f"**{clerk_name}** finds: {val}")
                    lines.append("")

            if t.get("tradeoff"):
                lines.append(t["tradeoff"])
                lines.append("")

            # #10: on the arc-reversal (pacing cliff at arc) and voice tensions,
            # an unreliable narrator reframes what looks like a defect — append
            # the deterministic caveat so the debate weighs it before flagging.
            if unreliable and t.get("type") in ("pacing_cliff_at_arc",
                                                "pacing_vs_voice"):
                lines.append(UNRELIABLE_CAVEAT)
                lines.append("")
    else:
        lines.append("---")
        lines.append("")
        lines.append("## Cross-Clerk Tensions")
        lines.append("")
        lines.append("*No cross-clerk tensions detected with available data.*")
        lines.append("")

    # L2 #11 tripwire: surface any metric that still rendered two different
    # values across sections (empty after the canonicalization above — fires
    # only if a future change reintroduces a divergent source).
    _emit_metric_reconciliation(lines, _metric_values)

    # --- Clerk coverage ---
    lines.append("---")
    lines.append("")
    lines.append("## Clerk Coverage")
    lines.append("")
    lines.append("| Clerk | Status |")
    lines.append("|-------|--------|")
    lines.append(f"| Continuity | {'✅' if continuity else '⬜'} |")
    lines.append(f"| Outline | {'✅' if outline else '⬜'} |")
    lines.append(f"| Style Guide | {'✅' if style else '⬜'} |")
    lines.append(f"| Voice | {'✅' if voice else '⬜'} |")
    lines.append(f"| Character | {'✅' if characters else '⬜'} |")
    lines.append(f"| Theme | {'✅' if themes_data else '⬜'} |")
    lines.append(f"| Plot Integrity | {'✅' if integrity else '⬜'} |")
    lines.append(f"| Worldbuilding | {'✅' if _worldbuilding_has_content(worldbuilding) else '⬜'} |")
    lines.append(f"| Pacing | {'✅' if pacing else '⬜'} |")
    lines.append(f"| Briefing | ✅ |")
    lines.append(f"| Editorial | *(per-chapter during evaluation)* |")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# F23 fix (2026-04-30): editorial_findings.json sidecar
# ---------------------------------------------------------------------------
# The Annotation Clerk consumes per-chapter `evaluation.json` files (produced
# by Manuscript I/O Clerk's per-chapter LLM evaluation step). When that step
# is skipped, only the brief gets attached and the .docx has 0 inline comments.
# The sidecar gives the Annotation Clerk a second source of structured findings
# aggregated from individual clerk JSONs. MVP scope: Style Guide Vale findings
# (375 on a 40-chapter manuscript). Theme/Character/Voice are queued follow-ups.

# ---------------------------------------------------------------------------
# Evidence grounding (PD(4)) — verify synthesized clerk claims carry real,
# verbatim source spans. Flagged, not deleted (audit, not censor). Currently
# grounds the Theme Clerk's evidence_samples (LLM-synthesized claims that embed
# quotes — the case most prone to misquote/paraphrase-as-evidence); the same
# pass extends to any (quote, chapter, dimension) source.
# ---------------------------------------------------------------------------

def _chapter_texts(mid: str) -> dict[int, str]:
    """Map 1-based chapter index -> chapter source text."""
    out: dict[int, str] = {}
    ch_dir = manuscript_dir(mid) / "chapters"
    if not ch_dir.exists():
        return out
    for d in sorted(ch_dir.glob("chapter_*")):
        try:
            idx = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        tf = d / "text.txt"
        if tf.exists():
            try:
                out[idx] = tf.read_text(errors="replace")
            except OSError:
                continue
    return out


def _extract_evidence_quotes(evidence: str) -> list[list[str]]:
    """Pull candidate verbatim quotes out of an LLM evidence string.

    Returns a list of quotes, each a list of contiguous fragments (an
    ellipsis-elided quote splits into fragments that must each ground).
    Drops possessive artifacts ("'s parentage") and sub-12-char noise that
    naive single-quote pairing produces around apostrophes."""
    import re
    quotes: list[list[str]] = []
    for m in re.finditer(r"'([^']+)'", evidence):
        q = m.group(1).strip()
        if q.lower().startswith("s ") or len(q) < 12:
            continue
        frags = [f.strip(" .,;:") for f in re.split(r"\.\.\.|…", q)]
        frags = [f for f in frags if len(f) >= 12]
        if frags:
            quotes.append(frags)
    return quotes


def _is_phantom_artifact(quote: str) -> bool:
    """Is this miss-group quote a single-quote-pairing PARSE artifact (connective
    analysis prose captured around a possessive apostrophe) rather than a
    genuinely-distinct quote worth flagging? Targets the artifact SHAPE — a
    mid-sentence fragment: a lowercase or dangling-punctuation lead, or a trailing
    possessive-apostrophe boundary. Sentence-cased distinct quotes return False so
    a genuine paraphrase/misquote is still flagged honestly (review: the
    blunt 'any grounded -> drop misses' rule dropped real distinct-quote misses)."""
    s = quote.strip()
    if not s:
        return True
    first = s[0]
    if first.islower():
        return True
    # Leading dangling punctuation — ')', em/en dash, comma, semicolon — is a
    # fragment sheared off mid-sentence, never the start of a real quoted line.
    if not first.isalnum() and first not in "\"'“‘":
        return True
    # Ends ON an apostrophe = the mis-paired possessive boundary ("...Dorothea'").
    if s[-1] in "'’":
        return True
    return False


# Theme-Clerk evidence that asserts the ABSENCE of a theme ("No reference to
# gambling in this chapter") is an analytical observation, not a quotable claim —
# absence can never ground, so it must not enter the grounding coverage table as
# an "unsupported claim" (council-flagged producer artifact;). The
# pattern matches only the leading absence-assertion shape (anchored at start),
# which on the live corpus fires on 22/22687 evidence samples, all genuine.
_NEG_ASSERTION_RE = re.compile(
    r"(?i)^\s*(there\s+(is|are)\s+)?no\s+(direct\s+|explicit\s+|specific\s+)?"
    r"(reference|mention|allusion|instance|depiction|discussion|exploration|"
    r"treatment|evidence|indication|presence|trace|hint|sign)s?\b")


def _is_negative_assertion(evidence: str) -> bool:
    """True when the evidence is a leading absence-assertion (see _NEG_ASSERTION_RE)."""
    return bool(_NEG_ASSERTION_RE.match(evidence or ""))


# FIX-1 (grounding-metric recalibration): the theme extractor asks the LLM for
# evidence = "a brief quote OR scene description" (phase2_extract.py:31), so a
# legitimate PARAPHRASE/scene-description that doesn't match the source verbatim
# was being counted as an "unsupported claim" — inflating the unsupported count
# and making correct analysis look untrustworthy. A scene description claims NO
# verbatim quote, so a grounding miss is EXPECTED there, not a misquote. The
# deterministic signal the producer prompt itself implies: an evidence string
# that wraps a span of >=5 chars in quote marks CLAIMS a verbatim quote (a miss
# is then a real misquote); a bare description claims none (a miss is benign).
# Matches single, double, and curly quote pairs.
_CLAIMED_QUOTE_RE = re.compile(r"['\"“‘]([^'\"”’]{5,})['\"”’]")


def _claims_verbatim_quote(evidence: str) -> bool:
    """True when the evidence wraps a >=5-char span in quote marks — i.e. it
    CLAIMS a verbatim quote (so a grounding miss is a genuine misquote). False
    for a bare scene description / paraphrase (a miss there is expected and is
    bucketed non-penalizing, FIX-1)."""
    return bool(_CLAIMED_QUOTE_RE.search(evidence or ""))


def _thread_asserts_absence(thread: dict, chapter) -> bool:
    """True when this thread treats the theme as ABSENT for the cited chapter —
    either mechanism 'absence' (what the author chooses NOT to show) or a
    chapter_developments entry with development 'absent' for that chapter. Such
    evidence can never ground a verbatim quote, so it must not enter the coverage
    denominator as an unsupported claim (FIX-2; stacks with the absence-assertion
    skip). Conservative: only the explicit schema values trigger it."""
    if "absence" in (thread.get("mechanisms") or []):
        return True
    for cd in (thread.get("chapter_developments") or []):
        if isinstance(cd, dict) and cd.get("chapter") == chapter \
                and cd.get("development") == "absent":
            return True
    return False


# Framework/archetype coherence guard (, read-path — no re-analysis).
# The Framework Classifier recurringly assigns a HIGH-confidence redemptive/return
# monomyth to a work whose emotional arc reads as a RECOVERY shape (e.g. "Man in
# Hole") while ALSO flagging a HIGH-confidence Tragedy archetype — the arc
# mis-registers an un-redeemed fall (council sev-5, dorian_gray "fifteenth
# round"). weiland_type is None corpus-wide, so the contradiction is read
# self-contained from plot/detection.json. A producer that already labels the arc
# a tragedy/inversion is self-consistent (a tragic monomyth is coherent) and is
# escaped — so this fires on 1 live work (dorian_gray), not the 5 the bare shape
# matched ( review).
_REDEMPTIVE_FRAMEWORKS = ("hero's journey", "hero’s journey", "rebirth",
                          "cinderella", "story circle", "monomyth")
_TRAGEDY_ARCHETYPES = ("tragedy", "icarus", "into the abyss")
# Mirror tools/brief_render_validator.py's journey-descent discriminator so the
# producer caveat fires on exactly the works the read-side validator flags
# (dorian_gray, frankenstein, first_men_in_moon). KEEP IN SYNC with that module.
_TRAGIC_SHAPE_RE = re.compile(r"\btragedy\b|invert|no recovery|un-?redeem", re.I)
_DESTRUCTION_RE = re.compile(
    r"\b(destruction|destroyed|self-destruct\w*|ruin\w*|damnation|annihilat\w*|"
    r"downfall|perish\w*|doom\w*|demise|suicide|madness|insanity)\b", re.I)
_RECOVERY_RE = re.compile(
    r"\b(hope\w*|resilien\w*|redeem\w*|redemption|recover\w*|ascend\w*|matur\w*|"
    r"triumph\w*|restor\w*|rescu\w*|reconcil\w*|salvation|renewal|reborn|grace|"
    r"peace|healing|reunit\w*|self-actualiz\w*|climbs? out|claws? out|resolv\w*|"
    r"relief|rebuild\w*|homeward|emerges?|happy ending)\b", re.I)


def _pov_pole(value: str) -> str | None:
    """The first/third pole implied by an LLM POV label, or None if indeterminate.
    Mirrors tools/brief_render_validator.py:_pov_pole (keep in sync)."""
    v = (value or "").lower()
    first, third = "first" in v, "third" in v
    if first and not third:
        return "first"
    if third and not first:
        return "third"
    return None


def _reconcile_pov(llm_pov: str, narr: dict) -> str:
    """B3 (the user): reconcile the LLM POV pole against the deterministic
    voice/narration.dominant. OVERRIDE only when the deterministic read is STRONG
    (a decided pole, shifts==False, >=60% chapter majority); otherwise ANNOTATE the
    conflict (never silently wrong). unknown/mixed/absent narration → unchanged.
    frankenstein (shifts=True) → annotated, not overridden — honest, its POV shifts."""
    if not isinstance(narr, dict):
        return llm_pov
    dom = narr.get("dominant")
    if dom not in ("first", "third"):
        return llm_pov
    pole = _pov_pole(llm_pov)
    if pole is None or pole == dom:
        return llm_pov                       # agree / indeterminate → unchanged
    dist = narr.get("distribution")
    dist = dist if isinstance(dist, dict) else {}
    total = sum(v for v in dist.values() if isinstance(v, (int, float)))
    dom_n = dist.get(dom, 0)
    strong = (narr.get("shifts") is False and total
              and isinstance(dom_n, (int, float)) and dom_n / total >= 0.6)
    label = {"first": "first-person", "third": "third-person"}[dom]
    if strong:
        return f"{label} (corrected from {llm_pov!r} — deterministic narration)"
    return (f"{llm_pov} ⚠ deterministic pronoun-ratio check says {label} "
            f"(narration shifts) — verify")


def _primary_resists_template(pf: dict) -> bool:
    """True when the primary framework explicitly resists every template (name
    starts 'none' or contains 'resist') — a list of 'secondary frameworks' then
    contradicts it. Real framework names never start 'none'/contain 'resist'."""
    name = (pf.get("name", "") or "").lower()
    return name.startswith("none") or "resist" in name


def _framework_coherence_flag(plot_detection: dict) -> str | None:
    """Return a contested-framework note when a redemptive primary framework at
    HIGH confidence co-occurs with a HIGH-confidence Tragedy archetype AND the
    emotional arc still reads as a RECOVERY shape (so the arc mis-registers an
    un-redeemed fall — the live dorian_gray sev-5); else None. Deterministic over
    on-disk detection.json only, gating on SHAPE (the blunt-rule lesson).
    An arc the producer already labels a tragedy/inversion is self-consistent (a
    tragic monomyth is a coherent reading) and is NOT flagged ( review)."""
    if not isinstance(plot_detection, dict):
        return None
    pf = plot_detection.get("primary_framework", {}) or {}
    name = (pf.get("name", "") or "").lower()
    conf = (pf.get("confidence", "") or "").lower()
    if not (conf == "high" and any(k in name for k in _REDEMPTIVE_FRAMEWORKS)):
        return None
    ea = plot_detection.get("emotional_arc", {}) or {}
    shape = ea.get("shape")
    shape = shape.lower() if isinstance(shape, str) else ""
    # Self-consistency escape: a producer-labelled tragic/inverted/no-recovery arc is
    # a coherent tragic monomyth (surfaced, not silently mislabeled) — NOT flagged.
    if _TRAGIC_SHAPE_RE.search(shape):
        return None
    desc = ea.get("description")
    desc = desc if isinstance(desc, str) else ""
    # branch (a): a Tragedy archetype at ANY confidence under a recovery-shaped arc —
    # the contradiction the HIGH-conf-only guard missed (frankenstein).
    tragedy_arch = any(
        isinstance(a, dict)
        and any(k in (a.get("name", "") or "").lower() for k in _TRAGEDY_ARCHETYPES)
        for a in (plot_detection.get("archetypes") or []))
    # branch (b): the arc's FINAL sentence ends in destruction, no recovery clause
    # anywhere (dorian_gray — no Tragedy archetype at all).
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", desc.strip()) if s]
    last = sentences[-1].lower() if sentences else ""
    arc_descent = bool(_DESTRUCTION_RE.search(last)
                       and not _RECOVERY_RE.search(desc.lower()))
    if not (tragedy_arch or arc_descent):
        return None
    return (f"primary framework “{pf.get('name', '?')}” (a redemptive monomyth) is "
            "high-confidence and the emotional arc reads as a recovery shape, but the "
            "arc mis-registers an un-redeemed fall — verify the framework assignment.")


def _ground_evidence(mid: str) -> list:
    """Ground the Theme Clerk's evidence_samples against chapter source text.
    Returns a flat list of GroundingResult (one per embedded quote)."""
    themes = _load_json(manuscript_dir(mid) / "themes" / "themes.json")
    if not themes:
        return []
    chtext = _chapter_texts(mid)
    results = []
    # #3b: per-thread roll-up — chapters where a sample grounded. A thread whose
    # evidence each grounds but spans >=2 distinct chapters gets one extra
    # DISTRIBUTED result (never fires unless each contributing sample grounds).
    thread_grounded_chapters: dict[str, set] = {}
    threads = themes.get("thematic_threads", {})
    for tid, thread in (threads.items() if isinstance(threads, dict) else []):
        # FIX-3: an EXPLICIT lowest-tier interpretive reading whose evidence
        # misses is not a misquote — suppress those misses (keying off the
        # explicit value only; a MISSING confidence_tier is KEPT/flagged).
        tier = thread.get("confidence_tier")
        for j, es in enumerate(thread.get("evidence_samples", []) or []):
            ch = es.get("chapter")
            ev = es.get("evidence", "") or ""
            # Skip absence-assertions ("No reference to X in this chapter"): they
            # assert a theme is NOT present, can never ground, and so must not be
            # counted as unsupported claims.
            if _is_negative_assertion(ev):
                continue
            # FIX-2: a thread that treats the theme as ABSENT for this chapter
            # (mechanism 'absence' / development 'absent') can never ground a
            # verbatim quote — hold it out of the denominator entirely.
            if _thread_asserts_absence(thread, ch):
                continue
            # FIX-1: scene-description / paraphrase evidence claims no verbatim
            # quote, so a miss is expected, not a misquote — it is bucketed as a
            # non-penalizing INTERPRETIVE result, held out of the denominator.
            claims_quote = _claims_verbatim_quote(ev)
            src = chtext.get(ch, "") if isinstance(ch, int) else ""
            chap_id = f"ch{ch:02d}" if isinstance(ch, int) else ""
            # #3a: when the single-quote extractor parses nothing usable, don't
            # drop the sample — ground the whole evidence string as one fragment
            # (align_quote's two-span recovery still applies) so a bare- or
            # double-quoted verbatim evidence string is grounded, not silently
            # vanished from the coverage table.
            quote_groups = _extract_evidence_quotes(ev)
            if not quote_groups and len(ev.strip()) >= 12:
                quote_groups = [[ev.strip()]]
            # Build one GroundingResult per parsed quote-group, collected for
            # THIS evidence sample so phantom siblings can be reconciled below.
            sample_results = []
            for k, frags in enumerate(quote_groups):
                frs = [_grounding.ground_claim(
                    f"themes_{tid}_{j}_{k}_{fi}", "themes", f, src,
                    chapter_id=chap_id, claim_text=ev)
                    for fi, f in enumerate(frags)]
                grounded = all(x.grounded for x in frs)
                best = max(frs, key=lambda x: x.ratio)
                if grounded and isinstance(ch, int):
                    thread_grounded_chapters.setdefault(tid, set()).add(ch)
                # FIX-1: a miss on evidence that claims no verbatim quote is an
                # interpretive scene-description, not a misquote — bucket it
                # non-penalizing (held out of the denominator) rather than
                # UNSUPPORTED. A miss on CLAIMED-quote evidence stays UNSUPPORTED.
                miss_status = (_grounding.UNSUPPORTED if claims_quote
                               else _grounding.INTERPRETIVE)
                sample_results.append(_grounding.GroundingResult(
                    claim_id=f"themes_{tid}_{j}_{k}", dimension="themes",
                    quote=" … ".join(frags),
                    status=best.status if grounded else miss_status,
                    ratio=best.ratio if grounded else 0.0,
                    method=best.method if grounded else "miss",
                    anchor=best.anchor if grounded else None))
            # Phantom-group suppression: the single-quote extractor mis-pairs
            # around possessive apostrophes (a real quote's closing ' with the
            # apostrophe in e.g. "Dorothea's"), capturing connective ANALYSIS
            # prose as extra quote-groups that read UNSUPPORTED and pollute the
            # brief's flagged-claims list. When a sample HAS a grounded group,
            # drop its miss siblings that are ARTIFACT-SHAPED only (
            # review: the blunt 'drop every miss sibling' rule also dropped real
            # distinct-quote misses). A sentence-cased distinct quote that misses
            # is KEPT as an honest flag, and a sample whose only group misses is
            # never touched (a genuine paraphrase still flags).
            if any(r.grounded for r in sample_results):
                sample_results = [
                    r for r in sample_results
                    if r.grounded or not _is_phantom_artifact(r.quote)]
            # FIX-3 (C2 option a): an EXPLICIT lowest-tier interpretive reading
            # ("thematic_reading") whose claimed quote misses is suppressed — at
            # that tier the "quote" is an interpretive gloss, not an authorial
            # line, so flagging it as a misquote is noise. Keys off the explicit
            # tier value ONLY: a MISSING confidence_tier is KEPT (still flagged),
            # which preserves test_absent_evidence_still_unsupported (no tier set).
            if tier == "thematic_reading":
                sample_results = [
                    r for r in sample_results
                    if r.status != _grounding.UNSUPPORTED]
            results.extend(sample_results)
    # #3b: emit the thread-level DISTRIBUTED roll-up (one per qualifying thread).
    for tid, chapters in thread_grounded_chapters.items():
        if len(chapters) >= 2:
            results.append(_grounding.GroundingResult(
                claim_id=f"themes_{tid}_distributed", dimension="themes",
                quote=f"evidence distributed across chapters "
                      f"{', '.join(str(c) for c in sorted(chapters))}",
                status=_grounding.DISTRIBUTED, ratio=100.0,
                method="distributed", anchor=None))
    return results


def _emit_grounding_section(lines: list[str], results: list) -> None:
    """Render the Evidence Grounding block near the top of the brief: per-
    dimension coverage + any unsupported claims (flagged, not removed)."""
    if not results:
        return
    cov = _grounding.coverage_by_dimension(results)
    lines.append("## Evidence Grounding")
    lines.append("")
    lines.append("*Verbatim-quote coverage of the quote-bearing clerk claims "
                 "against source text. Coverage measures claims that cite a "
                 "verbatim quote; interpretive scene-description evidence is "
                 "noted separately and does not count against coverage.*")
    lines.append("")
    lines.extend(_grounding.coverage_table_md(cov))
    lines.append("")
    # FIX-1: only CLAIMED-quote misses are flagged here — a claimed quote that
    # isn't in the source is a real misquote worth review. Scene-description
    # (INTERPRETIVE) misses are NOT failures and are summarized, not flagged, so
    # the section no longer implies the analysis is untrustworthy.
    unsupported = [r for r in results if r.status == _grounding.UNSUPPORTED]
    interpretive = sum(1 for r in results if r.status == _grounding.INTERPRETIVE)
    if unsupported:
        lines.append(f"**⚠ {len(unsupported)} claim(s) cite a quote not found "
                     "verbatim in the source** (likely a paraphrase rendered as "
                     "a quote or a misquote — review the wording, not the "
                     "reading):")
        lines.append("")
        for r in unsupported:
            lines.append(f"- `{r.dimension}` ({r.claim_id}): \"{r.quote[:120]}\"")
        lines.append("")
    else:
        lines.append("All quote-bearing claims carry a verbatim source span. ✓")
        lines.append("")
    if interpretive:
        lines.append(f"*{interpretive} interpretive scene-description "
                     "observation(s) carry no verbatim quote and are not scored "
                     "against coverage.*")
        lines.append("")


def _emit_grounding_sidecar(mid: str, results: list) -> tuple[Path, int]:
    """Write grounding.json next to the brief — machine-readable, shares the
    Anchor vocabulary with the sweep's ungrounded-predicate health check."""
    cov = _grounding.coverage_by_dimension(results)
    sidecar_path = manuscript_dir(mid) / "grounding.json"
    payload = {
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema_version": "1.0",
        "entailment_scorer": "hhem-2.1-open" if _grounding.entailment_available()
                             else "none (span-only)",
        "coverage": {dim: {"grounded": c.grounded, "total": c.total,
                           "ratio": round(c.ratio, 3),
                           "unsupported_ids": c.unsupported_ids,
                           "interpretive": c.interpretive}
                     for dim, c in cov.items()},
        "claims": [r.to_dict() for r in results],
    }
    sidecar_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    # "unsupported" = claimed-quote misses only (real misquotes); interpretive
    # scene-description misses are held out of the denominator (FIX-1).
    return sidecar_path, len([r for r in results
                              if r.status == _grounding.UNSUPPORTED])


def _anchor_finding(finding: dict, src: str, mid: str) -> dict:
    """A3 (S1) route-through-grounding for an editorial finding's ``quoted_text``.

    The briefing clerk copies a verbatim ``quoted_text`` (a Vale match) from an
    upstream sidecar without the source in local scope, so it re-reads the
    chapter (``src``) and aligns the quote here. A Vale match is a literal source
    substring -> it grounds exactly to a release-safe SpanRef; ``anchor=None`` /
    ``grounding_status="no_source"`` when the chapter text is unavailable.
    Stamps ``anchor`` + ``grounding_status`` in place and returns the finding."""
    quoted = finding.get("quoted_text", "")
    if quoted and src:
        ci = finding.get("chapter_index")
        chap_id = f"ch{ci:02d}" if isinstance(ci, int) else ""
        finding["anchor"], finding["grounding_status"] = _grounding.anchor_for_quote(
            quoted, src, chapter_id=chap_id, source_id=chapter_source_id(src, mid))
    else:
        finding["anchor"], finding["grounding_status"] = None, "no_source"
    return finding


def _collect_findings_sidecar(mid: str) -> list[dict]:
    """Aggregate anchor-able findings from individual clerk JSONs into a
    flat list. Each record has a stable schema the Annotation Clerk can
    consume without per-clerk knowledge."""
    mdir = manuscript_dir(mid)
    findings: list[dict] = []
    chtext = _chapter_texts(mid)  # A3 (S1): re-read source to anchor quoted_text

    style_dir = mdir / "style" / "per_chapter"
    if style_dir.exists():
        for chapter_file in sorted(style_dir.glob("chapter_*.json")):
            try:
                ch_index = int(chapter_file.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            try:
                ch_data = json.loads(chapter_file.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            for i, vf in enumerate(ch_data.get("vale", [])):
                match = vf.get("Match")
                if not match:
                    continue
                findings.append(_anchor_finding({
                    "id": f"style_vale_{ch_index:02d}_{i:03d}",
                    "source_clerk": "style_guide_vale",
                    "chapter_index": ch_index,
                    "severity": vf.get("Severity", "suggestion"),
                    "quoted_text": match,
                    "rule": vf.get("Check", ""),
                    "message": vf.get("Message", ""),
                }, chtext.get(ch_index, ""), mid))

    return findings


def _emit_findings_sidecar(mid: str) -> tuple[Path, int]:
    """Write editorial_findings.json next to the brief. Returns the path
    and the count of findings emitted."""
    findings = _collect_findings_sidecar(mid)
    sidecar_path = manuscript_dir(mid) / "editorial_findings.json"
    payload = {
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema_version": "1.0",
        "source_scope_mvp": "style_guide_vale",
        "findings": findings,
    }
    sidecar_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return sidecar_path, len(findings)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_brief(mid: str) -> int:
    print(f"=== Briefing Clerk — {mid} ===\n")
    brief = generate_brief(mid)
    brief_path = manuscript_dir(mid) / "editorial_brief.md"
    brief_path.write_text(brief)
    print(brief)
    print(f"\nSaved to: {brief_path}")

    sidecar_path, finding_count = _emit_findings_sidecar(mid)
    print(f"Sidecar findings: {sidecar_path} ({finding_count} entries)")

    g_path, g_unsupported = _emit_grounding_sidecar(mid, _ground_evidence(mid))
    print(f"Grounding sidecar: {g_path} ({g_unsupported} unsupported)")

    # F14 (2026-05-02): write compile_status.json so Director / orchestrator
    # see the degraded signal as structured JSON rather than parsing markdown.
    # Brief still renders (with FAILED markers) so a human reading the .docx
    # sees what's missing; automation gets `degraded: true` + section list.
    # T-3.12.2 (2026-06-05): a *missing* core section (clerk never ran) now also
    # counts as degraded — previously only parse-failures did, so a half-empty
    # brief reported `degraded: false`. `failed_sections` = could-not-load;
    # `missing_sections` = never-ran; degraded if either is non-empty.
    all_failures = list(_BRIEF_FAILURES)
    # EG-3: on the best-effort no-keys / --eval-backend local path
    # (orchestrator signals COUNCIL_EVAL_BACKEND=local), a content-floor failure
    # (ContractError) is demoted to degraded-but-exit-0 so a stranger still gets
    # a degraded brief rather than a hard failure; a genuinely broken clerk still
    # hard-fails. Production (cloud) leaves the env unset → no demotion.
    local_eval = os.environ.get("COUNCIL_EVAL_BACKEND") == "local"
    failures, demoted = _classify_failures(all_failures, local_eval)
    failed_sections = sorted({f["section"] for f in failures})
    demoted_sections = sorted({f["section"] for f in demoted})
    missing_sections = sorted(
        s for s in CORE_SECTIONS
        if not _BRIEF_PRESENT.get(s) and s not in failed_sections
        and s not in demoted_sections)
    # `degraded` reflects ALL shortfalls (demoted ones included) — the brief is
    # still partial; only the exit code is softened on the local path.
    degraded = bool(all_failures) or bool(missing_sections)
    status_path = manuscript_dir(mid) / "compile_status.json"
    status_path.write_text(json.dumps({
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema_version": "1.1",
        "degraded": degraded,
        "failed_sections": failed_sections,
        "demoted_sections": demoted_sections,
        "missing_sections": missing_sections,
        "failures": failures,
        "demoted_failures": demoted,
    }, indent=2, ensure_ascii=False))
    print(f"Compile status: {status_path} "
          f"(degraded={degraded}, failed_sections={failed_sections}, "
          f"demoted_sections={demoted_sections}, "
          f"missing_sections={missing_sections})")

    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
        if failures:
            msg = (f"**Editorial Brief complete (DEGRADED)** for `{mid}`\n"
                   f"Failed sections: {', '.join(failed_sections)}\n"
                   f"Report: `{brief_path}`")
        else:
            msg = f"**Editorial Brief complete** for `{mid}`\nReport: `{brief_path}`"
        post_as_webhook("Briefing Clerk", msg)
    except ImportError:
        pass  # Discord posting optional when run outside Manager context

    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="briefing_clerk",
        description="Briefing Clerk — compile editorial brief from all clerk findings.")
    ap.add_argument("manuscript_id")
    # PD(5)/SF-19: Athena's assessment now honours --model so a $0 local re-brief
    # (--model qwen/gemma) renders without the hardwired DeepSeek call. Default
    # deepseek keeps production byte-identical. Curated list (mirrors the plot
    # engines) excludes the embeddings-only "openai" backend.
    ap.add_argument("--model",
                    choices=["deepseek", "deepseek-or", "minimax", "gemma", "qwen",
                             "nemotron", "glm", "fugu", "together"],
                    default="deepseek",
                    help="LLM backend for Athena's editorial assessment "
                         "(glm/fugu = OpenRouter bake-off)")
    args = ap.parse_args(argv)
    set_backend(args.model)
    return cmd_brief(args.manuscript_id)


if __name__ == "__main__":
    sys.exit(main())
