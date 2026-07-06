"""Integration engine — cross-dimensional narrative consistency analysis.

Reads output from Outline Clerk, Continuity Clerk, and the Plot Clerk's
own data to detect misalignments between plot, character, theme, stakes,
causality, pacing, world consistency, and voice.

Produces two outputs:
1. Integration Report (editorial letter format for the Briefing Clerk)
2. Scene-level annotations (structured data for the working outline)
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from llm_backends import call_llm, parse_json_fence, load_api_keys
from misalignment_registry import get_phase1_patterns, CATEGORIES

load_api_keys()

MANUSCRIPTS_DIR = os.environ.get("MANUSCRIPTS_ROOT") or os.path.expanduser("manuscripts")

# Seed promise/texture boundary — kept in sync with integrity_engine's
# canonical definition. Only narrative-promise seeds count as orphans; texture
# and red_herrings do not (the user: foreshadowing = TEXTURE).
NARRATIVE_PROMISE_TYPES = {"chekhov_gun", "setup_payoff"}


# ─── Data Loading ─────────────────────────────────────────────────────

def load_manuscript_data(manuscript_id: str) -> dict:
    """Load all available clerk output for a manuscript."""
    base = os.path.join(MANUSCRIPTS_DIR, manuscript_id)
    data = {"manuscript_id": manuscript_id}

    # Outline Clerk
    outline_path = os.path.join(base, "outline", "outline.json")
    if os.path.exists(outline_path):
        with open(outline_path) as f:
            data["outline"] = json.load(f)

    # Continuity Clerk
    cont_path = os.path.join(base, "continuity", "inventory.json")
    if os.path.exists(cont_path):
        with open(cont_path) as f:
            data["continuity"] = json.load(f)

    # Plot detection (if available)
    plot_path = os.path.join(base, "plot", "detection.json")
    if os.path.exists(plot_path):
        with open(plot_path) as f:
            data["plot_detection"] = json.load(f)

    return data


def _compact_scenes(outline: dict, limit: int = 60) -> list[dict]:
    """Build compact scene list for LLM consumption."""
    scenes = outline.get("scenes", {})
    items = list(scenes.values()) if isinstance(scenes, dict) else scenes
    return [
        {
            "id": k if isinstance(scenes, dict) else f"sc_{i}",
            "chapter": sc.get("chapter", "?"),
            "characters": sc.get("characters_present", []),
            "threads": sc.get("plot_threads", []),
            "themes": sc.get("themes", []),
            "tension": sc.get("tension", "?"),
            "seeds_planted": sc.get("seeds_planted", []),
            "seeds_paid": sc.get("seeds_paid", []),
            "summary": str(sc.get("summary", ""))[:200],
        }
        for i, (k, sc) in enumerate(
            (list(scenes.items()) if isinstance(scenes, dict) else
             [(f"sc_{i}", s) for i, s in enumerate(items)])[:limit]
        )
    ]


def _compact_arcs(outline: dict) -> list[dict]:
    """Build compact character arc list."""
    arcs = outline.get("character_arcs", {})
    items = list(arcs.values()) if isinstance(arcs, dict) else arcs
    return [
        {
            "character": a.get("continuity_id", "?"),
            "arc_type": a.get("arc_type", "?"),
            "arc_summary": a.get("arc_summary", ""),
            "beat_count": len(a.get("beats", [])),
            "beats": [
                {"scene": b.get("scene", "?"), "position": b.get("position", "?"),
                 "note": b.get("note", "")[:150]}
                for b in a.get("beats", [])[:8]
            ],
        }
        for a in items[:30]
    ]


def _compact_seeds(outline: dict) -> dict:
    """Summarize seed state.

    The orphaned headline mirrors integrity_engine.audit_seeds: red_herrings
    are excluded (meant to go unpaid) and only narrative-promise types
    (NARRATIVE_PROMISE_TYPES) count as orphans; texture seeds do not.
    """
    seeds = outline.get("seeds", {})
    items = list(seeds.values()) if isinstance(seeds, dict) else seeds
    planted_no_payoff = [
        s for s in items
        if s.get("planted") and not s.get("paid")
        and s.get("type") != "red_herring"
        and s.get("type") in NARRATIVE_PROMISE_TYPES
    ]
    paid_no_plant = [s for s in items if s.get("paid") and not s.get("planted")]
    return {
        "total": len(items),
        "orphaned_setups": len(planted_no_payoff),
        "unearned_payoffs": len(paid_no_plant),
        "orphaned_sample": [
            {"description": s.get("description", "")[:150],
             "planted_in": s.get("planted", "?")}
            for s in planted_no_payoff[:10]
        ],
        "unearned_sample": [
            {"description": s.get("description", "")[:150],
             "paid_in": s.get("paid", "?")}
            for s in paid_no_plant[:5]
        ],
    }


# ─── LLM Analysis ────────────────────────────────────────────────────

ANALYSIS_PROMPT = """You are a senior developmental editor performing a cross-dimensional manuscript analysis. Your job is to find where the story's different dimensions — plot, character, theme, stakes, causality, pacing, and world consistency — fail to reinforce each other.

## Manuscript Data

### Character Arcs ({arc_count} characters tracked)
{arcs_text}

### Scene Summaries ({scene_count} scenes, showing first {shown_scenes})
{scenes_text}

### Seeds (Setup/Payoff tracking)
{seeds_text}

### Plot Threads ({thread_count} threads)
{threads_text}

### Themes ({theme_count} themes)
{themes_text}

{continuity_text}

## Misalignment Patterns to Check

{patterns_text}

## Instructions

Analyze the manuscript data for cross-dimensional misalignments. For each issue found:
1. Identify which pattern it matches
2. Cite specific scenes and characters
3. Explain WHY it's a problem (not just that it exists)
4. Rate severity: critical (breaks reader trust), moderate (weakens narrative), minor (craft refinement)

Also identify 2-3 cross-dimensional STRENGTHS — places where plot, character, and theme reinforce each other effectively. Lead with these (positive-first principle).

Respond in JSON:
{{
  "strengths": [
    {{
      "description": "What works well and why",
      "scenes": ["scene IDs involved"],
      "dimensions": ["plot", "character", "theme"]
    }}
  ],
  "misalignments": [
    {{
      "pattern_id": "cp_01",
      "pattern_name": "Arc without plot pressure",
      "category": "character_plot",
      "severity": "critical|moderate|minor",
      "scenes": ["scene IDs involved"],
      "characters": ["character IDs involved"],
      "description": "What's misaligned and why",
      "suggestion": "How it might be addressed"
    }}
  ],
  "summary": "2-3 sentence overall assessment"
}}"""


def run_integration_analysis(manuscript_data: dict,
                             scene_limit: int = 50) -> dict:
    """Run cross-dimensional analysis on a manuscript."""
    outline = manuscript_data.get("outline", {})
    continuity = manuscript_data.get("continuity", {})

    if not outline:
        return {"error": "No outline data found. Run outline_clerk.py build first."}

    # Build compact data for the prompt
    scenes = _compact_scenes(outline, limit=scene_limit)
    arcs = _compact_arcs(outline)
    seeds = _compact_seeds(outline)

    threads = outline.get("plot_threads", {})
    thread_items = list(threads.values()) if isinstance(threads, dict) else threads
    thread_summary = "\n".join(
        f"  - {t.get('name', '?')}: {t.get('summary', '')[:100]}"
        for t in thread_items[:30]
    )

    themes = outline.get("themes", {})
    theme_items = list(themes.values()) if isinstance(themes, dict) else themes
    theme_summary = "\n".join(
        f"  - {t.get('name', '?')}: {t.get('summary', '')[:100]}"
        for t in theme_items[:20]
    )

    # Continuity context
    cont_text = ""
    if continuity:
        char_count = len(continuity.get("characters", {}))
        fact_count = len(continuity.get("established_facts", []))
        cont_text = f"\n### Continuity Inventory\n{char_count} characters, {fact_count} established facts tracked."

    # Pattern descriptions
    patterns = get_phase1_patterns()
    pattern_text = "\n".join(
        f"  [{p['id']}] {p['name']} ({p['category']}): {p['description']}"
        for p in patterns
    )

    prompt = ANALYSIS_PROMPT.format(
        arc_count=len(arcs),
        arcs_text=json.dumps(arcs, indent=2)[:3000],
        scene_count=len(list(outline.get("scenes", {}).values()) if isinstance(outline.get("scenes"), dict) else outline.get("scenes", [])),
        shown_scenes=len(scenes),
        scenes_text=json.dumps(scenes, indent=2)[:6000],
        seeds_text=json.dumps(seeds, indent=2)[:2000],
        thread_count=len(thread_items),
        threads_text=thread_summary,
        theme_count=len(theme_items),
        themes_text=theme_summary,
        continuity_text=cont_text,
        patterns_text=pattern_text,
    )

    raw = call_llm(prompt, max_tokens=16000)
    if not raw:
        return {"error": "LLM call failed."}

    parsed = parse_json_fence(raw)
    return parsed if parsed else {"error": "Could not parse LLM response.", "raw": raw[:500]}


# ─── Report Generation ───────────────────────────────────────────────

def generate_integration_report(analysis: dict, manuscript_id: str) -> str:
    """Generate a Markdown integration report from the analysis results."""
    lines = [
        f"# Cross-Dimensional Integration Report",
        f"## Manuscript: {manuscript_id}",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]

    # Summary
    if analysis.get("summary"):
        lines.append("## Summary")
        lines.append("")
        lines.append(analysis["summary"])
        lines.append("")

    # Strengths (positive-first)
    strengths = analysis.get("strengths", [])
    if strengths:
        lines.append("## Cross-Dimensional Strengths")
        lines.append("")
        for s in strengths:
            dims = ", ".join(s.get("dimensions", []))
            scenes = ", ".join(s.get("scenes", []))
            lines.append(f"**[{dims}]** {s['description']}")
            if scenes:
                lines.append(f"  Scenes: {scenes}")
            lines.append("")

    # Misalignments by category
    misalignments = analysis.get("misalignments", [])
    if misalignments:
        lines.append("## Cross-Dimensional Misalignments")
        lines.append("")

        # Group by category
        by_category = {}
        for m in misalignments:
            cat = m.get("category", "unknown")
            by_category.setdefault(cat, []).append(m)

        for cat, items in by_category.items():
            cat_label = CATEGORIES.get(cat, cat)
            lines.append(f"### {cat_label}")
            lines.append("")
            for m in items:
                severity = m.get("severity", "?")
                marker = {"critical": "!!!", "moderate": "!!", "minor": "!"}.get(severity, "?")
                scenes = ", ".join(m.get("scenes", []))
                chars = ", ".join(m.get("characters", []))
                lines.append(f"**{marker} {m.get('pattern_name', '?')}** ({severity})")
                lines.append(f"  {m.get('description', '')}")
                if scenes:
                    lines.append(f"  Scenes: {scenes}")
                if chars:
                    lines.append(f"  Characters: {chars}")
                if m.get("suggestion"):
                    lines.append(f"  *Suggestion: {m['suggestion']}*")
                lines.append("")

    # Statistics
    lines.append("## Analysis Statistics")
    lines.append("")
    lines.append(f"- Strengths identified: {len(strengths)}")
    lines.append(f"- Misalignments found: {len(misalignments)}")
    critical = sum(1 for m in misalignments if m.get("severity") == "critical")
    moderate = sum(1 for m in misalignments if m.get("severity") == "moderate")
    minor = sum(1 for m in misalignments if m.get("severity") == "minor")
    lines.append(f"  - Critical: {critical}")
    lines.append(f"  - Moderate: {moderate}")
    lines.append(f"  - Minor: {minor}")
    lines.append(f"- Patterns checked: {len(get_phase1_patterns())}")
    lines.append("")

    return "\n".join(lines)


# ─── Scene-Level Annotations ─────────────────────────────────────────

def generate_scene_annotations(analysis: dict) -> list[dict]:
    """Generate scene-level annotations from the analysis results.

    Returns a list of annotations that can be consumed by the
    Outline Clerk or Annotation Clerk.
    """
    annotations = []
    for m in analysis.get("misalignments", []):
        for scene_id in m.get("scenes", []):
            annotations.append({
                "scene_id": scene_id,
                "pattern_id": m.get("pattern_id"),
                "pattern_name": m.get("pattern_name"),
                "category": m.get("category"),
                "severity": m.get("severity"),
                "description": m.get("description"),
                "suggestion": m.get("suggestion"),
            })
    # Sort by scene_id for outline ordering
    annotations.sort(key=lambda a: a["scene_id"])
    return annotations
