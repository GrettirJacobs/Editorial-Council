"""Plot Integrity engine — foreshadowing ledger, subplot weaving, causality chains.

Three core functions:
1. Seed Audit — orphaned setups, unearned payoffs, proportionality assessment
2. Subplot Weaving — thread health, convergence analysis, failure mode detection
3. Causality Chain — DAG validation, coincidence detection, motivation depth

Reads from: Outline Clerk (seeds, threads, scenes), Continuity Clerk (facts, timeline).
"""
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from llm_backends import call_llm, parse_json_fence, load_api_keys

load_api_keys()

MANUSCRIPTS_DIR = os.environ.get("MANUSCRIPTS_ROOT") or os.path.expanduser("manuscripts")


# ─── Seed Promise/Texture Boundary ────────────────────────────────────
# A planted-and-unpaid seed is only a real Chekhov's-gun violation when the
# seed makes a *narrative promise* the reader is owed. Seeds that merely add
# *texture* (atmospheric foreshadowing, callbacks) need not pay off — counting
# them as orphans is the Middlemarch 134/382 false-alarm noise.
#
# the user's decision (the contested boundary): foreshadowing = TEXTURE.
# The single intended knob is whether "foreshadowing" sits in
# NARRATIVE_PROMISE_TYPES or TEXTURE_TYPES — flip that one string to revisit.
NARRATIVE_PROMISE_TYPES = {"chekhov_gun", "setup_payoff"}
TEXTURE_TYPES = {"foreshadowing", "callback"}


# ─── Data Loading ─────────────────────────────────────────────────────

def load_data(manuscript_id: str) -> dict:
    base = os.path.join(MANUSCRIPTS_DIR, manuscript_id)
    data = {"manuscript_id": manuscript_id}
    outline_path = os.path.join(base, "outline", "outline.json")
    if os.path.exists(outline_path):
        with open(outline_path) as f:
            data["outline"] = json.load(f)
    cont_path = os.path.join(base, "continuity", "inventory.json")
    if os.path.exists(cont_path):
        with open(cont_path) as f:
            data["continuity"] = json.load(f)
    return data


def _chapter_number(chapter_id: str) -> int:
    """Extract chapter number from IDs like 'ch_01' or 'sc_03_01'."""
    parts = chapter_id.replace("ch_", "").replace("sc_", "").split("_")
    try:
        return int(parts[0])
    except (ValueError, IndexError):
        return 0


# ═══════════════════════════════════════════════════════════════════════
# 1. SEED AUDIT — Foreshadowing Ledger
# ═══════════════════════════════════════════════════════════════════════

def audit_seeds(outline: dict) -> dict:
    """Audit all seeds for orphaned setups, unearned payoffs, and proportionality."""
    seeds = outline.get("seeds", {})
    items = list(seeds.values()) if isinstance(seeds, dict) else seeds
    seed_keys = list(seeds.keys()) if isinstance(seeds, dict) else [f"seed_{i}" for i in range(len(items))]

    chapters = outline.get("chapters", {})
    chapter_word_counts = {}
    if isinstance(chapters, dict):
        for cid, ch in chapters.items():
            chapter_word_counts[cid] = ch.get("word_count", 0)

    results = {
        "total_seeds": len(items),
        "orphaned_setups": [],   # headline orphans: narrative-promise types ONLY
        "texture_setups": [],    # planted-unpaid texture (foreshadowing/callback) — minor
        "red_herrings": [],      # planted-unpaid red_herrings — excluded by design
        "unearned_payoffs": [],
        "proportionality_flags": [],
        "healthy_seeds": 0,
        "by_type": defaultdict(int),
    }

    for key, seed in zip(seed_keys, items):
        planted = seed.get("planted")
        paid = seed.get("paid")
        seed_type = seed.get("type", "unknown")
        description = seed.get("description", "")[:200]
        results["by_type"][seed_type] += 1

        if planted and not paid:
            entry = {
                "seed_id": key,
                "description": description,
                "planted_in": planted,
                "planted_chapter": _chapter_number(planted),
                "type": seed_type,
            }
            if seed_type == "red_herring":
                # Red herrings are *meant* to go unpaid — not an integrity defect.
                results["red_herrings"].append(entry)
            elif seed_type in NARRATIVE_PROMISE_TYPES:
                # Orphaned setup — real Chekhov's-gun violation; the headline figure.
                entry["severity"] = "critical" if seed_type == "chekhov_gun" else "moderate"
                results["orphaned_setups"].append(entry)
            else:
                # Texture (foreshadowing/callback + any out-of-vocab type): the
                # reader is not owed a payoff, so this is a minor mention, never
                # part of the headline orphan count.
                entry["severity"] = "minor"
                results["texture_setups"].append(entry)

        elif paid and not planted:
            # Unearned payoff — resolution without setup
            results["unearned_payoffs"].append({
                "seed_id": key,
                "description": description,
                "paid_in": paid,
                "paid_chapter": _chapter_number(paid),
                "type": seed_type,
                "severity": "critical",
            })

        elif planted and paid:
            # Both exist — check proportionality
            results["healthy_seeds"] += 1
            plant_ch = _chapter_number(planted)
            pay_ch = _chapter_number(paid)
            span = abs(pay_ch - plant_ch)

            # Proportionality heuristics
            if span == 0:
                # Setup and payoff in same chapter — may be too close
                results["proportionality_flags"].append({
                    "seed_id": key,
                    "description": description,
                    "planted_in": planted,
                    "paid_in": paid,
                    "span_chapters": span,
                    "issue": "Setup and payoff in same chapter — payoff may feel rushed if the setup has narrative weight",
                    "severity": "minor",
                })
            elif span > 50:
                # Very long-range — reader may have forgotten
                results["proportionality_flags"].append({
                    "seed_id": key,
                    "description": description,
                    "planted_in": planted,
                    "paid_in": paid,
                    "span_chapters": span,
                    "issue": f"Setup spans {span} chapters before payoff — reader may need reminder",
                    "severity": "minor",
                })
        else:
            # Neither planted nor paid — metadata only
            pass

    results["by_type"] = dict(results["by_type"])
    return results


# ═══════════════════════════════════════════════════════════════════════
# 2. SUBPLOT WEAVING — Thread Health Analysis
# ═══════════════════════════════════════════════════════════════════════

THREAD_HEALTH_PROMPT = """You are a narrative structure analyst. Evaluate the health of these plot threads from a novel outline.

For each thread, assess:
1. Does it have a clear beginning, complication, and resolution?
2. Does it converge with the main plot, or remain parallel?
3. Is it tangential (doesn't affect the main story)?
4. Is it dangling (started but never resolved)?

## Plot Threads ({thread_count})
{threads_text}

## Scene Distribution
{distribution_text}

Respond in JSON:
{{
  "thread_assessments": [
    {{
      "thread_id": "...",
      "thread_name": "...",
      "status": "healthy|dangling|tangential|parasitic|underdeveloped",
      "has_beginning": true|false,
      "has_complication": true|false,
      "has_resolution": true|false,
      "converges_with_main": true|false,
      "scene_count": N,
      "severity": "critical|moderate|minor",
      "assessment": "brief explanation"
    }}
  ],
  "thread_density": {{
    "overloaded_sections": ["chapters where too many threads are active"],
    "thin_sections": ["chapters with too few active threads"]
  }},
  "summary": "overall subplot health assessment"
}}"""


def analyze_subplot_weaving(outline: dict) -> dict:
    """Analyze plot thread health, convergence, and weaving patterns."""
    threads = outline.get("plot_threads", {})
    scenes = outline.get("scenes", {})
    thread_items = list(threads.items()) if isinstance(threads, dict) else [(f"t_{i}", t) for i, t in enumerate(threads)]
    scene_items = list(scenes.items()) if isinstance(scenes, dict) else [(f"s_{i}", s) for i, s in enumerate(scenes)]

    # Build thread-to-scene mapping
    thread_scenes = defaultdict(list)
    for sid, scene in scene_items:
        for tid in scene.get("plot_threads", []):
            thread_scenes[tid].append({
                "scene_id": sid,
                "chapter": scene.get("chapter", "?"),
            })

    # Build chapter-to-thread density
    chapter_threads = defaultdict(set)
    for sid, scene in scene_items:
        ch = scene.get("chapter", "?")
        for tid in scene.get("plot_threads", []):
            chapter_threads[ch].add(tid)

    # Deterministic analysis
    deterministic = {
        "total_threads": len(thread_items),
        "thread_scene_counts": {},
        "single_scene_threads": [],
        "dormant_threads": [],
    }

    for tid, thread in thread_items:
        scene_count = len(thread_scenes.get(tid, []))
        deterministic["thread_scene_counts"][tid] = scene_count
        if scene_count <= 1:
            deterministic["single_scene_threads"].append({
                "thread_id": tid,
                "name": thread.get("name", "?"),
                "scene_count": scene_count,
            })

        # Check for dormancy — thread active in early chapters but absent later
        if scene_count >= 3:
            chapters = sorted(set(
                _chapter_number(s["chapter"]) for s in thread_scenes.get(tid, [])
            ))
            if chapters:
                last_active = max(chapters)
                total_chapters = len(outline.get("chapters", {}))
                if total_chapters > 0 and last_active < total_chapters * 0.6:
                    deterministic["dormant_threads"].append({
                        "thread_id": tid,
                        "name": thread.get("name", "?"),
                        "last_active_chapter": last_active,
                        "total_chapters": total_chapters,
                    })

    # LLM analysis for qualitative assessment — only multi-scene threads
    multi_scene = [
        (tid, t) for tid, t in thread_items
        if len(thread_scenes.get(tid, [])) >= 2
    ]
    threads_text = "\n".join(
        f"  [{tid}] {t.get('name', '?')} (type: {t.get('type', '?')}): "
        f"{t.get('summary', '')[:100]} — appears in {len(thread_scenes.get(tid, []))} scenes"
        for tid, t in multi_scene[:25]
    )

    # Thread density by chapter
    density_lines = []
    for ch in sorted(chapter_threads.keys(), key=_chapter_number):
        count = len(chapter_threads[ch])
        density_lines.append(f"  {ch}: {count} active threads")

    prompt = THREAD_HEALTH_PROMPT.format(
        thread_count=len(thread_items),
        threads_text=threads_text,
        distribution_text="\n".join(density_lines[:30]),
    )

    raw = call_llm(prompt, max_tokens=16000)
    llm_analysis = parse_json_fence(raw) if raw else {}

    return {
        "deterministic": deterministic,
        "llm_analysis": llm_analysis,
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. CAUSALITY CHAIN — Validation and Coincidence Detection
# ═══════════════════════════════════════════════════════════════════════

CAUSALITY_PROMPT = """You are a narrative causality analyst. Examine these plot-critical scenes and assess whether each pivot point is causally justified.

For each major scene, determine:
1. Is this event caused by a prior character decision (earned) or by coincidence (convenient)?
2. How many character decisions trace backward to justify this event? (motivation depth)
3. Does the character have sufficient information and motivation to act this way?
4. Is this early-plot (coincidence acceptable) or late-plot (coincidence problematic)?

## Scenes (showing high-tension and thread-critical scenes)
{scenes_text}

## Established Facts
{facts_text}

Respond in JSON:
{{
  "causal_assessments": [
    {{
      "scene_id": "...",
      "chapter": "...",
      "event": "brief description of the pivotal event",
      "causal_status": "earned|coincidental|partially_earned",
      "motivation_depth": 1-5,
      "position_in_manuscript": "early|middle|late",
      "severity": "critical|moderate|minor|acceptable",
      "reasoning": "why this assessment",
      "suggestion": "how to strengthen causality if needed"
    }}
  ],
  "information_asymmetry_violations": [
    {{
      "scene_id": "...",
      "character": "...",
      "issue": "character acts on unknown information or ignores known information",
      "severity": "critical|moderate"
    }}
  ],
  "summary": "overall causality health"
}}"""


# Scenes per causality LLM call — keeps each prompt the original ~12-scene size.
_CAUSALITY_WINDOW = 12


def _select_pivotal_scenes(scene_items: list) -> list:
    """High-tension / multi-thread / seed-paying scenes; if too few are flagged,
    fall back to an evenly-spaced sample so short or low-signal works still get a
    causality pass."""
    pivotal = []
    for sid, scene in scene_items:
        tension = scene.get("tension", "")
        threads = scene.get("plot_threads", [])
        seeds_paid = scene.get("seeds_paid", [])
        if tension in ("climax", "crisis", "peak", "turning") or \
           len(threads) >= 3 or len(seeds_paid) >= 1:
            pivotal.append((sid, scene))
    if len(pivotal) < 10:
        step = max(1, len(scene_items) // 15)
        pivotal = scene_items[::step]
    return pivotal


def _chunk(seq: list, size: int) -> list:
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def _format_scenes(window: list) -> str:
    return "\n".join(
        f"  [{sid}] Ch.{s.get('chapter', '?')} — tension: {s.get('tension', '?')}, "
        f"characters: {s.get('characters_present', [])[:3]}\n"
        f"    Summary: {s.get('summary', '')[:150]}"
        for sid, s in window
    )


def validate_causality(outline: dict, continuity: dict = None) -> dict:
    """Validate causal chains, detect coincidences, check information asymmetry. (Gemini-audit ``plot_12scene`` → A11 long-narrative). The causality
    LLM used to see only the FIRST 12 pivotal scenes in *document order*
    (``pivotal_scenes[:12]``): on book-length works (War & Peace, Les Misérables,
    the Dumas saga) the late acts were never analyzed, the deterministic
    late-coincidence detector — which reads only the returned assessments — was
    structurally blind to them, and ``scenes_analyzed`` over-reported coverage.
    Now we WINDOW over ALL pivotal scenes (``_CAUSALITY_WINDOW`` per call) and
    merge the assessments, so coverage is exhaustive. ``CAUSALITY_MAX_WINDOWS``
    (default 0 = unlimited) is a cost safety-valve; any truncation is LOGGED to
    stderr (never silent) and recorded in the result."""
    scenes = outline.get("scenes", {})
    scene_items = list(scenes.items()) if isinstance(scenes, dict) else [(f"s_{i}", s) for i, s in enumerate(scenes)]

    pivotal_scenes = _select_pivotal_scenes(scene_items)
    windows = _chunk(pivotal_scenes, _CAUSALITY_WINDOW)

    try:
        max_windows = int(os.environ.get("CAUSALITY_MAX_WINDOWS", "0"))
    except ValueError:
        print("  [causality] WARNING: CAUSALITY_MAX_WINDOWS is not an integer; "
              "treating as 0 (unlimited).", file=sys.stderr)
        max_windows = 0
    truncated = 0
    if max_windows > 0 and len(windows) > max_windows:
        dropped = sum(len(w) for w in windows[max_windows:])
        truncated = len(windows) - max_windows
        print(f"  [causality] WARNING: {len(pivotal_scenes)} pivotal scenes "
              f"({len(windows)} windows) exceeds CAUSALITY_MAX_WINDOWS="
              f"{max_windows}; analyzing the first {max_windows}, dropping "
              f"{dropped} scenes.", file=sys.stderr)
        windows = windows[:max_windows]
    # Cost visibility (§10 / A14 cost-axis): each window is one paid LLM call, so
    # log the per-run fan-out even on the default unlimited path (was always 1).
    if windows:
        print(f"  [causality] {len(pivotal_scenes)} pivotal scenes → "
              f"{len(windows)} window(s) → {len(windows)} causality LLM call(s).",
              file=sys.stderr)

    # Continuity facts for information-asymmetry checking (shared across windows)
    facts_text = "(no continuity data available)"
    if continuity:
        facts = continuity.get("established_facts", [])
        facts_text = "\n".join(
            f"  - {f.get('fact', '?')} (ch.{f.get('source_chapter', '?')})"
            for f in facts[:15]
        )

    causal_assessments: list = []
    asym_violations: list = []
    summaries: list = []
    analyzed = 0
    for window in windows:
        if not window:
            continue
        prompt = CAUSALITY_PROMPT.format(
            scenes_text=_format_scenes(window),
            facts_text=facts_text,
        )
        raw = call_llm(prompt, max_tokens=16000)
        analyzed += len(window)
        parsed = parse_json_fence(raw) if raw else None
        if parsed is None:
            continue
        causal_assessments.extend(parsed.get("causal_assessments", []))
        asym_violations.extend(parsed.get("information_asymmetry_violations", []))
        if parsed.get("summary"):
            summaries.append(parsed["summary"])

    result = {
        "causal_assessments": causal_assessments,
        "information_asymmetry_violations": asym_violations,
        "summary": " ".join(summaries) if summaries
                   else "LLM analysis unavailable (timeout).",
    }

    # Deterministic late-plot coincidence check — now over the FULL merged set
    total_scenes = len(scene_items)
    late_coincidences = [
        a for a in causal_assessments
        if a.get("causal_status") == "coincidental"
        and a.get("position_in_manuscript") == "late"
    ]

    result["late_plot_coincidences"] = late_coincidences
    result["scenes_analyzed"] = analyzed          # ACTUAL scenes sent (honest; was the over-reported pivotal count)
    result["pivotal_scenes"] = len(pivotal_scenes)
    result["causality_windows"] = len(windows)
    result["total_scenes"] = total_scenes
    if truncated:
        result["causality_windows_truncated"] = truncated

    return result


# ═══════════════════════════════════════════════════════════════════════
# FULL INTEGRITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════

def run_full_integrity_analysis(manuscript_id: str) -> dict:
    """Run all three integrity checks on a manuscript."""
    data = load_data(manuscript_id)
    outline = data.get("outline")
    continuity = data.get("continuity")

    if not outline:
        return {"error": "No outline data found."}

    print("  [1/3] Auditing seeds (foreshadowing ledger)...")
    seed_results = audit_seeds(outline)

    print("  [2/3] Analyzing subplot weaving...")
    subplot_results = analyze_subplot_weaving(outline)

    print("  [3/3] Validating causality chains...")
    causality_results = validate_causality(outline, continuity)

    return {
        "manuscript_id": manuscript_id,
        "seed_audit": seed_results,
        "subplot_weaving": subplot_results,
        "causality": causality_results,
    }


# ═══════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ═══════════════════════════════════════════════════════════════════════

def generate_integrity_report(results: dict) -> str:
    """Generate Markdown integrity report."""
    mid = results.get("manuscript_id", "?")
    lines = [
        f"# Plot Integrity Report",
        f"## Manuscript: {mid}",
        "",
    ]

    # ── Seed Audit ──
    sa = results.get("seed_audit", {})
    lines.append("## 1. Foreshadowing Ledger (Seed Audit)")
    lines.append("")
    promise_orphans = len(sa.get("orphaned_setups", []))
    texture_mentions = len(sa.get("texture_setups", []))
    lines.append(f"- Total seeds: {sa.get('total_seeds', 0)}")
    lines.append(f"- Healthy (planted + paid): {sa.get('healthy_seeds', 0)}")
    lines.append(f"- Orphaned setups: {promise_orphans} promise-orphans, "
                 f"{texture_mentions} texture-mentions")
    lines.append(f"- Unearned payoffs: {len(sa.get('unearned_payoffs', []))}")
    lines.append(f"- Proportionality flags: {len(sa.get('proportionality_flags', []))}")
    lines.append("")

    orphaned = sa.get("orphaned_setups", [])
    if orphaned:
        critical = [o for o in orphaned if o["severity"] == "critical"]
        moderate = [o for o in orphaned if o["severity"] == "moderate"]
        if critical:
            lines.append(f"### Critical Orphaned Setups ({len(critical)} Chekhov's-gun promises with no payoff)")
            for o in critical[:10]:
                lines.append(f"- **{o['seed_id']}** (planted in {o['planted_in']}): {o['description']}")
            lines.append("")
        if moderate:
            lines.append(f"### Moderate Orphaned Setups ({len(moderate)})")
            for o in moderate[:10]:
                lines.append(f"- {o['seed_id']} (planted in {o['planted_in']}): {o['description'][:120]}")
            lines.append("")

    unearned = sa.get("unearned_payoffs", [])
    if unearned:
        lines.append(f"### Unearned Payoffs ({len(unearned)})")
        for u in unearned[:10]:
            lines.append(f"- **{u['seed_id']}** (paid in {u['paid_in']}): {u['description']}")
        lines.append("")

    # ── Subplot Weaving ──
    sw = results.get("subplot_weaving", {})
    det = sw.get("deterministic", {})
    llm = sw.get("llm_analysis") or {}
    lines.append("## 2. Subplot Weaving")
    lines.append("")
    lines.append(f"- Total threads: {det.get('total_threads', 0)}")
    lines.append(f"- Single-scene threads: {len(det.get('single_scene_threads', []))}")
    lines.append(f"- Dormant threads: {len(det.get('dormant_threads', []))}")
    lines.append("")

    if det.get("single_scene_threads"):
        lines.append("### Single-Scene Threads (underdeveloped)")
        for t in det["single_scene_threads"][:10]:
            lines.append(f"- {t['name']} ({t['thread_id']}): only {t['scene_count']} scene(s)")
        lines.append("")

    if det.get("dormant_threads"):
        lines.append("### Dormant Threads (active early, absent later)")
        for t in det["dormant_threads"][:10]:
            lines.append(f"- {t['name']}: last active in chapter {t['last_active_chapter']} "
                         f"of {t['total_chapters']}")
        lines.append("")

    if llm.get("summary"):
        lines.append(f"### Assessment")
        lines.append(llm["summary"])
        lines.append("")

    # ── Causality ──
    ca = results.get("causality", {})
    lines.append("## 3. Causality Chain Validation")
    lines.append("")
    lines.append(f"- Scenes analyzed: {ca.get('scenes_analyzed', 0)} of {ca.get('total_scenes', 0)}")

    assessments = ca.get("causal_assessments", [])
    coincidental = [a for a in assessments if a.get("causal_status") == "coincidental"]
    partially = [a for a in assessments if a.get("causal_status") == "partially_earned"]
    lines.append(f"- Fully earned: {len(assessments) - len(coincidental) - len(partially)}")
    lines.append(f"- Partially earned: {len(partially)}")
    lines.append(f"- Coincidental: {len(coincidental)}")
    lines.append("")

    late = ca.get("late_plot_coincidences", [])
    if late:
        lines.append(f"### Late-Plot Coincidences ({len(late)}) — HIGH PRIORITY")
        for a in late:
            lines.append(f"- **{a.get('scene_id', '?')}** (Ch.{a.get('chapter', '?')}): {a.get('event', '')}")
            lines.append(f"  {a.get('reasoning', '')}")
            if a.get("suggestion"):
                lines.append(f"  *Suggestion: {a['suggestion']}*")
        lines.append("")

    violations = ca.get("information_asymmetry_violations", [])
    if violations:
        lines.append(f"### Information Asymmetry Violations ({len(violations)})")
        for v in violations:
            lines.append(f"- **{v.get('scene_id', '?')}**: {v.get('character', '?')} — {v.get('issue', '')}")
        lines.append("")

    if ca.get("summary"):
        lines.append(f"### Assessment")
        lines.append(ca["summary"])
        lines.append("")

    return "\n".join(lines)
