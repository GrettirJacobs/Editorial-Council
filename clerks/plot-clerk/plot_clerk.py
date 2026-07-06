#!/usr/bin/env python3
"""Plot Clerk — Orchestrator for the council's literary analysis pipeline.

Subcommands:
    query       Direct knowledge base lookup
    detect      Identify plot structure in an existing manuscript
    stats       Knowledge base statistics

Future subcommands (not yet implemented):
    plan        Generative plot development
    evolve      Track plot changes during writing
    analyze     Evaluate plot execution quality

Usage:
    python3 plot_clerk.py query frameworks
    python3 plot_clerk.py query framework "Hero's Journey (Campbell/Vogler)"
    python3 plot_clerk.py query devices [--category setup_payoff]
    python3 plot_clerk.py query archetypes [--source Booker]
    python3 plot_clerk.py query genres
    python3 plot_clerk.py query genre "Epic Fantasy"
    python3 plot_clerk.py query archetype "Tragedy"
    python3 plot_clerk.py query propp
    python3 plot_clerk.py query polti
    python3 plot_clerk.py query search revenge betrayal
    python3 plot_clerk.py detect <manuscript_id> [--model deepseek]
    python3 plot_clerk.py stats
"""
import argparse
import json
import os
import sys
import textwrap

# Add parent for shared imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import knowledge_base as kb
from shared.dsc_client import (
    call_dsc_commentary, add_dsc_cli_args, parse_dsc_directive,
    format_commentary_block,
)

MANUSCRIPTS_DIR = os.environ.get("MANUSCRIPTS_ROOT") or os.path.expanduser("manuscripts")


# ─── Formatting helpers ──────────────────────────────────────────────

def wrap(text, indent=4, width=80):
    prefix = " " * indent
    return textwrap.fill(text, width=width, initial_indent=prefix, subsequent_indent=prefix)


def print_header(text):
    print(f"\n{'─' * 60}")
    print(f"  {text}")
    print(f"{'─' * 60}")


# ─── Query subcommand ────────────────────────────────────────────────

def cmd_query(args, driver):
    target = args.query_target

    if target == "frameworks":
        frameworks = kb.list_frameworks(driver)
        print_header("Plot Frameworks")
        for f in frameworks:
            year = f"({f['year']})" if f["year"] else ""
            print(f"\n  [{f['tradition']}] {f['name']} {year}")
            print(f"    Author: {f['author']}")
            print(f"    Stages: {f['stages']}")
            print(wrap(f['description']))

    elif target == "framework":
        if not args.name:
            print("Error: --name required for framework query", file=sys.stderr)
            sys.exit(1)
        stages = kb.get_framework_stages(driver, args.name)
        if not stages:
            print(f"Framework '{args.name}' not found.", file=sys.stderr)
            sys.exit(1)
        print_header(f"Framework: {args.name}")
        for st in stages:
            pos = ""
            if st["position_start"] is not None:
                pos = f" [{st['position_start']:.0%}"
                if st["position_end"] is not None and st["position_end"] != st["position_start"]:
                    pos += f"–{st['position_end']:.0%}"
                pos += "]"
            print(f"\n  {st['name']}{pos}")
            print(wrap(st["description"]))

    elif target == "devices":
        devices = kb.list_devices(driver, category=args.category)
        print_header("Plot Devices" + (f" ({args.category})" if args.category else ""))
        current_cat = None
        for d in devices:
            if d["category"] != current_cat:
                current_cat = d["category"]
                print(f"\n  ── {current_cat.upper()} ──")
            print(f"\n  {d['name']}")
            print(wrap(d["definition"]))
            if d["examples"]:
                for ex in d["examples"]:
                    print(wrap(f"Example: {ex}", indent=6))

    elif target == "archetypes":
        archetypes = kb.list_archetypes(driver, source=args.source)
        print_header("Plot Archetypes" + (f" ({args.source})" if args.source else ""))
        current_src = None
        for a in archetypes:
            if a["source"] != current_src:
                current_src = a["source"]
                print(f"\n  ── {current_src} ──")
            print(f"\n  {a['name']}  (arc: {a['arc']})")
            print(wrap(a["description"]))

    elif target == "archetype":
        if not args.name:
            print("Error: --name required for archetype query", file=sys.stderr)
            sys.exit(1)
        profile = kb.get_archetype_profile(driver, args.name)
        if not profile:
            print(f"Archetype '{args.name}' not found.", file=sys.stderr)
            sys.exit(1)
        print_header(f"Archetype: {profile['name']}")
        print(f"  Source: {profile['source']}")
        print(f"  Emotional arc: {profile['arc']}")
        print(wrap(profile["description"]))
        if profile["frameworks"]:
            print("\n  Framework mappings:")
            for m in profile["frameworks"]:
                print(f"    {m['framework']} ({m['strength']})")
        if profile["devices"]:
            print("\n  Typical devices:")
            for d in profile["devices"]:
                print(f"    {d['device']} ({d['frequency']})")

    elif target == "genres":
        genres = kb.list_genres(driver)
        print_header("Genres")
        for g in genres:
            print(f"\n  {g['name']}")
            print(wrap(g["description"]))
            print(wrap(f"Reader contract: {g['reader_contract']}", indent=6))

    elif target == "genre":
        if not args.name:
            print("Error: --name required for genre query", file=sys.stderr)
            sys.exit(1)
        profile = kb.get_genre_profile(driver, args.name)
        if not profile:
            print(f"Genre '{args.name}' not found.", file=sys.stderr)
            sys.exit(1)
        print_header(f"Genre: {profile['name']}")
        print(wrap(profile["description"]))
        print(f"\n  Reader contract:")
        print(wrap(profile["reader_contract"], indent=6))
        print(f"\n  Structural norms:")
        print(wrap(profile["structural_norms"], indent=6))
        if profile["frameworks"]:
            print(f"\n  Conventional frameworks:")
            for f in profile["frameworks"]:
                print(f"    {f['framework']} ({f['fit']})")
        if profile["devices"]:
            print(f"\n  Expected devices:")
            for d in profile["devices"]:
                print(f"    {d['device']} ({d['obligation']})")
                print(wrap(d["definition"], indent=8))

    elif target == "propp":
        functions = kb.get_propp_functions(driver)
        print_header("Propp's 31 Narrative Functions")
        for f in functions:
            print(f"\n  {f['number']:2d}. {f['name']} ({f['symbol']})  — role: {f['role']}")
            print(wrap(f["description"]))

    elif target == "polti":
        situations = kb.get_polti_situations(driver)
        print_header("Polti's 36 Dramatic Situations")
        for p in situations:
            elements = ", ".join(p["elements"]) if p["elements"] else ""
            print(f"\n  {p['number']:2d}. {p['name']}")
            print(wrap(p["description"]))
            if elements:
                print(wrap(f"Elements: {elements}", indent=6))

    elif target == "search":
        # Collect all positional args as keywords (name + keywords)
        all_keywords = []
        if args.name:
            all_keywords.append(args.name)
        if args.keywords:
            all_keywords.extend(args.keywords)
        if not all_keywords:
            print("Error: provide search keywords", file=sys.stderr)
            sys.exit(1)
        results = kb.search_by_theme(driver, all_keywords)
        print_header(f"Search: {' '.join(args.keywords)}")
        if not results:
            print("  No results found.")
        else:
            for r in results:
                print(f"\n  [{r['type']}] {r['name']}")
                if r.get("description"):
                    print(wrap(r["description"]))

    else:
        print(f"Unknown query target: {target}", file=sys.stderr)
        print("Valid targets: frameworks, framework, devices, archetypes, archetype,", file=sys.stderr)
        print("               genres, genre, propp, polti, search", file=sys.stderr)
        sys.exit(1)


# ─── Detect subcommand ───────────────────────────────────────────────

def _compact_outline(outline):
    """Build a compact summary from a full outline for LLM consumption.

    The outline.json uses dicts keyed by ID (e.g. scenes["sc_01_01"]).
    We flatten to lists and cap for context budget.
    """
    compact = {}
    meta = outline.get("metadata", {})
    if meta:
        compact["manuscript_id"] = meta.get("manuscript_id", "?")
        compact["total_chapters"] = meta.get("source_chapters", "?")
        compact["total_scenes"] = meta.get("total_scenes", "?")

    # Chapter POV distribution (L2 #5) — lets the detect LLM see a frame /
    # multi-narrator structure (e.g. Frankenstein's Walton→Victor→Creature)
    # that a flat scene list collapses. Counter over per-chapter `pov`.
    chapters = outline.get("chapters", {})
    ch_items = list(chapters.values()) if isinstance(chapters, dict) else chapters
    pov_dist = {}
    for ch in (ch_items or []):
        if not isinstance(ch, dict):
            continue
        pov = ch.get("pov")
        if pov:
            pov_dist[str(pov)] = pov_dist.get(str(pov), 0) + 1
    if pov_dist:
        compact["chapter_pov_distribution"] = pov_dist

    # Plot threads
    threads = outline.get("plot_threads", {})
    if threads:
        items = list(threads.values()) if isinstance(threads, dict) else threads
        compact["plot_threads"] = [
            {"name": t.get("name", "?"), "chapters": t.get("chapters", []),
             "status": t.get("status", "?")}
            for t in items[:50]
        ]

    # Themes
    themes = outline.get("themes", {})
    if themes:
        items = list(themes.values()) if isinstance(themes, dict) else themes
        compact["themes"] = [
            {"name": t.get("name", "?"), "chapters": t.get("chapters", [])}
            for t in items[:30]
        ]

    # Character arcs
    arcs = outline.get("character_arcs", {})
    if arcs:
        items = list(arcs.values()) if isinstance(arcs, dict) else arcs
        compact["character_arcs"] = [
            {"character": a.get("character", a.get("name", "?")),
             "arc": a.get("arc", a.get("arc_summary", "?")),
             "chapters": a.get("chapters", [])}
            for a in items[:40]
        ]

    # Seeds
    seeds = outline.get("seeds", {})
    if seeds:
        items = list(seeds.values()) if isinstance(seeds, dict) else seeds
        compact["narrative_seeds_count"] = len(items)
        compact["seed_sample"] = [
            {"text": s.get("text", s.get("seed_text", "?")),
             "chapter": s.get("chapter", "?"),
             "type": s.get("type", s.get("seed_type", "?"))}
            for s in items[:20]
        ]

    # Scenes — compact summary
    scenes = outline.get("scenes", {})
    if scenes:
        items = list(scenes.values()) if isinstance(scenes, dict) else scenes
        compact["scene_count"] = len(items)
        compact["scene_summary"] = [
            {"chapter": sc.get("chapter", "?"),
             "title": sc.get("title", sc.get("scene_title", "?")),
             "pov": sc.get("pov", "?"),
             "summary": str(sc.get("summary", sc.get("scene_summary", "?")))[:200]}
            for sc in items[:100]
        ]

    return compact


def _merge_narrative_structure(parsed, manuscript_id):
    """Merge outline/narrative_structure.json into the detection dict (L2 #5).

    Additive — adds a `narrative_structure` key, leaves existing detection keys
    untouched. Graceful: absent/unreadable file → no merge (parsed unchanged).
    """
    ns_file = os.path.join(
        MANUSCRIPTS_DIR, manuscript_id, "outline", "narrative_structure.json")
    if os.path.exists(ns_file):
        try:
            with open(ns_file) as nf:
                parsed["narrative_structure"] = json.load(nf)
        except (OSError, json.JSONDecodeError):
            pass
    return parsed


# ─── Framework label-deletion gate (deterministic post-process) ──────
#
# The detect prompt asks the LLM to return primary="none — resists template
# structure" for works that don't track a beat sheet, to default to low
# confidence, and to avoid anachronistic modern screenwriting labels — but the
# LLM ignores its own instructions. Live: My Ántonia / Moby-Dick returned
# primary="none"(high) alongside Hero's-Journey / Truby secondaries (a primary
# that contradicts its own secondaries), and Dorian Gray (1890 Gothic) drew a
# Dan-Harmon Story-Circle secondary. §7 (deterministic-first): a post-filter on
# the detection dict, applied before write, that the prompt cannot enforce.

# Hard-coded post-1900 screenwriting / modern story-method labels. Matched as
# case-insensitive substrings so the registry-style suffixes already in the data
# ("Truby's 22 Building Blocks (character-driven)", "Dan Harmon's Story Circle")
# are caught. Pre-1900 classical structures (Freytag, Aristotle, Hero's Journey,
# Kishōtenketsu, Three-Act) are deliberately NOT here — they are not anachronisms.
_MODERN_TEMPLATES = (
    "save the cat",
    "story circle",
    "dan harmon",
    "truby",                 # Truby's 22 Building Blocks / Anatomy of Story
    "blake snyder",
    "sequence method",
    "syd field",             # Syd Field paradigm
    "michael hauge",
    "story grid",
    "snowflake method",
)


def _looks_like_none_primary(name):
    """True when the primary framework is the 'no template' verdict.

    Matches the prompt's canonical "none — resists template structure" and the
    looser variants the LLM emits ("none", "resists template", "no template").
    """
    n = (name or "").strip().lower()
    if not n:
        return False
    return (
        n == "none"
        or n.startswith("none")
        or "resists template" in n
        or "no template" in n
        or "no recognizable template" in n
    )


def _is_modern_template(name):
    """True when the framework name is a hard-coded post-1900 screenwriting label."""
    n = (name or "").lower()
    return any(t in n for t in _MODERN_TEMPLATES)


# ─── Rule (3): a high-confidence Tragedy demotes ascent/return secondaries ──
# Ascent/return-shaped frameworks whose defining payoff (the monomyth boon-return,
# the rags→riches ascent, a redemptive rebirth) is structurally incompatible with a
# terminal-descent Tragedy. Mirrors briefing_clerk._REDEMPTIVE_FRAMEWORKS +
# tools/brief_render_validator._REDEMPTIVE_FRAMEWORKS (the render-side journey-descent
# guards), so the producer demote and the render flag agree on the framework class.
# KEEP IN SYNC with those two modules.
_ASCENT_FRAMEWORKS = (
    "hero's journey", "hero’s journey", "monomyth", "story circle",
    "rebirth", "cinderella", "rags to riches", "rags-to-riches",
)
# Tragedy / terminal-descent archetypes (mirrors the render guards' _TRAGEDY_ARCHETYPES).
_TRAGEDY_ARCHETYPES = ("tragedy", "icarus", "into the abyss")


def _is_ascent_framework(name):
    """True when a framework name is an ascent/return structure incompatible with a
    terminal-descent Tragedy. An explicitly 'inverted' ascent framework is itself a
    descent (coherent with the tragedy) and is excluded — the LLM emits '— inverted'
    suffixes (seen live on martin_eden's archetypes)."""
    n = (name or "").lower()
    if "invert" in n:
        return False
    return any(s in n for s in _ASCENT_FRAMEWORKS)


def _has_terminal_tragedy_archetype(parsed):
    """True when a HIGH-confidence Tragedy/Icarus/abyss archetype is present and is
    NOT an inversion. Gated on 'high' (mirrors the era-availability conservatism) so a
    moderate/low Tragedy reading never demotes; an 'inverted' tragedy is an ASCENT
    shape (its boon-return/ascent secondaries are coherent) and is excluded."""
    archetypes = parsed.get("archetypes")
    if not isinstance(archetypes, list):
        return False
    for a in archetypes:
        if not isinstance(a, dict):
            continue
        name = (a.get("name") or "").lower()
        conf = (a.get("confidence") or "").strip().lower()
        if conf == "high" and "invert" not in name and any(
                k in name for k in _TRAGEDY_ARCHETYPES):
            return True
    return False


def _work_era_century(manuscript_id):
    """Best-effort century (int) for the work from the corpus registry.

    Mirrors style_guide_clerk._period_signal: keyed by slug/legacy_slug, fail-soft
    (a missing/garbled registry yields None and never raises). Returns None when
    the era is unavailable — callers must degrade to rule (1) only.
    """
    try:
        from paths import DOCS_ROOT
    except ImportError:
        try:
            from shared.paths import DOCS_ROOT
        except ImportError:
            return None
    try:
        data = json.loads((DOCS_ROOT / "manuscript_corpus_registry.json").read_text())
        for m in data.get("manuscripts", []):
            if manuscript_id in (m.get("slug"), m.get("legacy_slug")):
                raw = m.get("era_century")
                return int(raw) if raw is not None else None
    except Exception:
        return None
    return None


def _apply_framework_gate(parsed, manuscript_id):
    """Deterministic post-filter on a detection dict (mutates + returns it).

    (1) If the primary classification is "none — resists template", DEMOTE every
        secondary framework to confidence 'not applicable' with a gate note — a
        primary of "none" contradicts its own secondaries.
    (2) HARD-DEMOTE modern screenwriting templates to 'not applicable' when the
        work is pre-20th-century (era_century < 20). When the era is unavailable,
        only rule (1) applies (conservative — no era-based demotion).
    (3) DEMOTE ascent/return-shaped secondary frameworks (Hero's Journey / monomyth
        / Story Circle / Rebirth / Cinderella / rags-to-riches) when a HIGH-confidence
        Tragedy archetype is present — a terminal descent is structurally incompatible
        with the monomyth boon-return / rags ascent. Gated on archetype confidence
        'high' and excludes inverted tragedies (an ascent shape). Era-independent (like
        rule 1). This is the PRODUCER-side complement to the render guards
        briefing_clerk._framework_coherence_flag + brief_render_validator's
        journey-descent check, which fire only on a redemptive PRIMARY; rule (3)
        catches a redemptive SECONDARY surviving under a classical primary — the
        crime_and_punishment / martin_eden case (Hero's Journey under a Freytag primary).
    """
    if not isinstance(parsed, dict):
        return parsed
    secondaries = parsed.get("secondary_frameworks")
    if not isinstance(secondaries, list):
        return parsed

    primary = parsed.get("primary_framework") or {}
    primary_is_none = _looks_like_none_primary(primary.get("name"))
    era = _work_era_century(manuscript_id)
    pre_20c = era is not None and era < 20
    high_tragedy = _has_terminal_tragedy_archetype(parsed)

    for sec in secondaries:
        if not isinstance(sec, dict):
            continue
        if primary_is_none:
            sec["confidence"] = "not applicable"
            sec["gate_note"] = (
                "demoted by framework gate: primary classification is "
                "'none — resists template structure', which contradicts naming a "
                "secondary framework"
            )
        elif high_tragedy and _is_ascent_framework(sec.get("name")):
            sec["confidence"] = "not applicable"
            sec["gate_note"] = (
                "demoted by framework gate: an ascent/return-shaped framework "
                "(monomyth boon-return / rags-to-riches ascent) is structurally "
                "incompatible with a high-confidence Tragedy archetype (terminal descent)"
            )
        elif pre_20c and _is_modern_template(sec.get("name")):
            sec["confidence"] = "not applicable"
            sec["gate_note"] = (
                f"demoted by framework gate: modern (post-1900) screenwriting "
                f"template is anachronistic for a {era}th-century work"
            )

    return parsed


def cmd_detect(args, driver):
    """Analyze an existing manuscript's plot structure using the knowledge base."""
    manuscript_id = args.manuscript_id

    # EG-3: graceful Neo4j-absent degradation. The plot knowledge base
    # (frameworks/archetypes/genres) lives in Neo4j; without it there is nothing
    # to match the manuscript against. Rather than crash the pipeline on a
    # stranger/no-keys machine, write a "not_configured" marker so the brief
    # renders an honest note, and exit 0. Mirrors worldbuilding's graph_store
    # marker (559b3f3); brief-side rendering at briefing_clerk.py.
    if driver is None:
        output_dir = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "plot")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "detection.json")
        marker = {
            "graph_store": "not_configured",
            "note": "Plot structure detection skipped — graph store (Neo4j) not "
                    "configured. The plot framework/archetype knowledge base was "
                    "unavailable, so no framework matching was performed.",
        }
        with open(output_file, "w") as f:
            json.dump(marker, f, indent=2)
        print("Neo4j not configured — wrote plot-detection 'not_configured' "
              f"marker to {output_file} (graceful degrade).", file=sys.stderr)
        return 0

    outline_dir = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "outline")
    outline_file = os.path.join(outline_dir, "outline.json")

    dsc_directive = parse_dsc_directive(args)

    if not os.path.exists(outline_file):
        print(f"Error: No outline found at {outline_file}", file=sys.stderr)
        print("Run outline_clerk.py build first.", file=sys.stderr)
        sys.exit(1)

    # Load and compact the outline
    with open(outline_file) as f:
        full_outline = json.load(f)
    context = _compact_outline(full_outline)

    # Gather knowledge base context for the LLM
    frameworks = kb.list_frameworks(driver)
    archetypes = kb.list_archetypes(driver)
    genres = kb.list_genres(driver)

    fw_summary = "\n".join(
        f"- {f['name']} ({f['tradition']}): {f['description']}"
        for f in frameworks
    )
    arch_summary = "\n".join(
        f"- {a['name']} ({a['source']}): {a['description']}"
        for a in archetypes
    )

    # Optional DSC steering: produce observer commentary on a representative
    # chapter, splice as a labeled block before the manuscript outline.
    commentary = None
    if dsc_directive:
        print(f"  DSC steering: {dsc_directive}")
        chapter_idx = getattr(args, "dsc_chapter", 1)
        import glob
        chapters_dir = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "chapters")
        matches = sorted(glob.glob(
            os.path.join(chapters_dir, f"chapter_{chapter_idx:02d}_*")))
        if not matches:
            sys.exit(f"--dsc-chapter {chapter_idx} not found in {chapters_dir}")
        with open(os.path.join(matches[0], "text.txt"), encoding="utf-8") as f:
            chapter_text = f.read()
        print(f"    → DSC /shape_context  axis={dsc_directive['axis']} "
              f"pole={dsc_directive['pole']} scale={dsc_directive['scale']}  "
              f"(commentary from chapter {chapter_idx:02d})")
        commentary = call_dsc_commentary(chapter_text, **dsc_directive)
        if commentary:
            print(f"      ({len(commentary)} chars)")

    commentary_section = ""
    if commentary:
        commentary_section = format_commentary_block(
            commentary,
            framing="## Editorial Commentary (style/angle perspective from "
                    "upstream stylistic analyst on a representative chapter "
                    "— use this to inform what to surface in the "
                    "manuscript-level detection)",
        ) + "\n"

    # Build the detection prompt
    prompt = f"""You are a literary analyst with deep knowledge of plot structure.

Analyze the following manuscript outline and identify:
1. Which plot framework(s) the manuscript most closely follows
2. Which archetype(s) describe the overall narrative pattern
3. Which plot devices are in use (foreshadowing, reversals, etc.)
4. Where the manuscript diverges from conventional structure — and whether this appears intentional or accidental
5. The emotional arc shape (man in hole, rags to riches, tragedy, etc.)

## Available Frameworks
{fw_summary}

## Available Archetypes
{arch_summary}

{commentary_section}## Manuscript Outline
{json.dumps(context, indent=2) if isinstance(context, dict) else context}

## Instructions
- Be specific: cite chapter numbers and scene descriptions when making claims
- Distinguish between intentional subversion and structural gaps
- If the manuscript uses a non-Western or anti-plot structure, recognize it as such
- Report confidence levels for each identification (high/moderate/low)
- A manuscript is NOT required to match any template. If the narrative resists conventional plot frameworks (episodic, slice-of-life, didactic, anti-plot, polyphonic, or simply not built on a recognizable template), set primary_framework.name to "none — resists template structure" and explain why in evidence. Forcing a beat sheet onto a text that does not use one is a worse error than reporting none.
- CONFIDENCE FLOOR: report "high" confidence for a framework ONLY when the manuscript's structure clearly and intentionally tracks that framework's defining beats. If you are mapping a template onto the text after the fact, or the fit requires reinterpreting events to fit named beats, the confidence is "low" (or report "none"). Default to "low" when uncertain — do NOT default to "high". Beware anachronism: do not assign a modern screenwriting template (e.g. Save the Cat) at high confidence to a pre-20th-century work.
- Confidence is PER framework: each secondary framework must carry its own independently-justified confidence reflecting that framework's individual fit, not a single global label copied across entries.

Respond in JSON:
{{
  "primary_framework": {{"name": "... or \\"none — resists template structure\\"", "confidence": "high|moderate|low", "evidence": "..."}},
  "secondary_frameworks": [{{"name": "...", "confidence": "...", "evidence": "..."}}],
  "archetypes": [{{"name": "...", "confidence": "...", "evidence": "..."}}],
  "devices_detected": [{{"device": "...", "locations": ["ch N: description"], "confidence": "..."}}],
  "structural_divergences": [{{"location": "...", "expected": "...", "actual": "...", "likely_intentional": true|false, "reasoning": "..."}}],
  "emotional_arc": {{"shape": "...", "description": "..."}},
  "summary": "..."
}}"""

    model = args.model or "deepseek"

    try:
        from shared.llm_backends import call_llm, set_backend, backend_label, parse_json_fence, load_api_keys
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
        from llm_backends import call_llm, set_backend, backend_label, parse_json_fence, load_api_keys

    load_api_keys()
    # PD(5)/SF-0/11: route through the backend dispatcher so qwen/gemma run $0
    # locally and minimax actually hits minimax (the old code billed DeepSeek
    # under both deepseek and minimax on a false "call_minimax doesn't exist").
    set_backend(model)
    print(f"Detecting plot structure for '{manuscript_id}' using {backend_label()}...")
    # max_tokens is a CAP, not a charge — non-reasoning models stop early and pay
    # only for what they emit. Reasoning backends (glm/fugu/together = GLM 5.2) spend
    # most of the budget on chain-of-thought, so a 4000 cap truncated the visible JSON
    # mid-object (the Pickwick "could not parse structured response" defect,
    # parse left Plot Structure unrendered). 16000 matches the nemotron rich-extraction
    # precedent and gives reasoning + the full detection object room to complete.
    raw = call_llm(prompt, max_tokens=16000)

    # Parse and display
    parsed = parse_json_fence(raw)
    if parsed:
        # L2 #5: merge the outline-sourced narrative structure into detection.json
        # under a `narrative_structure` key (additive — existing detection keys
        # are untouched). Graceful: absent file → no merge.
        _merge_narrative_structure(parsed, manuscript_id)

        # Framework label-deletion gate (deterministic post-process): the prompt
        # asks but cannot enforce — suppress secondaries when primary is "none",
        # and hard-demote modern screenwriting templates on pre-20thC works.
        _apply_framework_gate(parsed, manuscript_id)

        output_dir = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "plot")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "detection.json")
        with open(output_file, "w") as f:
            json.dump(parsed, f, indent=2)
        print(f"Detection saved to {output_file}")

        if commentary:
            commentary_file = os.path.join(output_dir, "detection_commentary.txt")
            with open(commentary_file, "w", encoding="utf-8") as f:
                f.write(commentary)
            print(f"DSC commentary saved to {commentary_file}")

        # Display summary
        print_header(f"Plot Detection: {manuscript_id}")
        if "primary_framework" in parsed:
            pf = parsed["primary_framework"]
            print(f"\n  Primary framework: {pf.get('name', '?')} ({pf.get('confidence', '?')})")
            print(wrap(pf.get("evidence", "")))
        if "archetypes" in parsed:
            print("\n  Archetypes identified:")
            for a in parsed["archetypes"]:
                print(f"    {a.get('name', '?')} ({a.get('confidence', '?')})")
        if "devices_detected" in parsed:
            print(f"\n  Devices detected: {len(parsed['devices_detected'])}")
            for d in parsed["devices_detected"]:
                print(f"    {d.get('device', '?')} ({d.get('confidence', '?')})")
        if "structural_divergences" in parsed:
            divs = parsed["structural_divergences"]
            intentional = sum(1 for d in divs if d.get("likely_intentional"))
            print(f"\n  Structural divergences: {len(divs)} ({intentional} likely intentional)")
        if "summary" in parsed:
            print(f"\n  Summary:")
            print(wrap(parsed["summary"]))

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
        framework = parsed.get("primary_framework", {}).get("name", "?")
        n_archetypes = len(parsed.get("archetypes", []))
        n_devices = len(parsed.get("devices_detected", []))
        post_as_webhook("Plot Clerk",
             f"**Plot detection complete** for `{manuscript_id}`: "
             f"framework={framework}, {n_archetypes} archetypes, {n_devices} devices")
        return 0
    else:
        print("Warning: Could not parse structured response.", file=sys.stderr)
        print(raw)
        return 1


# ─── Stats subcommand ────────────────────────────────────────────────

def cmd_stats(args, driver):
    s = kb.stats(driver)
    print_header("Plot Knowledge Base Statistics")
    for label, count in s["nodes"].items():
        print(f"  {label:20s} {count:>4d} nodes")
    print(f"  {'':20s} {'─' * 10}")
    print(f"  {'TOTAL':20s} {s['total_nodes']:>4d} nodes")
    print(f"  {'RELATIONSHIPS':20s} {s['relationships']:>4d}")


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot Clerk — Orchestrator for the council's literary analysis pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # query
    query_parser = subparsers.add_parser("query", help="Query the plot knowledge base")
    query_parser.add_argument("query_target", help="What to query: frameworks, framework, devices, archetypes, archetype, genres, genre, propp, polti, search")
    query_parser.add_argument("name", nargs="?", help="Name for framework/genre/archetype queries")
    query_parser.add_argument("keywords", nargs="*", help="Keywords for search queries")
    query_parser.add_argument("--category", help="Filter devices by category")
    query_parser.add_argument("--source", help="Filter archetypes by source (Booker, Tobias)")

    # detect
    detect_parser = subparsers.add_parser("detect", help="Detect plot structure in a manuscript")
    detect_parser.add_argument("manuscript_id", help="Manuscript identifier")
    detect_parser.add_argument("--model", choices=["deepseek", "deepseek-or", "minimax", "gemma", "qwen", "nemotron", "glm", "fugu", "together"], default="deepseek", help="LLM model to use")
    add_dsc_cli_args(detect_parser, default_scale=0.3)
    detect_parser.add_argument("--dsc-chapter", type=int, default=1,
                               help="Chapter index for DSC commentary input "
                                    "(default: 1; only used when --dsc-axis is set).")

    # stats
    subparsers.add_parser("stats", help="Knowledge base statistics")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    # EG-3: detect degrades gracefully when Neo4j is absent (writes a
    # "not_configured" marker, exit 0) so a stranger/no-keys pipeline run does not
    # cascade-fail. Operator commands (query/stats) have no degraded mode and keep
    # get_driver()'s hard fail.
    if args.command == "detect":
        driver = kb.try_get_driver()
        try:
            sys.exit(cmd_detect(args, driver))
        finally:
            if driver is not None:
                driver.close()

    driver = kb.get_driver()
    try:
        if args.command == "query":
            cmd_query(args, driver)
        elif args.command == "stats":
            cmd_stats(args, driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
