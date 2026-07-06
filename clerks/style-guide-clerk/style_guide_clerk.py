#!/usr/bin/env python3
"""Style Guide Clerk — Matrix #62.

Two-layer fiction craft analysis:
  Layer 1 — Deterministic: Vale with custom Gardner/Browne-King YAML rules
  Layer 2 — AI judgment: LLM determines which patterns are deliberate choices
            vs. genuine craft concerns

Same four-tier model as the Outline Clerk:
  DeepSeek V3 (default) → MiniMax M2.7 (enrich) → Claude (premium) → qwen (fallback)

Uses the Outline Clerk's event store for provenance tracking.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# Shared infrastructure.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    call_llm, parse_json_fence, manuscript_dir, set_backend, get_backend,
    backend_label, backend_choices, MODEL_BACKENDS, OLLAMA_MODEL,
    MANUSCRIPTS_ROOT,
)
from dsc_client import (  # noqa: E402
    add_dsc_cli_args, parse_dsc_directive, call_dsc_commentary,
    format_commentary_block, DSC_PASSAGE_CHARS,
)
from provenance import chapter_source_id, rights_tier_of, PD  # noqa: E402 — A3 (S1) clean-room source identity
from grounding import anchor_for_quote    # noqa: E402 — A3 (S1) bare-quote -> release-safe SpanRef

VERSION = "1.1.0"

CLERK_ROOT = Path(__file__).resolve().parent
VALE_BIN = CLERK_ROOT / "bin" / "vale"
VALE_CONFIG = CLERK_ROOT / ".vale.ini"
EXTRACTION_PROMPT_PATH = CLERK_ROOT / "extraction_prompt.txt"
ENRICHMENT_PROMPT_PATH = CLERK_ROOT / "enrichment_prompt.txt"

MAX_RETRIES = 3

# Vale rules (names as emitted, minus the ``FictionCraft.`` prefix that
# summarize_vale_findings strips) that detect PERIOD-TYPICAL constructions:
# "suddenly", "began/started to", "as if", filtering verbs, and summary
# show/tell markers. For a public-domain / pre-modern work these are
# descriptive frequencies, NOT craft lapses, so they're reported under a
# descriptive header rather than the corrective one.
PERIOD_SIGNATURE_RULES = frozenset({
    "Suddenly", "BeganStarted", "AsIfConstructions",
    "FilteringVerbs", "ShowTellMarkers",
})

# Schema-constrained decoding shape for per-chapter extraction — mirrors
# extraction_prompt.txt. Passed to call_llm(schema=...); on the LOCAL backend it
# forces Ollama structured output (small models otherwise emit clean JSON of the
# WRONG shape → parse_json_fence returns None/empty → every chapter SKIPPED → the
# 0-floor failure EG-3 found). No-op on cloud backends (they comply).
# Enum-ish fields kept as free strings (the clerk does not validate enums).
_EXTRACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "voice_observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "observation": {"type": "string"},
                    "evidence": {"type": "string"},
                    "consistency": {"type": "string"},
                },
                "required": ["category", "observation", "evidence", "consistency"],
            },
        },
        "craft_patterns": {
            "type": "object",
            "properties": {
                "dialogue_attribution": {"type": "string"},
                "filtering_verb_density": {"type": "string"},
                "show_tell_balance": {"type": "string"},
                "sentence_variety": {"type": "string"},
                "psychic_distance": {"type": "string"},
                "tense": {"type": "string"},
                "pov": {"type": "string"},
                "pov_character": {"type": "string"},
            },
        },
        "deliberate_choices": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "assessment": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["pattern", "assessment", "reason"],
            },
        },
        "style_decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "pattern": {"type": "string"},
                    "examples": {"type": "array", "items": {"type": "string"}},
                    "settled": {"type": "boolean"},
                },
                "required": ["category", "pattern", "examples", "settled"],
            },
        },
        "profluence_notes": {"type": "string"},
        "chapter_voice_summary": {"type": "string"},
    },
    "required": ["voice_observations", "craft_patterns", "deliberate_choices",
                 "style_decisions", "profluence_notes", "chapter_voice_summary"],
}


# ---------------------------------------------------------------------------
# A3 (S1) route-through-grounding
# ---------------------------------------------------------------------------

def _anchor_style(parsed: dict, text: str, mid: str, ch_idx: int) -> dict:
    """Anchor the style clerk's bare ``evidence`` (voice_observations[]) and
    ``examples`` (style_decisions[]) quotes to release-safe spans, in place.

    ``examples`` is a list of strings, so its anchors ride a PARALLEL sibling
    list (``examples_anchors``, index-aligned) that survives the release reduce
    while the bare ``examples``/``evidence`` text drops. Verbatim quotes ground
    to a PD SpanRef; illustrative paraphrases miss (anchor=None) — the per-clerk
    grounding-rate signal. The aggregated profile dedups whole decision dicts, so
    anchoring here also covers the manuscript-level ``settled_decisions``.
    Mutates and returns ``parsed``."""
    source_id = chapter_source_id(text, mid)
    cid = f"ch_{ch_idx:02d}"
    for obs in parsed.get("voice_observations", []):
        ev = obs.get("evidence", "")
        if ev:
            obs["evidence_anchor"], obs["evidence_grounding_status"] = anchor_for_quote(
                ev, text, chapter_id=cid, source_id=source_id)
    for dec in parsed.get("style_decisions", []):
        examples = dec.get("examples") or []
        if not examples:
            continue
        anchors, statuses = [], []
        for ex in examples:
            if ex:
                a, s = anchor_for_quote(ex, text, chapter_id=cid, source_id=source_id)
            else:
                a, s = None, "empty"
            anchors.append(a)
            statuses.append(s)
        dec["examples_anchors"] = anchors
        dec["examples_grounding_status"] = statuses
    return parsed


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def style_dir(mid: str) -> Path:
    d = manuscript_dir(mid) / "style"
    d.mkdir(parents=True, exist_ok=True)
    return d


def event_store(mid: str):
    """Get event store for style events. Imports from outline-clerk's shared module."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "outline-clerk"))
    from outline_events import EventStore
    return EventStore(style_dir(mid) / "events.db")


def load_manifest(mid: str) -> dict:
    p = manuscript_dir(mid) / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def _period_signal(mid: str) -> dict:
    """Best-effort era/provenance signal for the work (reuses the LOCAL PD
    classification — does not depend on the gated #10 era enrichment).

    A public-domain work is treated as PERIOD/pre-modern: its period-typical
    constructions (suddenly, began-to, as-if, filtering verbs, summary tell)
    are descriptive frequencies the editor weighs, NOT modern craft lapses.
    ``era_century`` is a courtesy hint pulled from the corpus registry; a
    missing/garbled registry yields None and never raises (fail-soft)."""
    is_pd = rights_tier_of(mid) == PD
    era_century = None
    try:
        from paths import DOCS_ROOT
        data = json.loads(
            (DOCS_ROOT / "manuscript_corpus_registry.json").read_text())
        for m in data.get("manuscripts", []):
            if mid in (m.get("slug"), m.get("legacy_slug")):
                raw = m.get("era_century")
                if raw is not None:
                    era_century = int(raw)
                break
    except Exception:
        era_century = None
    return {
        "is_period": is_pd,
        "era_century": era_century,
        "rights_tier": "PD" if is_pd else "IC",
    }


def load_existing_style_guide(mid: str) -> dict | None:
    p = style_dir(mid) / "style_guide.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def save_style_guide(mid: str, data: dict) -> None:
    p = style_dir(mid) / "style_guide.json"
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Phase 1 — Vale deterministic analysis
# ---------------------------------------------------------------------------

def run_vale(chapter_path: Path) -> list[dict]:
    """Run Vale on a chapter file. Returns list of finding dicts."""
    if not VALE_BIN.exists():
        print("    Vale binary not found, skipping deterministic layer",
              file=sys.stderr)
        return []
    try:
        result = subprocess.run(
            [str(VALE_BIN), "--config", str(VALE_CONFIG),
             "--output", "JSON", str(chapter_path)],
            capture_output=True, text=True, timeout=30,
            cwd=str(CLERK_ROOT),
        )
        if result.stdout.strip():
            data = json.loads(result.stdout)
            for path, findings in data.items():
                return findings
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as e:
        print(f"    Vale error: {e}", file=sys.stderr)
    return []


def summarize_vale_findings(findings: list[dict], is_period: bool = False) -> str:
    """Compact summary of Vale findings for LLM context injection.

    When ``is_period`` (the work is public-domain / pre-modern), the
    period-signature rules (see PERIOD_SIGNATURE_RULES) are reported under a
    DESCRIPTIVE header so the LLM does not auto-flag them as craft lapses;
    every other rule stays under the legacy corrective header. Pure
    string/count — no LLM."""
    if not findings:
        return "No deterministic craft findings."
    by_rule: dict[str, list[str]] = {}
    for f in findings:
        rule = f.get("Check", "unknown")
        line = f.get("Line", "?")
        match = f.get("Match", "")
        by_rule.setdefault(rule, []).append(f"L{line}: \"{match}\"")

    def _render(rule: str, instances: list[str]) -> str:
        short_rule = rule.replace("FictionCraft.", "")
        return (f"  {short_rule} ({len(instances)}): "
                + "; ".join(instances[:5])
                + ("..." if len(instances) > 5 else ""))

    corrective, period_sig = [], []
    for rule, instances in sorted(by_rule.items()):
        short_rule = rule.replace("FictionCraft.", "")
        if is_period and short_rule in PERIOD_SIGNATURE_RULES:
            period_sig.append(_render(rule, instances))
        else:
            corrective.append(_render(rule, instances))

    sections = []
    if corrective:
        sections.append("VALE CRAFT FINDINGS:\n" + "\n".join(corrective))
    if period_sig:
        sections.append(
            "PERIOD-SIGNATURE CONSTRUCTIONS (descriptive frequency, not "
            "defects — the work is public-domain/pre-modern; do NOT auto-flag "
            "as craft lapses):\n" + "\n".join(period_sig))
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Style profile compilation
# ---------------------------------------------------------------------------

def compile_style_profile(per_chapter: list[dict]) -> dict:
    """Compile per-chapter LLM extractions into a manuscript-level profile."""
    profile: dict = {
        "manuscript_voice": "",
        "settled_decisions": [],
        "craft_patterns": {
            "dialogue_attribution": {},
            "filtering_verb_density": {},
            "show_tell_balance": {},
            "sentence_variety": {},
            "psychic_distance": {},
            "tense": {},
            "pov": {},
        },
        "deliberate_choices": [],
        "craft_concerns": [],
        "trade_offs": [],
        "vale_summary": {},
        "chapters_analyzed": len(per_chapter),
    }

    # Count craft pattern values across chapters.
    for ch_data in per_chapter:
        cp = ch_data.get("craft_patterns", {})
        for field, value in cp.items():
            if field in profile["craft_patterns"] and value:
                profile["craft_patterns"][field][value] = \
                    profile["craft_patterns"][field].get(value, 0) + 1

        for decision in ch_data.get("style_decisions", []):
            if decision.get("settled"):
                existing = [d for d in profile["settled_decisions"]
                            if d.get("pattern") == decision.get("pattern")]
                if not existing:
                    profile["settled_decisions"].append(decision)

        for choice in ch_data.get("deliberate_choices", []):
            if choice.get("assessment") == "deliberate":
                profile["deliberate_choices"].append(choice)
            elif choice.get("assessment") == "concern":
                profile["craft_concerns"].append(choice)
            elif choice.get("assessment") == "period-signature":
                profile.setdefault("trade_offs", []).append(choice)

    # Determine dominant patterns.
    for field, counts in profile["craft_patterns"].items():
        if counts:
            dominant = max(counts, key=counts.get)
            profile["craft_patterns"][field] = {
                "dominant": dominant,
                "distribution": counts,
            }

    return profile


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render_style_guide(profile: dict, vale_totals: dict) -> str:
    """Render style_guide.json → style_guide.md."""
    lines = [
        f"# Style Guide — {profile.get('manuscript_id', '?')}",
        f"Generated {profile.get('generated', '?')} | "
        f"{profile.get('chapters_analyzed', '?')} chapters analyzed | "
        f"Style Guide Clerk v{VERSION}",
        "",
    ]

    # Craft patterns.
    lines.append("## Craft Patterns (manuscript-level)")
    lines.append("")
    cp = profile.get("craft_patterns", {})
    for field, data in cp.items():
        if isinstance(data, dict) and "dominant" in data:
            dist = data.get("distribution", {})
            dist_str = ", ".join(f"{k}: {v}" for k, v in sorted(dist.items()))
            lines.append(f"- **{field}:** {data['dominant']} ({dist_str})")
        else:
            lines.append(f"- **{field}:** {data}")
    lines.append("")

    # Settled style decisions.
    settled = profile.get("settled_decisions", [])
    if settled:
        lines.append(f"## Settled Style Decisions ({len(settled)})")
        lines.append("")
        for d in settled:
            examples = ", ".join(d.get("examples", [])[:3])
            lines.append(f"- **{d.get('category', '?')}:** "
                         f"{d.get('pattern', '')} (e.g., {examples})")
        lines.append("")

    # Deliberate choices.
    deliberate = profile.get("deliberate_choices", [])
    if deliberate:
        lines.append(f"## Deliberate Craft Choices ({len(deliberate)})")
        lines.append("(Patterns the linter flags but the author uses intentionally)")
        lines.append("")
        for c in deliberate[:20]:
            lines.append(f"- {c.get('pattern', '')}: {c.get('reason', '')}")
        if len(deliberate) > 20:
            lines.append(f"- ... and {len(deliberate) - 20} more")
        lines.append("")

    # Craft concerns.
    concerns = profile.get("craft_concerns", [])
    if concerns:
        lines.append(f"## Craft Concerns ({len(concerns)})")
        lines.append("(Patterns that may weaken the prose)")
        lines.append("")
        for c in concerns[:20]:
            lines.append(f"- {c.get('pattern', '')}: {c.get('reason', '')}")
        if len(concerns) > 20:
            lines.append(f"- ... and {len(concerns) - 20} more")
        lines.append("")

    # Period-signature trade-offs (descriptive frequencies, not defects).
    trade_offs = profile.get("trade_offs", [])
    if trade_offs:
        lines.append("## Period-Signature Trade-offs (descriptive frequency, not defects)")
        lines.append("")
        for c in trade_offs[:20]:
            lines.append(f"- {c.get('pattern', '')}: {c.get('reason', '')}")
        if len(trade_offs) > 20:
            lines.append(f"- ... and {len(trade_offs) - 20} more")
        lines.append("")

    # Vale summary.
    if vale_totals:
        lines.append("## Deterministic Findings (Vale)")
        lines.append("")
        lines.append("| Rule | Total | Per Chapter Avg |")
        lines.append("|------|-------|-----------------|")
        n_ch = max(profile.get("chapters_analyzed", 1), 1)
        for rule, count in sorted(vale_totals.items()):
            avg = count / n_ch
            lines.append(f"| {rule} | {count} | {avg:.1f} |")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    # backend set via shared module
    set_backend(getattr(args, "model", "deepseek"))
    mid = args.manuscript_id
    backend_label = f"{get_backend()} ({MODEL_BACKENDS[get_backend()].get('model_id', OLLAMA_MODEL)})"
    print(f"=== Style Guide Clerk — build {mid} [{backend_label}] ===\n")

    # Optional DSC steering — opt-in per P-048 operator note. Absent flags
    # → directive is None → bit-for-bit pre-DSC behavior. Style-Guide-calibrated
    # default scale is 0.5 (validated 0rrr on chapter_09 axis=language;
    # matches Voice's 0.5 language default — same axis carries over).
    dsc_directive = parse_dsc_directive(args)
    if dsc_directive:
        print(f"  DSC steering: {dsc_directive}\n")

    manifest = load_manifest(mid)
    period = _period_signal(mid)
    chapters = manifest["chapters"]
    system_prompt = EXTRACTION_PROMPT_PATH.read_text().strip()
    store = event_store(mid)

    # Provenance header — injected once when the work is PERIOD/public-domain so
    # the LLM treats period-typical constructions as descriptive, not corrective.
    provenance_header = ""
    if period["is_period"]:
        provenance_header = (
            "WORK PROVENANCE: public-domain pre-modern (period-typical "
            "constructions are descriptive, not corrective)\n\n")

    build_started_payload = {"version": VERSION, "chapters": len(chapters)}
    if dsc_directive:
        build_started_payload["dsc_directive"] = dsc_directive
    store.append(mid, "build_started", get_backend(), build_started_payload)

    if args.chapters:
        chapter_set = set()
        for part in args.chapters.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-", 1)
                chapter_set.update(range(int(lo), int(hi) + 1))
            else:
                chapter_set.add(int(part))
        chapters = [c for c in chapters if c["index"] in chapter_set]
        print(f"  Filtered to {len(chapters)} chapters")

    per_chapter_data: list[dict] = []
    vale_totals: dict[str, int] = {}
    processed = 0

    # Build running style profile for context injection.
    running_profile: dict = {}

    for i, ch in enumerate(chapters):
        cdir = manuscript_dir(mid) / "chapters" / ch["slug"]
        text_path = cdir / "text.txt"
        if not text_path.exists():
            continue
        text = text_path.read_text(encoding="utf-8")
        if len(text.strip()) < 50:
            continue

        print(f"  [{i+1}/{len(chapters)}] ch {ch['index']:02d} "
              f"\"{ch['title']}\" ({ch['word_count']} words)...", flush=True)

        # Phase 1: Vale.
        vale_findings = run_vale(text_path)
        vale_summary = summarize_vale_findings(
            vale_findings, is_period=period["is_period"])

        # Track vale totals.
        for f in vale_findings:
            rule = f.get("Check", "").replace("FictionCraft.", "")
            vale_totals[rule] = vale_totals.get(rule, 0) + 1

        store.append(mid, "style_pattern_detected", "vale", {
            "chapter": f"ch_{ch['index']:02d}",
            "finding_count": len(vale_findings),
            "by_rule": {f.get("Check", ""): 1 for f in vale_findings},
        }, chapter=f"ch_{ch['index']:02d}")

        # Phase 2: LLM.
        profile_ctx = ""
        if running_profile:
            profile_ctx = f"RUNNING STYLE PROFILE:\n{json.dumps(running_profile, indent=2)[:1500]}\n\n"

        chapter_text = text[:12000]

        # DSC commentary — opt-in. Spliced between vale_summary and CHAPTER
        # (matches validate_style_guide_clerk.py's apples-to-apples splice
        # point, which mirrors Voice's wiring pattern).
        commentary_block = ""
        if dsc_directive:
            passage = text[:DSC_PASSAGE_CHARS]
            commentary = call_dsc_commentary(
                passage,
                dsc_directive["axis"], dsc_directive["pole"],
                dsc_directive["scale"])
            if commentary:
                framing = (
                    "EDITORIAL COMMENTARY (style/angle perspective from "
                    "upstream stylistic analyst — use this to inform what to "
                    "surface in the style/craft analysis)"
                )
                commentary_block = format_commentary_block(
                    commentary, framing) + "\n"
                # Per-chapter forensics: which commentary the LLM saw.
                per_ch = style_dir(mid) / "per_chapter"
                per_ch.mkdir(exist_ok=True)
                (per_ch / f"chapter_{ch['index']:02d}_dsc_commentary.txt"
                    ).write_text(commentary, encoding="utf-8")
            # If commentary is None (DSC failure), fall through unsteered;
            # the inner call already logged the error.

        user_prompt = (
            f"{provenance_header}"
            f"{profile_ctx}"
            f"{vale_summary}\n\n"
            f"{commentary_block}"
            f"CHAPTER {ch['index']}: \"{ch['title']}\"\n---\n{chapter_text}"
        )

        t0 = time.time()
        raw = None
        parsed = None
        for attempt in range(1, MAX_RETRIES + 1):
            raw = call_llm(user_prompt, system=system_prompt,
                           schema=_EXTRACTION_JSON_SCHEMA)
            if raw:
                parsed = parse_json_fence(raw)
                if parsed:
                    break
            if attempt < MAX_RETRIES:
                print(f"    attempt {attempt}/{MAX_RETRIES} failed — retrying")
                time.sleep(2)

        elapsed = time.time() - t0

        if parsed is None:
            print(f"    SKIP (extraction failed, {elapsed:.1f}s)")
            continue

        n_obs = len(parsed.get("voice_observations", []))
        n_decisions = len(parsed.get("style_decisions", []))
        n_choices = len(parsed.get("deliberate_choices", []))
        print(f"    ok ({elapsed:.1f}s): {n_obs} observations, "
              f"{n_decisions} decisions, {n_choices} choice assessments")

        # A3 (S1): anchor the bare evidence/examples quotes to release-safe spans
        # before the artifact is persisted and aggregated into the profile.
        _anchor_style(parsed, text, mid, ch["index"])

        per_chapter_data.append(parsed)

        # Emit events.
        for obs in parsed.get("voice_observations", []):
            store.append(mid, "style_voice_observation", get_backend(), obs,
                         chapter=f"ch_{ch['index']:02d}")

        for decision in parsed.get("style_decisions", []):
            store.append(mid, "style_choice_confirmed", get_backend(), decision,
                         chapter=f"ch_{ch['index']:02d}")

        for choice in parsed.get("deliberate_choices", []):
            store.append(mid, "style_choice_confirmed", get_backend(), choice,
                         chapter=f"ch_{ch['index']:02d}")

        # Save per-chapter.
        per_ch = style_dir(mid) / "per_chapter"
        per_ch.mkdir(exist_ok=True)
        (per_ch / f"chapter_{ch['index']:02d}.json").write_text(
            json.dumps({"vale": vale_findings, "llm": parsed},
                       indent=2, ensure_ascii=False))

        # Update running profile for next chapter's context.
        running_profile = compile_style_profile(per_chapter_data)
        processed += 1

    store.append(mid, "build_completed", get_backend(),
                 {"processed": processed})

    # Compile final profile.
    print(f"\n  Analyzed {processed} chapters")
    print("\nCompiling style profile...")
    profile = compile_style_profile(per_chapter_data)
    profile["manuscript_id"] = mid
    profile["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_style_guide(mid, profile)

    # Render.
    md = render_style_guide(profile, vale_totals)
    md_path = style_dir(mid) / "style_guide.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"  Written: {md_path}")
    print(f"  Written: {style_dir(mid) / 'style_guide.json'}")

    store.close()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    n_decisions = len(profile.get("decisions", []))
    post_as_webhook("Style Guide Clerk",
         f"**Style guide complete** for `{mid}`: {n_decisions} style decisions")

    print("\nDone.")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    profile = load_existing_style_guide(args.manuscript_id)
    if not profile:
        print("No style guide found. Run `build` first.")
        return 1
    print(f"=== Style Guide: {profile.get('manuscript_id', '?')} ===")
    print(f"Chapters analyzed: {profile.get('chapters_analyzed', '?')}")

    cp = profile.get("craft_patterns", {})
    print("\nCraft patterns:")
    for field, data in cp.items():
        if isinstance(data, dict) and "dominant" in data:
            print(f"  {field}: {data['dominant']}")
        else:
            print(f"  {field}: {data}")

    settled = profile.get("settled_decisions", [])
    print(f"\nSettled decisions: {len(settled)}")
    for d in settled[:10]:
        print(f"  {d.get('category', '?')}: {d.get('pattern', '')}")

    concerns = profile.get("craft_concerns", [])
    print(f"\nCraft concerns: {len(concerns)}")
    for c in concerns[:10]:
        print(f"  {c.get('pattern', '')}")

    return 0


def cmd_context(args: argparse.Namespace) -> int:
    """Generate style context for Editorial Clerk injection."""
    profile = load_existing_style_guide(args.manuscript_id)
    if not profile:
        print("No style guide found. Run `build` first.")
        return 1

    parts = []

    # Settled decisions — these are what the Editorial Clerk needs most.
    settled = profile.get("settled_decisions", [])
    if settled:
        items = [f"{d.get('category', '?')}: {d.get('pattern', '')}"
                 for d in settled[:15]]
        parts.append("Style decisions: " + "; ".join(items))

    # Deliberate choices — don't flag these.
    deliberate = profile.get("deliberate_choices", [])
    if deliberate:
        items = [c.get("pattern", "") for c in deliberate[:10]]
        parts.append("Deliberate craft choices (do not flag): " + "; ".join(items))

    # Dominant patterns.
    cp = profile.get("craft_patterns", {})
    pattern_items = []
    for field, data in cp.items():
        if isinstance(data, dict) and "dominant" in data:
            pattern_items.append(f"{field}: {data['dominant']}")
    if pattern_items:
        parts.append("Voice patterns: " + "; ".join(pattern_items))

    result = " ".join(parts)
    print(result[:2000] if result else "(no style context available)")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="style_guide_clerk",
        description="Style Guide Clerk — fiction craft analysis (Matrix #62).")
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build",
                             help="Analyze manuscript style (Vale + LLM).")
    p_build.add_argument("manuscript_id")
    p_build.add_argument("--chapters",
                         help="Comma-separated chapter indices or ranges.")
    p_build.add_argument("--model", default="deepseek",
                         choices=list(MODEL_BACKENDS.keys()),
                         help="LLM backend (default: deepseek).")
    add_dsc_cli_args(p_build, default_scale=0.5)
    p_build.set_defaults(func=cmd_build)

    p_show = sub.add_parser("show", help="Display style guide summary.")
    p_show.add_argument("manuscript_id")
    p_show.set_defaults(func=cmd_show)

    p_ctx = sub.add_parser("context",
                           help="Generate style context for Editorial Clerk.")
    p_ctx.add_argument("manuscript_id")
    p_ctx.set_defaults(func=cmd_context)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
