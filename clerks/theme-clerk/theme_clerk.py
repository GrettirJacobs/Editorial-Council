#!/usr/bin/env python3
"""Theme Clerk — Matrix #61.

Tracks how theme develops, masks itself, and reveals itself across a
novel-length manuscript. JSON knowledge base (definitions + classification
criteria). Three-phase pipeline: deterministic classification →
per-chapter LLM extraction → cross-chapter synthesis.

Uses shared llm_backends.py for multi-model support.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add venv for VADER
VENV_PYTHON = Path(__file__).resolve().parent / "venv" / "bin" / "python3"
VENV_SITE = Path(__file__).resolve().parent / "venv" / "lib"
for p in sorted(VENV_SITE.glob("python*/site-packages")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Add shared backends
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    set_backend, get_backend, backend_choices, backend_label,
    load_api_keys, manuscript_dir,
)

from events import EventStore  # noqa: E402
from phase1_classify import run_phase1  # noqa: E402
from phase2_extract import extract_chapter  # noqa: E402

# DSC integration (shared with Outline/Plot/Voice/Character/Style Guide).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from dsc_client import (  # noqa: E402
    add_dsc_cli_args, parse_dsc_directive, call_dsc_commentary,
    format_commentary_block, DSC_PASSAGE_CHARS,
)
from phase3_synthesize import synthesize_themes  # noqa: E402
from subtext import analyze_subtext_tier2, compile_subtext_report  # noqa: E402
from genre_calibration import load_genre_context, get_primary_genre  # noqa: E402

MANUSCRIPTS_ROOT = Path(os.environ.get(
    "MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def themes_dir(mid: str) -> Path:
    d = MANUSCRIPTS_ROOT / mid / "themes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def per_chapter_dir(mid: str) -> Path:
    d = themes_dir(mid) / "per_chapter"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_manifest(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def load_outline(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "outline" / "outline.json"
    return json.loads(p.read_text()) if p.exists() else {}


def load_character_data(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "characters" / "arcs.json"
    return json.loads(p.read_text()) if p.exists() else {}


def parse_chapter_ranges(spec: str, total: int) -> list[int]:
    result = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            result.extend(range(int(lo), int(hi) + 1))
        else:
            result.append(int(part))
    return [i for i in result if 1 <= i <= total]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    """Full three-phase pipeline."""
    mid = args.manuscript_id
    print(f"Theme Clerk — build {mid} [{backend_label()}]")

    # Optional DSC steering — opt-in per P-048 operator note. Absent flags
    # → directive is None → bit-for-bit pre-DSC behavior. Theme-calibrated
    # default scale is 0.3 (validated 0sss on chapter_09 axis=storytelling;
    # matches Outline+Plot+Character's 0.3 storytelling default).
    dsc_directive = parse_dsc_directive(args)
    if dsc_directive:
        print(f"  DSC steering: {dsc_directive}")

    manifest = load_manifest(mid)
    chapters = manifest.get("chapters", [])
    total_chapters = len(chapters)
    outline = load_outline(mid)
    character_data = load_character_data(mid)

    tdir = themes_dir(mid)
    pdir = per_chapter_dir(mid)
    store = EventStore(tdir / "events.db")
    build_started_payload = {"total_chapters": total_chapters}
    if dsc_directive:
        build_started_payload["dsc_directive"] = dsc_directive
    store.append(mid, "build_started", get_backend(), build_started_payload)

    # Genre context
    genre_detection = load_genre_context(MANUSCRIPTS_ROOT, mid)
    genre = get_primary_genre(genre_detection)
    genre_ctx = f"Genre: {genre}" if genre else ""
    print(f"  Genre context: {genre}")

    # Filter chapters
    if hasattr(args, "chapters") and args.chapters:
        indices = parse_chapter_ranges(args.chapters, total_chapters)
    else:
        indices = list(range(1, total_chapters + 1))

    # --- Phase 1: Deterministic classification ---
    phase1 = run_phase1(mid, MANUSCRIPTS_ROOT, chapters)

    motif_map = phase1["motif_map"]
    (tdir / "motif_map.json").write_text(
        json.dumps(motif_map, indent=2, ensure_ascii=False))

    on_the_nose = phase1["on_the_nose"]
    (tdir / "on_the_nose.json").write_text(
        json.dumps(on_the_nose, indent=2, ensure_ascii=False))

    mismatches = phase1["sentiment_mismatches"]
    (tdir / "sentiment_mismatches.json").write_text(
        json.dumps(mismatches, indent=2, ensure_ascii=False))

    # --- Phase 2: Per-chapter LLM extraction ---
    print(f"  Phase 2: extracting themes from {len(indices)} chapters [{backend_label()}]...")
    extractions = []

    for ch in chapters:
        ch_idx = ch["index"]
        if ch_idx not in indices:
            continue

        out_path = pdir / f"chapter_{ch_idx:02d}.json"
        if out_path.exists() and not (hasattr(args, "force") and args.force):
            extractions.append(json.loads(out_path.read_text()))
            print(f"  [ch {ch_idx}] cached")
            continue

        print(f"  [ch {ch_idx}] extracting...", end=" ", flush=True)
        t0 = time.time()

        commentary_block = None
        if dsc_directive:
            ch_dir = MANUSCRIPTS_ROOT / mid / "chapters" / ch["slug"]
            text_path = ch_dir / "text.txt"
            if text_path.exists():
                passage = text_path.read_text(encoding="utf-8")[:DSC_PASSAGE_CHARS]
                commentary = call_dsc_commentary(
                    passage,
                    dsc_directive["axis"], dsc_directive["pole"],
                    dsc_directive["scale"])
                if commentary:
                    framing = (
                        "EDITORIAL COMMENTARY (style/angle perspective from "
                        "upstream stylistic analyst — use this to inform what to "
                        "surface in the thematic analysis)"
                    )
                    commentary_block = format_commentary_block(commentary, framing)
                    # Per-chapter forensics: which commentary the LLM saw.
                    (pdir / f"chapter_{ch_idx:02d}_dsc_commentary.txt").write_text(
                        commentary, encoding="utf-8")
                # If commentary is None (DSC failure), fall through unsteered.

        result = extract_chapter(
            mid, ch, MANUSCRIPTS_ROOT, outline, character_data,
            motif_map, genre_ctx, commentary_block=commentary_block)

        if result:
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            store.append(mid, "chapter_extracted", get_backend(),
                         {"threads": len(result.get("thematic_threads", []))},
                         chapter=f"ch_{ch_idx:02d}")
            elapsed = time.time() - t0
            n_threads = len(result.get("thematic_threads", []))
            print(f"{n_threads} threads ({elapsed:.1f}s)")
            extractions.append(result)
        else:
            print("FAILED")

    print(f"  Phase 2 complete: {len(extractions)} chapters extracted")

    # --- Subtext Tier 2 ---
    print("  Subtext Tier 2: analyzing flagged scenes...")
    subtext_findings = analyze_subtext_tier2(
        mismatches.get("findings", []), chapters,
        MANUSCRIPTS_ROOT, mid, character_data)
    subtext_report = compile_subtext_report(mismatches, subtext_findings)
    (tdir / "subtext.json").write_text(
        json.dumps(subtext_report, indent=2, ensure_ascii=False))
    print(f"    Subtext: {subtext_report['summary']['subtext_confirmed']} confirmed")

    # --- Phase 3: Cross-chapter synthesis ---
    themes = synthesize_themes(
        mid, MANUSCRIPTS_ROOT, extractions, motif_map, on_the_nose,
        character_data, outline, genre, total_chapters)
    (tdir / "themes.json").write_text(
        json.dumps(themes, indent=2, ensure_ascii=False))

    # --- Render report ---
    _render_report(mid, themes, subtext_report, motif_map, on_the_nose)

    n_threads = themes["metadata"]["total_threads"]
    n_ideas = len(themes.get("controlling_idea_candidates", []))
    store.append(mid, "build_completed", get_backend(), {
        "threads": n_threads,
        "controlling_ideas": n_ideas,
    })
    store.close()
    print(f"  Build complete. Report: {tdir / 'report.md'}")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    post_as_webhook("Theme Clerk",
         f"**Theme analysis complete** for `{mid}`: "
         f"{n_threads} thematic threads, {n_ideas} controlling idea candidates")

    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    """Phase 1 only — deterministic classification."""
    mid = args.manuscript_id
    manifest = load_manifest(mid)
    chapters = manifest.get("chapters", [])
    tdir = themes_dir(mid)

    phase1 = run_phase1(mid, MANUSCRIPTS_ROOT, chapters)
    for key, data in phase1.items():
        (tdir / f"{key}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Display results."""
    mid = args.manuscript_id
    tdir = themes_dir(mid)

    if hasattr(args, "theme") and args.theme:
        themes_path = tdir / "themes.json"
        if not themes_path.exists():
            sys.exit("No themes.json. Run 'build' first.")
        themes = json.loads(themes_path.read_text())
        thread = themes.get("thematic_threads", {}).get(args.theme)
        if thread:
            print(json.dumps(thread, indent=2))
        else:
            print(f"Thread '{args.theme}' not found.")
        return 0

    report_path = tdir / "report.md"
    if report_path.exists():
        print(report_path.read_text())
    else:
        print("No report. Run 'build' first.")
    return 0


def cmd_subtext(args: argparse.Namespace) -> int:
    """Display subtext findings."""
    mid = args.manuscript_id
    p = themes_dir(mid) / "subtext.json"
    if not p.exists():
        sys.exit("No subtext.json. Run 'build' first.")
    data = json.loads(p.read_text())
    print(f"Subtext density: {data['summary']['subtext_density']}")
    print(f"Confirmed: {data['summary']['subtext_confirmed']} instances")
    for f in data.get("findings", []):
        print(f"  Ch{f['chapter']}: \"{f['dialogue_excerpt'][:60]}...\"")
        print(f"    Inferred: {f.get('inferred_intent', '')}")
        print(f"    Thematic: {f.get('thematic_function', '')}")
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    """Generate context for downstream clerks."""
    mid = args.manuscript_id
    themes_path = themes_dir(mid) / "themes.json"
    if not themes_path.exists():
        sys.exit("No themes.json. Run 'build' first.")
    themes = json.loads(themes_path.read_text())

    fmt = getattr(args, "format", "compact")
    if fmt == "compact":
        lines = []
        for tid, t in themes.get("thematic_threads", {}).items():
            chs = len(t.get("chapters_active", []))
            conf = t.get("confidence_tier", "?")
            lines.append(f"- {tid}: {t.get('name', '')} ({chs} chapters, {conf})")
        for ci in themes.get("controlling_idea_candidates", []):
            lines.append(f"  Controlling idea ({ci.get('mckee_type', '?')}): {ci.get('statement', '')}")
        da = themes.get("directness_assessment", {})
        if da:
            lines.append(f"  Directness: {da.get('assessment', '?')} for {da.get('genre', '?')}")
        print("\n".join(lines))
    else:
        print(json.dumps(themes, indent=2))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    """Re-render report.md."""
    mid = args.manuscript_id
    tdir = themes_dir(mid)
    themes = json.loads((tdir / "themes.json").read_text()) if (tdir / "themes.json").exists() else {}
    subtext = json.loads((tdir / "subtext.json").read_text()) if (tdir / "subtext.json").exists() else {}
    motifs = json.loads((tdir / "motif_map.json").read_text()) if (tdir / "motif_map.json").exists() else {}
    otn = json.loads((tdir / "on_the_nose.json").read_text()) if (tdir / "on_the_nose.json").exists() else {}
    _render_report(mid, themes, subtext, motifs, otn)
    print(f"  Report rendered: {tdir / 'report.md'}")
    return 0


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def _render_report(mid: str, themes: dict, subtext: dict,
                   motifs: dict, on_the_nose: dict) -> None:
    """Render human-readable report.md."""
    tdir = themes_dir(mid)
    lines = [f"# Thematic Analysis — {mid}\n"]
    meta = themes.get("metadata", {})
    lines.append(f"Generated: {meta.get('generated', '?')}")
    lines.append(f"Genre: {meta.get('genre_context', '?')}")
    lines.append(f"Mode: {meta.get('mode', '?')}")
    lines.append(f"Threads identified: {meta.get('total_threads', 0)}")
    lines.append("")

    # Directness assessment
    da = themes.get("directness_assessment", {})
    if da:
        lines.append(f"## Thematic Directness")
        lines.append(f"**Assessment:** {da.get('assessment', '?')} (genre: {da.get('genre', '?')})")
        lines.append(f"On-the-nose instances: {on_the_nose.get('total', 0)}")
        lines.append("")

    # Controlling ideas
    cis = themes.get("controlling_idea_candidates", [])
    if cis:
        lines.append("## Controlling Idea Candidates\n")
        for ci in cis:
            lines.append(f"**{ci.get('mckee_type', '?').title()}:** {ci.get('statement', '')}")
            lines.append(f"- Value: {ci.get('value', '')}")
            lines.append(f"- Cause: {ci.get('cause', '')}")
            lines.append(f"- Confidence: {ci.get('confidence', '?')}")
            lines.append("")

    # Thematic threads
    threads = themes.get("thematic_threads", {})
    if threads:
        lines.append("## Thematic Threads\n")
        for tid, t in threads.items():
            chs = len(t.get("chapters_active", []))
            conf = t.get("confidence_tier", "?")
            lines.append(f"### {t.get('name', tid)}")
            lines.append(f"**Confidence:** {conf} | **Active chapters:** {chs} | "
                         f"**Mechanisms:** {', '.join(t.get('mechanisms', []))}")

            if t.get("thematic_question"):
                lines.append(f"\n*The text appears to ask:* {t['thematic_question']}")

            readings = t.get("possible_readings", [])
            if readings:
                lines.append("\n**Possible readings:**")
                for r in readings:
                    strength = r.get("strength", "?")
                    lines.append(f"- ({strength}) {r.get('reading', '')}")

            chars = t.get("characters_involved", [])
            if chars:
                lines.append(f"\n**Characters:** {', '.join(chars)}")
            lines.append("")

    # Tension pairs
    tensions = themes.get("tension_pairs", [])
    if tensions:
        lines.append("## Thematic Tensions\n")
        for tp in tensions:
            pair = tp.get("themes", [])
            lines.append(f"- **{' vs. '.join(pair)}**: {tp.get('description', '')}")
        lines.append("")

    # Genre alignment
    ga = themes.get("genre_thematic_alignment", {})
    if ga:
        lines.append("## Genre-Thematic Alignment\n")
        if ga.get("present"):
            lines.append(f"**Present (expected):** {', '.join(ga['present'])}")
        if ga.get("absent_but_expected"):
            lines.append(f"**Absent (expected for genre):** {', '.join(ga['absent_but_expected'])}")
        if ga.get("unexpected_but_present"):
            lines.append(f"**Unexpected (not typical for genre):** {', '.join(ga['unexpected_but_present'])}")
        lines.append("")

    # Motifs
    motif_data = motifs.get("motifs", {})
    if motif_data:
        lines.append("## Significant Motifs\n")
        for name, m in sorted(motif_data.items(),
                               key=lambda x: x[1].get("occurrences", 0),
                               reverse=True)[:15]:
            themes_assoc = ", ".join(m.get("possible_thematic_association", []))
            lines.append(f"- **{name}** ({m.get('occurrences', 0)}x, {m.get('distribution', '?')}): {themes_assoc}")
        lines.append("")

    # Subtext summary
    sub_summary = subtext.get("summary", {})
    if sub_summary:
        lines.append("## Subtext Analysis\n")
        lines.append(f"Density: {sub_summary.get('subtext_density', '?')}")
        lines.append(f"Confirmed instances: {sub_summary.get('subtext_confirmed', 0)}")
        for f in subtext.get("findings", [])[:5]:
            lines.append(f"- Ch{f['chapter']}: \"{f.get('dialogue_excerpt', '')[:60]}...\" → {f.get('thematic_function', '')}")
        lines.append("")

    (tdir / "report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="theme_clerk",
        description="Theme Clerk — thematic development analysis (Matrix #61).")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="Full three-phase pipeline.")
    p.add_argument("manuscript_id")
    p.add_argument("--chapters", help="Comma-separated ranges")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.add_argument("--force", action="store_true")
    add_dsc_cli_args(p, default_scale=0.3)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("classify", help="Phase 1 only (deterministic).")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("show", help="Display results.")
    p.add_argument("manuscript_id")
    p.add_argument("--theme", help="Show one thread")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("subtext", help="Display subtext findings.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_subtext)

    p = sub.add_parser("context", help="Generate context for downstream.")
    p.add_argument("manuscript_id")
    p.add_argument("--format", choices=["compact", "full"], default="compact")
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("render", help="Re-render report.md.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_render)

    args = ap.parse_args(argv)
    set_backend(getattr(args, "model", "deepseek"))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
