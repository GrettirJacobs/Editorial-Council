#!/usr/bin/env python3
"""Plot Integration Clerk (#68) — Cross-dimensional narrative consistency analysis.

Reads output from all other clerks and detects misalignments between
plot, character, theme, stakes, causality, pacing, and world consistency
that no individual clerk can see.

Subcommands:
    analyze <manuscript_id>   Run cross-dimensional analysis
    report <manuscript_id>    Generate integration report (Markdown)
    patterns                  List all misalignment patterns
    show <manuscript_id>      Show last analysis results

Usage:
    python3 integration_clerk.py analyze private_manuscript_v2
    python3 integration_clerk.py report private_manuscript_v2
    python3 integration_clerk.py patterns
"""
import argparse
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from integration_engine import (
    load_manuscript_data,
    run_integration_analysis,
    generate_integration_report,
    generate_scene_annotations,
)
from misalignment_registry import (
    get_all_patterns, get_phase1_patterns, CATEGORIES,
)

MANUSCRIPTS_DIR = os.environ.get("MANUSCRIPTS_ROOT") or os.path.expanduser("manuscripts")


def wrap(text, indent=4, width=78):
    prefix = " " * indent
    return textwrap.fill(
        text, width=width,
        initial_indent=prefix, subsequent_indent=prefix,
    )


def print_header(text):
    print(f"\n{'─' * 60}")
    print(f"  {text}")
    print(f"{'─' * 60}")


# ─── Analyze ──────────────────────────────────────────────────────────

def cmd_analyze(args):
    manuscript_id = args.manuscript_id
    print(f"Loading data for '{manuscript_id}'...")
    data = load_manuscript_data(manuscript_id)

    if "outline" not in data:
        print(f"Error: No outline found for {manuscript_id}.", file=sys.stderr)
        print("Run outline_clerk.py build first.", file=sys.stderr)
        sys.exit(1)

    available = []
    if "outline" in data:
        available.append("Outline Clerk")
    if "continuity" in data:
        available.append("Continuity Clerk")
    if "plot_detection" in data:
        available.append("Plot Detection")
    print(f"Data sources: {', '.join(available)}")

    print(f"Running cross-dimensional analysis ({len(get_phase1_patterns())} patterns)...")
    analysis = run_integration_analysis(data, scene_limit=args.scenes)

    if "error" in analysis:
        print(f"Error: {analysis['error']}", file=sys.stderr)
        sys.exit(1)

    # Save results
    output_dir = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "integration")
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "analysis.json")
    with open(results_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Analysis saved to {results_path}")

    # Generate and save report
    report = generate_integration_report(analysis, manuscript_id)
    report_path = os.path.join(output_dir, "integration_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report saved to {report_path}")

    # Generate and save scene annotations
    annotations = generate_scene_annotations(analysis)
    annot_path = os.path.join(output_dir, "scene_annotations.json")
    with open(annot_path, "w") as f:
        json.dump(annotations, f, indent=2)
    print(f"Scene annotations saved to {annot_path}")

    # Display summary
    print_header(f"Integration Analysis: {manuscript_id}")

    # Strengths (positive-first)
    strengths = analysis.get("strengths", [])
    if strengths:
        print(f"\n  Cross-Dimensional Strengths ({len(strengths)}):\n")
        for s in strengths:
            dims = ", ".join(s.get("dimensions", []))
            print(f"    [{dims}]")
            print(wrap(s["description"]))
            print()

    # Misalignments
    misalignments = analysis.get("misalignments", [])
    if misalignments:
        critical = sum(1 for m in misalignments if m.get("severity") == "critical")
        moderate = sum(1 for m in misalignments if m.get("severity") == "moderate")
        minor = sum(1 for m in misalignments if m.get("severity") == "minor")
        print(f"  Misalignments ({len(misalignments)}): "
              f"{critical} critical, {moderate} moderate, {minor} minor\n")
        for m in misalignments:
            severity = m.get("severity", "?")
            marker = {"critical": "!!!", "moderate": "!!", "minor": "!"}.get(severity, "?")
            print(f"    {marker} [{m.get('category', '?')}] {m.get('pattern_name', '?')} ({severity})")
            print(wrap(m.get("description", ""), indent=8))
            if m.get("suggestion"):
                print(wrap(f"Suggestion: {m['suggestion']}", indent=8))
            print()

    # Summary
    if analysis.get("summary"):
        print(f"  Summary:")
        print(wrap(analysis["summary"]))
        print()

    print(f"  Annotations: {len(annotations)} scene-level flags generated.")


# ─── Report ───────────────────────────────────────────────────────────

def cmd_report(args):
    manuscript_id = args.manuscript_id
    results_path = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "integration", "analysis.json")
    if not os.path.exists(results_path):
        print(f"No analysis found for {manuscript_id}. Run 'analyze' first.", file=sys.stderr)
        sys.exit(1)

    with open(results_path) as f:
        analysis = json.load(f)

    report = generate_integration_report(analysis, manuscript_id)
    report_path = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "integration", "integration_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report saved to {report_path}")
    print()
    print(report)


# ─── Patterns ─────────────────────────────────────────────────────────

def cmd_patterns(args):
    patterns = get_all_patterns()
    print_header("Misalignment Pattern Registry")
    current_cat = None
    for p in patterns:
        if p["category"] != current_cat:
            current_cat = p["category"]
            cat_label = CATEGORIES.get(current_cat, current_cat)
            print(f"\n  ── {cat_label} ──")
        phase = "Phase 1" if p["phase"] == 1 else "Phase 2+"
        print(f"\n    [{p['id']}] {p['name']} ({p['severity']}, {phase})")
        print(wrap(p["description"], indent=8))


# ─── Show ─────────────────────────────────────────────────────────────

def cmd_show(args):
    manuscript_id = args.manuscript_id
    results_path = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "integration", "analysis.json")
    if not os.path.exists(results_path):
        print(f"No analysis found for {manuscript_id}. Run 'analyze' first.", file=sys.stderr)
        sys.exit(1)

    with open(results_path) as f:
        analysis = json.load(f)

    print_header(f"Last Analysis: {manuscript_id}")

    strengths = analysis.get("strengths", [])
    misalignments = analysis.get("misalignments", [])

    print(f"\n  Strengths: {len(strengths)}")
    print(f"  Misalignments: {len(misalignments)}")
    if misalignments:
        by_cat = {}
        for m in misalignments:
            cat = m.get("category", "?")
            by_cat.setdefault(cat, []).append(m)
        for cat, items in by_cat.items():
            cat_label = CATEGORIES.get(cat, cat)
            print(f"    {cat_label}: {len(items)}")

    if analysis.get("summary"):
        print(f"\n  Summary: {analysis['summary']}")


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot Integration Clerk — Cross-dimensional narrative consistency analysis"
    )
    subparsers = parser.add_subparsers(dest="command")

    # analyze
    p = subparsers.add_parser("analyze", help="Run cross-dimensional analysis")
    p.add_argument("manuscript_id", help="Manuscript identifier")
    p.add_argument("--scenes", type=int, default=50,
                   help="Max scenes to include in analysis (default 50)")
    # PD(5)/SF-19: route the integration engine's LLM call through the active
    # backend so a $0 run (--model qwen/gemma) no longer hardwires DeepSeek.
    p.add_argument("--model", choices=["deepseek", "deepseek-or", "minimax", "gemma", "qwen", "nemotron", "glm", "fugu", "together"],
                   default="deepseek", help="LLM backend for the integration engine")

    # report
    p = subparsers.add_parser("report", help="Generate/display integration report")
    p.add_argument("manuscript_id", help="Manuscript identifier")

    # patterns
    subparsers.add_parser("patterns", help="List all misalignment patterns")

    # show
    p = subparsers.add_parser("show", help="Show last analysis results")
    p.add_argument("manuscript_id", help="Manuscript identifier")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "analyze":
        if getattr(args, "model", None):
            from llm_backends import set_backend
            set_backend(args.model)
        cmd_analyze(args)
    elif args.command == "report":
        cmd_report(args)
    elif args.command == "patterns":
        cmd_patterns(args)
    elif args.command == "show":
        cmd_show(args)


if __name__ == "__main__":
    main()
