#!/usr/bin/env python3
"""Plot Integrity Clerk (#67) — Structural promise checking.

Checks whether narrative promises are kept: foreshadowing pays off,
subplots converge, causality chains hold, coincidences don't resolve plots.

Subcommands:
    analyze <manuscript_id>   Run full integrity analysis (all three checks)
    seeds <manuscript_id>     Seed audit only (foreshadowing ledger)
    subplots <manuscript_id>  Subplot weaving analysis only
    causality <manuscript_id> Causality chain validation only
    report <manuscript_id>    Generate/display integrity report

Usage:
    python3 integrity_clerk.py analyze private_manuscript_v2
    python3 integrity_clerk.py seeds private_manuscript_v2
    python3 integrity_clerk.py report private_manuscript_v2
"""
import argparse
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from integrity_engine import (
    load_data, audit_seeds, analyze_subplot_weaving,
    validate_causality, run_full_integrity_analysis,
    generate_integrity_report,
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


def _save_results(manuscript_id, results):
    output_dir = os.path.join(MANUSCRIPTS_DIR, manuscript_id, "integrity")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "analysis.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    return path


# ─── Full Analyze ─────────────────────────────────────────────────────

def cmd_analyze(args):
    print(f"Running full integrity analysis for '{args.manuscript_id}'...")
    results = run_full_integrity_analysis(args.manuscript_id)

    if "error" in results:
        print(f"Error: {results['error']}", file=sys.stderr)
        sys.exit(1)

    path = _save_results(args.manuscript_id, results)
    print(f"Results saved to {path}")

    # Generate report
    report = generate_integrity_report(results)
    report_path = os.path.join(MANUSCRIPTS_DIR, args.manuscript_id, "integrity", "integrity_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report saved to {report_path}")

    # Display summary
    _display_summary(results)


def _display_summary(results):
    mid = results.get("manuscript_id", "?")
    print_header(f"Plot Integrity: {mid}")

    # Seeds
    sa = results.get("seed_audit", {})
    orphaned = len(sa.get("orphaned_setups", []))
    texture = len(sa.get("texture_setups", []))
    unearned = len(sa.get("unearned_payoffs", []))
    healthy = sa.get("healthy_seeds", 0)
    total = sa.get("total_seeds", 0)
    prop = len(sa.get("proportionality_flags", []))
    print(f"\n  Foreshadowing Ledger:")
    print(f"    {total} seeds total: {healthy} healthy, "
          f"{orphaned} promise-orphans, {texture} texture-mentions, "
          f"{unearned} unearned, {prop} proportionality flags")
    critical_orphaned = [o for o in sa.get("orphaned_setups", []) if o["severity"] == "critical"]
    if critical_orphaned:
        print(f"    Critical orphaned setups ({len(critical_orphaned)}):")
        for o in critical_orphaned[:5]:
            print(f"      - {o['seed_id']}: {o['description'][:80]}")

    # Subplots
    sw = results.get("subplot_weaving", {})
    det = sw.get("deterministic", {})
    llm = sw.get("llm_analysis") or {}
    print(f"\n  Subplot Weaving:")
    print(f"    {det.get('total_threads', 0)} threads, "
          f"{len(det.get('single_scene_threads', []))} single-scene, "
          f"{len(det.get('dormant_threads', []))} dormant")
    if det.get("dormant_threads"):
        for t in det["dormant_threads"][:3]:
            print(f"      Dormant: {t['name']} (last active ch.{t['last_active_chapter']})")
    if llm.get("summary"):
        print(f"    Assessment: {llm['summary'][:200]}")

    # Causality
    ca = results.get("causality", {})
    assessments = ca.get("causal_assessments", [])
    coincidental = [a for a in assessments if a.get("causal_status") == "coincidental"]
    late = ca.get("late_plot_coincidences", [])
    violations = ca.get("information_asymmetry_violations", [])
    print(f"\n  Causality Chains:")
    print(f"    {ca.get('scenes_analyzed', 0)} pivotal scenes analyzed")
    print(f"    {len(coincidental)} coincidental, {len(late)} late-plot coincidences")
    if violations:
        print(f"    {len(violations)} information asymmetry violations")
    if late:
        print(f"    Late-plot coincidences (HIGH PRIORITY):")
        for a in late[:3]:
            print(f"      - {a.get('scene_id', '?')}: {a.get('event', '')[:80]}")
    print()


# ─── Individual Checks ────────────────────────────────────────────────

def cmd_seeds(args):
    data = load_data(args.manuscript_id)
    if "outline" not in data:
        print("Error: No outline data found.", file=sys.stderr)
        sys.exit(1)
    print(f"Auditing seeds for '{args.manuscript_id}'...")
    results = audit_seeds(data["outline"])
    print_header("Foreshadowing Ledger")
    print(f"\n  Total: {results['total_seeds']}")
    print(f"  Healthy: {results['healthy_seeds']}")
    print(f"  Promise-orphans: {len(results['orphaned_setups'])}")
    print(f"  Texture-mentions: {len(results.get('texture_setups', []))}")
    print(f"  Unearned: {len(results['unearned_payoffs'])}")
    print(f"  Proportionality flags: {len(results['proportionality_flags'])}")
    print(f"  By type: {results['by_type']}")
    if results["orphaned_setups"]:
        print(f"\n  Orphaned setups (showing first 10):")
        for o in results["orphaned_setups"][:10]:
            sev = "!!!" if o["severity"] == "critical" else "!"
            print(f"    {sev} {o['seed_id']} (planted ch.{o['planted_chapter']}): "
                  f"{o['description'][:80]}")
    print()


def cmd_subplots(args):
    data = load_data(args.manuscript_id)
    if "outline" not in data:
        print("Error: No outline data found.", file=sys.stderr)
        sys.exit(1)
    print(f"Analyzing subplot weaving for '{args.manuscript_id}'...")
    results = analyze_subplot_weaving(data["outline"])
    det = results["deterministic"]
    print_header("Subplot Weaving")
    print(f"\n  Threads: {det['total_threads']}")
    print(f"  Single-scene: {len(det['single_scene_threads'])}")
    print(f"  Dormant: {len(det['dormant_threads'])}")
    llm = results.get("llm_analysis") or {}
    if llm.get("summary"):
        print(f"\n  Assessment: {llm['summary']}")
    print()


def cmd_causality(args):
    data = load_data(args.manuscript_id)
    if "outline" not in data:
        print("Error: No outline data found.", file=sys.stderr)
        sys.exit(1)
    print(f"Validating causality chains for '{args.manuscript_id}'...")
    results = validate_causality(data["outline"], data.get("continuity"))
    assessments = results.get("causal_assessments", [])
    print_header("Causality Chain Validation")
    print(f"\n  Scenes analyzed: {results.get('scenes_analyzed', 0)}")
    for a in assessments:
        status_marker = {"earned": "+", "coincidental": "!", "partially_earned": "~"}.get(
            a.get("causal_status", "?"), "?")
        print(f"    [{status_marker}] {a.get('scene_id', '?')} (Ch.{a.get('chapter', '?')}) "
              f"— {a.get('causal_status', '?')} (depth {a.get('motivation_depth', '?')})")
        print(wrap(a.get("event", ""), indent=8))
    if results.get("summary"):
        print(f"\n  {results['summary']}")
    print()


def cmd_report(args):
    results_path = os.path.join(MANUSCRIPTS_DIR, args.manuscript_id, "integrity", "analysis.json")
    if not os.path.exists(results_path):
        print(f"No analysis found. Run 'analyze' first.", file=sys.stderr)
        sys.exit(1)
    with open(results_path) as f:
        results = json.load(f)
    report = generate_integrity_report(results)
    print(report)


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot Integrity Clerk — Structural promise checking"
    )
    subparsers = parser.add_subparsers(dest="command")

    for cmd in ["analyze", "seeds", "subplots", "causality", "report"]:
        p = subparsers.add_parser(cmd)
        p.add_argument("manuscript_id", help="Manuscript identifier")
        # PD(5)/SF-19: the engine routes its LLM calls through call_llm on the
        # active backend; set it here so a $0 run (--model qwen/gemma) no longer
        # falls through to the old hardwired DeepSeek call.
        p.add_argument("--model", choices=["deepseek", "deepseek-or", "minimax", "gemma", "qwen", "nemotron", "glm", "fugu", "together"],
                       default="deepseek", help="LLM backend for the integrity engine")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    if getattr(args, "model", None):
        from llm_backends import set_backend
        set_backend(args.model)

    {"analyze": cmd_analyze, "seeds": cmd_seeds, "subplots": cmd_subplots,
     "causality": cmd_causality, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
