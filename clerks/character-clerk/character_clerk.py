#!/usr/bin/env python3
"""Character Clerk — Matrix #60.

Tracks character arcs: dynamic trajectory of change across a manuscript.
Two-pass spine (extraction → synthesis) with cumulative reader-experience
reference layer.

Uses shared llm_backends.py for multi-model support.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import sys
import time
from pathlib import Path

# Add shared backends to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    set_backend, get_backend, backend_choices, backend_label,
    load_api_keys, manuscript_dir,
)
from dsc_client import (  # noqa: E402
    add_dsc_cli_args, parse_dsc_directive, call_dsc_commentary,
    format_commentary_block, DSC_PASSAGE_CHARS,
)

# Local modules
from events import EventStore  # noqa: E402
from cumulative import (  # noqa: E402
    load_cumulative, save_cumulative, update_cumulative,
    empty_cumulative, select_for_analysis,
)
from extraction import extract_chapter  # noqa: E402
from synthesis import synthesize_arcs  # noqa: E402
from health import run_health_assessment  # noqa: E402
from relationships import analyze_relationships  # noqa: E402

MANUSCRIPTS_ROOT = Path(os.environ.get(
    "MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def characters_dir(mid: str) -> Path:
    d = MANUSCRIPTS_ROOT / mid / "characters"
    d.mkdir(parents=True, exist_ok=True)
    return d


def per_chapter_dir(mid: str) -> Path:
    d = characters_dir(mid) / "per_chapter"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_manifest(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def load_continuity(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "continuity" / "inventory.json"
    if not p.exists():
        print(f"  Warning: continuity inventory not found at {p}", file=sys.stderr)
        return {}
    return json.loads(p.read_text())


def load_outline(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "outline" / "outline.json"
    if not p.exists():
        print(f"  Warning: outline not found at {p}", file=sys.stderr)
        return {}
    return json.loads(p.read_text())


def load_narrative_structure(mid: str) -> dict:
    """Load the outline-sourced narrative structure (L2 #5).

    Mirrors load_outline: returns {} when the file is absent so the character
    clerk degrades gracefully on a manuscript built before this producer ran.
    """
    p = MANUSCRIPTS_ROOT / mid / "outline" / "narrative_structure.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def narrative_structure_summary(ns: dict) -> str:
    """One-line structure summary for soft prompt conditioning ('' if flat)."""
    if not isinstance(ns, dict):
        return ""
    n = ns.get("narrator_count", 0) or 0
    if n < 2 and not ns.get("frame_detected"):
        return ""
    frame = " a frame narrative was detected;" if ns.get("frame_detected") else ""
    return (f"This text has {n} distinct narrators;{frame} attribute each "
            f"character's actions and arc to the correct narrator's frame.")


def parse_chapter_ranges(spec: str, total: int) -> list[int]:
    """Parse '1-5,10,20-25' into list of chapter indices."""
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

def _compute_chapter_block(mid, ch, ch_idx, dsc_directive, structure_block, pdir):
    """Build the labeled-block (optional DSC commentary + narrative-structure) spliced
    into a chapter's extraction prompt. Factored from cmd_extract's loop so the serial
    path and the P1b parallel pre-extract build it identically. When dsc_directive is
    None (the common case) this is just structure_block."""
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
                    "surface in the character extraction)"
                )
                commentary_block = format_commentary_block(commentary, framing)
                # Per-chapter forensics: which commentary the LLM saw.
                (pdir / f"chapter_{ch_idx:02d}_dsc_commentary.txt").write_text(
                    commentary, encoding="utf-8")
            # If commentary is None (DSC failure), fall through unsteered;
            # the inner call already logged the error.
    # Splice the narrative-structure block into the same labeled-block slot the DSC
    # commentary uses (prepended, so both can coexist).
    block = commentary_block
    if structure_block:
        block = (f"{structure_block}\n\n{commentary_block}"
                 if commentary_block else structure_block)
    return block


def cmd_build(args: argparse.Namespace) -> int:
    """Full two-pass pipeline: extract → synthesize."""
    mid = args.manuscript_id
    print(f"Character Clerk — build {mid} [{backend_label()}]")

    ret = cmd_extract(args)
    if ret != 0:
        return ret
    return cmd_synthesize(args)


def cmd_extract(args: argparse.Namespace) -> int:
    """Pass 1: per-chapter extraction + cumulative update."""
    mid = args.manuscript_id
    manifest = load_manifest(mid)
    chapters = manifest.get("chapters", [])
    total_chapters = len(chapters)
    continuity = load_continuity(mid)
    outline = load_outline(mid)
    # L2 #5: soft narrative-structure conditioning. Built once; spliced into the
    # extraction prompt via the existing labeled-block slot so a frame /
    # multi-narrator layout isn't collapsed to one layer. '' when flat.
    structure_summary = narrative_structure_summary(load_narrative_structure(mid))
    structure_block = (
        f"--- Narrative structure (from Outline Clerk) ---\n{structure_summary}"
        if structure_summary else "")

    # Optional DSC steering — opt-in per P-048 operator note. Absent flags
    # → directive is None → bit-for-bit pre-DSC behavior. Character-calibrated
    # default scale is 0.3 (validated 0nnn on chapter_09 axis=character_focus;
    # matches Outline/Plot's 0.3 storytelling default).
    dsc_directive = parse_dsc_directive(args)
    if dsc_directive:
        print(f"  DSC steering: {dsc_directive}")

    print(f"  Pass 1: extracting from {total_chapters} chapters...")

    cdir = characters_dir(mid)
    pdir = per_chapter_dir(mid)
    store = EventStore(cdir / "events.db")

    # Rebuild cumulative deterministically from per_chapter sources at run start.
    # On-disk cumulative.json is treated as a cache; per_chapter files are canonical.
    # Avoids double-appending state_trajectory entries on re-runs.
    cumulative = empty_cumulative()
    if not (hasattr(args, "force") and args.force):
        for ch in chapters:
            ch_idx = ch["index"]
            out_path = pdir / f"chapter_{ch_idx:02d}.json"
            if out_path.exists():
                existing = json.loads(out_path.read_text())
                ts = existing.get("extracted_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                update_cumulative(cumulative, existing, ch_idx, ts)

    # Filter chapters if specified
    if hasattr(args, "chapters") and args.chapters:
        indices = parse_chapter_ranges(args.chapters, total_chapters)
    else:
        indices = list(range(1, total_chapters + 1))

    extract_started_payload = {
        "total_chapters": total_chapters, "chapters_requested": len(indices)}
    if dsc_directive:
        extract_started_payload["dsc_directive"] = dsc_directive
    store.append(mid, "extract_started", get_backend(), extract_started_payload)

    # P1b (giant-pipeline throughput, OPT-IN). The per-chapter LLM extraction is the
    # dominant wall-clock on a giant. UNLIKE continuity (P1a — stateless, byte-identical
    # parallel), character's extract_chapter READS the full fed-forward `cumulative`
    # ("what the reader knows so far") to track arcs across chapters. So a parallel
    # pre-extract feeds each pending chapter the run-START cumulative snapshot (the
    # checkpointed prefix on a resume, empty on a fresh build), NOT the chapter-by-chapter
    # accumulation — trading arc-continuity faithfulness for ~Nx speed. DEFAULT serial
    # (parallel<=1) is byte-identical + unchanged, and is what the pipeline and every
    # in-flight giant invoke; --parallel N>1 is a manual opt-in. The cumulative update,
    # save, and SQLite EventStore writes below stay single-threaded (no concurrency
    # hazard); extract_chapter does NOT mutate cumulative, so the workers share the
    # read-only snapshot safely.
    parallel = getattr(args, "parallel", 0)
    pre_extracted: dict[int, dict] = {}  # ch index -> result (None if it failed)
    if parallel and parallel > 1:
        force = hasattr(args, "force") and args.force
        pending = [ch for ch in chapters
                   if ch["index"] in indices
                   and not ((pdir / f"chapter_{ch['index']:02d}.json").exists()
                            and not force)]
        if pending:
            print(f"  parallel mode: {parallel} workers ({len(pending)} chapter(s)) "
                  f"— NOTE: each chapter extracts against the run-start cumulative "
                  f"snapshot, not the chapter-by-chapter accumulation; arc continuity "
                  f"is reduced vs serial (opt-in speed/faithfulness trade)")
            snapshot = copy.deepcopy(cumulative)

            def _pre(ch):
                block = _compute_chapter_block(
                    mid, ch, ch["index"], dsc_directive, structure_block, pdir)
                return extract_chapter(
                    mid, ch, MANUSCRIPTS_ROOT, continuity, outline, snapshot,
                    commentary_block=block)

            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
                futs = {pool.submit(_pre, ch): ch for ch in pending}
                for fut in concurrent.futures.as_completed(futs):
                    ch = futs[fut]
                    pre_extracted[ch["index"]] = fut.result()

    extracted = 0
    for ch in chapters:
        ch_idx = ch["index"]
        if ch_idx not in indices:
            continue

        out_path = pdir / f"chapter_{ch_idx:02d}.json"
        if out_path.exists() and not (hasattr(args, "force") and args.force):
            # Cumulative was already rebuilt from per_chapter sources at run start.
            print(f"  [ch {ch_idx}] already extracted, skipping")
            continue

        print(f"  [ch {ch_idx}] extracting...", end=" ", flush=True)
        t0 = time.time()

        # Use the P1b parallel pre-extracted result if present & non-None; otherwise
        # (serial mode, or a failed/absent pre-extract) extract inline against the
        # fully accumulated cumulative.
        if ch_idx in pre_extracted and pre_extracted[ch_idx] is not None:
            result = pre_extracted[ch_idx]
        else:
            block = _compute_chapter_block(
                mid, ch, ch_idx, dsc_directive, structure_block, pdir)
            result = extract_chapter(
                mid, ch, MANUSCRIPTS_ROOT, continuity, outline, cumulative,
                commentary_block=block)

        if result:
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            ts = result["extracted_at"]
            update_cumulative(cumulative, result, ch_idx, ts)
            save_cumulative(cdir, cumulative)
            store.append(mid, "chapter_extracted", get_backend(),
                         {"characters_found": len(result["characters"])},
                         chapter=f"ch_{ch_idx:02d}")
            elapsed = time.time() - t0
            n_chars = len(result["characters"])
            print(f"{n_chars} characters ({elapsed:.1f}s)")
            extracted += 1
        else:
            print("FAILED")

    store.append(mid, "extract_completed", get_backend(),
                 {"chapters_extracted": extracted})
    save_cumulative(cdir, cumulative)

    full, brief = select_for_analysis(cumulative)
    print(f"  Pass 1 complete: {extracted} chapters extracted")
    print(f"  Significance: {len(full)} full analysis, {len(brief)} brief mention, "
          f"{len(cumulative.get('characters', {})) - len(full) - len(brief)} below threshold")
    store.close()
    return 0


def cmd_synthesize(args: argparse.Namespace) -> int:
    """Pass 2: cross-chapter synthesis."""
    mid = args.manuscript_id
    manifest = load_manifest(mid)
    total_chapters = len(manifest.get("chapters", []))
    continuity = load_continuity(mid)
    outline = load_outline(mid)

    cdir = characters_dir(mid)
    cumulative = load_cumulative(cdir)
    store = EventStore(cdir / "events.db")

    if not cumulative.get("characters"):
        print("  Error: no extractions found. Run 'extract' first.", file=sys.stderr)
        store.close()
        return 1

    # Collapse `new`-prefix draft artifacts BEFORE synthesis. The corpus
    # pipeline runs `build` (extract→synthesize) and NEVER the manual `coref`
    # subcommand, so without this every arcs.json inherits the extractor's
    # char_new_X / char_X duplicates (sized at 74 corpus-wide by
    # tools/coref_audit.py). This is the DETERMINISTIC, no-LLM slice
    # only ($0, runs every build); the harder alias tiers still need `coref`.
    from coreference import (  # noqa: WPS433
        deterministic_new_prefix_merges, apply_merge_groups,
        remap_per_chapter_files,
    )
    artifact_groups = deterministic_new_prefix_merges(cumulative)
    if artifact_groups:
        remap = apply_merge_groups(cumulative, artifact_groups)
        save_cumulative(cdir, cumulative)
        n_fields = remap_per_chapter_files(per_chapter_dir(mid), remap)
        print(f"  Coref (deterministic): collapsed {len(remap)} new_-prefix "
              f"artifact id(s); {n_fields} per-chapter field(s) remapped")
        store.append(mid, "coref_artifacts_collapsed", get_backend(),
                     {"merged_away": len(remap), "fields_remapped": n_fields})

    print(f"  Pass 2: synthesizing arcs [{backend_label()}]...")
    store.append(mid, "synthesis_started", get_backend(), {})

    # Arc classification
    arcs = synthesize_arcs(mid, MANUSCRIPTS_ROOT, cumulative, outline,
                           continuity, total_chapters)
    arcs_path = cdir / "arcs.json"
    arcs_path.write_text(json.dumps(arcs, indent=2, ensure_ascii=False))
    print(f"  Arcs written: {arcs_path}")

    for cid in arcs.get("arcs", {}):
        store.append(mid, "arc_classified", get_backend(),
                     {"weiland": arcs["arcs"][cid].get("arc_classification", {}).get("weiland_type", "?")},
                     entity=cid)

    # Relationship analysis
    print("  Analyzing relationships...")
    rels = analyze_relationships(cumulative, arcs)
    rels_path = cdir / "relationships.json"
    rels_path.write_text(json.dumps(rels, indent=2, ensure_ascii=False))
    print(f"  Relationships written: {rels_path} ({len(rels.get('relationships', {}))} pairs)")

    # Health assessment
    print("  Running health assessment...")
    health = run_health_assessment(arcs, cumulative, outline, total_chapters)
    health_path = cdir / "health.json"
    health_path.write_text(json.dumps(health, indent=2, ensure_ascii=False))

    n_errors = sum(1 for f in health.get("findings", []) if f["severity"] == "error")
    n_warnings = sum(1 for f in health.get("findings", []) if f["severity"] == "warning")
    n_info = sum(1 for f in health.get("findings", []) if f["severity"] == "info")
    print(f"  Health: score={health['overall_health']['score']:.2f} "
          f"({n_errors} errors, {n_warnings} warnings, {n_info} info)")

    store.append(mid, "health_assessed", get_backend(), {
        "score": health["overall_health"]["score"],
        "findings": len(health.get("findings", [])),
    })

    # Render report
    _render_report(mid, arcs, rels, health, cumulative)

    n_arcs = len(arcs.get("arcs", {}))
    n_rels = len(rels.get("relationships", {}))
    store.append(mid, "synthesis_completed", get_backend(), {
        "arcs_analyzed": n_arcs,
        "relationships_analyzed": n_rels,
    })
    store.close()
    print("  Pass 2 complete.")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    post_as_webhook("Character Clerk",
         f"**Character synthesis complete** for `{mid}`: "
         f"{n_arcs} arcs, {n_rels} relationships, "
         f"health={health['overall_health']['score']:.2f} "
         f"({n_errors} errors, {n_warnings} warnings)")

    return 0


def cmd_coref(args: argparse.Namespace) -> int:
    """Cross-chapter character coreference: cluster alias char_ids and merge.

    Strict-token-subset clustering + LLM validation per cluster (conservative-
    merge bias). Updates cumulative.json + per_chapter/*.json in-place; writes
    coref_mapping.json audit log next to cumulative.json.

    Use `--dry-run` to preview merges without applying. Run `synthesize` (or
    `project`) afterward to regenerate arcs.json/health.json/relationships.json
    from the merged cumulative.
    """
    from coreference import run_coreference_pass  # noqa: WPS433
    mid = args.manuscript_id
    cdir = characters_dir(mid)
    pdir = per_chapter_dir(mid)
    cumulative_path = cdir / "cumulative.json"
    if not cumulative_path.exists():
        sys.exit("No cumulative.json found. Run 'extract' or 'build' first.")

    print(f"Character Clerk — coref {mid} [{backend_label()}]"
          f"{' (DRY RUN)' if args.dry_run else ''}")
    summary = run_coreference_pass(cumulative_path, pdir, dry_run=args.dry_run)
    print(f"  {summary['clusters']} cluster(s) examined; "
          f"{summary['llm_failures']} LLM failure(s); "
          f"{len(summary['merges'])} merge group(s) proposed; "
          f"{len(summary['distinct_pairs'])} distinct-pair finding(s).")
    if not args.dry_run:
        print(f"  Applied: {summary['total_merged_away']} char_id(s) merged away; "
              f"{summary['fields_remapped']} field(s) remapped in per_chapter files.")
        print(f"  Audit log: {cdir / 'coref_mapping.json'}")
        print("  Next: run 'synthesize' (or 'project') to regenerate Pass 2 outputs.")
    else:
        print("  DRY RUN — nothing written. Review proposed merges in coref_mapping.json.")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Display arc analysis results."""
    mid = args.manuscript_id
    cdir = characters_dir(mid)

    if hasattr(args, "character") and args.character:
        arcs_path = cdir / "arcs.json"
        if not arcs_path.exists():
            sys.exit("No arcs.json found. Run 'build' first.")
        arcs = json.loads(arcs_path.read_text())
        cid = args.character
        arc = arcs.get("arcs", {}).get(cid) or arcs.get("brief_mentions", {}).get(cid)
        if arc:
            print(json.dumps(arc, indent=2))
        else:
            print(f"Character '{cid}' not found in analysis.")
        return 0

    if hasattr(args, "relationship") and args.relationship:
        rels_path = cdir / "relationships.json"
        if not rels_path.exists():
            sys.exit("No relationships.json found. Run 'build' first.")
        rels = json.loads(rels_path.read_text())
        pair = args.relationship
        rel = rels.get("relationships", {}).get(pair)
        if rel:
            print(json.dumps(rel, indent=2))
        else:
            print(f"Relationship '{pair}' not found.")
        return 0

    # Default: summary
    report_path = cdir / "report.md"
    if report_path.exists():
        print(report_path.read_text())
    else:
        print("No report found. Run 'build' first.")
    return 0


def cmd_health(args: argparse.Namespace) -> int:
    """Display health assessment."""
    mid = args.manuscript_id
    health_path = characters_dir(mid) / "health.json"
    if not health_path.exists():
        sys.exit("No health.json found. Run 'build' first.")
    health = json.loads(health_path.read_text())
    print(f"Overall: {health['overall_health']['summary']}")
    for f in health.get("findings", []):
        sev = f["severity"].upper()
        print(f"  [{sev}] {f['character']}: {f['description']}")
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    """Generate context string for downstream clerks."""
    mid = args.manuscript_id
    cdir = characters_dir(mid)
    arcs_path = cdir / "arcs.json"

    if not arcs_path.exists():
        sys.exit("No arcs.json found. Run 'build' first.")

    arcs = json.loads(arcs_path.read_text())
    fmt = getattr(args, "format", "compact")

    if fmt == "compact":
        lines = []
        for cid, arc in arcs.get("arcs", {}).items():
            cls = arc.get("arc_classification", {})
            w = cls.get("weiland_type", "?")
            r = cls.get("reagan_shape", "?")
            weight = arc.get("narrative_weight", "?")
            lines.append(f"- {cid}: {w}/{r}, weight={weight}, beats={arc.get('beat_count', 0)}")
        health_path = cdir / "health.json"
        if health_path.exists():
            health = json.loads(health_path.read_text())
            for f in health.get("findings", []):
                if f["severity"] in ("error", "warning"):
                    lines.append(f"  ⚠ {f['character']}: {f['type']} ({f['severity']})")
        print("\n".join(lines))
    else:
        print(json.dumps(arcs, indent=2))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    """Re-render report.md from existing JSON."""
    mid = args.manuscript_id
    cdir = characters_dir(mid)
    arcs = json.loads((cdir / "arcs.json").read_text()) if (cdir / "arcs.json").exists() else {}
    rels = json.loads((cdir / "relationships.json").read_text()) if (cdir / "relationships.json").exists() else {}
    health = json.loads((cdir / "health.json").read_text()) if (cdir / "health.json").exists() else {}
    cumulative = load_cumulative(cdir)
    _render_report(mid, arcs, rels, health, cumulative)
    print(f"  Report rendered: {cdir / 'report.md'}")
    return 0


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def _render_report(mid: str, arcs: dict, rels: dict, health: dict,
                   cumulative: dict) -> None:
    """Render human-readable report.md."""
    cdir = characters_dir(mid)
    lines = [f"# Character Arc Analysis — {mid}\n"]
    lines.append(f"Generated: {arcs.get('metadata', {}).get('generated', '?')}")
    lines.append(f"Characters analyzed: {arcs.get('metadata', {}).get('total_characters_analyzed', 0)}")
    lines.append(f"Characters mentioned: {arcs.get('metadata', {}).get('total_characters_mentioned', 0)}")
    lines.append("")

    # Health summary
    oh = health.get("overall_health", {})
    lines.append(f"## Health: {oh.get('score', 0):.0%}")
    lines.append(f"{oh.get('summary', '')}\n")

    # Findings
    findings = health.get("findings", [])
    if findings:
        lines.append("### Findings\n")
        for f in sorted(findings, key=lambda x: {"error": 0, "warning": 1, "info": 2}.get(x["severity"], 3)):
            icon = {"error": "🔴", "warning": "🟡", "info": "🔵"}.get(f["severity"], "⚪")
            lines.append(f"{icon} **{f['character']}** — {f['type']}: {f['description']}")
            if f.get("recommendation"):
                lines.append(f"   → {f['recommendation']}")
            lines.append("")

    # Character arcs
    lines.append("## Character Arcs\n")
    for cid, arc in sorted(arcs.get("arcs", {}).items(),
                           key=lambda x: x[1].get("beat_count", 0), reverse=True):
        cls = arc.get("arc_classification", {})
        lines.append(f"### {cid}")
        lines.append(f"**Type:** {cls.get('weiland_type', '?')} | "
                     f"**Shape:** {cls.get('reagan_shape', '?')} | "
                     f"**Weight:** {arc.get('narrative_weight', '?')} | "
                     f"**Beats:** {arc.get('beat_count', 0)}")
        hauge = cls.get("hauge_alignment", {})
        if hauge:
            lines.append(f"**Hauge alignment:** {hauge.get('assessment', '?')}")
        if arc.get("arc_summary"):
            lines.append(f"\n{arc['arc_summary']}")
        gaps = arc.get("mckee_gaps", [])
        if gaps:
            lines.append(f"\n**McKee gaps ({len(gaps)}):**")
            for g in gaps:
                lines.append(f"- Ch{g.get('chapter', '?')}: expected \"{g.get('expectation', '')}\" → "
                             f"got \"{g.get('reality', '')}\"")
        lines.append("")

    # Brief mentions
    briefs = arcs.get("brief_mentions", {})
    if briefs:
        lines.append("## Brief Mentions\n")
        for cid, b in sorted(briefs.items()):
            chs = b.get("chapters_seen", [])
            lines.append(f"- **{cid}** (ch {', '.join(str(c) for c in chs[:5])}): {b.get('arc_note', '')}")
        lines.append("")

    # Relationships
    rel_data = rels.get("relationships", {})
    if rel_data:
        lines.append("## Key Relationships\n")
        for pair, r in sorted(rel_data.items()):
            shape = r.get("cambridge_shape", "?")
            itype = r.get("arc_interaction_type", "?")
            lines.append(f"- **{pair}**: {shape} ({itype})")
            shifts = r.get("power_shifts", [])
            if shifts:
                for s in shifts:
                    lines.append(f"  Power shift at ch{s.get('chapter', '?')}: {s.get('from', '?')} → {s.get('to', '?')}")
        lines.append("")

    # Interaction map
    imap = rels.get("interaction_map", {})
    if any(imap.values()):
        lines.append("## Interaction Map\n")
        for key in ("catalyst_pairs", "parallel_arcs", "inverse_arcs"):
            pairs = imap.get(key, [])
            if pairs:
                lines.append(f"**{key.replace('_', ' ').title()}:** {', '.join('↔'.join(p) for p in pairs)}")
        lines.append("")

    (cdir / "report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="character_clerk",
        description="Character Clerk — arc trajectory analysis (Matrix #60).")
    sub = ap.add_subparsers(dest="command", required=True)

    # build
    p = sub.add_parser("build", help="Full two-pass pipeline.")
    p.add_argument("manuscript_id")
    p.add_argument("--chapters", help="Comma-separated ranges (e.g., '1-20,25')")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.add_argument("--force", action="store_true")
    p.add_argument("--parallel", type=int, default=0, metavar="N",
                   help="P1b opt-in: pre-extract pending chapters with N concurrent "
                        "workers (default 0 = serial). NOT byte-identical — parallel "
                        "chapters see the run-start cumulative snapshot, reducing arc "
                        "continuity; for giant wall-clock only.")
    add_dsc_cli_args(p, default_scale=0.3)
    p.set_defaults(func=cmd_build)

    # extract
    p = sub.add_parser("extract", help="Pass 1 only.")
    p.add_argument("manuscript_id")
    p.add_argument("--chapters", help="Comma-separated ranges")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.add_argument("--force", action="store_true")
    p.add_argument("--parallel", type=int, default=0, metavar="N",
                   help="P1b opt-in: pre-extract pending chapters with N concurrent "
                        "workers (default 0 = serial). NOT byte-identical — parallel "
                        "chapters see the run-start cumulative snapshot, reducing arc "
                        "continuity; for giant wall-clock only.")
    add_dsc_cli_args(p, default_scale=0.3)
    p.set_defaults(func=cmd_extract)

    # synthesize
    p = sub.add_parser("synthesize", help="Pass 2 only.")
    p.add_argument("manuscript_id")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.set_defaults(func=cmd_synthesize)

    # coref — cross-chapter character coreference (F15 fix shape, 2026-05-01).
    p = sub.add_parser("coref", help=(
        "Cross-chapter character coreference: cluster alias char_ids "
        "(e.g. char_marilyn vs char_marilyn_gomes) and merge."))
    p.add_argument("manuscript_id")
    p.add_argument("--model", default="minimax", choices=backend_choices(),
                   help="LLM backend for cluster validation. Default: minimax "
                        "(per F15 design 2026-05-01; revisit if cost-prohibitive).")
    p.add_argument("--dry-run", action="store_true",
                   help="Preview merges without applying (writes coref_mapping.json "
                        "with proposals; does not modify cumulative.json or "
                        "per_chapter files).")
    p.set_defaults(func=cmd_coref)

    # project — alias for synthesize. Named for parity with worldbuilding-clerk's
    # coref → project workflow so a single Manual P-NNN protocol applies to both
    # clerks. Functionally identical to `synthesize`: re-runs Pass 2 from the
    # current cumulative.json.
    p = sub.add_parser("project", help=(
        "Re-run Pass 2 synthesis (alias for synthesize; named for parity with "
        "worldbuilding-clerk's coref → project workflow)."))
    p.add_argument("manuscript_id")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.set_defaults(func=cmd_synthesize)

    # show
    p = sub.add_parser("show", help="Display results.")
    p.add_argument("manuscript_id")
    p.add_argument("--character", help="Show one character's arc")
    p.add_argument("--relationship", help="Show one relationship pair")
    p.set_defaults(func=cmd_show)

    # health
    p = sub.add_parser("health", help="Display health assessment.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_health)

    # context
    p = sub.add_parser("context", help="Generate context for downstream.")
    p.add_argument("manuscript_id")
    p.add_argument("--chapter", type=int)
    p.add_argument("--character")
    p.add_argument("--format", choices=["compact", "full"], default="compact")
    p.set_defaults(func=cmd_context)

    # render
    p = sub.add_parser("render", help="Re-render report.md.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_render)

    args = ap.parse_args(argv)
    set_backend(getattr(args, "model", "deepseek"))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
