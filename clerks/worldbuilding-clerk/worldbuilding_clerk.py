#!/usr/bin/env python3
"""Worldbuilding Clerk — Matrix #10.

Extracts, models, and validates the fictional world from a manuscript.
Three-pronged knowledge base: Neo4j graph + Obsidian wiki + lorebook.

Uses shared llm_backends.py for multi-model support.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add venv site-packages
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
from extraction import (  # noqa: E402
    extract_chapter, extraction_to_entities, extract_relationships,
)
from consistency import run_all_checks  # noqa: E402
from world_knowledge import (  # noqa: E402
    init_neo4j_schema, neo4j_available, upsert_entity, create_relationship,
    get_world_model_context, get_relationship_counts, project_wiki_page,
    generate_lorebook_entry, save_lorebook,
    purge_orphan_neo4j_nodes, purge_orphan_wiki_pages,
    audit_relationships, heal_stale_relationships, clear_wb_relationships,
    backfill_bitemporal_stamps, audit_bitemporal,
)
from schema import BITEMPORAL_BACKFILL_RUN_ID  # noqa: E402

MANUSCRIPTS_ROOT = Path(os.environ.get(
    "MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))
WIKI_ROOT = Path.home() / "council" / "wiki"

# wb fix: the create_relationship replay sites index rel["to_label"]
# etc. directly, so a malformed/cache-poisoned rel (a missing endpoint label —
# the new wb_failed cause) crashed the WHOLE stage with KeyError. Extraction now
# rejects such rels, but EXISTING caches on disk still hold them, and extraction
# is skipped when a cache exists — so the replay must tolerate them: skip + count.
_REQUIRED_REL_KEYS = ("from_label", "from_uid", "rel_type", "to_label", "to_uid")


def _rel_complete(rel) -> bool:
    return isinstance(rel, dict) and all(rel.get(k) for k in _REQUIRED_REL_KEYS)


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def wb_dir(mid: str) -> Path:
    d = MANUSCRIPTS_ROOT / mid / "worldbuilding"
    d.mkdir(parents=True, exist_ok=True)
    return d


def per_chapter_dir(mid: str) -> Path:
    d = wb_dir(mid) / "per_chapter"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_manifest(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def load_continuity(mid: str) -> dict:
    p = MANUSCRIPTS_ROOT / mid / "continuity" / "inventory.json"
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
# Accumulated entity merging
# ---------------------------------------------------------------------------

def merge_entity(accumulated: dict, entity: dict) -> None:
    """Merge a new entity into the accumulated world model."""
    uid = entity.get("uid", "")
    if not uid:
        return

    if uid in accumulated:
        existing = accumulated[uid]
        # Merge source chapters
        for ch in entity.get("source_chapters", []):
            if ch not in existing.get("source_chapters", []):
                existing.setdefault("source_chapters", []).append(ch)
        # Merge LangExtract source spans (T-4.2.9.B Fork 1 audit trail)
        existing_spans = existing.setdefault("source_spans", [])
        for span in entity.get("source_spans", []):
            if span not in existing_spans:
                existing_spans.append(span)
        # Merge details
        for d in entity.get("details", []):
            if d not in existing.get("details", []):
                existing.setdefault("details", []).append(d)
        # Upgrade confidence if new evidence
        if len(existing.get("source_chapters", [])) >= 3:
            existing["confidence"] = "established"
        elif len(existing.get("source_chapters", [])) >= 2:
            existing["confidence"] = "mentioned"
        # Update description if empty
        if entity.get("description") and not existing.get("description"):
            existing["description"] = entity["description"]
        # T-4.2.6.A — backfill chronology scalars onto pre-existing entries
        # so a cached re-build picks up new fields without --force.
        for k in ("narrative_status", "anchor_chapter", "anchor_paragraph",
                  "anchor_scene_id", "reveal_first_mentioned_in",
                  "reveal_fully_revealed_in", "reveal_kind"):
            if existing.get(k) is None and entity.get(k) is not None:
                existing[k] = entity[k]
    else:
        accumulated[uid] = entity.copy()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    """Full pipeline: extract → populate Neo4j → check → project wiki/lorebook."""
    mid = args.manuscript_id
    print(f"Worldbuilding Clerk — build {mid} [{backend_label()}]")

    manifest = load_manifest(mid)
    chapters = manifest.get("chapters", [])
    total_chapters = len(chapters)
    continuity = load_continuity(mid)

    wdir = wb_dir(mid)
    pdir = per_chapter_dir(mid)
    store = EventStore(wdir / "events.db")
    store.append(mid, "build_started", get_backend(),
                 {"total_chapters": total_chapters})

    # Initialize Neo4j schema
    if neo4j_available():
        init_neo4j_schema()
        print("  Neo4j: connected, schema initialized")
    else:
        print("  Neo4j: unavailable — will extract but skip graph population")

    # Filter chapters
    if hasattr(args, "chapters") and args.chapters:
        indices = parse_chapter_ranges(args.chapters, total_chapters)
    else:
        indices = list(range(1, total_chapters + 1))

    # --- Extraction ---
    print(f"  Extracting world elements from {len(indices)} chapters...")
    accumulated: dict[str, dict] = {}
    all_extractions = []

    # Load existing accumulated state if not forcing
    accumulated_path = wdir / "accumulated_entities.json"
    if accumulated_path.exists() and not (hasattr(args, "force") and args.force):
        accumulated = json.loads(accumulated_path.read_text())

    for ch in chapters:
        ch_idx = ch["index"]
        if ch_idx not in indices:
            continue

        out_path = pdir / f"chapter_{ch_idx:02d}.json"
        if out_path.exists() and not (hasattr(args, "force") and args.force):
            extraction = json.loads(out_path.read_text())
            entities = extraction_to_entities(extraction)
            for e in entities:
                merge_entity(accumulated, e)
            all_extractions.append(extraction)
            print(f"  [ch {ch_idx}] cached")
            continue

        print(f"  [ch {ch_idx}] extracting...", end=" ", flush=True)
        t0 = time.time()
        world_ctx = get_world_model_context(mid) if neo4j_available() else _local_world_context(accumulated)

        result = extract_chapter(mid, ch, MANUSCRIPTS_ROOT, continuity, world_ctx)
        if result:
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            entities = extraction_to_entities(result)
            n_entities = len(entities)
            for e in entities:
                merge_entity(accumulated, e)
            store.append(mid, "chapter_extracted", get_backend(),
                         {"entities": n_entities}, chapter=f"ch_{ch_idx:02d}")
            elapsed = time.time() - t0
            print(f"{n_entities} entities ({elapsed:.1f}s)")
            all_extractions.append(result)
        else:
            print("FAILED")

    # Save accumulated state
    accumulated_path.write_text(json.dumps(accumulated, indent=2, ensure_ascii=False))
    print(f"  Extraction complete: {len(accumulated)} unique world entities")

    # --- Neo4j population ---
    if neo4j_available():
        print("  Populating Neo4j...")
        n_written = 0
        for uid, entity in accumulated.items():
            label = entity.get("type", "Concept")
            props = {k: v for k, v in entity.items()
                     if k not in ("type", "uid") and v is not None
                     and not isinstance(v, (list, dict))}
            props["manuscript_id"] = mid
            if upsert_entity(label, uid, props):
                n_written += 1
        print(f"    {n_written} entities written to Neo4j")

    # --- Relationship extraction (Pass 2) ---
    if neo4j_available():
        print(f"  Extracting relationships from {len(indices)} chapters...")
        total_rels = 0
        for ch in chapters:
            ch_idx = ch["index"]
            if ch_idx not in indices:
                continue

            rel_path = pdir / f"chapter_{ch_idx:02d}_rels.json"
            if rel_path.exists() and not (hasattr(args, "force") and args.force):
                rel_data = json.loads(rel_path.read_text())
                cached = [r for r in rel_data.get("relationships", [])
                          if _rel_complete(r)]
                skipped = len(rel_data.get("relationships", [])) - len(cached)
                total_rels += len(cached)
                # Populate Neo4j from cache (skip malformed cache-poisoned rels
                # rather than crash the stage on a missing endpoint label).
                for rel in cached:
                    create_relationship(
                        rel["from_label"], rel["from_uid"],
                        rel["rel_type"],
                        rel["to_label"], rel["to_uid"],
                        rel.get("properties"))
                note = f", {skipped} malformed skipped" if skipped else ""
                print(f"    [ch {ch_idx}] cached ({len(cached)} rels{note})")
                continue

            print(f"    [ch {ch_idx}] extracting rels...", end=" ", flush=True)
            t0 = time.time()
            world_ctx = get_world_model_context(mid) if neo4j_available() else _local_world_context(accumulated)
            rel_result = extract_relationships(mid, ch, MANUSCRIPTS_ROOT, accumulated, world_ctx)
            if rel_result:
                rel_path.write_text(json.dumps(rel_result, indent=2, ensure_ascii=False))
                rels = [r for r in rel_result.get("relationships", [])
                        if _rel_complete(r)]
                rejected = rel_result.get("rejected_count", 0)
                for rel in rels:
                    create_relationship(
                        rel["from_label"], rel["from_uid"],
                        rel["rel_type"],
                        rel["to_label"], rel["to_uid"],
                        rel.get("properties"))
                total_rels += len(rels)
                elapsed = time.time() - t0
                rej_note = f", {rejected} rejected" if rejected else ""
                print(f"{len(rels)} rels{rej_note} ({elapsed:.1f}s)")
                store.append(mid, "relationship_extracted", get_backend(),
                             {"relationships": len(rels), "rejected": rejected},
                             chapter=f"ch_{ch_idx:02d}")
            else:
                print("FAILED")
        print(f"  Relationship extraction complete: {total_rels} relationships")

    # --- Consistency checking ---
    if neo4j_available():
        print("  Running consistency checks...")
        consistency = run_all_checks(mid)
        (wdir / "consistency.json").write_text(
            json.dumps(consistency, indent=2, ensure_ascii=False))
        print(f"    {consistency['checks_run']} checks, {consistency['total_findings']} findings")
    else:
        consistency = {"checks_run": 0, "total_findings": 0, "findings": []}

    # --- Wiki projection ---
    print("  Projecting wiki pages...")
    n_pages = 0
    for uid, entity in accumulated.items():
        project_wiki_page(entity, WIKI_ROOT, mid)
        n_pages += 1
    print(f"    {n_pages} wiki pages generated")

    # --- Lorebook generation ---
    print("  Generating lorebook...")
    lorebook_entries = []
    for uid, entity in accumulated.items():
        entry = generate_lorebook_entry(entity)
        if entry.get("text"):
            lorebook_entries.append(entry)
    save_lorebook(lorebook_entries, wdir / "lorebook.json")
    print(f"    {len(lorebook_entries)} lorebook entries")

    # --- World model summary ---
    # F27 fix (2026-05-02): scope relationship counts by manuscript_id so
    # per-manuscript world_model.json doesn't get the global cross-manuscript
    # total stamped in.
    graph_ok = neo4j_available()
    rel_counts = get_relationship_counts(mid) if graph_ok else {}
    world_model = {
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        # EG-3: explicit graph-store status so a consumer (the brief)
        # can show "graph store not configured" instead of presenting an absent
        # graph's empty relationship_counts as a real (analyzed-but-empty)
        # finding — the stranger/no-Neo4j graceful-degrade case (the user decision).
        "graph_store": "connected" if graph_ok else "not_configured",
        "entity_counts": _count_by_type(accumulated),
        "total_entities": len(accumulated),
        "relationship_counts": rel_counts,
        "total_relationships": sum(rel_counts.values()),
        "consistency_issues": consistency.get("findings", []),
        "chapters_extracted": len(all_extractions),
    }
    (wdir / "world_model.json").write_text(
        json.dumps(world_model, indent=2, ensure_ascii=False))

    # --- World bible ---
    _render_world_bible(mid, accumulated, consistency)

    n_entities = len(accumulated)
    n_consistency = consistency.get("total_findings", 0)
    n_lorebook = len(lorebook_entries)
    store.append(mid, "build_completed", get_backend(), {
        "entities": n_entities,
        "consistency_findings": n_consistency,
        "lorebook_entries": n_lorebook,
    })
    store.close()
    print(f"  Build complete. World bible: {wdir / 'world_bible.md'}")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    post_as_webhook("Worldbuilding Clerk",
         f"**Worldbuilding extraction complete** for `{mid}`: "
         f"{n_entities} entities, {n_consistency} consistency findings, "
         f"{n_lorebook} lorebook entries")

    return 0


def cmd_purge(args: argparse.Namespace) -> int:
    """Purge orphan WB nodes (Neo4j) and wiki pages whose uid is not in
    the current accumulated_entities.json. Regenerates consistency.json
    and world_model.json from the cleaned state.
    """
    mid = args.manuscript_id
    wdir = wb_dir(mid)
    acc_path = wdir / "accumulated_entities.json"
    if not acc_path.exists():
        sys.exit(f"No accumulated_entities.json at {acc_path}. Run 'build' first.")

    accumulated = json.loads(acc_path.read_text())
    current_uids = set(accumulated.keys())
    print(f"Worldbuilding Clerk — purge {mid}")
    print(f"  Current entity set: {len(current_uids)} uids")

    if neo4j_available():
        print("  Purging Neo4j orphans...")
        neo_stats = purge_orphan_neo4j_nodes(current_uids, mid)
        for label, n in sorted(neo_stats["deleted_by_label"].items()):
            print(f"    {label}: {n}")
        print(f"    Total Neo4j nodes deleted: {neo_stats['total_deleted']}")
    else:
        print("  Neo4j unavailable — skipping graph purge.")
        neo_stats = {"deleted_by_label": {}, "total_deleted": 0}

    print("  Purging wiki orphans...")
    wiki_stats = purge_orphan_wiki_pages(current_uids, WIKI_ROOT, mid)
    for typ, n in sorted(wiki_stats["deleted_by_type"].items()):
        print(f"    {typ}: {n}")
    print(f"    Total wiki pages deleted: {wiki_stats['total_deleted']}")
    if wiki_stats["skipped_no_uid"]:
        print(f"    Skipped (no neo4j_uid): {wiki_stats['skipped_no_uid']}")
    if wiki_stats.get("skipped_unstamped"):
        print(f"    Skipped (no manuscript_id stamp — pre-SF-15 pages): "
              f"{wiki_stats['skipped_unstamped']}")
    if wiki_stats.get("skipped_other_manuscript"):
        print(f"    Skipped (other manuscript): "
              f"{wiki_stats['skipped_other_manuscript']}")

    if neo4j_available():
        print("  Re-running consistency checks...")
        consistency = run_all_checks(mid)
        (wdir / "consistency.json").write_text(
            json.dumps(consistency, indent=2, ensure_ascii=False))
        print(f"    {consistency['checks_run']} checks, {consistency['total_findings']} findings")
    else:
        consistency = {"checks_run": 0, "total_findings": 0, "findings": []}

    print("  Regenerating world_model.json...")
    # F27 fix (2026-05-02): scope by manuscript_id (see equivalent comment above).
    rel_counts = get_relationship_counts(mid) if neo4j_available() else {}
    world_model = {
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "entity_counts": _count_by_type(accumulated),
        "total_entities": len(accumulated),
        "relationship_counts": rel_counts,
        "total_relationships": sum(rel_counts.values()),
        "consistency_issues": consistency.get("findings", []),
        "chapters_extracted": world_model_get_chapter_count(wdir),
    }
    (wdir / "world_model.json").write_text(
        json.dumps(world_model, indent=2, ensure_ascii=False))
    print(f"    Total entities: {world_model['total_entities']}, "
          f"relationships: {world_model['total_relationships']}, "
          f"types: {len(rel_counts)}")
    return 0


def cmd_project(args: argparse.Namespace) -> int:
    """Re-project from a known-good accumulated_entities.json.

    Use after `coref` (which mutates accumulated_entities.json + rel files)
    when you don't want `build`'s per-chapter re-merge step to undo the
    merges. Re-upserts entities to Neo4j, replays cached rel files into
    Neo4j, runs consistency checks, regenerates wiki pages, lorebook,
    world_model.json, and world_bible.md from the current accumulated.
    """
    mid = args.manuscript_id
    wdir = wb_dir(mid)
    pdir = per_chapter_dir(mid)
    acc_path = wdir / "accumulated_entities.json"
    if not acc_path.exists():
        sys.exit(f"No accumulated_entities.json at {acc_path}. Run 'build' first.")

    accumulated = json.loads(acc_path.read_text())
    print(f"Worldbuilding Clerk — project {mid}")
    print(f"  Loaded {len(accumulated)} entities from accumulated_entities.json")

    if neo4j_available():
        init_neo4j_schema()
        print("  Re-upserting entities to Neo4j...")
        n_written = 0
        for uid, entity in accumulated.items():
            label = entity.get("type", "Concept")
            props = {k: v for k, v in entity.items()
                     if k not in ("type", "uid") and v is not None
                     and not isinstance(v, (list, dict))}
            props["manuscript_id"] = mid
            if upsert_entity(label, uid, props):
                n_written += 1
        print(f"    {n_written} entities upserted")

        print("  Replaying cached relationships...")
        total_rels = 0
        for rel_path in sorted(pdir.glob("chapter_*_rels.json")):
            rel_data = json.loads(rel_path.read_text())
            for rel in rel_data.get("relationships", []) or []:
                if not _rel_complete(rel):
                    continue  # skip malformed/cache-poisoned rel (missing label/uid)
                if rel.get("from_uid") not in accumulated or rel.get("to_uid") not in accumulated:
                    continue
                create_relationship(
                    rel["from_label"], rel["from_uid"],
                    rel["rel_type"],
                    rel["to_label"], rel["to_uid"],
                    rel.get("properties"))
                total_rels += 1
        print(f"    {total_rels} relationships replayed")

        print("  Running consistency checks...")
        consistency = run_all_checks(mid)
        (wdir / "consistency.json").write_text(
            json.dumps(consistency, indent=2, ensure_ascii=False))
        print(f"    {consistency['checks_run']} checks, {consistency['total_findings']} findings")
    else:
        consistency = {"checks_run": 0, "total_findings": 0, "findings": []}
        total_rels = 0

    print("  Re-projecting wiki pages...")
    for uid, entity in accumulated.items():
        project_wiki_page(entity, WIKI_ROOT, mid)
    print(f"    {len(accumulated)} wiki pages")

    print("  Regenerating lorebook...")
    lorebook_entries = []
    for uid, entity in accumulated.items():
        entry = generate_lorebook_entry(entity)
        if entry.get("text"):
            lorebook_entries.append(entry)
    save_lorebook(lorebook_entries, wdir / "lorebook.json")
    print(f"    {len(lorebook_entries)} lorebook entries")

    # F27 fix (2026-05-02): scope by manuscript_id (see equivalent comment above).
    rel_counts = get_relationship_counts(mid) if neo4j_available() else {}
    world_model = {
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "entity_counts": _count_by_type(accumulated),
        "total_entities": len(accumulated),
        "relationship_counts": rel_counts,
        "total_relationships": sum(rel_counts.values()),
        "consistency_issues": consistency.get("findings", []),
        "chapters_extracted": world_model_get_chapter_count(wdir),
    }
    (wdir / "world_model.json").write_text(
        json.dumps(world_model, indent=2, ensure_ascii=False))

    _render_world_bible(mid, accumulated, consistency)
    print(f"  World bible: {wdir / 'world_bible.md'}")
    return 0


def cmd_coref(args: argparse.Namespace) -> int:
    """Cross-chapter coreference pass — canonicalize variant phrasings of the same entity.

    Heuristic clusters entities by keyword overlap, then asks an LLM whether
    each cluster represents one underlying entity (merge) or distinct things
    (keep). Updates accumulated_entities.json and per-chapter rel files in
    place; saves coref_mapping.json for audit. Run `purge` afterward to clean
    Neo4j + wiki of the orphaned duplicate uids.
    """
    from coreference import run_coreference_pass

    mid = args.manuscript_id
    wdir = wb_dir(mid)
    acc_path = wdir / "accumulated_entities.json"
    if not acc_path.exists():
        sys.exit(f"No accumulated_entities.json at {acc_path}. Run 'build' first.")

    pdir = per_chapter_dir(mid)
    print(f"Worldbuilding Clerk — coref {mid} [{backend_label()}]")

    types = tuple(args.types.split(",")) if args.types else (
        "Faction", "Office", "Culture", "Concept", "Location", "Rule", "Event")

    summary = run_coreference_pass(acc_path, pdir, types=types)
    print()
    print(f"  Total entities merged away: {summary['total_entities_merged_away']}")
    print(f"  Relationship endpoints remapped: {summary['rels_remapped']}")
    print(f"  Audit log: {acc_path.parent / 'coref_mapping.json'}")
    print()
    print("  Run `purge` next to drop the orphaned duplicate uids from Neo4j + wiki,")
    print("  then `build` (cached) to regenerate world_bible.md + lorebook.json.")
    return 0


def cmd_nli_check(args: argparse.Namespace) -> int:
    """NLI hallucination gate (T-4.2.9.B Fork 3) — post-build faithfulness audit.

    For every accumulated entity that carries a Fork-1 source_span, ask the
    configured LLM to grade entailment between the source span (premise) and
    the synthesized entity claim (hypothesis). Verdicts written to
    nli_report.json. Soft gate: entities are flagged but NOT removed.
    """
    from nli_gate import audit_accumulated, write_report

    mid = args.manuscript_id
    wdir = wb_dir(mid)
    acc_path = wdir / "accumulated_entities.json"
    if not acc_path.exists():
        sys.exit(f"No accumulated_entities.json at {acc_path}. Run 'build' first.")

    print(f"Worldbuilding Clerk — nli-check {mid} [{backend_label()}]")
    accumulated = json.loads(acc_path.read_text())
    report = audit_accumulated(
        accumulated, MANUSCRIPTS_ROOT, mid,
        max_entities=args.max_entities,
    )
    out_path = write_report(report, wdir)
    print()
    print(f"  Audited:    {report['n_audited']} (entity, span) targets")
    print(f"  Tally:      {report['tally']}")
    print(f"  Flagged:    {report['n_flagged']} (contradiction, "
          f"or neutral with confidence>=0.7)")
    print(f"  Elapsed:    {report['elapsed_seconds']}s")
    print(f"  Report:     {out_path}")
    return 0


def world_model_get_chapter_count(wdir: Path) -> int:
    """Count chapters extracted by inspecting per_chapter/ directory."""
    pdir = wdir / "per_chapter"
    if not pdir.exists():
        return 0
    return sum(1 for _ in pdir.glob("chapter_*.json")
               if not _.name.endswith("_rels.json"))


def cmd_audit(args: argparse.Namespace) -> int:
    """Relationship-graph integrity audit (T-4.2.6.A.1, 2026-04-30).

    Default: read-only diff between cached chapter_*_rels.json and live Neo4j.
    --heal-stale: delete live WB edges whose key is not in the cache.
    --rebuild:   clear all WB edges and replay the cache (clean slate; uses
                 the new evidence/source_chapter aggregation in create_relationship).
    """
    if not neo4j_available():
        sys.exit("Neo4j unavailable — cannot audit.")

    mid = args.manuscript_id
    wdir = wb_dir(mid)
    pdir = per_chapter_dir(mid)
    acc_path = wdir / "accumulated_entities.json"
    if not acc_path.exists():
        sys.exit(f"No accumulated_entities.json at {acc_path}. Run 'build' first.")

    accumulated = json.loads(acc_path.read_text())
    valid_uids = set(accumulated.keys())

    print(f"Worldbuilding Clerk — audit {mid}")
    print(f"  Current entity set: {len(valid_uids)} uids")

    # --- Read-only diff ---
    report = audit_relationships(pdir, valid_uids)
    print()
    print("=== Relationship integrity ===")
    print(f"  Cache unique keys:      {report['cache_unique_keys']}")
    print(f"  Live keys (scoped):     {report['live_keys_scoped']}")
    print(f"  cache_only:             {report['cache_only_count']} "
          f"(in cache but not live — would be replayed by 'project')")
    print(f"  live_only:              {report['live_only_count']} "
          f"(in live but not cache — STALE; --heal-stale removes these)")
    print(f"  Duplicate-call excess:  {report['duplicate_call_excess_total']} "
          f"across types {report['duplicate_call_excess_by_type']}")
    print(f"  Keys with property variation (provenance candidates): "
          f"{report['keys_with_property_variation']}")
    if report["live_only_count"] and report["live_only"]:
        print()
        print("  Sample live_only edges (up to 20):")
        for k in report["live_only"][:20]:
            print(f"    {k[0]}({k[1]}) -[:{k[2]}]-> {k[3]}({k[4]})")

    # --- Optional heal modes ---
    if args.heal_stale:
        print()
        print("=== --heal-stale ===")
        result = heal_stale_relationships(pdir, valid_uids)
        for t, n in sorted(result["deleted_by_type"].items()):
            print(f"  {t}: {n}")
        print(f"  Total stale edges deleted: {result['total_deleted']}")

    if args.bitemporal_validate:
        print()
        print("=== --bitemporal-validate ===")
        bt = audit_bitemporal()
        if "error" in bt:
            print(f"  ERROR: {bt['error']}")
        else:
            print(f"  Edges:   total={bt['edges_total']}, "
                  f"missing valid_chapter_start={bt['edges_missing_valid_start']}, "
                  f"missing transaction_run_id={bt['edges_missing_transaction_run_id']}")
            print(f"  Nodes:   total={bt['nodes_total']}, "
                  f"missing valid_chapter_start={bt['nodes_missing_valid_start']}, "
                  f"missing transaction_run_id={bt['nodes_missing_transaction_run_id']}")
            if bt.get("edge_run_id_distribution"):
                print(f"  Edge run_id distribution (top {len(bt['edge_run_id_distribution'])}):")
                for rid, n in bt["edge_run_id_distribution"].items():
                    print(f"    {rid}: {n}")
            print(f"  PASSES: {bt['passes']}")

    if args.bitemporal_backfill:
        print()
        print(f"=== --bitemporal-backfill (run_id={BITEMPORAL_BACKFILL_RUN_ID}) ===")
        bf = backfill_bitemporal_stamps(BITEMPORAL_BACKFILL_RUN_ID)
        if "error" in bf:
            print(f"  ERROR: {bf['error']}")
        print(f"  Edges backfilled: {bf['edges_backfilled']}")
        print(f"  Nodes backfilled: {bf['nodes_backfilled']}")

    if args.rebuild:
        print()
        print("=== --rebuild (clear + replay cache) ===")
        n_cleared = clear_wb_relationships(mid)
        print(f"  Cleared {n_cleared} live WB edges")
        total_replayed = 0
        for rel_path in sorted(pdir.glob("chapter_*_rels.json")):
            rel_data = json.loads(rel_path.read_text())
            for rel in rel_data.get("relationships", []) or []:
                if not _rel_complete(rel):
                    continue  # skip malformed/cache-poisoned rel (missing label/uid)
                if rel.get("from_uid") not in valid_uids \
                   or rel.get("to_uid") not in valid_uids:
                    continue
                create_relationship(
                    rel["from_label"], rel["from_uid"],
                    rel["rel_type"],
                    rel["to_label"], rel["to_uid"],
                    rel.get("properties"))
                total_replayed += 1
        print(f"  Replayed {total_replayed} cached relationship calls")
        # Re-audit post-rebuild
        post = audit_relationships(pdir, valid_uids)
        print(f"  Post-rebuild live keys: {post['live_keys_scoped']} "
              f"(expected {post['cache_unique_keys']})")
        if post["live_only_count"] == 0 and post["cache_only_count"] == 0:
            print("  Live graph matches cache canonical set.")
        # Refresh world_model.json relationship counts so downstream
        # consumers see the post-rebuild state.
        # F27 fix (2026-05-02): manuscript-scoped (see comment at line 303).
        rel_counts = get_relationship_counts(mid)
        wm_path = wdir / "world_model.json"
        if wm_path.exists():
            wm = json.loads(wm_path.read_text())
            wm["relationship_counts"] = rel_counts
            wm["total_relationships"] = sum(rel_counts.values())
            wm["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            wm_path.write_text(json.dumps(wm, indent=2, ensure_ascii=False))
            print(f"  Refreshed world_model.json "
                  f"(total_relationships={wm['total_relationships']}).")

    # --- Persist audit report ---
    audit_path = wdir / "relationship_audit.json"
    audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print()
    print(f"  Report written: {audit_path}")
    return 0


def cmd_project_characters(args: argparse.Namespace) -> int:
    """Project Character Clerk relationship trajectories into the WB Neo4j
    graph as bitemporal WBCharacter + WBRelationship + WBEvent + PARTICIPATE_IN
    edges + WBRelationshipState materialized view (T-4.2.6.B.2 + B.4)."""
    if not neo4j_available():
        sys.exit("Neo4j unavailable — cannot project characters.")
    from character_projector import project_characters, render_summary
    init_neo4j_schema()
    counts = project_characters(
        MANUSCRIPTS_ROOT, args.manuscript_id,
        run_id=args.run_id,
        refresh_state=not args.no_refresh_state,
    )
    print(f"Worldbuilding Clerk — project_characters {args.manuscript_id}")
    print(render_summary(counts))
    return 0 if "error" not in counts else 1


def cmd_export_lorebook(args: argparse.Namespace) -> int:
    """Export the manuscript's WBCharacter + WBRelationshipState graph as a
    Character Card V3 JSON (T-4.2.6.B.6)."""
    if not neo4j_available():
        sys.exit("Neo4j unavailable — cannot export.")
    from character_card_export import export
    out_path = wb_dir(args.manuscript_id) / "character_card_v3.json"
    if args.output:
        out_path = Path(args.output)
    result = export(args.manuscript_id, out_path)
    print(f"Worldbuilding Clerk — export_lorebook {args.manuscript_id}")
    if "error" in result:
        print(f"  ERROR: {result['error']}")
        return 1
    print(f"  Characters:     {result['characters']}")
    print(f"  Relationships:  {result['relationships']}")
    print(f"  Lorebook entries: {result['entries']}")
    print(f"  Output:         {result['output']}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Run consistency checks only."""
    if not neo4j_available():
        sys.exit("Neo4j unavailable — cannot run consistency checks.")
    print("  Running consistency checks...")
    consistency = run_all_checks(args.manuscript_id)
    wdir = wb_dir(args.manuscript_id)
    (wdir / "consistency.json").write_text(
        json.dumps(consistency, indent=2, ensure_ascii=False))
    print(f"  {consistency['checks_run']} checks, {consistency['total_findings']} findings")
    for f in consistency.get("findings", []):
        sev = f["severity"].upper()
        print(f"  [{sev}] {f['check']}: {f['description']}")
        print(f"    {json.dumps(f['details'], indent=4)}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Display world model."""
    mid = args.manuscript_id
    wdir = wb_dir(mid)

    if hasattr(args, "entity") and args.entity:
        acc_path = wdir / "accumulated_entities.json"
        if not acc_path.exists():
            sys.exit("No accumulated_entities.json. Run 'build' first.")
        accumulated = json.loads(acc_path.read_text())
        entity = accumulated.get(args.entity)
        if entity:
            print(json.dumps(entity, indent=2))
        else:
            print(f"Entity '{args.entity}' not found.")
        return 0

    bible_path = wdir / "world_bible.md"
    if bible_path.exists():
        print(bible_path.read_text())
    else:
        print("No world bible. Run 'build' first.")
    return 0


def cmd_lorebook(args: argparse.Namespace) -> int:
    """Display lorebook summary."""
    mid = args.manuscript_id
    lb_path = wb_dir(mid) / "lorebook.json"
    if not lb_path.exists():
        sys.exit("No lorebook.json. Run 'build' first.")
    data = json.loads(lb_path.read_text())
    print(f"Lorebook: {data['total_entries']} entries")
    for e in data.get("entries", []):
        ao = " [ALWAYS ON]" if e.get("always_on") else ""
        print(f"  [{e['priority']:4d}] {e['display_name']} ({e['category']}){ao} — {e['token_cost']} tokens")
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    """Generate context for downstream clerks."""
    mid = args.manuscript_id
    model_path = wb_dir(mid) / "world_model.json"
    if not model_path.exists():
        sys.exit("No world_model.json. Run 'build' first.")
    model = json.loads(model_path.read_text())
    counts = model.get("entity_counts", {})
    print(f"World model: {model.get('total_entities', 0)} entities")
    for t, c in sorted(counts.items()):
        print(f"  {t}: {c}")
    issues = model.get("consistency_issues", [])
    if issues:
        print(f"Consistency issues: {len(issues)}")
        for i in issues[:5]:
            print(f"  [{i['severity']}] {i['check']}: {i['description']}")
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _local_world_context(accumulated: dict, max_chars: int = 2000) -> str:
    """Build world context from accumulated entities when Neo4j is unavailable."""
    lines = []
    by_type: dict[str, list[str]] = {}
    for uid, e in accumulated.items():
        t = e.get("type", "unknown")
        by_type.setdefault(t, []).append(e.get("name", uid))
    for t, names in sorted(by_type.items()):
        lines.append(f"{t.upper()}: [{', '.join(names[:15])}]")
    text = "\n".join(lines)
    return text[:max_chars]


def _count_by_type(accumulated: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in accumulated.values():
        t = e.get("type", "unknown")
        counts[t] = counts.get(t, 0) + 1
    return counts


def _entity_name(e: dict) -> str:
    """Coerce an entity's ``name`` to a string for sorting/display.

    The LLM occasionally emits an entity ``name`` as a list/number instead of a
    string (e.g. ["Paris", "France"]). The render step sorted entities by their
    raw ``name`` (``sorted(..., key=lambda x: x.get("name"))``), so one odd field
    raised ``TypeError: '<' not supported between 'list' and 'str'`` and killed
    the world-bible render even when a full lorebook had been extracted
    (e.g. verne_in_search_of_the_castaways: a 209 KB lorebook, then a render
    crash). Mirror extraction._slugify's defensive coercion at this render seam
    (the same llm-output-shape-fragility class)."""
    name = e.get("name", "?")
    if isinstance(name, str):
        return name
    if isinstance(name, (list, tuple)):
        return " ".join(str(x) for x in name)
    return str(name)


def _render_world_bible(mid: str, accumulated: dict, consistency: dict) -> None:
    """Render the world bible as a single Markdown document."""
    wdir = wb_dir(mid)
    # F27 fix (2026-05-02): scope by manuscript_id (see comment at line 303).
    rel_counts = get_relationship_counts(mid) if neo4j_available() else {}
    total_rels = sum(rel_counts.values())

    lines = [f"# World Bible — {mid}\n"]
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Total entities: {len(accumulated)} | Relationships: {total_rels}\n")

    # Group by type
    by_type: dict[str, list[dict]] = {}
    for uid, e in accumulated.items():
        t = e.get("type", "unknown")
        by_type.setdefault(t, []).append(e)

    type_order = ["Culture", "Location", "Faction", "Office", "Rule", "Event", "Concept", "Item"]
    for t in type_order:
        entities = by_type.get(t, [])
        if not entities:
            continue
        lines.append(f"## {t}s ({len(entities)})\n")
        for e in sorted(entities, key=_entity_name):
            name = _entity_name(e)
            desc = e.get("description", "")
            conf = e.get("confidence", "?")
            chs = e.get("source_chapters", [])
            lines.append(f"### {name}")
            lines.append(f"*Confidence: {conf} | Chapters: {', '.join(str(c) for c in sorted(chs)[:10])}*\n")
            if desc:
                lines.append(desc)
            details = e.get("details", [])
            if details:
                for d in details[:5]:
                    lines.append(f"- {d}")
            if e.get("domain"):
                lines.append(f"\n**Domain:** {e['domain']}")
            if e.get("statement"):
                lines.append(f"**Rule:** {e['statement']}")
            if e.get("inspired_by"):
                lines.append(f"**Inspired by:** {e['inspired_by']}")
            lines.append("")

    # Relationships section
    if rel_counts:
        lines.append(f"## Relationships ({total_rels})\n")
        for rtype, count in sorted(rel_counts.items(), key=lambda x: -x[1]):
            lines.append(f"- {rtype}: {count}")
        lines.append("")

    # Consistency section
    findings = consistency.get("findings", [])
    if findings:
        lines.append(f"## Consistency Issues ({len(findings)})\n")
        for f in findings:
            lines.append(f"- **[{f['severity']}]** {f['check']}: {f['description']}")
        lines.append("")

    (wdir / "world_bible.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="worldbuilding_clerk",
        description="Worldbuilding Clerk — world extraction and validation (Matrix #10).")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="Full pipeline: extract → graph → check → project.")
    p.add_argument("manuscript_id")
    p.add_argument("--chapters", help="Comma-separated ranges")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("purge", help="Purge orphan WB nodes + stale wiki pages whose uid is not in accumulated_entities.json.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_purge)

    p = sub.add_parser("coref", help="Cross-chapter coreference pass: merge variant phrasings of the same entity.")
    p.add_argument("manuscript_id")
    p.add_argument("--types", help="Comma-separated entity types (default: all worldbuilding types).")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.set_defaults(func=cmd_coref)

    p = sub.add_parser("project", help="Re-project artifacts from accumulated_entities.json without per-chapter re-merge (use after coref).")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_project)

    p = sub.add_parser("project_characters",
                       help="Project Character Clerk trajectories into Neo4j as bitemporal WBCharacter + WBRelationship + Event graph (T-4.2.6.B.2 + B.4).")
    p.add_argument("manuscript_id")
    p.add_argument("--run-id", help="Bitemporal run_id stamp (default: phase_b_project_<timestamp>).")
    p.add_argument("--no-refresh-state", action="store_true",
                   help="Skip the WBRelationshipState wipe-and-replace step (B.4).")
    p.set_defaults(func=cmd_project_characters)

    p = sub.add_parser("export_lorebook",
                       help="Export WBCharacter + WBRelationshipState as a Character Card V3 JSON (T-4.2.6.B.6).")
    p.add_argument("manuscript_id")
    p.add_argument("--output", help="Output file path (default: manuscripts/<mid>/worldbuilding/character_card_v3.json).")
    p.set_defaults(func=cmd_export_lorebook)

    p = sub.add_parser("check", help="Consistency checks only.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("audit", help="Relationship-graph integrity audit (cache vs live diff).")
    p.add_argument("manuscript_id")
    p.add_argument("--heal-stale", action="store_true",
                   help="Delete live WB edges whose key is not in cache.")
    p.add_argument("--rebuild", action="store_true",
                   help="Clear all WB edges and replay cache cleanly.")
    p.add_argument("--bitemporal-validate", action="store_true",
                   help="Read-only check that all WB nodes/edges carry bitemporal stamps.")
    p.add_argument("--bitemporal-backfill", action="store_true",
                   help="Retrofit valid_chapter_start + transaction_run_id/at onto pre-Phase-B WB nodes/edges.")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("show", help="Display world model.")
    p.add_argument("manuscript_id")
    p.add_argument("--entity", help="Show one entity by UID")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("lorebook", help="Display lorebook.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_lorebook)

    p = sub.add_parser("context", help="Context for downstream clerks.")
    p.add_argument("manuscript_id")
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("nli-check",
                       help="NLI faithfulness audit (T-4.2.9.B Fork 3): grade each entity's claim against its source span.")
    p.add_argument("manuscript_id")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.add_argument("--max-entities", type=int, default=None,
                   help="Cap audit to N (entity, span) targets. Default: all with source_spans.")
    p.set_defaults(func=cmd_nli_check)

    args = ap.parse_args(argv)
    set_backend(getattr(args, "model", "deepseek"))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
