#!/usr/bin/env python3
"""Continuity Clerk — Matrix #3.

Builds a running character/fact/timeline inventory from evaluated manuscript
chapters. Uses qwen2.5:14b via the local GPU host Ollama tunnel for entity extraction.
Generates context strings that the Manuscript I/O Clerk consumes via --context
or auto-context.

Deterministic-first: reads evaluation JSONs and chapter text; uses LLM only
for structured entity extraction and cross-chapter contradiction detection.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path

MANUSCRIPTS_ROOT = Path(os.environ.get(
    "MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))
# A6: continuity now routes through the shared backend (`call_llm`) so it
# honours the pipeline's `--model` like every other heavy stage — cloud DeepSeek
# for cloud-lane works (fast + parallel across the cloud slots; was the giants'
# ~43h-on-local bottleneck because this clerk ignored --model and hardwired local
# Ollama), local qwen for the local lane ($0). The qwen path preserves the
# EG-3 behaviour: llm_backends' own OLLAMA_MODEL honours CLI > clerk-env >
# CLERK_MODEL > default, so the stranger-harness's CLERK_MODEL is still respected.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, set_backend, backend_choices  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from alias_resolver import canonicalize_characters  # noqa: E402


def manuscript_dir(mid: str) -> Path:
    return MANUSCRIPTS_ROOT / mid


def continuity_dir(mid: str) -> Path:
    d = manuscript_dir(mid) / "continuity"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_manifest(mid: str) -> dict:
    p = manuscript_dir(mid) / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def load_narrative_structure(mid: str) -> dict:
    """Load the outline-sourced narrative structure (L2 #5).

    Mirrors character_clerk.load_outline: returns {} when the file is absent so
    consumers degrade gracefully on a manuscript built before this producer ran.
    """
    p = manuscript_dir(mid) / "outline" / "narrative_structure.json"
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
    return (f"This text has {n} distinct narrators;{frame} treat each narrator's "
            f"section as a separate point-of-view layer.")


def load_chapter_data(mid: str, chapter: dict) -> tuple[str, dict | None]:
    """Return (chapter_text, evaluation_record_or_None)."""
    cdir = manuscript_dir(mid) / "chapters" / chapter["slug"]
    text = ""
    text_path = cdir / "text.txt"
    if text_path.exists():
        text = text_path.read_text(encoding="utf-8")
    eval_path = cdir / "evaluation.json"
    rec = None
    if eval_path.exists():
        rec = json.loads(eval_path.read_text())
    return text, rec


EXTRACT_PROMPT_TEMPLATE = """\
You are a continuity analyst for a novel manuscript. Read the chapter text below and extract structured information.

Return a JSON object (inside a ```json code fence) with these fields:
- "characters": array of objects with "name" (the primary name used in this chapter), "aliases" (array of OTHER name-forms used for THIS SAME character in this chapter — full name, patronymic, diminutive, nickname, title; [] if none), "details" (array of traits/facts), "relationships" (array), "first_appearance" (bool)
- "timeline_events": array of objects with "event", "when" (time reference if stated), "characters_involved" (array)
- "settings": array of objects with "name", "details"
- "established_facts": array of strings — facts that could be contradicted later (e.g., "Bas is left-handed", "the school has 12 students")
- "chapter_summary": 2-3 sentence summary of what happens

Extract ONLY what is explicitly stated in the text. Do not infer or speculate.
Keep each field concise. If a category has no entries, use an empty array.

Chapter %d: "%s"
---
%s"""


def parse_json_fence(raw: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def extract_chapter(mid: str, chapter: dict,
                    structure_summary: str = "") -> dict | None:
    """Extract continuity entities from a single chapter via LLM."""
    text, rec = load_chapter_data(mid, chapter)
    if not text or len(text.strip()) < 20:
        return None

    prompt = EXTRACT_PROMPT_TEMPLATE % (
        chapter["index"], chapter["title"], text[:12000],
    )
    # L2 #5: soft-inject the narrative structure so the model conditions on a
    # frame / multi-narrator layout instead of collapsing it to one layer.
    if structure_summary:
        prompt = f"NARRATIVE STRUCTURE: {structure_summary}\n\n{prompt}"

    raw = call_llm(prompt)
    if not raw:
        return None

    parsed = parse_json_fence(raw)
    if not parsed:
        print(f"    failed to parse extraction JSON")
        return None

    parsed["chapter_index"] = chapter["index"]
    parsed["chapter_title"] = chapter["title"]
    parsed["extracted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return parsed


def merge_inventory(existing: dict, extraction: dict) -> dict:
    """Merge a single chapter's extraction into the running inventory."""
    ch_idx = extraction["chapter_index"]

    chars = existing.setdefault("characters", {})
    for c in (extraction.get("characters") or []):
        if isinstance(c, str):
            c = {"name": c}
        if not isinstance(c, dict):
            continue
        name = c.get("name", "").strip()
        if not name:
            continue
        entry = chars.setdefault(name, {
            "details": [], "relationships": [],
            "chapters_seen": [], "first_seen": ch_idx,
        })
        if ch_idx not in entry["chapters_seen"]:
            entry["chapters_seen"].append(ch_idx)
        for d in (c.get("details") or []):
            if d and d not in entry["details"]:
                entry["details"].append(d)
        for r in (c.get("relationships") or []):
            if r and r not in entry["relationships"]:
                entry["relationships"].append(r)
        # L2 #6: carry the per-chapter alias forms so the finalize coreference
        # pass can collapse fragments of one character (e.g. Rodya ≡ Raskolnikov).
        for a in (c.get("aliases") or []):
            a = a.strip() if isinstance(a, str) else ""
            if a and a != name:
                aliases = entry.setdefault("aliases", [])
                if a not in aliases:
                    aliases.append(a)

    timeline = existing.setdefault("timeline", [])
    timeline_sigs = {(e.get("event"), e.get("source_chapter"))
                     for e in timeline if isinstance(e, dict)}
    for evt in (extraction.get("timeline_events") or []):
        if isinstance(evt, str):
            evt = {"event": evt}
        if not isinstance(evt, dict):
            continue
        evt["source_chapter"] = ch_idx
        sig = (evt.get("event"), ch_idx)
        if sig in timeline_sigs:
            continue
        timeline.append(evt)
        timeline_sigs.add(sig)

    settings = existing.setdefault("settings", {})
    for s in (extraction.get("settings") or []):
        if isinstance(s, str):
            name, details = s, ""
        elif isinstance(s, dict):
            name = s.get("name", "").strip()
            details = s.get("details", "")
        else:
            continue
        if not name:
            continue
        entry = settings.setdefault(name, {
            "details": "", "chapters_seen": [],
        })
        if ch_idx not in entry["chapters_seen"]:
            entry["chapters_seen"].append(ch_idx)
        if details and not entry["details"]:
            entry["details"] = details

    facts = existing.setdefault("established_facts", [])
    fact_sigs = {(e.get("fact"), e.get("source_chapter"))
                 for e in facts if isinstance(e, dict)}
    for f in (extraction.get("established_facts") or []):
        if f and (f, ch_idx) not in fact_sigs:
            facts.append({"fact": f, "source_chapter": ch_idx})
            fact_sigs.add((f, ch_idx))

    summaries = existing.setdefault("chapter_summaries", {})
    summary = extraction.get("chapter_summary", "")
    if summary:
        summaries[str(ch_idx)] = summary

    existing["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return existing


def rebuild_from_checkpoints(chapters: list[dict], pdir: Path) -> tuple[dict, set]:
    """A6 resume primitive: per_chapter/*.json is the CANONICAL resume key.

    Rebuild the running inventory deterministically by replaying each chapter's
    checkpoint in index order (merge_inventory is an idempotent accumulate) and
    return (inventory, set_of_resumed_chapter_indices). A chapter is "done" iff
    its checkpoint file exists and parses to a dict — independent of whether it
    yielded facts/characters (the old inventory-derived key missed factless
    chapters and re-extracted them every redispatch). A corrupt/torn checkpoint
    is skipped so that one chapter is re-extracted rather than wedging the build.
    """
    inventory: dict = {}
    resumed: set = set()
    for c in sorted(chapters, key=lambda ch: ch["index"]):
        ckpt = pdir / f"chapter_{c['index']:02d}.json"
        if not ckpt.exists():
            continue
        try:
            prior = json.loads(ckpt.read_text(encoding="utf-8"))
            if not isinstance(prior, dict):
                raise ValueError("checkpoint is not an object")
        except (json.JSONDecodeError, OSError, ValueError):
            continue  # corrupt/torn checkpoint → re-extract this chapter
        inventory = merge_inventory(inventory, prior)
        resumed.add(c["index"])
    return inventory, resumed


def load_inventory(mid: str) -> dict:
    p = continuity_dir(mid) / "inventory.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def save_inventory(mid: str, inventory: dict):
    p = continuity_dir(mid) / "inventory.json"
    p.write_text(json.dumps(inventory, indent=2, ensure_ascii=False))


def generate_context(inventory: dict, up_to_chapter: int,
                     max_chars: int = 2000) -> str:
    """Generate a context string from the inventory for chapters up to N."""
    parts = []

    chars = inventory.get("characters", {})
    relevant = {name: data for name, data in chars.items()
                if any(ch < up_to_chapter for ch in data.get("chapters_seen", []))}
    if relevant:
        char_lines = []
        for name, data in sorted(relevant.items(),
                                  key=lambda x: x[1].get("first_seen", 999)):
            details = "; ".join(
                str(d) for d in data.get("details", [])[:5])
            rels = "; ".join(
                str(r) if isinstance(r, str) else r.get("description", str(r))
                for r in data.get("relationships", [])[:3])
            line = f"{name}"
            if details:
                line += f" ({details})"
            if rels:
                line += f" [{rels}]"
            char_lines.append(line)
        parts.append("Characters: " + ". ".join(char_lines[:20]))

    facts = inventory.get("established_facts", [])
    recent_facts = [f["fact"] for f in facts
                    if f.get("source_chapter", 0) < up_to_chapter][-15:]
    if recent_facts:
        parts.append("Established facts: " + "; ".join(recent_facts))

    summaries = inventory.get("chapter_summaries", {})
    recent = {int(k): v for k, v in summaries.items()
              if int(k) < up_to_chapter}
    if recent:
        last_5 = sorted(recent.items())[-5:]
        parts.append("Recent chapters: " + " | ".join(
            f"Ch{k}: {v[:100]}" for k, v in last_5))

    result = " ".join(parts)
    return result[:max_chars] if result else ""


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manuscript_id)
    chapters = manifest["chapters"]
    structure_summary = narrative_structure_summary(
        load_narrative_structure(args.manuscript_id))

    if args.chapter is not None:
        chapters = [c for c in chapters if c["index"] == args.chapter]
        if not chapters:
            sys.exit(f"Chapter #{args.chapter} not found.")

    # A6 long-narrative robustness: per_chapter/*.json is the CANONICAL resume
    # key, NOT inventory.json's facts/characters. The old already_extracted was
    # inferred from established_facts[].source_chapter + characters[].chapters_seen,
    # so a chapter whose extraction yielded only timeline/settings/summary (0
    # facts, 0 characters) left no trace and was RE-EXTRACTED on every redispatch.
    # That is why continuity never converges on a giant (War & Peace / Les Mis):
    # at ~7 min/chapter local it times out mid-book, and the next attempt redoes
    # the same factless chapters instead of advancing — exhausting REDISPATCH_CAP.
    # Mirror character_clerk: the per-chapter checkpoint files are canonical;
    # rebuild the inventory deterministically from them at run start (merge is an
    # idempotent accumulate), and skip any chapter that already has a checkpoint.
    cdir = continuity_dir(args.manuscript_id) / "per_chapter"
    if args.force:
        inventory, already_extracted = {}, set()
    else:
        inventory, already_extracted = rebuild_from_checkpoints(chapters, cdir)
        if already_extracted:
            save_inventory(args.manuscript_id, inventory)
            print(f"  resumed {len(already_extracted)} chapter(s) from "
                  f"per_chapter checkpoints")

    # P1 (giant-pipeline throughput): the per-chapter LLM extraction is the
    # dominant wall-clock on a giant (~7 min/chapter → ~43h serial on a
    # 365-chapter book). extract_chapter is STATELESS — each chapter conditions
    # only on its own text + the fixed structure_summary, NOT on a fed-forward
    # running inventory — so the calls are embarrassingly parallel. When
    # --parallel N>1, run the pending chapters' LLM calls concurrently up front
    # (mirrors the evaluate stage's ThreadPoolExecutor); the loop below then
    # consumes the cached results, so the merge + atomic checkpoint stay
    # single-threaded and the on-disk output is byte-identical to a serial run
    # (same chapter-order merge). --parallel<=1 (the default, and what every
    # in-flight run invokes) leaves the loop's inline extract_chapter call
    # untouched → non-disruptive to a running pipeline.
    parallel = getattr(args, "parallel", 0)
    pre_extracted: dict[int, tuple] = {}  # chapter index -> (extraction, elapsed)
    if parallel and parallel > 1:
        pending = [c for c in chapters
                   if args.force or c["index"] not in already_extracted]
        if pending:
            print(f"  parallel mode: {parallel} workers "
                  f"({len(pending)} chapter(s))")

            def _extract_timed(c):
                t0 = time.time()
                return (extract_chapter(args.manuscript_id, c,
                                        structure_summary), time.time() - t0)

            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=parallel) as pool:
                futures = {pool.submit(_extract_timed, c): c for c in pending}
                for future in concurrent.futures.as_completed(futures):
                    c = futures[future]
                    pre_extracted[c["index"]] = future.result()

    processed = 0
    for c in chapters:
        if c["index"] in already_extracted and not args.force:
            print(f"  skip #{c['index']} '{c['title']}' (checkpoint present)")
            continue
        print(f"  extract #{c['index']} '{c['title']}' "
              f"({c['word_count']} words)...", flush=True)
        if c["index"] in pre_extracted:
            extraction, elapsed = pre_extracted[c["index"]]
        else:
            t0 = time.time()
            extraction = extract_chapter(args.manuscript_id, c, structure_summary)
            elapsed = time.time() - t0
        if extraction is None:
            print(f"    skip (empty or extraction failed)")
            continue
        n_chars = len(extraction.get("characters", []))
        n_facts = len(extraction.get("established_facts", []))
        n_events = len(extraction.get("timeline_events", []))
        print(f"    ok ({elapsed:.1f}s): {n_chars} characters, "
              f"{n_facts} facts, {n_events} events")
        inventory = merge_inventory(inventory, extraction)
        save_inventory(args.manuscript_id, inventory)
        cdir.mkdir(exist_ok=True)
        # Atomic checkpoint write: the per-chapter file is the resume key, so a
        # SIGKILL (hard timeout) mid-write must not leave a torn JSON that the
        # next attempt either re-extracts (loses progress) or — worse — half-reads.
        tmp = cdir / f"chapter_{c['index']:02d}.json.tmp"
        tmp.write_text(json.dumps(extraction, indent=2, ensure_ascii=False))
        tmp.replace(cdir / f"chapter_{c['index']:02d}.json")
        already_extracted.add(c["index"])
        processed += 1

    print(f"\nExtracted {processed} chapter(s).")

    # L2 #6: collapse alias/patronymic/diminutive fragments of one character into
    # a single entry (continuity keyed by raw extracted name → one person split
    # into many; anna_karenina fragmented to 196 keys). Conservative, deterministic
    # coreference run on the FINAL aggregate only — per_chapter checkpoints stay
    # raw so the A6 resume key is byte-stable. Idempotent: re-running canonicalize
    # on an already-canonical inventory is a no-op.
    raw_char_count = len(inventory.get("characters", {}))
    canon_chars, alias_map = canonicalize_characters(inventory.get("characters", {}))
    inventory["characters"] = canon_chars
    if alias_map:
        inventory["alias_map"] = alias_map
    elif "alias_map" in inventory:
        del inventory["alias_map"]
    save_inventory(args.manuscript_id, inventory)
    if raw_char_count != len(canon_chars):
        print(f"  coreference: {raw_char_count} raw name-forms → "
              f"{len(canon_chars)} characters ({len(alias_map)} folded)")

    chars = inventory.get("characters", {})
    facts = inventory.get("established_facts", [])
    n_chars = len(chars)
    n_facts = len(facts)
    n_timeline = len(inventory.get('timeline', []))
    n_settings = len(inventory.get('settings', {}))
    print(f"Inventory: {n_chars} characters, {n_facts} facts, "
          f"{n_timeline} timeline events, {n_settings} settings")

    if processed > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
        post_as_webhook("Continuity Clerk",
             f"**Continuity extraction complete** for `{args.manuscript_id}`: "
             f"{processed} chapters processed — {n_chars} characters, "
             f"{n_facts} facts, {n_timeline} timeline events")

    return 0


def cmd_show(args: argparse.Namespace) -> int:
    inventory = load_inventory(args.manuscript_id)
    if not inventory:
        print("No continuity inventory found. Run `build` first.")
        return 1

    chars = inventory.get("characters", {})
    print(f"=== {args.manuscript_id} Continuity Inventory ===\n")
    print(f"Characters ({len(chars)}):")
    for name, data in sorted(chars.items(),
                              key=lambda x: x[1].get("first_seen", 999)):
        chs = data.get("chapters_seen", [])
        details = "; ".join(data.get("details", [])[:3])
        print(f"  {name} (chapters {chs[:5]}{'...' if len(chs) > 5 else ''})")
        if details:
            print(f"    {details}")

    facts = inventory.get("established_facts", [])
    print(f"\nEstablished facts ({len(facts)}):")
    for f in facts[-20:]:
        print(f"  ch{f.get('source_chapter', '?')}: {f['fact'][:100]}")

    settings = inventory.get("settings", {})
    print(f"\nSettings ({len(settings)}):")
    for name, data in sorted(settings.items()):
        print(f"  {name}: {data.get('details', '')[:80]}")

    return 0


def cmd_context(args: argparse.Namespace) -> int:
    inventory = load_inventory(args.manuscript_id)
    if not inventory:
        print("No continuity inventory found. Run `build` first.")
        return 1
    ctx = generate_context(inventory, args.chapter)
    if ctx:
        print(ctx)
    else:
        print("(no context available for this chapter)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="continuity_clerk",
        description="Continuity Clerk — cross-chapter entity and fact tracking.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build",
                             help="Extract entities from evaluated chapters.")
    p_build.add_argument("manuscript_id")
    p_build.add_argument("--chapter", type=int,
                         help="Extract only this chapter.")
    p_build.add_argument("--force", action="store_true",
                         help="Re-extract chapters already in the inventory.")
    p_build.add_argument("--model", choices=backend_choices(), default="qwen",
                         help="LLM backend (A6: the pipeline forwards --model so "
                              "cloud-lane works run continuity on DeepSeek; "
                              "default qwen = local $0).")
    p_build.add_argument("--parallel", type=int, default=0, metavar="N",
                         help="Extract N chapters concurrently (P1 giant-pipeline "
                              "throughput). extract_chapter is stateless, so the "
                              "on-disk output is identical to serial. Default: "
                              "sequential.")
    p_build.set_defaults(func=cmd_build)

    p_show = sub.add_parser("show",
                            help="Display the continuity inventory.")
    p_show.add_argument("manuscript_id")
    p_show.set_defaults(func=cmd_show)

    p_ctx = sub.add_parser("context",
                           help="Generate context string for a chapter.")
    p_ctx.add_argument("manuscript_id")
    p_ctx.add_argument("--chapter", type=int, required=True,
                       help="Generate context for chapters before this one.")
    p_ctx.set_defaults(func=cmd_context)

    args = ap.parse_args(argv)
    if getattr(args, "model", None):
        set_backend(args.model)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
