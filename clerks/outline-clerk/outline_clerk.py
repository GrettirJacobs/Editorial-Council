#!/usr/bin/env python3
"""Outline Clerk — Matrix #58.

Extracts a multidimensional relational outline from an existing manuscript.
Produces cross-referenced structural map (outline.json) and human-readable
rendering (outline.md).

Four-phase pipeline:
  Phase 1 — Deterministic setup (chapter skeleton, scene detection)
  Phase 2 — LLM extraction (qwen2.5:14b, chapter-by-chapter, sequential)
  Phase 3 — Deterministic compilation (registries, cross-validation)
  Phase 4 — Render (JSON → Markdown)

Follows the Continuity Clerk architecture pattern: LLM extraction,
incremental inventory, context generation for downstream consumers.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

# A6: per_chapter checkpoint identity. Bumped only when the extraction format or
# semantics change (forces re-extraction of older checkpoints). The checkpoint
# carries a `_ckpt` envelope (schema + source hash + slug) so a resume can reject
# a checkpoint that belongs to a different chapter/source (re-split, re-ingest) or
# an older format — the silent wrong-chapter merge risk on giants.
CHECKPOINT_SCHEMA = 1


def _source_sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _checkpoint_valid(loaded, sk: dict) -> bool:
    """Whether a loaded per-chapter checkpoint may be resumed for skeleton `sk`.

    (1) SHAPE: must be a dict whose `scenes` is a list — so a `{}` / null / [] /
        truncated-but-parseable file is re-extracted, never counted as a yielded
        chapter that would overwrite a good outline.json (the PC(3) guard counts
        resumed chapters). (2) IDENTITY: if it carries a `_ckpt` envelope, it must
        match this chapter's index + source hash + schema — so a re-split /
        re-ingest / format change forces re-extraction instead of silently merging
        a stale extraction under the wrong chapter (the giant-book corruption risk).
        Legacy checkpoints (pre-A6, no `_ckpt`) are accepted on shape alone so the
        existing on-disk giant per_chapter sets still resume.
    """
    if not isinstance(loaded, dict) or not isinstance(loaded.get("scenes"), list):
        return False
    meta = loaded.get("_ckpt")
    if isinstance(meta, dict):
        if meta.get("schema") != CHECKPOINT_SCHEMA:
            return False
        if meta.get("index") != sk.get("index"):
            return False
        if meta.get("source_sha") != _source_sha(sk.get("text", "")):
            return False
    return True

# Shared infrastructure.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    call_llm, parse_json_fence, manuscript_dir, set_backend, get_backend,
    backend_label, backend_choices, MODEL_BACKENDS, OLLAMA_MODEL,
    MANUSCRIPTS_ROOT,
)

from scene_detector import detect_scene_breaks, split_into_scenes
from outline_schema import validate_outline
from outline_events import EventStore, project_outline

VERSION = "1.3.0"

CLERK_ROOT = Path(__file__).resolve().parent
EXTRACTION_PROMPT_PATH = CLERK_ROOT / "extraction_prompt.txt"
ENRICHMENT_PROMPT_PATH = CLERK_ROOT / "enrichment_prompt.txt"

MAX_RETRIES = 3

# Dynamic Steering Clerk integration (Path β-refined, validated April 26).
# Optional augmentation: when enrich is invoked with --dsc-axis/--dsc-pole, the
# steered DSC produces 500-token observer commentary on the chapter excerpt;
# the cloud LLM consumes (chapter + existing extraction + commentary) and the
# steering biases what gets surfaced in the JSON enrichment. The HTTP call,
# directive parsing, CLI flags, and commentary-block templating live in
# shared/dsc_client.py (factored at 2nd-clerk wiring per the ≥3-call-sites
# refactor threshold).
from dsc_client import (  # noqa: E402
    DSC_AXES, DSC_SCALE_MAX,
    call_dsc_commentary, add_dsc_cli_args, parse_dsc_directive,
    format_commentary_block,
)


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def outline_dir(mid: str) -> Path:
    d = manuscript_dir(mid) / "outline"
    d.mkdir(parents=True, exist_ok=True)
    return d


def event_store(mid: str) -> EventStore:
    """Get or create the event store for a manuscript."""
    return EventStore(outline_dir(mid) / "events.db")


def load_manifest(mid: str) -> dict:
    p = manuscript_dir(mid) / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def load_continuity_inventory(mid: str) -> dict | None:
    p = manuscript_dir(mid) / "continuity" / "inventory.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def load_existing_outline(mid: str) -> dict | None:
    p = outline_dir(mid) / "outline.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def load_voice_narration(mid: str) -> dict | None:
    """The voice clerk's narration signal ({"dominant","shifts",...}) from
    voice_profile.json — the structural discriminator for the narrator-overcount
    fold. None when voice hasn't run yet (the fold then no-ops, conservative)."""
    p = manuscript_dir(mid) / "voice" / "voice_profile.json"
    if p.exists():
        try:
            return (json.loads(p.read_text()) or {}).get("narration")
        except (ValueError, OSError):
            return None
    return None


def save_outline(mid: str, data: dict) -> None:
    p = outline_dir(mid) / "outline.json"
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def save_narrative_structure(mid: str, data: dict) -> None:
    p = outline_dir(mid) / "narrative_structure.json"
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Narrative structure (L2 #5) — deterministic frame/multi-narrator detection
# ---------------------------------------------------------------------------
#
# Multi-narrator / frame structure (Frankenstein = Walton → Victor → Creature)
# is latent in the outline (per-chapter `pov` + plot_threads typed "framing")
# but never propagated downstream, so continuity/voice collapse it to one layer.
# This producer derives an OUTLINE-sourced (not detection-sourced — plot_detect
# needs Neo4j, absent on corpus machines) narrative_structure dict for the
# consumers + the brief. Deterministic, no LLM.
#
# REAL-DATA HAZARD: raw distinct-pov counts false-positive everywhere (Jane Eyre
# = 9 misspelling-variants of one narrator). So pov ids are NORMALIZED and
# clustered (shared significant token) before counting, and a narrator cluster
# counts only above a chapter-coverage floor (>=2 chapters OR >=~10% of chapters).

# Reuse the continuity clerk's normalization primitives if importable (token-set
# clustering family), else a small local fallback — same case/punct/translit fold.
try:  # pragma: no cover - import path varies by harness
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "continuity-clerk"))
    from alias_resolver import _normalize as _ar_normalize, _translit as _ar_translit
except Exception:  # noqa: BLE001 - any import failure → local fallback
    _ar_normalize = None
    _ar_translit = None

_NS_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_NS_WS = re.compile(r"\s+")
# Split tokens on whitespace AND underscores: real pov values are char_* slugs
# (`char_jane_eyre`, `char_i_jane_eyre`), and `\w` keeps underscores, so without
# this a whole slug is one token and misspelling variants of one narrator never
# share a token to cluster on (the exact "Jane Eyre = 9 variants → 4 narrators"
# real-data over-count the clustering exists to prevent; the prior tests only
# used space-separated display names, so the slug shape went uncaught).
_NS_TOKEN_SPLIT = re.compile(r"[\s_]+")
# POV tokens that carry no identity (don't cluster narrators on them). `char` is
# the slug prefix; `i` is the first-person marker captured in `char_i_<name>`
# povs; `new` is the extractor's newly-introduced-character marker (`new_<name>`)
# — none distinguishes a narrator.
_NS_STOPWORDS = frozenset({
    "the", "a", "an", "of", "and", "narrator", "pov", "point", "view",
    "mr", "mrs", "ms", "dr", "miss", "lord", "lady", "captain",
    "char", "i", "new",
})


def _ns_normalize(pov) -> str:
    if not isinstance(pov, str):
        return ""
    if _ar_normalize is not None and _ar_translit is not None:
        return _ar_translit(_ar_normalize(pov))
    return _NS_WS.sub(" ", _NS_PUNCT.sub(" ", pov.lower())).strip()


def _ns_tokens(norm: str) -> frozenset:
    return frozenset(t for t in _NS_TOKEN_SPLIT.split(norm)
                     if t and t not in _NS_STOPWORDS)


def _ns_edit_close(a: str, b: str, max_d: int = 2) -> bool:
    """True if `a`,`b` are the same name token modulo spelling noise / a short
    form: a prefix relation (>=4 chars: "huck" of "huckleberry") or a bounded
    Levenshtein distance <= max_d ("eyre"/"eyer"). False for two genuinely
    different names ("charles"/"emilia", "nicholas"/"petya")."""
    if a == b:
        return True
    if (a.startswith(b) or b.startswith(a)) and min(len(a), len(b)) >= 4:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return False
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[lb] <= max_d


def _ns_same_narrator(ta: frozenset, tb: frozenset) -> bool:
    """Whether two normalized pov token-sets denote the SAME narrator.

    Folds misspelling variants and short forms of one name — they share a token
    AND every distinctive remaining token on the smaller side is a spelling
    variant / short form (`_ns_edit_close`) of a remaining token on the larger
    side. Does NOT fold two distinct people who merely share a family/given name
    (`char_charles_gould` vs `char_emilia_gould` share "gould" but "charles" and
    "emilia" are different names; the Rostov siblings share "rostov"). This is
    the discriminator a bare shared-token test lacks — shared-surname families
    would otherwise collapse into one narrator."""
    if not (ta & tb):
        return False
    only_a, only_b = ta - tb, tb - ta
    if not only_a or not only_b:
        return True  # subset — a short form ({"huck"} ⊆ {"huck", "finn"})
    small, large = (only_a, only_b) if len(only_a) <= len(only_b) else (only_b, only_a)
    return all(any(_ns_edit_close(s, l) for l in large) for s in small)


# Fraction of decided chapters that may read first-person before a third-dominant
# book counts as a genuine person-SHIFT (a real embedded first-person narrator)
# rather than dialogue-heavy noise. Anna Karenina reads first in 6/239 chapters
# (~2.5%) — stray dialogue-`I`, not a narrator — so the fold still fires; a book
# with a substantial first-person stratum stays multi-narrator.
_NS_FIRST_PERSON_NOISE_FRAC = 0.10


def _narration_is_single_omniscient(narration) -> bool:
    """Whether the voice clerk's narration signal denotes ONE omniscient (third)
    narrator — the precondition for collapsing focalized character POVs.

    True only when dominant=='third' and the person-shift is negligible: either
    no shift at all, or the first-person stratum is below the noise floor (stray
    dialogue-`I` in an otherwise third-person book, not an embedded first-person
    narrator). Missing/empty/non-third narration → False (conservative: never
    collapse a genuine multi-narrator frame on absent evidence)."""
    if not isinstance(narration, dict):
        return False
    if narration.get("dominant") != "third":
        return False
    if not narration.get("shifts"):
        return True
    dist = narration.get("distribution") or {}
    if not isinstance(dist, dict):
        return False
    decided = sum(v for v in dist.values() if isinstance(v, (int, float)))
    first = dist.get("first", 0) or 0
    if not decided:
        return False
    return (first / decided) <= _NS_FIRST_PERSON_NOISE_FRAC


def compute_narrative_structure(
    outline: dict,
    narration: dict | None = None,
    form: str | None = None,
) -> dict:
    """Derive the narrative_structure dict from an assembled outline (no LLM).

    Schema:
      {"narrators": [{"pov_id": str, "chapter_count": int}],
       "narrator_count": int | None, "frame_detected": bool,
       "framing_threads": [str], "multi_pov": bool, "source": "outline"}

    `narration` (the voice clerk's voice_profile.json `narration` block:
    {"dominant", "shifts", "distribution", "chapters"}) is the structural
    discriminator the bare per-chapter pov count lacks: a third-person omniscient
    book lists many `char_*` POVs that are FOCALIZATION centers, not nested
    narrators. When narration is third-dominant with no real person-shift (and no
    typed framing thread), those focalized character POVs collapse to a single
    omniscient narrator. Genuine multi-narrator frames (Frankenstein, Dracula)
    read first/mixed or person-shift in the voice signal, so they never collapse.

    `form` (the manifest's form field; absent on old works → prose) suppresses the
    narrator count for dramatic works — a play has NO narrator, so narrator_count
    becomes None ('n/a — dramatic form' at the brief), not a category-error 0.
    """
    chapters = outline.get("chapters", {}) or {}
    ch_items = list(chapters.values()) if isinstance(chapters, dict) else list(chapters)
    total = len(ch_items)

    # Count chapters per normalized pov, keeping a display label per norm key.
    per_norm_count: dict[str, int] = {}
    per_norm_label: dict[str, str] = {}
    for ch in ch_items:
        if not isinstance(ch, dict):
            continue
        norm = _ns_normalize(ch.get("pov"))
        if not norm:
            continue
        per_norm_count[norm] = per_norm_count.get(norm, 0) + 1
        per_norm_label.setdefault(norm, str(ch.get("pov")))

    # Cluster normalized pov keys that denote the same narrator (folds
    # misspelling variants + short forms: "Jane Eyre"/"Jane Erye",
    # "Huckleberry Finn"/"Huck Finn" — see _ns_same_narrator). Two distinct
    # people sharing a family/given name (the Gould spouses, the Rostov siblings)
    # are kept apart. Keys sharing no significant token stay distinct.
    keys = list(per_norm_count)
    parent = {k: k for k in keys}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    toks = {k: _ns_tokens(k) for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if _ns_same_narrator(toks[a], toks[b]):
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

    clusters: dict[str, list[str]] = {}
    for k in keys:
        clusters.setdefault(_find(k), []).append(k)

    framing_threads = sorted(
        pt_id for pt_id, pt in (outline.get("plot_threads", {}) or {}).items()
        if isinstance(pt, dict) and pt.get("type") == "framing"
    )
    # Tokens that appear in a framing-thread id (e.g. "walton" in
    # "walton_frame") — a frame-anchoring narrator is genuine even at 1 chapter.
    frame_tokens: set[str] = set()
    for ft in framing_threads:
        frame_tokens |= set(_ns_tokens(_ns_normalize(ft.replace("_", " "))))

    # A cluster is a real narrator if it clears the chapter-coverage floor
    # (>=2 chapters OR >=~10% of chapters — the OR's looser bar, so genuine
    # narrators in a short book survive) OR it anchors a framing thread (so a
    # brief frame narrator like Walton×1 still counts). Orphan misspelling
    # singletons that share no token with a larger cluster AND no framing thread
    # fall below the floor and are dropped — the false-positive guard.
    pct_floor = -(-total // 10) if total else 2  # ceil(10%)
    narrators = []
    # An explicit "omniscient" pov label is narration, NOT a character-narrator,
    # and it is positive evidence the book is omniscient (so its multiple POVs are
    # focalization centers, not nested narrators — i.e. NOT a frame narrative).
    # Drop such clusters from the narrator list AND suppress the count-based frame
    # heuristic for this book (a real typed framing thread still wins below).
    # Zero-regression on the corpus: no genuine frame narrative (Frankenstein,
    # Dracula, Wuthering Heights, The Time Machine, …) carries an "omniscient" pov
    # — they rely on named/first-person narrators, so frame stays detected for
    # them. The remaining focalization-vs-narrator over-count on label-free
    # omniscient books (Anna Karenina, Middlemarch) needs the structural
    # discriminator and is intentionally out of scope here.
    omniscient_present = False
    for members in clusters.values():
        count = sum(per_norm_count[m] for m in members)
        # Match the original display label, not the normalized key: the optional
        # Arabic-translit normalize path mangles "omniscient" -> "omniscint".
        if any("omniscient" in per_norm_label[m].lower() for m in members):
            if count >= 2 or count >= pct_floor:  # floor-gated: a 1-off mislabel
                omniscient_present = True          # must not declare the book omni
            continue
        member_tokens = set().union(*(toks[m] for m in members)) if members else set()
        is_frame_narrator = bool(member_tokens & frame_tokens)
        if not (count >= 2 or count >= pct_floor or is_frame_narrator):
            continue
        # Display id = the label of the highest-count member.
        head = max(members, key=lambda m: per_norm_count[m])
        narrators.append({"pov_id": per_norm_label[head], "chapter_count": count})
    narrators.sort(key=lambda n: (-n["chapter_count"], n["pov_id"]))

    narrator_count = len(narrators)

    # NARRATOR-OVERCOUNT FOLD: a third-person-omniscient book lists many
    # focalized `char_*` POVs that are focalization centers, not nested
    # narrators. When the voice clerk's narration signal says the book is
    # third-dominant with no real person-shift — AND there is no typed framing
    # thread (a genuine frame always wins) — collapse those focalized POVs to a
    # single omniscient narrator. GUARDS: no-op when already <=1 narrator (don't
    # fabricate a merge), and only fires on third-dominant + negligible shift
    # (a first/mixed-dominant or person-shifting book is a genuine multi-narrator
    # frame — Frankenstein/Dracula — and is left untouched). A first-person-
    # retrospective novel that reads "third" by pronoun ratio (My Ántonia: one
    # char_i pov) already has narrator_count==1 → the <=1 guard makes it a no-op.
    if (narrator_count >= 2 and not framing_threads
            and _narration_is_single_omniscient(narration)):
        head = max(narrators, key=lambda n: n["chapter_count"])
        narrators = [{"pov_id": head["pov_id"],
                      "chapter_count": sum(n["chapter_count"] for n in narrators)}]
        narrator_count = 1

    # DRAMATIC FORM: a play has no narrator. Emit None (rendered as
    # 'n/a — dramatic form' by the brief), never a category-error 0.
    if (form or "").lower() == "drama":
        return {
            "narrators": [],
            "narrator_count": None,
            "frame_detected": False,
            "framing_threads": framing_threads,
            "multi_pov": False,
            "source": "outline",
        }

    return {
        "narrators": narrators,
        "narrator_count": narrator_count,
        "frame_detected": bool(framing_threads) or (
            narrator_count >= 2 and not omniscient_present),
        "framing_threads": framing_threads,
        "multi_pov": narrator_count >= 2,
        "source": "outline",
    }


def load_extraction_prompt() -> str:
    return EXTRACTION_PROMPT_PATH.read_text().strip()


# ---------------------------------------------------------------------------
# Continuity Clerk integration
# ---------------------------------------------------------------------------

def _slugify(name: str) -> str:
    """Turn a character name into a slug: 'Elena De Vries' → 'char_elena_de_vries'."""
    s = name.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return f"char_{s}" if s else "char_unknown"


def build_character_index(inventory: dict) -> dict[str, str]:
    """Map character names and aliases to char_* slugs.

    Returns {lowercase_name: char_slug} for lookup during extraction.
    """
    index: dict[str, str] = {}
    for name, data in inventory.get("characters", {}).items():
        slug = _slugify(name)
        index[name.lower()] = slug
        # Add common short forms (first name, last name).
        parts = name.split()
        for part in parts:
            if len(part) > 2:  # skip initials
                index.setdefault(part.lower(), slug)
    return index


def build_character_context(inventory: dict, max_chars: int = 1500) -> str:
    """Compact character list for injection into LLM prompt."""
    chars = inventory.get("characters", {})
    lines = []
    for name, data in sorted(chars.items(),
                              key=lambda x: x[1].get("first_seen", 999)):
        slug = _slugify(name)
        details = "; ".join(str(d) for d in (data.get("details") or [])[:3])
        line = f"  {slug}: {name}"
        if details:
            line += f" ({details})"
        lines.append(line)
    result = "KNOWN CHARACTERS:\n" + "\n".join(lines)
    return result[:max_chars]


def build_fact_context(inventory: dict, up_to_chapter: int,
                       max_chars: int = 800) -> str:
    """Compact fact/event list for injection into LLM prompt."""
    parts = []

    facts = inventory.get("established_facts", [])
    relevant = [f for f in facts
                if f.get("source_chapter", 0) < up_to_chapter]
    if relevant:
        fact_lines = []
        for i, f in enumerate(relevant[-20:]):  # last 20
            fact_lines.append(f"  fact_{i:03d}: {f['fact'][:80]}")
        parts.append("ESTABLISHED FACTS:\n" + "\n".join(fact_lines))

    timeline = inventory.get("timeline", [])
    relevant_events = [e for e in timeline
                       if e.get("source_chapter", 0) < up_to_chapter]
    if relevant_events:
        event_lines = []
        for i, e in enumerate(relevant_events[-15:]):  # last 15
            evt = e.get("event", str(e))[:80]
            event_lines.append(f"  event_{i:03d}: {evt}")
        parts.append("TIMELINE EVENTS:\n" + "\n".join(event_lines))

    result = "\n\n".join(parts)
    return result[:max_chars]


# ---------------------------------------------------------------------------
# Tiered registry context (design doc §, Open Question #2)
# ---------------------------------------------------------------------------

def build_compact_registry(outline: dict) -> str:
    """Tier 1 — slim index of all known entities (IDs + names only)."""
    parts = []

    threads = outline.get("plot_threads", {})
    if threads:
        items = []
        for pt_id, pt in threads.items():
            status = "resolved" if pt.get("resolved") else "active"
            items.append(f"{pt_id} ({pt.get('name', '?')}, {status})")
        parts.append("PLOT THREADS: " + "; ".join(items))

    themes = outline.get("themes", {})
    if themes:
        items = [f"{th_id} ({th.get('name', '?')})"
                 for th_id, th in themes.items()]
        parts.append("THEMES: " + "; ".join(items))

    seeds = outline.get("seeds", {})
    open_seeds = {sid: s for sid, s in seeds.items() if not s.get("paid")}
    if open_seeds:
        items = []
        for sid, s in open_seeds.items():
            planted = s.get("planted", "?")
            items.append(f"{sid} (planted {planted}: {s.get('description', '?')[:40]})")
        parts.append("OPEN SEEDS: " + "; ".join(items))

    return "\n".join(parts)


def build_targeted_context(outline: dict, chapter_text: str,
                           char_index: dict[str, str],
                           prev_chapters: list[str],
                           max_chars: int = 1500) -> str:
    """Tier 2 — full details for entities likely relevant to this chapter."""
    parts = []

    # Characters mentioned in chapter text.
    mentioned_chars = set()
    text_lower = chapter_text.lower()
    for name, slug in char_index.items():
        if name in text_lower:
            mentioned_chars.add(slug)

    # Plot threads active in adjacent chapters.
    active_threads = set()
    scenes = outline.get("scenes", {})
    for sc_id, sc in scenes.items():
        if sc.get("chapter") in prev_chapters:
            for pt in sc.get("plot_threads", []):
                active_threads.add(pt)

    if active_threads:
        thread_details = []
        for pt_id in active_threads:
            pt = outline.get("plot_threads", {}).get(pt_id)
            if pt:
                thread_details.append(
                    f"  {pt_id}: {pt.get('name', '?')} — {pt.get('summary', '')[:80]}")
        if thread_details:
            parts.append("ACTIVE THREAD DETAILS:\n" + "\n".join(thread_details))

    # Open seeds (unpaid) — always include full detail, these need watching.
    seeds = outline.get("seeds", {})
    open_seeds = {sid: s for sid, s in seeds.items() if not s.get("paid")}
    if open_seeds:
        seed_details = []
        for sid, s in open_seeds.items():
            seed_details.append(
                f"  {sid}: {s.get('description', '?')[:80]} "
                f"(planted {s.get('planted', '?')}, thread {s.get('plot_thread', 'none')})")
        if seed_details:
            parts.append("OPEN SEED DETAILS:\n" + "\n".join(seed_details))

    result = "\n\n".join(parts)
    return result[:max_chars]


# ---------------------------------------------------------------------------
# Phase 1 — Deterministic setup
# ---------------------------------------------------------------------------

def phase1_build_skeleton(mid: str) -> tuple[list[dict], dict | None]:
    """Read chapters, detect scene breaks, load continuity inventory.

    Returns (chapter_skeletons, continuity_inventory_or_None).
    """
    manifest = load_manifest(mid)
    inventory = load_continuity_inventory(mid)

    skeletons = []
    for ch in manifest["chapters"]:
        cdir = manuscript_dir(mid) / "chapters" / ch["slug"]
        text_path = cdir / "text.txt"
        text = ""
        if text_path.exists():
            text = text_path.read_text(encoding="utf-8")

        breaks = detect_scene_breaks(text)
        scene_texts = split_into_scenes(text, breaks)

        skeletons.append({
            "index": ch["index"],
            "title": ch["title"],
            "slug": ch["slug"],
            "word_count": ch["word_count"],
            "text": text,
            "scene_breaks": breaks,
            "scene_texts": scene_texts,
            "scene_count": max(len(scene_texts), 1),
        })

    return skeletons, inventory


# ---------------------------------------------------------------------------
# Phase 2 — LLM extraction
# ---------------------------------------------------------------------------

def _build_extraction_input(
    skeleton: dict,
    inventory: dict | None,
    char_index: dict[str, str],
    running_outline: dict,
    system_prompt: str,
) -> tuple[str, str]:
    """Build the system prompt and user prompt for one chapter extraction."""
    ch_idx = skeleton["index"]

    # User prompt parts.
    parts = []

    # Continuity context.
    if inventory:
        parts.append(build_character_context(inventory))
        parts.append("")
        parts.append(build_fact_context(inventory, ch_idx))
        parts.append("")

    # Tiered registry context.
    compact = build_compact_registry(running_outline)
    if compact:
        parts.append("EXISTING OUTLINE REGISTRY:\n" + compact)
        parts.append("")

    # Targeted enrichment (Tier 2).
    prev_chs = [f"ch_{i:02d}" for i in range(max(1, ch_idx - 3), ch_idx)]
    targeted = build_targeted_context(
        running_outline, skeleton["text"], char_index, prev_chs)
    if targeted:
        parts.append("CONTEXT FOR THIS CHAPTER:\n" + targeted)
        parts.append("")

    # Provisional scene breaks.
    if skeleton["scene_breaks"]:
        break_desc = ", ".join(
            f"line {b.line_number} ({b.marker_type})"
            for b in skeleton["scene_breaks"])
        parts.append(f"PROVISIONAL SCENE BREAKS: {break_desc}")
    else:
        parts.append("PROVISIONAL SCENE BREAKS: none detected (single scene)")
    parts.append("")

    # Chapter text.
    text = skeleton["text"]
    # Truncate very long chapters to avoid token overflow.
    if len(text) > 15000:
        text = text[:15000] + "\n\n[... chapter truncated at 15000 chars ...]"
    parts.append(f"CHAPTER {ch_idx}: \"{skeleton['title']}\"\n---\n{text}")

    return system_prompt, "\n".join(parts)


def phase2_extract_chapter(
    skeleton: dict,
    inventory: dict | None,
    char_index: dict[str, str],
    running_outline: dict,
    system_prompt: str,
) -> dict | None:
    """Extract structural outline from one chapter via LLM.

    Returns the parsed extraction dict, or None on failure.
    """
    sys_prompt, user_prompt = _build_extraction_input(
        skeleton, inventory, char_index, running_outline, system_prompt)

    for attempt in range(1, MAX_RETRIES + 1):
        raw = call_llm(user_prompt, system=sys_prompt)
        if not raw:
            if attempt < MAX_RETRIES:
                print(f"    attempt {attempt}/{MAX_RETRIES}: no response — retrying")
                time.sleep(2)
                continue
            return None

        parsed = parse_json_fence(raw)
        if parsed is not None:
            return parsed

        if attempt < MAX_RETRIES:
            print(f"    attempt {attempt}/{MAX_RETRIES}: JSON parse failed — retrying")
            time.sleep(2)
        else:
            print(f"    FAIL after {MAX_RETRIES} attempts: could not parse JSON")
            # Save raw response for debugging.
            per_ch = outline_dir(skeleton.get("_mid", "")) / "per_chapter"
            per_ch.mkdir(exist_ok=True)
            (per_ch / f"chapter_{skeleton['index']:02d}_raw.txt").write_text(
                raw, encoding="utf-8")

    return None


def _merge_extraction_into_outline(
    extraction: dict,
    ch_idx: int,
    ch_title: str,
    scene_count_heuristic: int,
    running_outline: dict,
) -> None:
    """Merge one chapter's extraction into the running outline (in place)."""
    ch_id = f"ch_{ch_idx:02d}"

    scenes_raw = extraction.get("scenes", [])
    if not scenes_raw:
        # Fallback: single scene for the whole chapter.
        scenes_raw = [{
            "sequence": 1,
            "summary": extraction.get("chapter_summary", ""),
            "characters_present": [],
            "plot_threads": [],
            "themes": [],
            "continuity_refs": [],
            "seeds_planted": [],
            "seeds_paid": [],
            "tension": "static",
        }]

    scene_ids = []
    for sc in scenes_raw:
        if not isinstance(sc, dict):
            continue  #: LLM may emit a non-dict scene element
        seq = sc.get("sequence", len(scene_ids) + 1)
        sc_id = f"sc_{ch_idx:02d}_{seq:02d}"
        scene_ids.append(sc_id)

        # Process seeds_planted — extract new seed definitions.
        planted_slugs = []
        for seed_entry in (sc.get("seeds_planted") or []):
            if isinstance(seed_entry, str):
                planted_slugs.append(seed_entry)
            elif isinstance(seed_entry, dict):
                slug = seed_entry.get("slug", "")
                if slug:
                    planted_slugs.append(slug)
                    # Register the new seed.
                    if slug not in running_outline["seeds"]:
                        running_outline["seeds"][slug] = {
                            "type": seed_entry.get("type", "foreshadowing"),
                            "planted": sc_id,
                            "paid": None,
                            "plot_thread": seed_entry.get("plot_thread"),
                            "description": seed_entry.get("description", ""),
                        }

        # Process seeds_paid — mark existing seeds as paid.
        paid_slugs = []
        for seed_ref in (sc.get("seeds_paid") or []):
            if isinstance(seed_ref, str) and seed_ref in running_outline["seeds"]:
                running_outline["seeds"][seed_ref]["paid"] = sc_id
                paid_slugs.append(seed_ref)

        running_outline["scenes"][sc_id] = {
            "chapter": ch_id,
            "sequence": seq,
            "location": sc.get("location"),
            "time_marker": sc.get("time_marker"),
            "characters_present": sc.get("characters_present", []),
            "plot_threads": sc.get("plot_threads", []),
            "themes": sc.get("themes", []),
            "continuity_refs": sc.get("continuity_refs", []),
            "seeds_planted": planted_slugs,
            "seeds_paid": paid_slugs,
            "tension": sc.get("tension", "static"),
            "summary": sc.get("summary", ""),
        }

    # Register chapter.
    running_outline["chapters"][ch_id] = {
        "title": ch_title,
        "word_count": 0,  # filled in later from skeleton
        "pov": extraction.get("chapter_pov"),
        "scenes": scene_ids,
        "summary": extraction.get("chapter_summary", ""),
    }

    # Register new plot threads.
    for pt in (extraction.get("new_plot_threads") or []):
        if not isinstance(pt, dict):
            continue
        slug = pt.get("slug", "")
        if slug and slug not in running_outline["plot_threads"]:
            running_outline["plot_threads"][slug] = {
                "name": pt.get("name", slug),
                "type": pt.get("type", "subplot"),
                "introduced": scene_ids[0] if scene_ids else ch_id,
                "resolved": None,
                "chapters_active": [ch_id],
                "dependencies": [],
                "summary": pt.get("summary", ""),
            }

    # Register new themes.
    for th in (extraction.get("new_themes") or []):
        if not isinstance(th, dict):
            continue
        slug = th.get("slug", "")
        if slug and slug not in running_outline["themes"]:
            running_outline["themes"][slug] = {
                "name": th.get("name", slug),
                "introduced": ch_id,
                "chapters_active": [ch_id],
                "plot_threads": [],
                "summary": th.get("summary", ""),
            }

    # Update existing plot thread / theme chapter lists.
    for sc_id_local in scene_ids:
        sc_data = running_outline["scenes"].get(sc_id_local, {})
        for pt_ref in sc_data.get("plot_threads", []):
            if pt_ref in running_outline["plot_threads"]:
                chs = running_outline["plot_threads"][pt_ref]["chapters_active"]
                if ch_id not in chs:
                    chs.append(ch_id)
        for th_ref in sc_data.get("themes", []):
            if th_ref in running_outline["themes"]:
                chs = running_outline["themes"][th_ref]["chapters_active"]
                if ch_id not in chs:
                    chs.append(ch_id)

    # Character arc beats.
    for beat in (extraction.get("character_arc_beats") or []):
        if not isinstance(beat, dict):
            continue
        char_id = beat.get("char_id", "")
        if not char_id:
            continue
        arc = running_outline["character_arcs"].setdefault(char_id, {
            "continuity_id": char_id,
            "arc_type": "flat",  # upgraded later if beats show movement
            "arc_summary": "",
            "beats": [],
        })
        arc["beats"].append({
            "scene": scene_ids[0] if scene_ids else ch_id,
            "position": beat.get("position", "static"),
            "note": beat.get("note", ""),
        })


# ---------------------------------------------------------------------------
# Phase 3 — Deterministic compilation
# ---------------------------------------------------------------------------

def phase3_compile(running_outline: dict, skeletons: list[dict]) -> dict:
    """Finalize the outline: derive computed fields, cross-validate."""
    # Fill in word counts from skeletons.
    for sk in skeletons:
        ch_id = f"ch_{sk['index']:02d}"
        if ch_id in running_outline["chapters"]:
            running_outline["chapters"][ch_id]["word_count"] = sk["word_count"]

    # Derive plot thread introduced/resolved from scene data.
    for pt_id, pt in running_outline["plot_threads"].items():
        scenes_with_thread = [
            sc_id for sc_id, sc in running_outline["scenes"].items()
            if pt_id in sc.get("plot_threads", [])
        ]
        if scenes_with_thread:
            scenes_with_thread.sort()
            pt["introduced"] = scenes_with_thread[0]
            # Only mark resolved if the last scene has resolution tension.
            last_sc = running_outline["scenes"].get(scenes_with_thread[-1], {})
            if last_sc.get("tension") == "resolution":
                pt["resolved"] = scenes_with_thread[-1]

    # Derive theme → plot_thread associations.
    for th_id, th in running_outline["themes"].items():
        associated_threads = set()
        for sc_id, sc in running_outline["scenes"].items():
            if th_id in sc.get("themes", []):
                for pt in sc.get("plot_threads", []):
                    associated_threads.add(pt)
        th["plot_threads"] = sorted(associated_threads)

    # Infer character arc types from beat patterns.
    for arc_id, arc in running_outline["character_arcs"].items():
        positions = [b.get("position", "static") for b in arc.get("beats", [])]
        if "pivot" in positions or "crisis" in positions:
            arc["arc_type"] = "transformation"
        elif positions.count("ascending") > positions.count("descending"):
            arc["arc_type"] = "growth"
        elif positions.count("descending") > positions.count("ascending"):
            arc["arc_type"] = "fall"
        elif any(p != "static" for p in positions):
            arc["arc_type"] = "testing"
        # else stays "flat"

    # Update metadata.
    running_outline["metadata"]["total_scenes"] = len(running_outline["scenes"])
    running_outline["metadata"]["generated"] = time.strftime(
        "%Y-%m-%dT%H:%M:%S%z")

    return running_outline


def run_diagnostics(outline: dict) -> dict:
    """Run cross-validation checks. Returns a diagnostics dict."""
    diag: dict = {
        "orphaned_seeds": [],
        "single_scene_threads": [],
        "schema_problems": [],
    }

    # Orphaned seeds (planted but not paid, excluding red_herrings).
    for sid, seed in outline.get("seeds", {}).items():
        if not seed.get("paid") and seed.get("type") != "red_herring":
            diag["orphaned_seeds"].append({
                "seed_id": sid,
                "planted": seed.get("planted"),
                "type": seed.get("type"),
                "description": seed.get("description", ""),
            })

    # Plot threads that appear in only one scene.
    for pt_id, pt in outline.get("plot_threads", {}).items():
        chs = pt.get("chapters_active", [])
        if len(chs) <= 1:
            diag["single_scene_threads"].append({
                "thread_id": pt_id,
                "name": pt.get("name", ""),
                "chapters": chs,
            })

    # Schema validation.
    diag["schema_problems"] = validate_outline(outline)

    return diag


# ---------------------------------------------------------------------------
# Phase 4 — Render
# ---------------------------------------------------------------------------

def phase4_render(outline: dict, diagnostics: dict) -> str:
    """Render outline.json → Markdown."""
    meta = outline.get("metadata", {})
    lines = [
        f"# Outline — {meta.get('manuscript_id', '?')}",
        f"Generated {meta.get('generated', '?')} | "
        f"{meta.get('source_chapters', '?')} chapters | "
        f"{meta.get('total_scenes', '?')} scenes | "
        f"Outline Clerk v{VERSION}",
        "",
    ]

    # Plot threads table.
    threads = outline.get("plot_threads", {})
    if threads:
        lines.append(f"## Plot Threads ({len(threads)} identified)")
        lines.append("")
        lines.append("| Thread | Type | Introduced | Resolved | Chapters |")
        lines.append("|--------|------|-----------|----------|----------|")
        for pt_id, pt in sorted(threads.items()):
            _active = pt.get("chapters_active") or []
            chs = ", ".join(str(x) for x in _active[:10])
            if len(_active) > 10:
                chs += "..."
            resolved = pt.get("resolved") or "—"
            lines.append(
                f"| {pt.get('name', pt_id)} | {pt.get('type', '?')} | "
                f"{pt.get('introduced', '?')} | {resolved} | {chs} |")
        lines.append("")

    # Themes table.
    themes = outline.get("themes", {})
    if themes:
        lines.append(f"## Themes ({len(themes)} identified)")
        lines.append("")
        lines.append("| Theme | Introduced | Chapters | Related Threads |")
        lines.append("|-------|-----------|----------|-----------------|")
        for th_id, th in sorted(themes.items()):
            chs = ", ".join(str(x) for x in (th.get("chapters_active") or [])[:10])
            pts = ", ".join(str(x) for x in (th.get("plot_threads") or [])[:5])
            lines.append(
                f"| {th.get('name', th_id)} | {th.get('introduced', '?')} | "
                f"{chs} | {pts} |")
        lines.append("")

    # Chapter-by-chapter.
    lines.append("## Chapter-by-Chapter")
    lines.append("")
    chapters = outline.get("chapters", {})
    scenes = outline.get("scenes", {})
    for ch_id in sorted(chapters.keys()):
        ch = chapters[ch_id]
        lines.append(
            f"### {ch_id}: {ch.get('title', '?')} "
            f"({ch.get('word_count', '?')} words)")
        pov = ch.get("pov") or "omniscient"
        sc_ids = ch.get("scenes", [])
        lines.append(f"**POV:** {pov} | **Scenes:** {len(sc_ids)}")
        lines.append("")

        for sc_id in sc_ids:
            sc = scenes.get(sc_id, {})
            loc = sc.get("location") or "unspecified"
            tm = sc.get("time_marker") or ""
            loc_str = f"{loc}, {tm}" if tm else loc
            lines.append(f"**{sc_id}** — {loc_str}")

            chars = sc.get("characters_present", [])
            if chars:
                lines.append(f"- Characters: {', '.join(chars)}")
            pts = sc.get("plot_threads", [])
            if pts:
                lines.append(f"- Plot threads: {', '.join(pts)}")
            ths = sc.get("themes", [])
            if ths:
                lines.append(f"- Themes: {', '.join(ths)}")
            planted = sc.get("seeds_planted", [])
            if planted:
                lines.append(f"- Seeds planted: {', '.join(planted)}")
            paid = sc.get("seeds_paid", [])
            if paid:
                lines.append(f"- Seeds paid off: {', '.join(paid)}")
            lines.append(f"- Tension: {sc.get('tension', '?')}")
            summary = sc.get("summary", "")
            if summary:
                lines.append(f"\n> {summary}")
            lines.append("")
        lines.append("")

    # Character arcs.
    arcs = outline.get("character_arcs", {})
    if arcs:
        lines.append(f"## Character Arcs ({len(arcs)} tracked)")
        lines.append("")
        for arc_id, arc in sorted(arcs.items()):
            lines.append(
                f"### {arc_id} — {arc.get('arc_type', '?')}")
            if arc.get("arc_summary"):
                lines.append(f"*{arc['arc_summary']}*")
            beats = arc.get("beats", [])
            if beats:
                lines.append("")
                lines.append("| Scene | Position | Note |")
                lines.append("|-------|----------|------|")
                for beat in beats:
                    lines.append(
                        f"| {beat.get('scene', '?')} | "
                        f"{beat.get('position', '?')} | "
                        f"{beat.get('note', '')} |")
            lines.append("")

    # Diagnostics.
    lines.append("## Diagnostics")
    lines.append("")

    orphans = diagnostics.get("orphaned_seeds", [])
    if orphans:
        lines.append(f"### Orphaned Seeds ({len(orphans)})")
        lines.append("")
        lines.append("| Seed | Planted | Type | Description |")
        lines.append("|------|---------|------|-------------|")
        for o in orphans:
            lines.append(
                f"| {o['seed_id']} | {o.get('planted', '?')} | "
                f"{o.get('type', '?')} | {o.get('description', '')[:60]} |")
        lines.append("")
    else:
        lines.append("No orphaned seeds detected.")
        lines.append("")

    single = diagnostics.get("single_scene_threads", [])
    if single:
        lines.append(f"### Single-Chapter Threads ({len(single)})")
        lines.append("(May be false positives — review for significance)")
        lines.append("")
        for s in single:
            lines.append(
                f"- **{s.get('thread_id')}** ({s.get('name', '?')}): "
                f"only in {s.get('chapters', [])}")
        lines.append("")

    problems = diagnostics.get("schema_problems", [])
    if problems:
        lines.append(f"### Schema Validation ({len(problems)} issues)")
        lines.append("")
        for p in problems:
            lines.append(f"- {p}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Event emission helpers
# ---------------------------------------------------------------------------

def _emit_build_events(store: EventStore, mid: str, agent: str,
                       ch_idx: int, ch_title: str,
                       extraction: dict, outline: dict) -> None:
    """Emit events from a single chapter's extraction into the event store."""
    ch_id = f"ch_{ch_idx:02d}"

    # Chapter outlined event.
    store.append(mid, "chapter_outlined", agent, {
        "chapter_id": ch_id,
        "title": ch_title,
        "word_count": outline.get("chapters", {}).get(ch_id, {}).get("word_count", 0),
        "pov": extraction.get("chapter_pov"),
        "scenes": outline.get("chapters", {}).get(ch_id, {}).get("scenes", []),
        "summary": extraction.get("chapter_summary", ""),
    }, chapter=ch_id)

    # Scene events.
    for sc in extraction.get("scenes", []):
        seq = sc.get("sequence", 1)
        sc_id = f"sc_{ch_idx:02d}_{seq:02d}"
        sc_data = outline.get("scenes", {}).get(sc_id, {})
        store.append(mid, "scene_extracted", agent, sc_data,
                     chapter=ch_id, entity=sc_id)

        # Seed events from this scene.
        for seed_entry in sc.get("seeds_planted", []):
            if isinstance(seed_entry, dict):
                slug = seed_entry.get("slug", "")
                if slug:
                    store.append(mid, "seed_planted", agent, {
                        "type": seed_entry.get("type", "foreshadowing"),
                        "planted": sc_id,
                        "paid": None,
                        "plot_thread": seed_entry.get("plot_thread"),
                        "description": seed_entry.get("description", ""),
                    }, chapter=ch_id, entity=slug)

        for seed_ref in sc.get("seeds_paid", []):
            if isinstance(seed_ref, str):
                store.append(mid, "seed_paid", agent,
                             {"paid_at": sc_id},
                             chapter=ch_id, entity=seed_ref)

    # Thread events.
    for pt in extraction.get("new_plot_threads", []):
        slug = pt.get("slug", "")
        if slug:
            store.append(mid, "thread_identified", agent, {
                "name": pt.get("name", slug),
                "type": pt.get("type", "subplot"),
                "summary": pt.get("summary", ""),
            }, chapter=ch_id, entity=slug)

    # Theme events.
    for th in extraction.get("new_themes", []):
        slug = th.get("slug", "")
        if slug:
            store.append(mid, "theme_identified", agent, {
                "name": th.get("name", slug),
                "summary": th.get("summary", ""),
            }, chapter=ch_id, entity=slug)

    # Arc beat events.
    for beat in extraction.get("character_arc_beats", []):
        char_id = beat.get("char_id", "")
        if char_id:
            store.append(mid, "arc_beat_added", agent, {
                "beat": {
                    "scene": outline.get("chapters", {}).get(ch_id, {}).get("scenes", [""])[0],
                    "position": beat.get("position", "static"),
                    "note": beat.get("note", ""),
                },
            }, chapter=ch_id, entity=char_id)


def _emit_enrich_events(store: EventStore, mid: str, agent: str,
                        ch_idx: int, enrichment: dict) -> None:
    """Emit events from an enrichment pass on a single chapter."""
    ch_id = f"ch_{ch_idx:02d}"

    for sc in enrichment.get("scenes_to_add", []):
        seq = sc.get("sequence", 99)
        sc_id = f"sc_{ch_idx:02d}_{seq:02d}"
        store.append(mid, "scene_added", agent, {
            "chapter": ch_id,
            "sequence": seq,
            "location": sc.get("location"),
            "time_marker": sc.get("time_marker"),
            "characters_present": sc.get("characters_present", []),
            "plot_threads": sc.get("plot_threads", []),
            "themes": sc.get("themes", []),
            "tension": sc.get("tension", "static"),
            "summary": sc.get("summary", ""),
            "reason": sc.get("reason", ""),
        }, chapter=ch_id, entity=sc_id)

        for seed_entry in sc.get("seeds_planted", []):
            if isinstance(seed_entry, dict) and seed_entry.get("slug"):
                store.append(mid, "seed_planted", agent, {
                    "type": seed_entry.get("type", "foreshadowing"),
                    "planted": sc_id,
                    "paid": None,
                    "plot_thread": seed_entry.get("plot_thread"),
                    "description": seed_entry.get("description", ""),
                }, chapter=ch_id, entity=seed_entry["slug"])

    for sc_enrich in enrichment.get("scenes_to_enrich", []):
        sc_id = sc_enrich.get("scene_id", "")
        if not sc_id:
            continue
        enrich_data = {}
        if sc_enrich.get("add_characters"):
            enrich_data["characters_present"] = sc_enrich["add_characters"]
        if sc_enrich.get("add_plot_threads"):
            enrich_data["plot_threads"] = sc_enrich["add_plot_threads"]
        if sc_enrich.get("add_themes"):
            enrich_data["themes"] = sc_enrich["add_themes"]
        if sc_enrich.get("correct_tension"):
            enrich_data["tension"] = sc_enrich["correct_tension"].split(" (was:")[0].strip()
        if sc_enrich.get("improved_summary"):
            enrich_data["summary"] = sc_enrich["improved_summary"]
        if sc_enrich.get("reason"):
            enrich_data["_enrich_reason"] = sc_enrich["reason"]
        if enrich_data:
            store.append(mid, "scene_enriched", agent, enrich_data,
                         chapter=ch_id, entity=sc_id)

        for seed_entry in sc_enrich.get("add_seeds_planted", []):
            if isinstance(seed_entry, dict) and seed_entry.get("slug"):
                store.append(mid, "seed_planted", agent, {
                    "type": seed_entry.get("type", "foreshadowing"),
                    "planted": sc_id,
                    "paid": None,
                    "plot_thread": seed_entry.get("plot_thread"),
                    "description": seed_entry.get("description", ""),
                }, chapter=ch_id, entity=seed_entry["slug"])

        for seed_ref in sc_enrich.get("add_seeds_paid", []):
            if isinstance(seed_ref, str):
                store.append(mid, "seed_paid", agent,
                             {"paid_at": sc_id},
                             chapter=ch_id, entity=seed_ref)

    for pt in enrichment.get("new_plot_threads", []):
        slug = pt.get("slug", "")
        if slug:
            store.append(mid, "thread_identified", agent, {
                "name": pt.get("name", slug),
                "type": pt.get("type", "subplot"),
                "summary": pt.get("summary", ""),
            }, chapter=ch_id, entity=slug)

    for th in enrichment.get("new_themes", []):
        slug = th.get("slug", "")
        if slug:
            store.append(mid, "theme_identified", agent, {
                "name": th.get("name", slug),
                "summary": th.get("summary", ""),
            }, chapter=ch_id, entity=slug)

    for correction in enrichment.get("character_arc_corrections", []):
        char_id = correction.get("char_id", "")
        if char_id:
            store.append(mid, "arc_beat_enriched", agent, {
                "arc_type": correction.get("correct_position"),
                "beat": {
                    "scene": ch_id,
                    "position": correction.get("correct_position", ""),
                    "note": correction.get("improved_note", ""),
                },
            }, chapter=ch_id, entity=char_id)

    for beat in enrichment.get("new_arc_beats", []):
        char_id = beat.get("char_id", "")
        if char_id:
            store.append(mid, "arc_beat_added", agent, {
                "beat": {
                    "scene": beat.get("scene", ch_id),
                    "position": beat.get("position", "static"),
                    "note": beat.get("note", ""),
                },
            }, chapter=ch_id, entity=char_id)

    for corr in enrichment.get("corrections", []):
        registry_map = {
            "scene": "scenes", "thread": "plot_threads",
            "theme": "themes", "seed": "seeds",
        }
        registry = registry_map.get(corr.get("entity_type", ""), "")
        if registry and corr.get("entity_id"):
            store.append(mid, "entity_corrected", agent, {
                "registry": registry,
                "entity_id": corr["entity_id"],
                "corrections": {corr["field"]: corr["new_value"]},
                "reason": corr.get("reason", ""),
            }, chapter=ch_id, entity=corr["entity_id"])


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_enrich(args: argparse.Namespace) -> int:
    """Enrichment pass: read existing outline + chapter text, find gaps."""
    # backend set via shared module
    set_backend(getattr(args, "model", "minimax"))
    mid = args.manuscript_id
    backend_label = f"{get_backend()} ({MODEL_BACKENDS[get_backend()].get('model_id', OLLAMA_MODEL)})"
    print(f"=== Outline Clerk — enrich {mid} [{backend_label}] ===\n")

    # Load existing outline.
    existing = load_existing_outline(mid)
    if not existing:
        sys.exit("No outline found. Run `build` first.")

    manifest = load_manifest(mid)
    system_prompt = ENRICHMENT_PROMPT_PATH.read_text().strip()
    store = event_store(mid)

    dsc_directive = parse_dsc_directive(args)
    if dsc_directive:
        print(f"  DSC steering: {dsc_directive}")

    store.append(mid, "enrich_started", get_backend(), {
        "version": VERSION,
        "base_agents": existing.get("metadata", {}).get("agents", []),
        "dsc_directive": dsc_directive,
    })

    chapters = manifest["chapters"]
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

    compact_registry = build_compact_registry(existing)
    enriched = 0
    total_additions = 0

    for i, ch in enumerate(chapters):
        ch_id = f"ch_{ch['index']:02d}"
        ch_data = existing.get("chapters", {}).get(ch_id)
        if not ch_data:
            continue

        # Read chapter text.
        cdir = manuscript_dir(mid) / "chapters" / ch["slug"]
        text_path = cdir / "text.txt"
        if not text_path.exists() or len(text_path.read_text().strip()) < 20:
            continue

        text = text_path.read_text(encoding="utf-8")
        if len(text) > 15000:
            text = text[:15000] + "\n\n[... truncated ...]"

        # Build existing extraction summary for this chapter.
        scene_ids = ch_data.get("scenes", [])
        existing_scenes = []
        for sc_id in scene_ids:
            sc = existing.get("scenes", {}).get(sc_id, {})
            existing_scenes.append({
                "scene_id": sc_id,
                "location": sc.get("location"),
                "characters": sc.get("characters_present", []),
                "plot_threads": sc.get("plot_threads", []),
                "themes": sc.get("themes", []),
                "seeds_planted": sc.get("seeds_planted", []),
                "seeds_paid": sc.get("seeds_paid", []),
                "tension": sc.get("tension"),
                "summary": sc.get("summary", ""),
            })

        existing_extraction = json.dumps({
            "chapter_pov": ch_data.get("pov"),
            "chapter_summary": ch_data.get("summary", ""),
            "scenes": existing_scenes,
        }, indent=2)

        print(f"  [{i+1}/{len(chapters)}] ch {ch['index']:02d} "
              f"\"{ch['title']}\"...", flush=True)

        # Optional DSC steering: produce observer commentary on the chapter
        # excerpt, splice as a labeled block into the user prompt.
        commentary: str | None = None
        if dsc_directive:
            print(f"    → DSC /shape_context  axis={dsc_directive['axis']} "
                  f"pole={dsc_directive['pole']} scale={dsc_directive['scale']}",
                  flush=True)
            t_dsc = time.time()
            commentary = call_dsc_commentary(text, **dsc_directive)
            if commentary:
                print(f"      {time.time() - t_dsc:.1f}s "
                      f"({len(commentary)} chars)")

        if commentary:
            commentary_block = format_commentary_block(
                commentary,
                framing="EDITORIAL COMMENTARY (style/angle perspective from "
                        "upstream stylistic analyst — use this to inform "
                        "what to surface in the enrichment):",
            )
            user_prompt = (
                f"EXISTING OUTLINE REGISTRY:\n{compact_registry}\n\n"
                f"EXISTING EXTRACTION FOR THIS CHAPTER:\n{existing_extraction}\n\n"
                f"{commentary_block}\n"
                f"CHAPTER {ch['index']}: \"{ch['title']}\"\n---\n{text}"
            )
        else:
            user_prompt = (
                f"EXISTING OUTLINE REGISTRY:\n{compact_registry}\n\n"
                f"EXISTING EXTRACTION FOR THIS CHAPTER:\n{existing_extraction}\n\n"
                f"CHAPTER {ch['index']}: \"{ch['title']}\"\n---\n{text}"
            )

        t0 = time.time()
        raw = call_llm(user_prompt, system=system_prompt)
        elapsed = time.time() - t0

        if raw is None:
            print(f"    SKIP (no response, {elapsed:.1f}s)")
            continue

        parsed = parse_json_fence(raw)
        if parsed is None:
            # One retry.
            raw = call_llm(user_prompt, system=system_prompt)
            if raw:
                parsed = parse_json_fence(raw)
            if parsed is None:
                print(f"    SKIP (JSON parse failed, {elapsed:.1f}s)")
                continue

        # Count additions.
        n_added = (len(parsed.get("scenes_to_add", []))
                   + len(parsed.get("scenes_to_enrich", []))
                   + len(parsed.get("new_plot_threads", []))
                   + len(parsed.get("new_themes", []))
                   + len(parsed.get("character_arc_corrections", []))
                   + len(parsed.get("new_arc_beats", []))
                   + len(parsed.get("corrections", [])))

        print(f"    ok ({elapsed:.1f}s): {n_added} additions/corrections")

        # Emit enrichment events.
        _emit_enrich_events(store, mid, get_backend(), ch["index"], parsed)

        # Save per-chapter enrichment for debugging.
        per_ch = outline_dir(mid) / "per_chapter_enrich"
        per_ch.mkdir(exist_ok=True)
        (per_ch / f"chapter_{ch['index']:02d}.json").write_text(
            json.dumps(parsed, indent=2, ensure_ascii=False))
        if commentary:
            (per_ch / f"chapter_{ch['index']:02d}_commentary.txt").write_text(
                commentary, encoding="utf-8")

        enriched += 1
        total_additions += n_added

    store.append(mid, "enrich_completed", get_backend(),
                 {"enriched": enriched, "total_additions": total_additions})

    # Re-project outline from events and save.
    print(f"\n  Enriched {enriched} chapters, {total_additions} total additions")
    print("\nProjecting outline from events...")
    outline = project_outline(store, mid)
    save_outline(mid, outline)

    diagnostics = run_diagnostics(outline)
    print(f"  {len(outline['scenes'])} scenes, "
          f"{len(outline['plot_threads'])} threads, "
          f"{len(outline['themes'])} themes, "
          f"{len(outline['seeds'])} seeds, "
          f"{len(outline['character_arcs'])} character arcs")
    print(f"  Agents: {', '.join(outline['metadata'].get('agents', []))}")
    print(f"  Events: {outline['metadata'].get('event_count', 0)}")

    # Re-render markdown.
    md = phase4_render(outline, diagnostics)
    md_path = outline_dir(mid) / "outline.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"  Written: {md_path}")

    store.close()
    print("\nDone.")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    # backend set via shared module
    set_backend(getattr(args, "model", "deepseek"))
    mid = args.manuscript_id
    backend_label = f"{get_backend()} ({MODEL_BACKENDS[get_backend()].get('model_id', OLLAMA_MODEL)})"
    print(f"=== Outline Clerk — build {mid} [{backend_label}] ===\n")

    # Phase 1.
    print("Phase 1: Building skeleton...")
    skeletons, inventory = phase1_build_skeleton(mid)
    total_scenes = sum(sk["scene_count"] for sk in skeletons)
    print(f"  {len(skeletons)} chapters, ~{total_scenes} provisional scenes")

    char_index: dict[str, str] = {}
    if inventory:
        char_index = build_character_index(inventory)
        print(f"  Continuity inventory loaded: {len(inventory.get('characters', {}))} characters")
    else:
        print("  No continuity inventory found (proceeding without)")

    # Initialize event store.
    store = event_store(mid)
    store.append(mid, "build_started", get_backend(), {
        "source_chapters": len(skeletons),
        "continuity_version": inventory.get("last_updated") if inventory else None,
        "version": VERSION,
    })

    # Initialize or load running outline.
    running_outline: dict = {
        "metadata": {
            "manuscript_id": mid,
            "generated": "",
            "source_chapters": len(skeletons),
            "total_scenes": 0,
            "continuity_version": inventory.get("last_updated") if inventory else None,
            "outline_clerk_version": VERSION,
        },
        "chapters": {},
        "scenes": {},
        "plot_threads": {},
        "themes": {},
        "seeds": {},
        "character_arcs": {},
    }

    # Phase 2.
    system_prompt = load_extraction_prompt()
    print(f"\nPhase 2: LLM extraction ({backend_label}, sequential)...")

    # Filter chapters if --chapters specified.
    if args.chapters:
        chapter_set = set()
        for part in args.chapters.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-", 1)
                chapter_set.update(range(int(lo), int(hi) + 1))
            else:
                chapter_set.add(int(part))
        skeletons = [sk for sk in skeletons if sk["index"] in chapter_set]
        print(f"  Filtered to {len(skeletons)} chapters: {sorted(chapter_set)}")

    # A6 long-narrative robustness: per_chapter/*.json is the RESUME KEY, not
    # just a debug artifact. A chapter's LLM extraction is checkpointed before
    # the next chapter runs; on a redispatch after a stage timeout the build
    # reloads each existing checkpoint (deterministic, no LLM) so the
    # fed-forward `running_outline` is rebuilt and no chapter is re-extracted.
    # This is what lets a giant (War & Peace / Les Misérables) finish across
    # redispatch attempts instead of restarting from scratch each time. Matches
    # the existing per-chapter checkpoint+skip in continuity_clerk/character_clerk.
    per_ch = outline_dir(mid) / "per_chapter"
    extracted = 0   # freshly LLM-extracted this run
    resumed = 0     # reloaded from a prior run's checkpoint

    # P1b (giant-pipeline throughput, OPT-IN). The per-chapter LLM extraction is the
    # dominant wall-clock on a giant. UNLIKE continuity (P1a — stateless, byte-identical
    # parallel), outline's phase2_extract_chapter READS the fed-forward `running_outline`
    # (compact registry + last-3-chapter context) to link new scenes to prior
    # seeds/threads/arcs. So a parallel pre-extract feeds each pending chapter the
    # run-START outline snapshot (empty on a fresh build), NOT the fully accumulated
    # outline — trading cross-chapter linking faithfulness for ~Nx speed. DEFAULT serial
    # (parallel<=1) is byte-identical + unchanged, and is what the pipeline and every
    # in-flight giant invoke; --parallel N>1 is a manual opt-in. The merge/checkpoint/
    # event writes below stay single-threaded (no concurrency hazard); phase2_extract_chapter
    # does NOT mutate running_outline, so the workers share the read-only snapshot safely.
    parallel = getattr(args, "parallel", 0)
    pre_extracted: dict[int, dict] = {}  # sk index -> extraction (None if it failed)
    if parallel and parallel > 1:
        def _needs_extract(sk):
            ckpt = per_ch / f"chapter_{sk['index']:02d}.json"
            if args.force or not ckpt.exists():
                return True
            try:
                return not _checkpoint_valid(
                    json.loads(ckpt.read_text(encoding="utf-8")), sk)
            except (json.JSONDecodeError, OSError):
                return True
        pending = [sk for sk in skeletons if _needs_extract(sk)]
        if pending:
            print(f"  parallel mode: {parallel} workers ({len(pending)} chapter(s)) "
                  f"— NOTE: each chapter extracts against the run-start outline "
                  f"snapshot, not the fully fed-forward running_outline; cross-chapter "
                  f"linking is reduced vs serial (opt-in speed/faithfulness trade)")
            snapshot = copy.deepcopy(running_outline)
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
                futs = {
                    pool.submit(phase2_extract_chapter, sk, inventory, char_index,
                                snapshot, system_prompt): sk
                    for sk in pending
                }
                for fut in concurrent.futures.as_completed(futs):
                    sk = futs[fut]
                    pre_extracted[sk["index"]] = fut.result()

    for i, sk in enumerate(skeletons):
        sk["_mid"] = mid  # for debug file saving
        print(f"  [{i+1}/{len(skeletons)}] ch {sk['index']:02d} "
              f"\"{sk['title']}\" ({sk['word_count']} words, "
              f"{sk['scene_count']} scenes)...", flush=True)

        ckpt = per_ch / f"chapter_{sk['index']:02d}.json"
        extraction = None
        from_ckpt = False
        if ckpt.exists() and not args.force:
            try:
                loaded = json.loads(ckpt.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                loaded = None  # corrupt/torn checkpoint → re-extract below
            if _checkpoint_valid(loaded, sk):
                extraction = loaded
                from_ckpt = True
            elif loaded is not None:
                print(f"    checkpoint rejected (identity/shape mismatch) "
                      f"→ re-extracting")

        if from_ckpt:
            n_scenes = len(extraction.get("scenes", []))
            print(f"    resumed from checkpoint ({n_scenes} scenes)")
        else:
            # Use the parallel pre-extracted result if present & non-None; otherwise
            # (serial mode, or a failed/absent pre-extract) extract inline against the
            # fully fed-forward running_outline.
            if sk["index"] in pre_extracted and pre_extracted[sk["index"]] is not None:
                extraction = pre_extracted[sk["index"]]
                elapsed = 0.0
            else:
                t0 = time.time()
                extraction = phase2_extract_chapter(
                    sk, inventory, char_index, running_outline, system_prompt)
                elapsed = time.time() - t0

            if extraction is None:
                print(f"    SKIP (extraction failed)")
                continue

            n_scenes = len(extraction.get("scenes", []))
            n_threads = len(extraction.get("new_plot_threads", []))
            n_themes = len(extraction.get("new_themes", []))
            print(f"    ok ({elapsed:.1f}s): {n_scenes} scenes, "
                  f"{n_threads} new threads, {n_themes} new themes")

        _merge_extraction_into_outline(
            extraction, sk["index"], sk["title"],
            sk["scene_count"], running_outline)

        if from_ckpt:
            resumed += 1
            continue

        # Emit events + checkpoint the extraction (only for freshly-extracted
        # chapters; a resumed chapter's events were emitted on the run that
        # first extracted it).
        _emit_build_events(store, mid, get_backend(),
                           sk["index"], sk["title"], extraction,
                           running_outline)
        per_ch.mkdir(exist_ok=True)
        # Stamp the checkpoint with its identity so a later resume can detect a
        # re-split / re-ingest / format change and re-extract instead of silently
        # merging a stale extraction under the wrong chapter.
        extraction["_ckpt"] = {
            "schema": CHECKPOINT_SCHEMA,
            "index": sk["index"],
            "slug": sk.get("slug", ""),
            "source_sha": _source_sha(sk.get("text", "")),
        }
        # Atomic write: the per-chapter file is the resume key, so a SIGKILL
        # (hard timeout) mid-write must not leave a torn JSON.
        tmp = per_ch / f"chapter_{sk['index']:02d}.json.tmp"
        tmp.write_text(json.dumps(extraction, indent=2, ensure_ascii=False))
        tmp.replace(ckpt)
        extracted += 1

    yielded = extracted + resumed
    print(f"\n  Yielded {yielded}/{len(skeletons)} chapters "
          f"({extracted} extracted, {resumed} resumed)")

    store.append(mid, "build_completed", get_backend(),
                 {"extracted": extracted, "resumed": resumed,
                  "yielded": yielded, "total": len(skeletons)})

    # PC(3): zero-yield build must exit nonzero, and must NOT overwrite an
    # existing outline.json with an empty one. Exit code attests execution;
    # yielded >= 1 attests the build actually assembled an outline (a full
    # checkpoint-resume run yields entirely from disk — extracted==0 — and is
    # a legitimate, complete build, so the guard counts resumed chapters too).
    if yielded == 0:
        print(f"FAIL: zero-yield build — 0/{len(skeletons)} chapters "
              f"extracted; leaving any existing outline untouched",
              file=sys.stderr)
        return 1

    # Phase 3.
    print("\nPhase 3: Compiling registries...")
    outline = phase3_compile(running_outline, skeletons)
    diagnostics = run_diagnostics(outline)
    save_outline(mid, outline)
    # L2 #5: derive + persist narrative structure (frame/multi-narrator) for
    # downstream consumers + the brief. Deterministic, outline-sourced. The
    # voice narration signal collapses focalized-character POVs under one
    # omniscient narrator; the manifest form marks dramatic works as narrator-less.
    narrative_structure = compute_narrative_structure(
        outline,
        narration=load_voice_narration(mid),
        form=load_manifest(mid).get("form"),
    )
    save_narrative_structure(mid, narrative_structure)
    print(f"  narrators={narrative_structure['narrator_count']}, "
          f"frame={narrative_structure['frame_detected']}")
    print(f"  {len(outline['scenes'])} scenes, "
          f"{len(outline['plot_threads'])} threads, "
          f"{len(outline['themes'])} themes, "
          f"{len(outline['seeds'])} seeds, "
          f"{len(outline['character_arcs'])} character arcs")
    if diagnostics["orphaned_seeds"]:
        print(f"  {len(diagnostics['orphaned_seeds'])} orphaned seeds")
    if diagnostics["schema_problems"]:
        print(f"  {len(diagnostics['schema_problems'])} schema issues")

    # Phase 4.
    print("\nPhase 4: Rendering Markdown...")
    md = phase4_render(outline, diagnostics)
    md_path = outline_dir(mid) / "outline.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"  Written: {md_path}")

    json_path = outline_dir(mid) / "outline.json"
    print(f"  Written: {json_path}")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    n_scenes = len(outline.get("scenes", []))
    n_seeds = len(outline.get("seeds", []))
    n_threads = len(outline.get("plot_threads", []))
    post_as_webhook("Outline Clerk",
         f"**Outline build complete** for `{mid}`: {n_scenes} scenes, "
         f"{n_seeds} seeds, {n_threads} plot threads")

    print(f"\nDone.")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    outline = load_existing_outline(args.manuscript_id)
    if not outline:
        print("No outline found. Run `build` first.")
        return 1

    meta = outline.get("metadata", {})
    print(f"=== Outline: {meta.get('manuscript_id', '?')} ===")
    print(f"Generated: {meta.get('generated', '?')}")
    print(f"Chapters: {meta.get('source_chapters', '?')}")
    print(f"Scenes: {meta.get('total_scenes', '?')}")
    print(f"Plot threads: {len(outline.get('plot_threads', {}))}")
    print(f"Themes: {len(outline.get('themes', {}))}")
    print(f"Seeds: {len(outline.get('seeds', {}))}")
    print(f"Character arcs: {len(outline.get('character_arcs', {}))}")

    print("\nPlot threads:")
    for pt_id, pt in sorted(outline.get("plot_threads", {}).items()):
        status = "resolved" if pt.get("resolved") else "active"
        chs = len(pt.get("chapters_active", []))
        print(f"  {pt_id}: {pt.get('name', '?')} ({pt.get('type', '?')}, "
              f"{status}, {chs} chapters)")

    print("\nThemes:")
    for th_id, th in sorted(outline.get("themes", {}).items()):
        chs = len(th.get("chapters_active", []))
        print(f"  {th_id}: {th.get('name', '?')} ({chs} chapters)")

    return 0


def cmd_context(args: argparse.Namespace) -> int:
    outline = load_existing_outline(args.manuscript_id)
    if not outline:
        print("No outline found. Run `build` first.")
        return 1

    if args.chapter:
        # Context for a specific chapter.
        ch_id = f"ch_{args.chapter:02d}"
        ch = outline.get("chapters", {}).get(ch_id)
        if not ch:
            print(f"Chapter {ch_id} not found in outline.")
            return 1
        parts = [f"Outline context for {ch_id}: {ch.get('title', '?')}"]
        parts.append(f"POV: {ch.get('pov', 'omniscient')}")
        parts.append(f"Summary: {ch.get('summary', '')}")
        for sc_id in ch.get("scenes", []):
            sc = outline.get("scenes", {}).get(sc_id, {})
            parts.append(f"  {sc_id}: {sc.get('summary', '')}")
            if sc.get("plot_threads"):
                parts.append(f"    Threads: {', '.join(sc['plot_threads'])}")
            if sc.get("seeds_planted"):
                parts.append(f"    Seeds planted: {', '.join(sc['seeds_planted'])}")
            if sc.get("seeds_paid"):
                parts.append(f"    Seeds paid: {', '.join(sc['seeds_paid'])}")
        print("\n".join(parts))

    elif args.thread:
        pt = outline.get("plot_threads", {}).get(args.thread)
        if not pt:
            print(f"Thread '{args.thread}' not found.")
            return 1
        parts = [f"Thread {args.thread}: {pt.get('name', '?')}"]
        parts.append(f"Type: {pt.get('type', '?')}")
        parts.append(f"Introduced: {pt.get('introduced', '?')}")
        parts.append(f"Resolved: {pt.get('resolved', 'unresolved')}")
        parts.append(f"Summary: {pt.get('summary', '')}")
        parts.append(f"Active in: {', '.join(pt.get('chapters_active', []))}")
        # Show scenes in this thread.
        for sc_id, sc in sorted(outline.get("scenes", {}).items()):
            if args.thread in sc.get("plot_threads", []):
                parts.append(f"  {sc_id}: {sc.get('summary', '')[:80]}")
        print("\n".join(parts))

    elif args.character:
        arc = outline.get("character_arcs", {}).get(args.character)
        if not arc:
            print(f"Character '{args.character}' not found in arcs.")
            return 1
        parts = [f"Character arc: {args.character}"]
        parts.append(f"Arc type: {arc.get('arc_type', '?')}")
        parts.append(f"Summary: {arc.get('arc_summary', '')}")
        for beat in arc.get("beats", []):
            parts.append(
                f"  {beat.get('scene', '?')}: {beat.get('position', '?')} — "
                f"{beat.get('note', '')}")
        print("\n".join(parts))

    else:
        # Default: compact registry.
        print(build_compact_registry(outline))

    return 0


def cmd_render(args: argparse.Namespace) -> int:
    outline = load_existing_outline(args.manuscript_id)
    if not outline:
        print("No outline found. Run `build` first.")
        return 1
    diagnostics = run_diagnostics(outline)
    md = phase4_render(outline, diagnostics)
    md_path = outline_dir(args.manuscript_id) / "outline.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Rendered: {md_path}")
    return 0


def cmd_diagnostics(args: argparse.Namespace) -> int:
    outline = load_existing_outline(args.manuscript_id)
    if not outline:
        print("No outline found. Run `build` first.")
        return 1
    diag = run_diagnostics(outline)
    print(json.dumps(diag, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Review command
# ---------------------------------------------------------------------------

REVIEW_FILTERS = {
    "orphaned-seeds", "single-threads", "unreviewed",
    "enriched", "all-seeds", "all-threads", "all-themes",
}


def _gather_reviewable(outline: dict, filter_name: str,
                       chapter: int | None = None) -> list[dict]:
    """Gather entities matching a review filter."""
    items: list[dict] = []

    if filter_name == "orphaned-seeds":
        for sid, seed in outline.get("seeds", {}).items():
            if not seed.get("paid") and seed.get("type") != "red_herring":
                if seed.get("_review_status"):
                    continue  # already reviewed
                items.append({
                    "registry": "seeds",
                    "entity_id": sid,
                    "planted": seed.get("planted", "?"),
                    "type": seed.get("type", "?"),
                    "description": seed.get("description", ""),
                    "created_by": seed.get("_created_by", "?"),
                    "enriched_by": seed.get("_enriched_by"),
                    "decision": "",
                    "classify_as": "",
                    "note": "",
                })

    elif filter_name == "single-threads":
        for pt_id, pt in outline.get("plot_threads", {}).items():
            if len(pt.get("chapters_active", [])) <= 1:
                if pt.get("_review_status"):
                    continue
                items.append({
                    "registry": "plot_threads",
                    "entity_id": pt_id,
                    "name": pt.get("name", ""),
                    "type": pt.get("type", ""),
                    "chapters": pt.get("chapters_active", []),
                    "summary": pt.get("summary", ""),
                    "created_by": pt.get("_created_by", "?"),
                    "decision": "",
                    "note": "",
                })

    elif filter_name == "unreviewed":
        for registry_name in ("seeds", "plot_threads", "themes",
                              "character_arcs"):
            for eid, entity in outline.get(registry_name, {}).items():
                if not entity.get("_review_status"):
                    items.append({
                        "registry": registry_name,
                        "entity_id": eid,
                        "summary": entity.get("description",
                                    entity.get("summary",
                                    entity.get("name", ""))),
                        "created_by": entity.get("_created_by", "?"),
                        "enriched_by": entity.get("_enriched_by"),
                        "decision": "",
                        "note": "",
                    })

    elif filter_name == "enriched":
        for registry_name in ("scenes", "seeds", "plot_threads", "themes",
                              "character_arcs"):
            for eid, entity in outline.get(registry_name, {}).items():
                if entity.get("_enriched_by"):
                    items.append({
                        "registry": registry_name,
                        "entity_id": eid,
                        "summary": entity.get("description",
                                    entity.get("summary",
                                    entity.get("name", ""))),
                        "created_by": entity.get("_created_by", "?"),
                        "enriched_by": entity.get("_enriched_by"),
                        "decision": "",
                        "note": "",
                    })

    elif filter_name.startswith("all-"):
        registry_map = {
            "all-seeds": "seeds",
            "all-threads": "plot_threads",
            "all-themes": "themes",
        }
        registry_name = registry_map.get(filter_name, "")
        if registry_name:
            for eid, entity in outline.get(registry_name, {}).items():
                items.append({
                    "registry": registry_name,
                    "entity_id": eid,
                    "summary": entity.get("description",
                                entity.get("summary",
                                entity.get("name", ""))),
                    "created_by": entity.get("_created_by", "?"),
                    "enriched_by": entity.get("_enriched_by"),
                    "review_status": entity.get("_review_status"),
                    "decision": "",
                    "note": "",
                })

    # Filter by chapter if specified.
    if chapter is not None:
        ch_id = f"ch_{chapter:02d}"
        items = [item for item in items
                 if item.get("planted", "").startswith(f"sc_{chapter:02d}")
                 or ch_id in str(item.get("chapters", []))]

    return items


def cmd_review(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    outline = load_existing_outline(mid)
    if not outline:
        print("No outline found. Run `build` first.")
        return 1

    store = event_store(mid)

    # --- Generate mode ---
    if args.generate:
        filter_name = args.generate
        chapter = getattr(args, "chapter", None)
        items = _gather_reviewable(outline, filter_name, chapter)
        if not items:
            print(f"No items matching '{filter_name}'"
                  + (f" in chapter {chapter}" if chapter else "") + ".")
            return 0

        template = {
            "_instructions": (
                "Fill in 'decision' for each item: 'accept', 'reject', or 'classify'. "
                "If 'classify', also fill 'classify_as' (e.g., 'red_herring', 'intentional'). "
                "'note' is optional. Then run: "
                f"python3 outline_clerk.py review {mid} --apply <this_file>"
            ),
            "manuscript_id": mid,
            "filter": filter_name,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "items": items,
        }

        out_name = f"review_{filter_name.replace('-', '_')}.json"
        out_path = outline_dir(mid) / out_name
        out_path.write_text(json.dumps(template, indent=2, ensure_ascii=False))
        print(f"Generated review template: {out_path}")
        print(f"  {len(items)} items to review")
        print(f"  Fill in 'decision' field, then run:")
        print(f"    python3 outline_clerk.py review {mid} --apply {out_path}")
        return 0

    # --- Apply mode ---
    if args.apply:
        apply_path = Path(args.apply)
        if not apply_path.exists():
            sys.exit(f"File not found: {apply_path}")
        template = json.loads(apply_path.read_text())
        items = template.get("items", [])
        applied = 0
        skipped = 0

        for item in items:
            decision = item.get("decision", "").strip().lower()
            if not decision:
                skipped += 1
                continue

            registry = item.get("registry", "")
            entity_id = item.get("entity_id", "")
            note = item.get("note", "")
            classify_as = item.get("classify_as", "")

            if decision == "accept":
                store.append(mid, "human_accepted", "user", {
                    "registry": registry,
                    "entity_id": entity_id,
                    "note": note,
                }, entity=entity_id)
                applied += 1

            elif decision == "reject":
                store.append(mid, "human_rejected", "user", {
                    "registry": registry,
                    "entity_id": entity_id,
                    "note": note,
                }, entity=entity_id)
                applied += 1

            elif decision == "classify":
                store.append(mid, "human_classified", "user", {
                    "registry": registry,
                    "entity_id": entity_id,
                    "classify_as": classify_as,
                    "note": note,
                }, entity=entity_id)
                # Also reclassify the seed if applicable.
                if registry == "seeds" and classify_as:
                    store.append(mid, "seed_reclassified", "user", {
                        "type": classify_as,
                    }, entity=entity_id)
                applied += 1

            else:
                print(f"  Unknown decision '{decision}' for {entity_id}, skipping")
                skipped += 1

        # Re-project and save.
        print(f"Applied {applied} decisions ({skipped} skipped)")
        outline = project_outline(store, mid)
        save_outline(mid, outline)
        diagnostics = run_diagnostics(outline)
        md = phase4_render(outline, diagnostics)
        (outline_dir(mid) / "outline.md").write_text(md, encoding="utf-8")
        print(f"Outline re-projected from {store.event_count(mid)} events")
        store.close()
        return 0

    # --- One-off modes ---
    entity_id = args.accept or args.reject or args.classify or args.note_entity
    if not entity_id:
        print("Specify --generate, --apply, or a one-off flag "
              "(--accept/--reject/--classify/--note).")
        return 1

    if args.accept:
        store.append(mid, "human_accepted", "user", {
            "registry": _find_registry(outline, args.accept),
            "entity_id": args.accept,
            "note": args.note_text or "",
        }, entity=args.accept)
        print(f"Accepted: {args.accept}")

    elif args.reject:
        store.append(mid, "human_rejected", "user", {
            "registry": _find_registry(outline, args.reject),
            "entity_id": args.reject,
            "note": args.note_text or "",
        }, entity=args.reject)
        print(f"Rejected: {args.reject}")

    elif args.classify:
        classify_as = args.classify_as or ""
        store.append(mid, "human_classified", "user", {
            "registry": _find_registry(outline, args.classify),
            "entity_id": args.classify,
            "classify_as": classify_as,
            "note": args.note_text or "",
        }, entity=args.classify)
        if classify_as:
            store.append(mid, "seed_reclassified", "user", {
                "type": classify_as,
            }, entity=args.classify)
        print(f"Classified: {args.classify} as {classify_as}")

    elif args.note_entity:
        store.append(mid, "human_note", "user", {
            "registry": _find_registry(outline, args.note_entity),
            "entity_id": args.note_entity,
            "note": args.note_text or "",
        }, entity=args.note_entity)
        print(f"Note added to: {args.note_entity}")

    # Re-project.
    outline = project_outline(store, mid)
    save_outline(mid, outline)
    diagnostics = run_diagnostics(outline)
    md = phase4_render(outline, diagnostics)
    (outline_dir(mid) / "outline.md").write_text(md, encoding="utf-8")
    print(f"Outline re-projected from {store.event_count(mid)} events")
    store.close()
    return 0


def _find_registry(outline: dict, entity_id: str) -> str:
    """Find which registry an entity belongs to."""
    for reg in ("seeds", "scenes", "plot_threads", "themes", "character_arcs"):
        if entity_id in outline.get(reg, {}):
            return reg
    return "unknown"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="outline_clerk",
        description="Outline Clerk — structural outline extraction (Matrix #58).")
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build",
                             help="Extract outline from manuscript (all 4 phases).")
    p_build.add_argument("manuscript_id")
    p_build.add_argument("--chapters",
                         help="Comma-separated chapter indices or ranges "
                              "(e.g., '1,2,3' or '5-10').")
    p_build.add_argument("--model", default="deepseek",
                         choices=list(MODEL_BACKENDS.keys()),
                         help="LLM backend for extraction. "
                              "deepseek (default, ~$0.06/novel), "
                              "minimax (~$0.30/novel), "
                              "qwen (free, local fallback).")
    p_build.add_argument("--force", action="store_true",
                         help="Ignore per-chapter checkpoints and re-extract "
                              "every chapter (A6: build resumes from "
                              "per_chapter/*.json by default).")
    p_build.add_argument("--parallel", type=int, default=0, metavar="N",
                         help="P1b opt-in: pre-extract pending chapters with N "
                              "concurrent workers (default 0 = serial). UNLIKE "
                              "continuity this is NOT byte-identical — parallel "
                              "chapters see the run-start outline snapshot, reducing "
                              "cross-chapter linking; for giant wall-clock only.")
    p_build.set_defaults(func=cmd_build)

    p_enrich = sub.add_parser("enrich",
                              help="Enrichment pass over existing outline.")
    p_enrich.add_argument("manuscript_id")
    p_enrich.add_argument("--chapters",
                          help="Comma-separated chapter indices or ranges.")
    p_enrich.add_argument("--model", default="minimax",
                          choices=list(MODEL_BACKENDS.keys()),
                          help="LLM backend for enrichment (default: minimax).")
    add_dsc_cli_args(p_enrich, default_scale=0.3)
    p_enrich.set_defaults(func=cmd_enrich)

    p_show = sub.add_parser("show", help="Display outline summary.")
    p_show.add_argument("manuscript_id")
    p_show.set_defaults(func=cmd_show)

    p_ctx = sub.add_parser("context",
                           help="Generate context for downstream clerks.")
    p_ctx.add_argument("manuscript_id")
    p_ctx.add_argument("--chapter", type=int,
                       help="Context for a specific chapter.")
    p_ctx.add_argument("--thread",
                       help="Context for a specific plot thread (pt_slug).")
    p_ctx.add_argument("--character",
                       help="Context for a specific character arc (char_slug).")
    p_ctx.set_defaults(func=cmd_context)

    p_render = sub.add_parser("render",
                              help="Re-render Markdown from existing outline.json.")
    p_render.add_argument("manuscript_id")
    p_render.set_defaults(func=cmd_render)

    p_diag = sub.add_parser("diagnostics",
                            help="Run cross-validation diagnostics.")
    p_diag.add_argument("manuscript_id")
    p_diag.set_defaults(func=cmd_diagnostics)

    p_rev = sub.add_parser("review",
                           help="Human review: generate templates, apply decisions, "
                                "or one-off accept/reject/classify.")
    p_rev.add_argument("manuscript_id")
    p_rev.add_argument("--generate",
                       choices=sorted(REVIEW_FILTERS),
                       help="Generate a review template for items matching this filter.")
    p_rev.add_argument("--chapter", type=int,
                       help="Limit --generate to a specific chapter.")
    p_rev.add_argument("--apply",
                       help="Apply decisions from a review template JSON file.")
    p_rev.add_argument("--accept",
                       help="Accept an entity (by ID).")
    p_rev.add_argument("--reject",
                       help="Reject an entity (by ID).")
    p_rev.add_argument("--classify",
                       help="Classify an entity (by ID). Use --as to specify type.")
    p_rev.add_argument("--as", dest="classify_as",
                       help="Classification type (e.g., red_herring, intentional).")
    p_rev.add_argument("--note", dest="note_entity",
                       help="Add a note to an entity (by ID).")
    p_rev.add_argument("--note-text", dest="note_text",
                       help="Text for --accept/--reject/--classify/--note.")
    p_rev.set_defaults(func=cmd_review)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
