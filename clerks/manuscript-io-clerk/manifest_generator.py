#!/usr/bin/env python3
"""Manuscript Manifest Generator — Three-tier metadata extraction.

Tier 1 (Deterministic): Word counts, sentence stats, tense, POV, dialogue
    ratio, readability, stylometric fingerprint. No LLM needed.
Tier 2 (LLM-inferred): Genre, tone, POV depth, timeline structure, setting,
    plot abstract, cast size. One LLM call.
Tier 3 (Human-supplied): Draft stage, author intent, known craft choices,
    comparable titles. Optional fields in manifest.

Usage:
    python manifest_generator.py <manuscript_id> [--backend qwen] [--skip-llm]

Produces: manuscripts/<id>/manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import textstat

# Shared infrastructure
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (
    call_llm, set_backend, backend_label,
    manuscript_dir, parse_json_fence, backend_choices,
)

# Load shared credentials
_creds_path = Path.home() / ".config" / "openclaw" / "credentials.env"
if _creds_path.exists():
    for _line in _creds_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

VERSION = "1.0.0"

MANUSCRIPTS_ROOT = Path(os.environ.get(
    "MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))

_DIALOGUE_RE = re.compile(
    r'(?:"|"\u201c|\u201d)(.+?)(?:"|"\u201c|\u201d)'
    r"|(?:'\u2018|\u2019)(.+?)(?:'\u2018|\u2019)",
    re.DOTALL,
)

_PRONOUN_I = re.compile(r"\bI\b")
_PRONOUN_HE = re.compile(r"\b(?:he|him|his)\b", re.IGNORECASE)
_PRONOUN_SHE = re.compile(r"\b(?:she|her|hers)\b", re.IGNORECASE)
_PRONOUN_THEY = re.compile(r"\b(?:they|them|their|theirs)\b", re.IGNORECASE)
_PRONOUN_YOU = re.compile(r"\b(?:you|your|yours)\b", re.IGNORECASE)

_PAST_TENSE = re.compile(r"\b\w+ed\b", re.IGNORECASE)
_PRESENT_TENSE = re.compile(r"\b(?:is|are|am|has|does|goes|says|comes|takes|makes|gives|gets|knows|thinks|feels|sees|seems|looks|runs|walks|stands|sits)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Tier 1: Deterministic extraction
# ---------------------------------------------------------------------------

def extract_tier1(full_text: str, chapters: list[dict]) -> dict:
    """Extract all deterministic metadata from the manuscript text."""
    words = full_text.split()
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r'[.!?]+', full_text) if s.strip() and len(s.split()) > 1]
    sentence_count = len(sentences)

    # Sentence length stats
    sent_lengths = [len(s.split()) for s in sentences]
    avg_sentence_length = sum(sent_lengths) / len(sent_lengths) if sent_lengths else 0
    sent_variance = (
        sum((l - avg_sentence_length) ** 2 for l in sent_lengths) / len(sent_lengths)
        if len(sent_lengths) > 1 else 0
    )

    # Word length stats
    word_lengths = [len(w) for w in words if w.isalpha()]
    avg_word_length = sum(word_lengths) / len(word_lengths) if word_lengths else 0

    # Paragraph stats
    paragraphs = [p.strip() for p in full_text.split("\n\n") if p.strip() and len(p.split()) > 3]
    para_lengths = [len(p.split()) for p in paragraphs]
    avg_paragraph_length = sum(para_lengths) / len(para_lengths) if para_lengths else 0

    # Type-token ratio (standardized over 1000-word windows)
    unique_words = set(w.lower() for w in words if w.isalpha())
    ttr = len(unique_words) / len(words) if words else 0

    # Hapax legomena (words appearing exactly once)
    word_freq = Counter(w.lower() for w in words if w.isalpha())
    hapax = sum(1 for count in word_freq.values() if count == 1)
    hapax_ratio = hapax / len(unique_words) if unique_words else 0

    # Dialogue percentage
    dialogue_words = 0
    for m in _DIALOGUE_RE.finditer(full_text):
        content = m.group(1) or m.group(2) or ""
        dialogue_words += len(content.split())
    dialogue_percentage = dialogue_words / word_count if word_count > 0 else 0

    # POV detection via pronoun ratios
    i_count = len(_PRONOUN_I.findall(full_text))
    he_count = len(_PRONOUN_HE.findall(full_text))
    she_count = len(_PRONOUN_SHE.findall(full_text))
    they_count = len(_PRONOUN_THEY.findall(full_text))
    you_count = len(_PRONOUN_YOU.findall(full_text))
    total_pronouns = i_count + he_count + she_count + they_count + you_count

    if total_pronouns > 0:
        i_ratio = i_count / total_pronouns
        you_ratio = you_count / total_pronouns
        if i_ratio > 0.4:
            pov_mode = "first person"
        elif you_ratio > 0.4:
            pov_mode = "second person"
        else:
            pov_mode = "third person"
    else:
        pov_mode = "indeterminate"

    # Tense detection
    past_count = len(_PAST_TENSE.findall(full_text))
    present_count = len(_PRESENT_TENSE.findall(full_text))
    if past_count + present_count > 0:
        past_ratio = past_count / (past_count + present_count)
        if past_ratio > 0.65:
            primary_tense = "past"
        elif past_ratio < 0.35:
            primary_tense = "present"
        else:
            primary_tense = "mixed"
    else:
        primary_tense = "indeterminate"

    # Readability scores
    readability = {
        "flesch_reading_ease": textstat.flesch_reading_ease(full_text),
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(full_text),
        "gunning_fog": textstat.gunning_fog(full_text),
        "smog_index": textstat.smog_index(full_text),
        "coleman_liau_index": textstat.coleman_liau_index(full_text),
        "automated_readability_index": textstat.automated_readability_index(full_text),
        "reading_time_minutes": textstat.reading_time(full_text, ms_per_char=14.69) / 60000,
    }

    # Chapter word counts
    chapter_word_counts = [ch["word_count"] for ch in chapters]
    avg_chapter_length = sum(chapter_word_counts) / len(chapter_word_counts) if chapter_word_counts else 0

    return {
        # Identity
        "word_count": word_count,
        "chapter_count": len(chapters),
        "sentence_count": sentence_count,
        "paragraph_count": len(paragraphs),
        # Structure
        "chapter_word_counts": chapter_word_counts,
        "avg_chapter_length": round(avg_chapter_length),
        "chapter_titles": [ch["title"] for ch in chapters],
        # Stylometric fingerprint
        "avg_sentence_length": round(avg_sentence_length, 1),
        "sentence_length_variance": round(sent_variance, 1),
        "avg_word_length": round(avg_word_length, 2),
        "avg_paragraph_length": round(avg_paragraph_length, 1),
        "type_token_ratio": round(ttr, 4),
        "hapax_legomena_ratio": round(hapax_ratio, 4),
        "vocabulary_size": len(unique_words),
        # Dialogue
        "dialogue_percentage": round(dialogue_percentage, 3),
        # Narrative
        "pov_mode": pov_mode,
        "primary_tense": primary_tense,
        "pronoun_ratios": {
            "I": round(i_count / total_pronouns, 3) if total_pronouns else 0,
            "he_him": round(he_count / total_pronouns, 3) if total_pronouns else 0,
            "she_her": round(she_count / total_pronouns, 3) if total_pronouns else 0,
            "they_them": round(they_count / total_pronouns, 3) if total_pronouns else 0,
            "you_your": round(you_count / total_pronouns, 3) if total_pronouns else 0,
        },
        # Readability
        "readability": readability,
    }


# ---------------------------------------------------------------------------
# Tier 2: LLM-inferred metadata
# ---------------------------------------------------------------------------

_LLM_PROMPT = """You are the Manuscript I/O Clerk. You are reading a manuscript for the first time. Based on the text provided, extract the following metadata. Be specific and evidence-grounded.

Manuscript statistics:
- Word count: {word_count:,}
- Chapters: {chapter_count}
- POV mode (detected): {pov_mode}
- Primary tense (detected): {primary_tense}
- Dialogue percentage: {dialogue_pct:.1%}
- Flesch-Kincaid grade: {fk_grade:.1f}

Chapter titles: {chapter_titles}

Text sample (first 4000 characters of the manuscript):
{sample_start}

Text sample (last 2000 characters of the manuscript):
{sample_end}

Respond in JSON:
{{
  "genre": "primary genre (e.g., literary fiction, historical fiction, thriller, fantasy, romance, science fiction, mystery)",
  "subgenre": "more specific classification if applicable",
  "tone_register": "literary | commercial | comedic | dark | lyric | sparse | ornate | conversational",
  "pov_depth": "omniscient | limited | close | deep",
  "pov_structure": "single | alternating | rotating",
  "number_of_pov_characters": 0,
  "timeline_structure": "linear | non-linear | parallel | frame | episodic",
  "narrative_distance": "close | medium | distant",
  "setting_period": "time period or era",
  "setting_locations": ["primary locations"],
  "plot_abstract": "2-3 sentence summary of what this manuscript is about",
  "cast_size_estimate": 0,
  "content_warnings": ["if applicable, otherwise empty list"],
  "epistolary_elements": false,
  "estimated_target_audience": "adult | young adult | middle grade | children"
}}"""


def extract_tier2(full_text: str, tier1: dict) -> dict:
    """Extract LLM-inferred metadata."""
    chapter_titles = ", ".join(tier1.get("chapter_titles", [])[:20])

    prompt = _LLM_PROMPT.format(
        word_count=tier1["word_count"],
        chapter_count=tier1["chapter_count"],
        pov_mode=tier1["pov_mode"],
        primary_tense=tier1["primary_tense"],
        dialogue_pct=tier1["dialogue_percentage"],
        fk_grade=tier1["readability"]["flesch_kincaid_grade"],
        chapter_titles=chapter_titles,
        sample_start=full_text[:4000],
        sample_end=full_text[-2000:] if len(full_text) > 2000 else "",
    )

    system = (
        "You are the Manuscript I/O Clerk. You classify manuscripts on first read. "
        "Be specific, evidence-grounded, and honest about uncertainty. "
        "Respond only with valid JSON."
    )

    raw = call_llm(prompt, system)
    if not raw:
        return {"_error": "LLM unavailable — Tier 2 metadata not generated"}

    result = parse_json_fence(raw)
    if not result:
        return {"_error": "LLM returned unparseable response"}

    return result


# ---------------------------------------------------------------------------
# Tier 3: Human-supplied (template with empty fields)
# ---------------------------------------------------------------------------

def tier3_template() -> dict:
    """Generate empty template for human-supplied metadata."""
    return {
        "draft_stage": None,       # "first draft", "second revision", etc.
        "author_intent": None,     # synopsis or stated goals
        "comparable_titles": [],   # 2-3 recent comparable titles
        "known_craft_choices": [], # "unreliable narrator", "intentional fragments", etc.
        "is_complete": None,       # true/false — prevents false positives on partial manuscripts
        "target_audience": None,   # age range, market
        "notes": None,             # any other context from the writer or the user
    }


# ---------------------------------------------------------------------------
# Manifest assembly
# ---------------------------------------------------------------------------

def generate_manifest(
    manuscript_id: str,
    full_text: str,
    chapters: list[dict],
    original_file: str,
    skip_llm: bool = False,
) -> dict:
    """Generate the complete manifest for a manuscript."""
    print(f"  Tier 1: Extracting deterministic metadata...", flush=True)
    tier1 = extract_tier1(full_text, chapters)

    if skip_llm:
        tier2 = {"_skipped": "LLM inference skipped via --skip-llm"}
    else:
        print(f"  Tier 2: LLM-inferred metadata...", flush=True)
        tier2 = extract_tier2(full_text, tier1)

    tier3 = tier3_template()

    # Build chapters array expected by consuming clerks
    chapter_records = []
    for i, ch in enumerate(chapters, start=1):
        chapter_records.append({
            "index": i,
            "slug": ch.get("dir", ch.get("slug", "")),
            "title": ch["title"],
            "word_count": ch["word_count"],
            "exceeds_soft_limit": ch["word_count"] > 4000,
            "evaluated_at": None,
        })

    manifest = {
        "_meta": {
            "version": VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "generator": "Manuscript I/O Clerk — manifest_generator.py",
            "model_used": backend_label() if not skip_llm else "none (--skip-llm)",
        },
        "identity": {
            "manuscript_id": manuscript_id,
            "original_file": original_file,
            "title": tier2.get("plot_abstract", "")[:80] if isinstance(tier2.get("plot_abstract"), str) else None,
        },
        "chapters": chapter_records,
        "deterministic": tier1,
        "inferred": tier2,
        "human_supplied": tier3,
    }

    return manifest


def save_manifest(manifest: dict, manuscript_id: str) -> Path:
    """Save manifest to the manuscript directory."""
    mdir = MANUSCRIPTS_ROOT / manuscript_id
    mdir.mkdir(parents=True, exist_ok=True)
    out_path = mdir / "manifest.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return out_path


def print_manifest_summary(manifest: dict) -> None:
    """Print a human-readable summary of the manifest."""
    det = manifest["deterministic"]
    inf = manifest.get("inferred", {})

    print(f"\n{'='*60}")
    print(f"Manuscript Manifest: {manifest['identity']['manuscript_id']}")
    print(f"{'='*60}")
    print(f"Words: {det['word_count']:,} | Chapters: {det['chapter_count']} | Sentences: {det['sentence_count']:,}")
    print(f"Avg sentence: {det['avg_sentence_length']} words | Avg chapter: {det['avg_chapter_length']:,} words")
    print(f"Dialogue: {det['dialogue_percentage']:.1%} | TTR: {det['type_token_ratio']:.3f} | Vocab: {det['vocabulary_size']:,} unique words")
    print(f"POV: {det['pov_mode']} | Tense: {det['primary_tense']}")
    print(f"Readability: Flesch-Kincaid grade {det['readability']['flesch_kincaid_grade']:.1f}, "
          f"reading ease {det['readability']['flesch_reading_ease']:.1f}")
    print(f"Est. reading time: {det['readability']['reading_time_minutes']:.0f} minutes")

    if inf and "_error" not in inf and "_skipped" not in inf:
        print(f"\nGenre: {inf.get('genre', '?')} / {inf.get('subgenre', '?')}")
        print(f"Tone: {inf.get('tone_register', '?')}")
        print(f"POV depth: {inf.get('pov_depth', '?')} | Structure: {inf.get('pov_structure', '?')}")
        print(f"Timeline: {inf.get('timeline_structure', '?')}")
        print(f"Setting: {inf.get('setting_period', '?')} — {', '.join(inf.get('setting_locations', []))}")
        print(f"Cast: ~{inf.get('cast_size_estimate', '?')} characters")
        print(f"\nAbstract: {inf.get('plot_abstract', '(none)')}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Manuscript Manifest Generator")
    parser.add_argument("manuscript_id", help="Manuscript directory name under manuscripts/")
    parser.add_argument("--backend", choices=backend_choices(), default="qwen",
                        help="LLM backend for Tier 2 metadata")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip Tier 2 LLM inference (deterministic only)")
    args = parser.parse_args()

    set_backend(args.backend)
    print(f"Manifest Generator v{VERSION} — backend: {backend_label()}")

    mdir = MANUSCRIPTS_ROOT / args.manuscript_id
    chapters_dir = mdir / "chapters"

    if not chapters_dir.exists():
        print(f"No chapters directory at {chapters_dir}", file=sys.stderr)
        sys.exit(1)

    # Load all chapter texts
    chapters = []
    full_text_parts = []
    chapter_dirs = sorted(d for d in chapters_dir.iterdir() if d.is_dir())

    for chap_dir in chapter_dirs:
        text_file = chap_dir / "text.txt"
        if not text_file.exists():
            continue
        text = text_file.read_text()
        title = chap_dir.name.replace("_", " ").title()
        chapters.append({
            "title": title,
            "word_count": len(text.split()),
            "dir": chap_dir.name,
        })
        full_text_parts.append(text)

    full_text = "\n\n".join(full_text_parts)
    print(f"Loaded {len(chapters)} chapters, {len(full_text.split()):,} words")

    # Detect original file
    original_file = None
    for ext in [".docx", ".md", ".txt", ".odt"]:
        candidates = list(mdir.glob(f"*{ext}"))
        if candidates:
            original_file = candidates[0].name
            break

    manifest = generate_manifest(
        manuscript_id=args.manuscript_id,
        full_text=full_text,
        chapters=chapters,
        original_file=original_file or "unknown",
        skip_llm=args.skip_llm,
    )

    out_path = save_manifest(manifest, args.manuscript_id)
    print(f"\nManifest saved to {out_path}")

    print_manifest_summary(manifest)


if __name__ == "__main__":
    main()
