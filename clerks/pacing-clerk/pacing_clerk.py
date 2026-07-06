#!/usr/bin/env python3
"""Pacing Clerk — Three-layer narrative pacing analysis.

Layer 1 (Statistical): Sentence length, dialogue ratio, readability curves,
    word counts per scene/chapter. Uses spaCy + TextDescriptives (MIT).
Layer 2 (Arc): Boyd narrative arc model — staging, plot progression, cognitive
    tension curves. Adapted from NarrativeArc (MIT, C# → Python port).
Layer 3 (LLM Judgment): Scene type classification, narrative speed, chapter
    ending type, anomaly interpretation. Uses DeepSeek V3 / qwen2.5:14b.

Usage:
    python pacing_clerk.py <manuscript_id> [--chapter N] [--backend qwen]

Design: the project's design notes: Discord_Channel_Architecture.md §2
SOUL: the (private) managers tree: clerks/pacing/SOUL.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

# spaCy + TextDescriptives are imported lazily inside get_nlp() (the only call
# site) so the module is importable stdlib-only — the pure Layer-1/Layer-2
# statistical functions can be unit-tested without the NLP venv.

# Shared infrastructure
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (
    call_llm, call_deepseek, set_backend, backend_label,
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

# spaCy pipeline with TextDescriptives readability
_nlp = None

def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        import textdescriptives  # noqa: F401 — registers spaCy pipeline factories
        _nlp = spacy.load("en_core_web_sm")
        _nlp.add_pipe("textdescriptives/readability")
    return _nlp


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SceneStats:
    """Statistical measurements for a single scene/passage."""
    scene_index: int
    word_count: int
    sentence_count: int
    avg_sentence_length: float
    sentence_length_variance: float
    dialogue_ratio: float  # fraction of words in dialogue
    readability: dict = field(default_factory=dict)


@dataclass
class ChapterPacing:
    """Complete pacing analysis for one chapter."""
    chapter_id: str
    chapter_num: int
    word_count: int
    scene_count: int
    scenes: list[SceneStats] = field(default_factory=list)
    # Layer 1: Statistical
    avg_sentence_length: float = 0.0
    sentence_length_variance: float = 0.0
    dialogue_ratio: float = 0.0
    readability: dict = field(default_factory=dict)
    # Layer 2: Arc position
    arc_staging: float = 0.0      # Boyd: proportion of staging language
    arc_progression: float = 0.0  # Boyd: proportion of plot-progress language
    arc_tension: float = 0.0      # Boyd: proportion of cognitive-tension language
    # Layer 3: LLM judgment
    scene_types: list[str] = field(default_factory=list)
    chapter_ending_type: str = ""  # "hook", "resolution", "cliffhanger", "transition"
    narrative_speed: str = ""      # "compressed", "normal", "expanded", "frozen"
    pacing_assessment: str = ""    # LLM's overall pacing judgment
    anomalies: list[str] = field(default_factory=list)


@dataclass
class ManuscriptPacing:
    """Complete pacing analysis for a manuscript."""
    manuscript_id: str
    total_chapters: int
    total_words: int
    chapters: list[ChapterPacing] = field(default_factory=list)
    # Manuscript-level statistics
    avg_chapter_length: float = 0.0
    chapter_length_variance: float = 0.0
    overall_dialogue_ratio: float = 0.0
    # Manuscript-level anomalies
    anomalies: list[str] = field(default_factory=list)
    model_used: str = ""


# ---------------------------------------------------------------------------
# Layer 1: Statistical measurement
# ---------------------------------------------------------------------------

# Match double-quoted dialogue only — curly “…” (U+201C/U+201D) or straight "…".
# Escapes (not literal curly chars) keep it encoding-robust: the prior pattern had
# its curly chars silently lost at authoring → three identical ASCII quotes → 0.0
# on every Project-Gutenberg (curly-quote) manuscript. The single-quote
# alternation was DROPPED on purpose: U+2019 doubles as the apostrophe, so single
# quotes counted contraction-bounded spans as dialogue and massively over-reported.
_DIALOGUE_RE = re.compile(
    "(?:“|\")(.+?)(?:”|\")",
    re.DOTALL,
)


def _measure_dialogue_ratio(text: str) -> float:
    """Estimate fraction of text that is dialogue."""
    total_words = len(text.split())
    if total_words == 0:
        return 0.0
    dialogue_words = 0
    for m in _DIALOGUE_RE.finditer(text):
        content = m.group(1) or ""
        dialogue_words += len(content.split())
    return min(dialogue_words / total_words, 1.0)


def _split_scenes(text: str) -> list[str]:
    """Split chapter text into scenes at scene breaks.

    Scene breaks are indicated by blank lines, centered asterisks,
    horizontal rules, or '***' / '---' / '###' markers.
    """
    pattern = r"\n\s*(?:\*\s*\*\s*\*|---+|###|~\s*~\s*~)\s*\n|\n\s*\n\s*\n"
    parts = re.split(pattern, text)
    # Filter out empty/whitespace-only scenes
    return [p.strip() for p in parts if p.strip() and len(p.split()) >= 10]


def measure_chapter(text: str, chapter_num: int, chapter_id: str) -> ChapterPacing:
    """Layer 1: Statistical measurement of a single chapter."""
    nlp = get_nlp()

    scenes = _split_scenes(text)
    if not scenes:
        scenes = [text]

    scene_stats = []
    all_sentence_lengths = []

    for i, scene_text in enumerate(scenes):
        doc = nlp(scene_text)
        sents = list(doc.sents)
        sent_lengths = [len(s) for s in sents]

        avg_len = sum(sent_lengths) / len(sent_lengths) if sent_lengths else 0
        variance = (
            sum((l - avg_len) ** 2 for l in sent_lengths) / len(sent_lengths)
            if len(sent_lengths) > 1
            else 0
        )

        scene_stats.append(SceneStats(
            scene_index=i,
            word_count=len(scene_text.split()),
            sentence_count=len(sents),
            avg_sentence_length=round(avg_len, 1),
            sentence_length_variance=round(variance, 1),
            dialogue_ratio=round(_measure_dialogue_ratio(scene_text), 3),
            readability=doc._.readability if hasattr(doc._, "readability") else {},
        ))
        all_sentence_lengths.extend(sent_lengths)

    total_words = sum(s.word_count for s in scene_stats)
    overall_avg = sum(all_sentence_lengths) / len(all_sentence_lengths) if all_sentence_lengths else 0
    overall_var = (
        sum((l - overall_avg) ** 2 for l in all_sentence_lengths) / len(all_sentence_lengths)
        if len(all_sentence_lengths) > 1
        else 0
    )

    # Chapter-level readability (process full text)
    full_doc = nlp(text[:100000])  # cap to avoid memory issues
    chapter_readability = full_doc._.readability if hasattr(full_doc._, "readability") else {}

    return ChapterPacing(
        chapter_id=chapter_id,
        chapter_num=chapter_num,
        word_count=total_words,
        scene_count=len(scenes),
        scenes=scene_stats,
        avg_sentence_length=round(overall_avg, 1),
        sentence_length_variance=round(overall_var, 1),
        dialogue_ratio=round(
            sum(s.dialogue_ratio * s.word_count for s in scene_stats) / total_words
            if total_words > 0 else 0, 3
        ),
        readability=chapter_readability,
    )


# ---------------------------------------------------------------------------
# Layer 2: Narrative arc model (Boyd et al.)
# ---------------------------------------------------------------------------

# Boyd's three narrative processes, approximated via LIWC-like word categories.
# These are simplified proxies — the full LIWC implementation uses ~6,000 words.
# We use the most discriminating terms from each category.

_STAGING_WORDS = set("""
    the a an this that these those is was were are been being
    at in on by with from into through during before after
    here there where when while above below near
    he she it they him her them his its their
    said told asked replied answered whispered
""".split())

_PROGRESSION_WORDS = set("""
    but then so because until although however yet still
    suddenly finally eventually meanwhile afterward
    went came took gave made found got left turned
    started began continued stopped tried decided
    ran walked moved pulled pushed opened closed
    killed died fell broke hit cut
""".split())

_TENSION_WORDS = set("""
    think know believe feel want need understand realize
    thought knew felt wanted needed wondered considered
    why how what if whether should could would might
    maybe perhaps probably certainly surely
    seemed appeared looked sounded
    must have should ought
    never always nothing everything
    strange wrong different difficult impossible
""".split())


def _compute_arc_scores(text: str) -> tuple[float, float, float]:
    """Compute Boyd narrative arc scores for a text passage."""
    words = text.lower().split()
    total = len(words)
    if total == 0:
        return 0.0, 0.0, 0.0

    staging = sum(1 for w in words if w in _STAGING_WORDS)
    progression = sum(1 for w in words if w in _PROGRESSION_WORDS)
    tension = sum(1 for w in words if w in _TENSION_WORDS)

    return (
        round(staging / total, 4),
        round(progression / total, 4),
        round(tension / total, 4),
    )


def add_arc_scores(chapter: ChapterPacing, text: str) -> None:
    """Layer 2: Add Boyd narrative arc scores to a chapter."""
    s, p, t = _compute_arc_scores(text)
    chapter.arc_staging = s
    chapter.arc_progression = p
    chapter.arc_tension = t


# ---------------------------------------------------------------------------
# Layer 3: LLM judgment
# ---------------------------------------------------------------------------

_LLM_PROMPT = """You are a narrative pacing analyst. Analyze the following chapter excerpt for pacing.

Chapter {chapter_num} ({word_count} words, {scene_count} scenes, avg sentence length {avg_sl} words, dialogue ratio {dial_ratio:.0%})

Readability: Flesch-Kincaid grade {fk_grade:.1f}, Flesch reading ease {fre:.1f}
Arc scores: staging {staging:.3f}, progression {progression:.3f}, tension {tension:.3f}

Text excerpt (first 3000 chars):
{excerpt}

Respond in JSON:
{{
  "scene_types": ["action" | "dialogue" | "exposition" | "introspection" | "description" | "transition" for each scene],
  "chapter_ending_type": "hook" | "resolution" | "cliffhanger" | "transition",
  "narrative_speed": "compressed" | "normal" | "expanded" | "frozen",
  "pacing_assessment": "One sentence: how does this chapter's pacing serve or hinder the narrative?",
  "anomalies": ["List any pacing anomalies — unusual scene lengths, tempo shifts, momentum issues"]
}}"""


def load_narrative_structure(mid: str) -> dict:
    """Load the outline-sourced narrative structure (L2 #5).

    Mirrors character_clerk.load_outline: {} when absent → graceful degrade.
    """
    p = manuscript_dir(mid) / "outline" / "narrative_structure.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def load_manifest_form(mid: str) -> str:
    """Read the work's FORM label from its manifest (A11 form-awareness).

    The form detector writes ``manifest['form']`` (``"drama"`` for a
    stage play, ``"novel"`` otherwise). Mirrors the briefing/fetcher consumers'
    ``m.get("form", ...)`` access. Absent manifest or absent field → ``"novel"``
    so prose behaviour is bit-for-bit unchanged (graceful degrade)."""
    p = manuscript_dir(mid) / "manifest.json"
    if not p.exists():
        return "novel"
    try:
        return json.loads(p.read_text()).get("form") or "novel"
    except (OSError, json.JSONDecodeError):
        return "novel"


def narrative_structure_summary(ns: dict) -> str:
    """One-line structure summary for soft prompt conditioning ('' if flat)."""
    if not isinstance(ns, dict):
        return ""
    n = ns.get("narrator_count", 0) or 0
    if n < 2 and not ns.get("frame_detected"):
        return ""
    frame = " a frame narrative was detected;" if ns.get("frame_detected") else ""
    return (f"This text has {n} distinct narrators;{frame} pacing may shift "
            f"between narrator sections — read tempo changes at a frame boundary "
            f"as structure, not as a pacing defect.")


def add_llm_judgment(chapter: ChapterPacing, text: str,
                     structure_summary: str = "") -> None:
    """Layer 3: Add LLM pacing judgment to a chapter."""
    fk = chapter.readability.get("flesch_kincaid_grade", 0)
    fre = chapter.readability.get("flesch_reading_ease", 0)

    prompt = _LLM_PROMPT.format(
        chapter_num=chapter.chapter_num,
        word_count=chapter.word_count,
        scene_count=chapter.scene_count,
        avg_sl=chapter.avg_sentence_length,
        dial_ratio=chapter.dialogue_ratio,
        fk_grade=fk,
        fre=fre,
        staging=chapter.arc_staging,
        progression=chapter.arc_progression,
        tension=chapter.arc_tension,
        excerpt=text[:3000],
    )
    # L2 #5: soft-inject the narrative structure so a frame/multi-narrator tempo
    # shift is read as structure, not a pacing anomaly.
    if structure_summary:
        prompt = f"NARRATIVE STRUCTURE: {structure_summary}\n\n{prompt}"

    system = (
        "You are the Pacing Clerk. You analyze narrative pacing — the reader's experience "
        "of time and momentum through a story. You measure what can be measured and apply "
        "judgment where measurement is insufficient. Respond only with valid JSON."
    )

    raw = call_llm(prompt, system)
    if not raw:
        chapter.pacing_assessment = "LLM unavailable — statistical layers only"
        return

    result = parse_json_fence(raw)
    if not result:
        chapter.pacing_assessment = f"LLM returned unparseable response"
        return

    chapter.scene_types = result.get("scene_types", [])
    chapter.chapter_ending_type = result.get("chapter_ending_type", "")
    chapter.narrative_speed = result.get("narrative_speed", "")
    chapter.pacing_assessment = result.get("pacing_assessment", "")
    chapter.anomalies = result.get("anomalies", [])


# ---------------------------------------------------------------------------
# Manuscript-level analysis
# ---------------------------------------------------------------------------

def _detect_manuscript_anomalies(pacing: ManuscriptPacing,
                                 form: str = "novel") -> list[str]:
    """Detect manuscript-level pacing anomalies.

    A11 form-awareness: the length-outlier, low-dialogue "sag", and second-half
    tension-decline checks below are NOVEL-BASELINE yardsticks. For a stage play
    (``form == "drama"``) scene-length variation and dialogue-density swings are
    intrinsic to the form, not pacing defects — Congreve's 59 scenes tripped 3
    spurious length outliers + 7 spurious "sag" runs under the prose baseline
    ( lone regressor). For drama we suppress those novel-specific flags
    and emit a single form-appropriate observation instead. Any non-drama form
    (incl. an absent/empty manifest, which defaults to ``"novel"``) runs the
    unchanged prose path."""
    anomalies = []
    if not pacing.chapters:
        return anomalies

    if form == "drama":
        # Scene count is the play's structural grain; scene-length variation and
        # dialogue-density shifts between scenes ARE the dramatic form, so the
        # prose-baseline sag/outlier/decline heuristics do not apply. Surface the
        # measured shape as an observation, not a defect.
        n = len(pacing.chapters)
        anomalies.append(
            f"Dramatic form — {n} scenes; scene-length and dialogue-density "
            f"variation is intrinsic to the medium, not a pacing defect "
            f"(novel-baseline sag/outlier checks suppressed)"
        )
        return anomalies

    lengths = [c.word_count for c in pacing.chapters]
    avg = sum(lengths) / len(lengths)
    std = (sum((l - avg) ** 2 for l in lengths) / len(lengths)) ** 0.5

    for c in pacing.chapters:
        if c.word_count > avg + 2 * std:
            anomalies.append(
                f"Chapter {c.chapter_num} is {c.word_count} words "
                f"({c.word_count / avg:.1f}x average) — significantly longer than baseline"
            )
        elif c.word_count < avg - 2 * std and c.word_count > 0:
            anomalies.append(
                f"Chapter {c.chapter_num} is {c.word_count} words "
                f"({c.word_count / avg:.1f}x average) — significantly shorter than baseline"
            )

    # Detect consecutive low-dialogue chapters (possible pacing sag).
    # Low dialogue ALONE is not a defect — interiority-driven, epistolary, and
    # atmospheric prose is legitimately low-dialogue. The council debate
    # found this dialogue-only flag misread Frankenstein's epistolary frame and Dorian
    # Gray's aestheticism as "sags," and contradicted the Voice clerk on the same
    # pages. Only call it a sag when low dialogue COINCIDES with below-average tension
    # (real momentum loss); a low-dialogue stretch whose tension holds is intentional
    # interiority and is not flagged.
    all_tensions = [c.arc_tension for c in pacing.chapters]
    avg_tension = sum(all_tensions) / len(all_tensions) if all_tensions else 0.0
    low_dialogue_run = 0
    run_tension_sum = 0.0
    for c in pacing.chapters:
        if c.dialogue_ratio < 0.05:
            low_dialogue_run += 1
            run_tension_sum += c.arc_tension
            if low_dialogue_run >= 3:
                run_avg_tension = run_tension_sum / low_dialogue_run
                if run_avg_tension < avg_tension * 0.85:
                    anomalies.append(
                        f"Chapters {c.chapter_num - 2}–{c.chapter_num}: three consecutive chapters "
                        f"with <5% dialogue and below-average tension "
                        f"({run_avg_tension:.3f} vs {avg_tension:.3f} mean) — potential pacing sag"
                    )
        else:
            low_dialogue_run = 0
            run_tension_sum = 0.0

    # Detect tension arc shape
    tensions = [c.arc_tension for c in pacing.chapters]
    if len(tensions) >= 5:
        mid = len(tensions) // 2
        first_half_avg = sum(tensions[:mid]) / mid
        second_half_avg = sum(tensions[mid:]) / (len(tensions) - mid)
        if second_half_avg < first_half_avg * 0.7:
            anomalies.append(
                f"Tension declines in second half ({second_half_avg:.3f} vs {first_half_avg:.3f}) "
                f"— possible momentum loss"
            )

    return anomalies


def analyze_manuscript(mid: str, chapter_filter: int | None = None) -> ManuscriptPacing:
    """Run full three-layer pacing analysis on a manuscript."""
    mdir = manuscript_dir(mid)
    chapters_dir = mdir / "chapters"

    if not chapters_dir.exists():
        print(f"No chapters directory at {chapters_dir}", file=sys.stderr)
        sys.exit(1)

    # Find chapter directories
    chapter_dirs = sorted(
        [d for d in chapters_dir.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )

    if chapter_filter is not None:
        chapter_dirs = [
            d for d in chapter_dirs
            if f"chapter_{chapter_filter:02d}" in d.name or f"chapter_{chapter_filter}_" in d.name
        ]

    pacing = ManuscriptPacing(
        manuscript_id=mid,
        total_chapters=len(chapter_dirs),
        total_words=0,
        model_used=backend_label(),
    )

    structure_summary = narrative_structure_summary(load_narrative_structure(mid))

    for i, chap_dir in enumerate(chapter_dirs):
        text_file = chap_dir / "text.txt"
        if not text_file.exists():
            continue

        text = text_file.read_text()
        chapter_num = i + 1

        # Try to extract chapter number from directory name
        m = re.search(r"chapter_(\d+)", chap_dir.name)
        if m:
            chapter_num = int(m.group(1))

        print(f"  Chapter {chapter_num}: {chap_dir.name}...", end=" ", flush=True)

        # Layer 1: Statistical
        chapter = measure_chapter(text, chapter_num, chap_dir.name)

        # Layer 2: Arc scores
        add_arc_scores(chapter, text)

        # Layer 3: LLM judgment
        add_llm_judgment(chapter, text, structure_summary)

        pacing.chapters.append(chapter)
        pacing.total_words += chapter.word_count

        status = chapter.chapter_ending_type or "measured"
        print(f"{chapter.word_count}w, {chapter.scene_count} scenes, ending={status}")

    # Manuscript-level statistics
    if pacing.chapters:
        lengths = [c.word_count for c in pacing.chapters]
        pacing.avg_chapter_length = round(sum(lengths) / len(lengths), 0)
        pacing.chapter_length_variance = round(
            sum((l - pacing.avg_chapter_length) ** 2 for l in lengths) / len(lengths), 0
        )
        total_w = sum(c.word_count for c in pacing.chapters)
        pacing.overall_dialogue_ratio = round(
            sum(c.dialogue_ratio * c.word_count for c in pacing.chapters) / total_w
            if total_w > 0 else 0, 3
        )

    # Manuscript-level anomalies (A11: form-aware — drama suppresses the
    # novel-baseline sag/outlier/decline checks).
    pacing.anomalies = _detect_manuscript_anomalies(pacing, load_manifest_form(mid))

    return pacing


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_results(pacing: ManuscriptPacing) -> Path:
    """Save pacing analysis results to the manuscript directory."""
    mdir = manuscript_dir(pacing.manuscript_id)
    out_dir = mdir / "pacing"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "pacing_analysis.json"
    with open(out_path, "w") as f:
        json.dump(asdict(pacing), f, indent=2, default=str)

    return out_path


def print_summary(pacing: ManuscriptPacing) -> None:
    """Print a human-readable pacing summary."""
    print(f"\n{'='*60}")
    print(f"Pacing Analysis: {pacing.manuscript_id}")
    print(f"{'='*60}")
    print(f"Chapters: {pacing.total_chapters}")
    print(f"Total words: {pacing.total_words:,}")
    print(f"Avg chapter length: {pacing.avg_chapter_length:,.0f} words")
    print(f"Overall dialogue ratio: {pacing.overall_dialogue_ratio:.1%}")
    print(f"Model: {pacing.model_used}")

    if pacing.anomalies:
        print(f"\nManuscript-Level Anomalies:")
        for a in pacing.anomalies:
            print(f"  - {a}")

    print(f"\nPer-Chapter Summary:")
    print(f"{'Ch':>3} {'Words':>6} {'Scenes':>6} {'AvgSL':>6} {'Dial%':>6} "
          f"{'Stage':>6} {'Prog':>6} {'Tens':>6} {'Ending':>12} {'Speed':>10}")
    print("-" * 85)
    for c in pacing.chapters:
        print(f"{c.chapter_num:3d} {c.word_count:6d} {c.scene_count:6d} "
              f"{c.avg_sentence_length:6.1f} {c.dialogue_ratio:5.1%} "
              f"{c.arc_staging:6.3f} {c.arc_progression:6.3f} {c.arc_tension:6.3f} "
              f"{(c.chapter_ending_type or '-'):>12} {(c.narrative_speed or '-'):>10}")

        if c.anomalies:
            for a in c.anomalies:
                print(f"      ^ {a}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pacing Clerk — three-layer narrative pacing analysis")
    parser.add_argument("manuscript_id", help="Manuscript ID (directory name under manuscripts/)")
    parser.add_argument("--chapter", type=int, default=None, help="Analyze only this chapter number")
    parser.add_argument("--model", "--backend", dest="backend",
                        choices=backend_choices(), default="qwen",
                        help="LLM backend for Layer 3 judgment (CV-11: $0 local "
                             "default; the pipeline forwards --model like every "
                             "other analysis stage; --backend kept as an alias)")
    args = parser.parse_args()

    set_backend(args.backend)
    print(f"Pacing Clerk v{VERSION} — backend: {backend_label()}")

    pacing = analyze_manuscript(args.manuscript_id, args.chapter)

    out_path = save_results(pacing)
    print(f"\nResults saved to {out_path}")

    print_summary(pacing)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    n_chapters = len(pacing.chapters)
    n_scenes = sum(ch.scene_count for ch in pacing.chapters)
    n_findings = len(pacing.anomalies)
    post_as_webhook("Pacing Clerk",
         f"**Pacing analysis complete** for `{args.manuscript_id}`: "
         f"{n_chapters} chapters, {n_scenes} scenes, {n_findings} findings")


if __name__ == "__main__":
    main()
