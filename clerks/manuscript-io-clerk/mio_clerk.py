#!/usr/bin/env python3
"""Manuscript I/O Clerk — MVP.

Ingests .docx, .md, .pdf, .epub, or .html manuscripts, splits by chapter
headings, submits each chapter to the Editorial Clerk (MiniMax M2.7 with
sandwich-JSON schema prompt), stores structured evaluations on disk under
manuscripts/<manuscript_id>/.

PDF, EPUB, and HTML ingestion uses MarkItDown (Microsoft, MIT) for
conversion to markdown before chapter splitting.  Original source file is
always preserved; a working_copy.md is generated for downstream clerks and
human reference.

Source: Track A #2 of Handoff_April_16_2026_Evening. Consumes the schema
defined in the project's design notes: Editorial_Clerk_Output_Schema.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

# The OpenAI SDK is imported lazily inside call_editorial_clerk() (its only call
# site) so the module is importable stdlib-only — the pure parse/validate/verify
# helpers can be unit-tested without the openai venv.

CLERK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CLERK_ROOT.parent / "shared"))
import chapter_split  # noqa: E402 — the canonical splitter, shared with the pipeline
import provenance  # noqa: E402 — A3 clean-room: per-chapter source_id at ingest
import form_detect  # noqa: E402 — local (clerk dir); deterministic FORM detection (A11 Inc-2)
import llm_backends  # noqa: E402 — egress contract; stdlib-only at import (: hoisted to module scope so the :688 _assert_egress_allowed backstop resolves — it previously NameError'd because the only import was scoped inside the sibling _assert_local_only_backend)
try:
    import cost_ledger  # noqa: E402 — sibling in clerks/shared (on sys.path L37); cost agent v1. Best-effort: GIANT-HARDENING FIX 3 closes the evaluate-stage observability gap (zero ledger rows despite a billed MiniMax call).
except ImportError:  # pragma: no cover — shared dir always present on the live path
    cost_ledger = None

MANUSCRIPTS_ROOT = Path(os.environ.get("MANUSCRIPTS_ROOT",
                                       Path.home() / "council" / "manuscripts"))
SYSTEM_PROMPT_PATH = CLERK_ROOT / "editorial_clerk_system_prompt.txt"
ENV_FILE = CLERK_ROOT / ".env"
CREDENTIALS_FILE = Path.home() / ".config" / "openclaw" / "credentials.env"

CHAPTER_WORD_WARN = 4000  # warn when a chapter exceeds this
HEADING_RE = re.compile(r"^\s*chapter\s+[IVXLCDM\d]+\b.*$", re.IGNORECASE)


def _parse_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def load_env() -> dict[str, str]:
    """Resolve config from the same three sources pipeline preflight accepts.

    SF-5 fix (2026-06-10): this read ONLY the clerk-local .env, so a run
    could pass preflight (which also accepts os.environ and the shared
    credentials.env) and still sys.exit() at the evaluate stage mid-run.
    Precedence: local .env > os.environ > ~/.config/openclaw/credentials.env.
    """
    env = _parse_env_file(CREDENTIALS_FILE)
    for k, v in os.environ.items():
        env[k] = v
    env.update(_parse_env_file(ENV_FILE))
    return env


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text().strip()


def slugify(s: str, max_len: int = 40) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    return s[:max_len] or "untitled"


# ---------------------------------------------------------------------------
# Chapter splitting
# ---------------------------------------------------------------------------

@dataclass
class Chapter:
    index: int                # 1-based chapter order
    title: str                # heading text
    text: str                 # chapter body (heading excluded)
    word_count: int


def split_markdown(text: str) -> list[Chapter]:
    """Split text (.txt/.md) into chapters via the canonical shared splitter — Roman / Arabic / English-word chapter numbers + a bare-centered-
    Roman fallback. Previously this used a narrow `^chapter [roman|digit]` matcher
    that fell back to one "Full manuscript" chapter for word-form, bare-Roman, and
    part-structured works (so they couldn't be processed). HEADING_RE is retained
    for the .docx path (split_docx)."""
    # min_body_chars floor (Phase-3 audit): never ingest an empty/one-line "chapter"
    # from a Gutenberg transcriber's-errata block ("Chapter 3." in a corrections list).
    # A real chapter is thousands of characters; 200 is a wide margin below any genuine
    # chapter and above an erratum line.
    return [Chapter(idx + 1, title, body, len(body.split()))
            for idx, (title, body) in enumerate(
                chapter_split.split_into_chapters(text, min_body_chars=200))]


def split_docx(path: Path) -> list[Chapter]:
    try:
        from docx import Document  # type: ignore
    except ImportError:
        sys.exit("python-docx not installed; activate the clerk's venv first.")
    doc = Document(str(path))
    chapters: list[Chapter] = []
    current_title: str | None = None
    current_paragraphs: list[str] = []

    def flush():
        nonlocal current_title, current_paragraphs
        if current_title is None and not current_paragraphs:
            return
        body = "\n\n".join(p for p in current_paragraphs if p).strip()
        chapters.append(Chapter(len(chapters) + 1,
                                current_title or "Preamble",
                                body, len(body.split())))
        current_title = None
        current_paragraphs = []

    for p in doc.paragraphs:
        style = (p.style.name if p.style and p.style.name else "").lower()
        text = p.text
        is_heading = style.startswith("heading 1") or style.startswith("heading 2")
        is_textual_chapter_marker = bool(text.strip()) and HEADING_RE.match(text)
        if is_heading or is_textual_chapter_marker:
            flush()
            current_title = text.strip() or "Untitled"
        else:
            current_paragraphs.append(text)
    flush()
    if not chapters:
        return [Chapter(1, "Full manuscript", "", 0)]
    return chapters


def convert_with_markitdown(path: Path) -> str:
    """Convert a file to markdown using MarkItDown.  Returns the markdown text."""
    try:
        from markitdown import MarkItDown
    except ImportError:
        sys.exit("markitdown not installed; run: pip install 'markitdown[docx,pdf,epub]'")
    md = MarkItDown()
    result = md.convert_local(path)
    return result.markdown


def split_manuscript(path: Path) -> list[Chapter]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return split_markdown(path.read_text(encoding="utf-8"))
    if suffix == ".docx":
        return split_docx(path)
    if suffix in {".pdf", ".epub", ".html", ".htm"}:
        text = convert_with_markitdown(path)
        chapters = split_markdown(text)
        if not chapters or (len(chapters) == 1
                            and chapters[0].title == "Full manuscript"):
            print(f"  note: no chapter headings detected in {suffix} — "
                  f"treating as single chapter")
        return chapters
    sys.exit(f"Unsupported file type: {suffix} "
             f"(supported: .docx, .md, .txt, .pdf, .epub, .html)")


# ---------------------------------------------------------------------------
# Storage layout
# ---------------------------------------------------------------------------

def manuscript_dir(manuscript_id: str) -> Path:
    return MANUSCRIPTS_ROOT / manuscript_id


def chapter_dir(manuscript_id: str, index: int, title: str) -> Path:
    slug = f"chapter_{index:02d}_{slugify(title)}"
    return manuscript_dir(manuscript_id) / "chapters" / slug


def load_manifest(manuscript_id: str) -> dict:
    mpath = manuscript_dir(manuscript_id) / "manifest.json"
    if not mpath.exists():
        sys.exit(f"Unknown manuscript: {manuscript_id}")
    return json.loads(mpath.read_text())


def save_manifest(manuscript_id: str, manifest: dict) -> None:
    mpath = manuscript_dir(manuscript_id) / "manifest.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def cmd_ingest(args: argparse.Namespace) -> int:
    src = Path(args.path).expanduser().resolve()
    if not src.is_file():
        sys.exit(f"Source file not found: {src}")
    manuscript_id = args.id or slugify(src.stem)
    mdir = manuscript_dir(manuscript_id)
    if (mdir / "manifest.json").exists() and not args.force:
        sys.exit(f"Manuscript '{manuscript_id}' already ingested; pass --force to re-ingest.")

    # Read+split the source BEFORE clearing anything: a prepped work keeps its
    # source.txt (and paratext/) INSIDE mdir, so a whole-dir wipe would delete the
    # file we're ingesting from. Key the "already exists" guard off manifest.json,
    # not dir existence, so a prepped-but-never-ingested work ingests cleanly. Clear
    # only prior ingest OUTPUTS (chapters/ + working_copy); preserve prepped artifacts.
    chapters = split_manuscript(src)
    mdir.mkdir(parents=True, exist_ok=True)
    chapters_root = mdir / "chapters"
    if chapters_root.exists():
        shutil.rmtree(chapters_root)
    (mdir / "working_copy.md").unlink(missing_ok=True)
    dest_src = mdir / f"source{src.suffix.lower()}"
    if src.resolve() != dest_src.resolve():
        shutil.copy2(src, dest_src)

    chapter_records = []
    for ch in chapters:
        cdir = chapter_dir(manuscript_id, ch.index, ch.title)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "text.txt").write_text(ch.text, encoding="utf-8")
        # A3 clean-room (S1): tag each chapter with a fail-closed source_id
        # (content_hash + rights tier). Written both to the manifest record and
        # a sidecar so any clerk reading the chapter dir — manifest or not — can
        # stamp the same identity onto the spans it emits. Additive.
        sid = provenance.chapter_source_id(ch.text, manuscript_id)
        (cdir / "source_id.txt").write_text(sid, encoding="utf-8")
        chapter_records.append({
            "index": ch.index,
            "title": ch.title,
            "slug": cdir.name,
            "word_count": ch.word_count,
            "exceeds_soft_limit": ch.word_count > CHAPTER_WORD_WARN,
            "source_id": sid,
            "evaluated_at": None,
        })

    manifest = {
        "manuscript_id": manuscript_id,
        "author": getattr(args, "author", None),
        "source_file": src.name,
        "source_size_bytes": src.stat().st_size,
        "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "chapter_count": len(chapters),
        "total_word_count": sum(c.word_count for c in chapters),
        # Deterministic FORM (A11 Inc-2): routes a stage play to the drama
        # profile so it isn't scored with prose metrics. Prose -> "novel" (SCALE then
        # routes fable/short). Additive: pre-existing manifests with no form field
        # fall through to scale inference in select_profile (zero-regression).
        "form": form_detect.detect_form("\n".join(c.text for c in chapters)),
        "chapters": chapter_records,
    }
    save_manifest(manuscript_id, manifest)

    # Generate working copy — full manuscript as .md reassembled from chapters.
    wc_parts = []
    for ch in chapters:
        wc_parts.append(f"## {ch.title}\n")
        wc_parts.append(ch.text)
        wc_parts.append("")  # blank line between chapters
    wc_path = mdir / "working_copy.md"
    wc_path.write_text("\n".join(wc_parts), encoding="utf-8")

    print(f"Ingested {manuscript_id}: {len(chapters)} chapter(s), "
          f"{manifest['total_word_count']} words total.")
    print(f"  working copy: {wc_path}")
    warn_list = [c for c in chapter_records if c["exceeds_soft_limit"]]
    if warn_list:
        print(f"  WARNING: {len(warn_list)} chapter(s) exceed the "
              f"{CHAPTER_WORD_WARN}-word soft limit; evaluations may be "
              f"coarser or may hit token caps:")
        for w in warn_list:
            print(f"    - #{w['index']} '{w['title']}' ({w['word_count']} words)")
    return 0


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def _load_continuity_inventory(manuscript_id: str) -> dict | None:
    """Load the Continuity Clerk's inventory if it exists."""
    inv_path = manuscript_dir(manuscript_id) / "continuity" / "inventory.json"
    if inv_path.exists():
        return json.loads(inv_path.read_text())
    return None


def _context_from_inventory(inventory: dict, up_to_index: int,
                            max_chars: int = 2000) -> str:
    """Generate context from Continuity Clerk inventory."""
    parts = []
    chars = inventory.get("characters", {})
    relevant = {name: data for name, data in chars.items()
                if any(ch < up_to_index
                       for ch in data.get("chapters_seen", []))}
    if relevant:
        char_lines = []
        for name, data in sorted(relevant.items(),
                                  key=lambda x: x[1].get("first_seen", 999)):
            details = "; ".join(
                str(d) for d in data.get("details", [])[:4])
            rels = "; ".join(
                str(r) if isinstance(r, str)
                else r.get("description", str(r))
                for r in data.get("relationships", [])[:2])
            line = name
            if details:
                line += f" ({details})"
            if rels:
                line += f" [{rels}]"
            char_lines.append(line)
        parts.append("Characters: " + ". ".join(char_lines[:15]))
    facts = inventory.get("established_facts", [])
    recent = [f["fact"] for f in facts
              if f.get("source_chapter", 0) < up_to_index][-10:]
    if recent:
        parts.append("Facts: " + "; ".join(recent))
    summaries = inventory.get("chapter_summaries", {})
    recent_sums = {int(k): v for k, v in summaries.items()
                   if int(k) < up_to_index}
    if recent_sums:
        last_3 = sorted(recent_sums.items())[-3:]
        parts.append("Recent: " + " | ".join(
            f"Ch{k}: {v[:80]}" for k, v in last_3))
    result = " ".join(parts)
    return result[:max_chars] if result else ""


def _context_from_evaluations(manuscript_id: str,
                              up_to_index: int) -> str | None:
    """Lightweight fallback: scrape context from evaluation JSONs."""
    mdir = manuscript_dir(manuscript_id)
    characters: dict[str, set[str]] = {}
    facts: list[str] = []
    for i in range(1, up_to_index):
        slug_dirs = sorted(mdir.glob(f"chapters/chapter_{i:02d}_*"))
        if not slug_dirs:
            continue
        epath = slug_dirs[0] / "evaluation.json"
        if not epath.exists():
            continue
        rec = json.loads(epath.read_text())
        response = rec.get("response", {})
        summary = response.get("summary", "")
        if summary:
            facts.append(f"Ch{i}: {summary[:200]}")
        for ev in response.get("evaluations", []):
            for name in ev.get("characters", []):
                characters.setdefault(name, set())
            nc = ev.get("narrative_context")
            if nc and ev.get("category") == "continuity":
                characters.setdefault("_continuity", set()).add(
                    f"Ch{i}: {nc[:150]}")
    if not characters and not facts:
        return None
    parts = []
    char_names = [k for k in characters if k != "_continuity"]
    if char_names:
        parts.append(f"Characters seen: {', '.join(sorted(char_names))}.")
    cont = characters.get("_continuity", set())
    if cont:
        parts.append("Continuity notes: " + " | ".join(sorted(cont)[:10]))
    if facts:
        parts.append("Chapter summaries: " + " | ".join(facts[-10:]))
    return " ".join(parts)[:2000]


def _context_from_outline(manuscript_id: str, chapter_index: int,
                          max_chars: int = 1000) -> str | None:
    """Load outline context for a chapter via the Outline Clerk."""
    outline_clerk = (Path.home() / "council" / "clerks" / "outline-clerk"
                     / "outline_clerk.py")
    if not outline_clerk.exists():
        return None
    outline_json = manuscript_dir(manuscript_id) / "outline" / "outline.json"
    if not outline_json.exists():
        return None
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, str(outline_clerk), "context", manuscript_id,
             "--chapter", str(chapter_index)],
            capture_output=True, text=True, timeout=10,
            cwd=str(outline_clerk.parent),
        )
        if result.returncode == 0 and result.stdout.strip():
            ctx = result.stdout.strip()
            return ctx[:max_chars] if ctx else None
    except (subprocess.TimeoutExpired, OSError):
        pass
    return None


def _context_from_style_guide(manuscript_id: str,
                              max_chars: int = 800) -> str | None:
    """Load style guide context via the Style Guide Clerk."""
    style_clerk = (Path.home() / "council" / "clerks" / "style-guide-clerk"
                   / "style_guide_clerk.py")
    if not style_clerk.exists():
        return None
    style_json = manuscript_dir(manuscript_id) / "style" / "style_guide.json"
    if not style_json.exists():
        return None
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, str(style_clerk), "context", manuscript_id],
            capture_output=True, text=True, timeout=10,
            cwd=str(style_clerk.parent),
        )
        if result.returncode == 0 and result.stdout.strip():
            ctx = result.stdout.strip()
            return ctx[:max_chars] if ctx else None
    except (subprocess.TimeoutExpired, OSError):
        pass
    return None


def build_auto_context(manuscript_id: str, up_to_index: int) -> str | None:
    """Build context for a chapter. Combines Continuity Clerk inventory,
    Outline Clerk structural context, and Style Guide Clerk style context
    when available; falls back to evaluation-JSON scraping."""
    parts = []

    # Continuity context.
    inventory = _load_continuity_inventory(manuscript_id)
    if inventory:
        ctx = _context_from_inventory(inventory, up_to_index)
        if ctx:
            parts.append(ctx)

    # Outline context.
    outline_ctx = _context_from_outline(manuscript_id, up_to_index)
    if outline_ctx:
        parts.append(f"[Structural outline: {outline_ctx}]")

    # Style guide context.
    style_ctx = _context_from_style_guide(manuscript_id)
    if style_ctx:
        parts.append(f"[Style guide: {style_ctx}]")

    if parts:
        return " ".join(parts)

    return _context_from_evaluations(manuscript_id, up_to_index)


def build_user_prompt(manuscript_id: str, chapter: dict,
                      context_note: str | None) -> str:
    cdir = manuscript_dir(manuscript_id) / "chapters" / chapter["slug"]
    body = (cdir / "text.txt").read_text(encoding="utf-8")
    parts = []
    if context_note:
        parts.append(f"[Context from earlier chapters of {manuscript_id}: "
                     f"{context_note}]\n")
    parts.append(
        f"Please evaluate this chapter for grammar and continuity.\n"
        f"Manuscript ID: {manuscript_id}. Chapter: {chapter['index']}. "
        f"Title: {chapter['title']!r}.\n"
    )
    parts.append("---\n")
    parts.append(body)
    return "\n".join(parts)


def parse_editorial_response(raw: str) -> tuple[str | None, dict]:
    think = None
    m_think = re.search(r"<think>(.*?)</think>", raw, re.DOTALL)
    if m_think:
        think = m_think.group(1).strip()
    # Strip any <think> block so it can't swallow the JSON in the raw fallback.
    if m_think:
        raw = raw[:m_think.start()] + raw[m_think.end():]
    # Prefer a fenced block (production/MiniMax style). EG-3 depth:
    # fall back to an unfenced JSON object — Ollama's json_object mode (forced
    # for the local backend below) returns raw JSON with no code fence, which a
    # strict fence-only parser previously rejected ("no JSON code fence"),
    # collapsing the critical evaluate stage on a small local model.
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m_fence:
        return think, json.loads(m_fence.group(1))
    m_obj = re.search(r"\{.*\}", raw, re.DOTALL)  # greedy: first { … last }
    if not m_obj:
        raise ValueError("no JSON object in response")
    return think, json.loads(m_obj.group(0))


def validate_evaluation_set(obj: dict) -> list[str]:
    problems: list[str] = []
    top = obj.get("type")
    if top not in {"evaluation_set", "synopsis", "revision_diff", "direct_answer"}:
        problems.append(f"unknown top-level type: {top!r}")
    if top == "evaluation_set":
        for f in ("manuscript_id", "chapter", "scene", "evaluations", "summary"):
            if f not in obj:
                problems.append(f"missing top-level field: {f}")
        for i, ev in enumerate(obj.get("evaluations", [])):
            for f in ("id", "category", "severity", "location", "characters",
                      "finding", "suggested_correction", "rationale",
                      "narrative_context", "confidence"):
                if f not in ev:
                    problems.append(f"evaluations[{i}] missing field: {f}")
            if ev.get("category") not in {"grammar", "continuity"}:
                problems.append(f"evaluations[{i}].category={ev.get('category')!r} "
                                f"(Editorial Clerk should emit only grammar|continuity)")
            if ev.get("severity") not in {"minor", "moderate", "major"}:
                problems.append(f"evaluations[{i}].severity={ev.get('severity')!r} "
                                f"(Editorial Clerk should cap at 'major')")
            loc = ev.get("location", {})
            if not isinstance(loc, dict) or "quoted_text" not in loc:
                problems.append(f"evaluations[{i}].location.quoted_text missing")
    return problems


def verify_quoted_text(parsed: dict, manuscript_id: str,
                       chapter: dict) -> int:
    """Check each evaluation's quoted_text against the chapter source text.
    If a quoted_text is not a verbatim substring, attempt to find the closest
    match and replace it in-place. Returns the number of corrections made."""
    if parsed.get("type") != "evaluation_set":
        return 0
    cdir = manuscript_dir(manuscript_id) / "chapters" / chapter["slug"]
    text_path = cdir / "text.txt"
    if not text_path.exists() or text_path.stat().st_size == 0:
        return 0
    source = text_path.read_text(encoding="utf-8")
    source_lower = source.lower()
    corrections = 0

    for ev in parsed.get("evaluations", []):
        loc = ev.get("location")
        if not isinstance(loc, dict):
            continue
        qt = loc.get("quoted_text", "")
        if not qt or len(qt) < 5:
            continue
        # Already verbatim?
        if qt in source:
            continue
        # Try case-insensitive
        if qt.lower() in source_lower:
            idx = source_lower.index(qt.lower())
            loc["quoted_text"] = source[idx:idx + len(qt)]
            corrections += 1
            continue
        # Fuzzy: slide fixed-length windows near matching blocks
        best_ratio = 0.0
        best_span = ""
        qt_lower = qt.lower()
        qt_len = len(qt)
        sm = difflib.SequenceMatcher(None, source_lower, qt_lower,
                                     autojunk=False)
        for block in sm.get_matching_blocks():
            if block.size < qt_len * 0.2:
                continue
            # Try windows of qt_len centered around the match
            for offset in range(-qt_len, block.size + 1, max(1, qt_len // 4)):
                ws = max(0, block.a + offset)
                we = min(len(source), ws + qt_len + qt_len // 3)
                if we - ws < qt_len * 0.5:
                    continue
                candidate = source[ws:we]
                ratio = difflib.SequenceMatcher(
                    None, candidate.lower(), qt_lower,
                    autojunk=False).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_span = candidate
            if best_ratio >= 0.90:
                break
        if best_ratio >= 0.70 and best_span:
            loc["quoted_text"] = best_span
            corrections += 1

    return corrections


# EG-3 depth: the editorial evaluation_set shape, expressed as a JSON
# schema so the local backend can use Ollama schema-constrained decoding. A small
# model (qwen2.5:7b) emits clean JSON but, with json-mode alone, picks its OWN
# shape (e.g. a scene summary) instead of the editorial set — constraining the
# schema forces the exact shape validate_evaluation_set() expects. Mirrors that
# validator's required fields; production (MiniMax) is unaffected.
_EVALUATION_SET_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["evaluation_set"]},
        "manuscript_id": {"type": "string"},
        "chapter": {"type": "integer"},
        "scene": {"type": "string"},
        "summary": {"type": "string"},
        "evaluations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "category": {"type": "string", "enum": ["grammar", "continuity"]},
                    "severity": {"type": "string",
                                 "enum": ["minor", "moderate", "major"]},
                    "location": {
                        "type": "object",
                        "properties": {"quoted_text": {"type": "string"}},
                        "required": ["quoted_text"],
                    },
                    "characters": {"type": "array", "items": {"type": "string"}},
                    "finding": {"type": "string"},
                    "suggested_correction": {"type": "string"},
                    "rationale": {"type": "string"},
                    "narrative_context": {"type": "string"},
                    "confidence": {"type": "string"},
                },
                "required": ["id", "category", "severity", "location", "characters",
                             "finding", "suggested_correction", "rationale",
                             "narrative_context", "confidence"],
            },
        },
    },
    "required": ["type", "manuscript_id", "chapter", "scene", "evaluations",
                 "summary"],
}


def _assert_local_only_backend(backend: str) -> None:
    """Fail-closed: refuse a cloud editorial backend under COUNCIL_LOCAL_ONLY=1. (Gemini-audit ``mio_egress``). mio bypasses the shared
    ``llm_backends`` dispatcher, so ``call_editorial_clerk`` was the one
    editorial-LLM call site NOT covered by the egress contract: a
    standalone ``COUNCIL_LOCAL_ONLY=1 python3 mio_clerk.py evaluate <family_ms>``
    outside the pipeline / run_local_only.sh wrappers could POST family/the restricted tier
    chapter text to MiniMax. This makes it the 6th fail-closed site — refuse the
    cloud backend up front (unswallowable, before any openai import or POST).
    """
    import llm_backends  # shared, on sys.path (L37); stdlib-only at import
    if backend != "local" and llm_backends.local_only_active():
        raise llm_backends.LocalOnlyViolation(
            f"{llm_backends.LOCAL_ONLY_ENV}=1: refusing cloud editorial backend "
            f"'{backend}' in mio_clerk (use --backend local for $0 loopback eval)")


def call_editorial_clerk(env: dict, system_prompt: str,
                         user_prompt: str,
                         backend: str = "minimax",
                         content_sensitivity: str | None = None) -> tuple[str, dict]:
    _assert_local_only_backend(backend)
    # A19 INC-3b: the §13 rights gate — the fail-CLOSED second layer the
    # egress guard (fail-OPEN) lacks. mio constructs its OWN OpenAI client to a
    # cloud backend, bypassing llm_backends' three choke points, so the gate is
    # wired HERE for the cloud path — this is the canonical B1 editorial leak (a
    # standalone `mio_clerk.py evaluate <family_ms> --backend minimax` with
    # COUNCIL_LOCAL_ONLY off would POST family chapter text to MiniMax). 'local' is
    # a loopback alias, not a registry key, so it is exempt (always rights-eligible).
    # content_sensitivity resolves via llm_backends (env COUNCIL_CONTENT_SENSITIVITY,
    # default RESTRICTED). RightsViolation is unswallowable; keep OUTSIDE any try.
    import llm_backends
    if backend != "local":
        llm_backends._assert_rights(backend, content_sensitivity)
    from openai import OpenAI
    # T-3.12.3c: optional $0 local backend. The OpenAI SDK speaks to any
    # OpenAI-compatible endpoint, so 'local' points it at the local GPU host Ollama /v1
    # tunnel instead of MiniMax. Default 'minimax' is unchanged production
    # behaviour. (Local-model output *quality* against the strict editorial
    # schema is validated at the cold-run, T-3.12.7 — this only wires the path.)
    if backend == "local":
        default_base = os.environ.get(
            "OLLAMA_URL", "http://127.0.0.1:11435").rstrip("/") + "/v1"
        base_url = env.get("LOCAL_BASE_URL", default_base)
        client = OpenAI(api_key="local", base_url=base_url)
        # EG-3 depth: honour CLERK_MODEL — the model var the rest of
        # the pipeline, stranger_smoke, and the README all use — before the
        # production default. A stranger who pulled qwen2.5:7b (our documented
        # local default) previously hit 404 here because evaluate alone
        # hard-coded qwen2.5:14b, collapsing the critical path. Order: explicit
        # LOCAL_MODEL/MIO_LOCAL_MODEL override → CLERK_MODEL → 14b prod default.
        model = env.get("LOCAL_MODEL",
                        os.environ.get("MIO_LOCAL_MODEL",
                        os.environ.get("CLERK_MODEL", "qwen2.5:14b")))
    else:
        base_url = env.get("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
        # GIANT-HARDENING FIX 1 (retry/backoff): a transient MiniMax instant-reject
        # window (4xx/429/transient-5xx the SDK doesn't ride out within the window)
        # was failing ALL chapters of a giant in ~1-2s, permanently stranding 6 works
        # whose every dispatcher attempt (the outer 4× redispatch cap) landed inside
        # one bad window. The OpenAI SDK retries
        # 429/500/502/503/504 + connection/timeout errors with exponential backoff +
        # honored Retry-After when max_retries > 0 (default is 2; we raise to 5 and set
        # a bounded per-request timeout so a dip is ridden out, not instantly fatal).
        # Bounded — the SDK caps backoff and never loops forever. Cloud path ONLY:
        # the local client (above) is left untouched, so $0 loopback eval is unaffected.
        max_retries = int(env.get("MINIMAX_MAX_RETRIES", "5"))
        req_timeout = float(env.get("MINIMAX_TIMEOUT_SECONDS", "120"))
        client = OpenAI(api_key=env["MINIMAX_API_KEY"], base_url=base_url,
                        max_retries=max_retries, timeout=req_timeout)
        model = env.get("MINIMAX_MODEL", "MiniMax-M2.7")
    # Connection-level backstop: raises LocalOnlyViolation if base_url resolves
    # to a non-loopback host under COUNCIL_LOCAL_ONLY=1 (covers a stray
    # LOCAL_BASE_URL/MINIMAX_BASE_URL override that points off-box).
    llm_backends._assert_egress_allowed(base_url)
    create_kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=16000,
    )
    # EG-3 depth: constrain the local backend to the editorial schema
    # via Ollama schema-constrained decoding (the "force structured
    # output" pattern, taken to its full form). json-mode alone let a small model
    # pick its own JSON shape (a scene summary), failing validate_evaluation_set;
    # pinning the schema forces the exact evaluation_set. MiniMax production is
    # left untouched (it reliably fences, and schema support there is not assumed).
    if backend == "local":
        create_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "evaluation_set",
                            "schema": _EVALUATION_SET_JSON_SCHEMA},
        }
    resp = client.chat.completions.create(**create_kwargs)
    # GIANT-HARDENING FIX 3 (evaluate cost-ledger): hand the provider usage block
    # back to the caller so _evaluate_one can append a cost_ledger.jsonl row. The
    # SDK returns a Pydantic usage model; normalise to a plain dict (cost_ledger
    # expects a mapping). Empty dict when the provider omits usage — the ledger
    # treats that as a $0/estimate row rather than crashing.
    usage = {}
    raw_usage = getattr(resp, "usage", None)
    if raw_usage is not None:
        usage = (raw_usage.model_dump() if hasattr(raw_usage, "model_dump")
                 else dict(raw_usage) if isinstance(raw_usage, dict) else {})
    return resp.choices[0].message.content, usage


def _chapter_text_hash(manuscript_id: str, chapter: dict) -> str:
    cdir = manuscript_dir(manuscript_id) / "chapters" / chapter["slug"]
    text_path = cdir / "text.txt"
    if not text_path.exists():
        return ""
    return hashlib.sha256(text_path.read_bytes()).hexdigest()[:16]


def _should_skip(manuscript_id: str, chapter: dict, force: bool,
                 changed_only: bool) -> str | None:
    """Return a skip reason string, or None if chapter should be evaluated."""
    cdir = manuscript_dir(manuscript_id) / "chapters" / chapter["slug"]
    eval_path = cdir / "evaluation.json"
    if not eval_path.exists():
        return None
    if force:
        return None
    if changed_only:
        rec = json.loads(eval_path.read_text())
        prev_hash = rec.get("text_hash", "")
        curr_hash = _chapter_text_hash(manuscript_id, chapter)
        if prev_hash and prev_hash == curr_hash:
            return "unchanged"
        return None
    return "already evaluated"


def _record_evaluate_cost(backend: str, status: str, latency_s: float,
                          usage: dict | None, manuscript_id: str) -> None:
    """GIANT-HARDENING FIX 3: append one cost_ledger.jsonl row for the evaluate
    stage's editorial LLM call, closing the observability gap (the evaluate stage
    emitted ZERO ledger rows despite being a billed MiniMax call). Mirrors the
    shared seam (llm_backends._record_call -> cost_ledger.record). Best-effort:
    cost_ledger.record itself never raises, and we no-op if the module is absent.

    The mio 'local' backend maps to the ledger's 'qwen' key so it is priced $0
    (gpu_amortized) exactly as other local stages are; 'minimax' passes through
    to its RATES row. Stage is pinned to 'evaluate' (not read from COUNCIL_STAGE)
    so a standalone `mio_clerk.py evaluate` is still correctly attributed.
    """
    if cost_ledger is None:
        return
    ledger_backend = "qwen" if backend == "local" else backend
    cost_ledger.record(ledger_backend, status, latency_s, usage or {},
                       work=manuscript_id, stage="evaluate")


def _evaluate_one(env: dict, system_prompt: str, manuscript_id: str,
                  chapter: dict, context_note: str | None,
                  backend: str = "minimax") -> dict | None:
    """Evaluate a single chapter. Returns the record dict or None on failure."""
    cdir = manuscript_dir(manuscript_id) / "chapters" / chapter["slug"]
    user_prompt = build_user_prompt(manuscript_id, chapter, context_note)
    max_attempts = 3
    think, parsed, raw, elapsed, usage = None, None, None, 0, {}
    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        try:
            raw, usage = call_editorial_clerk(env, system_prompt, user_prompt,
                                              backend)
        except Exception as e:
            # A19 INC-3b /: a §13 block (rights gate or local-only guard)
            # must NEVER be swallowed into a silent return-None — it means a leak
            # was PREVENTED, not a transient API dip. Surface it loudly so the
            # operator sees the §13 refusal rather than misreading an empty result.
            import llm_backends
            if isinstance(e, (llm_backends.RightsViolation,
                              llm_backends.LocalOnlyViolation)):
                raise
            elapsed = time.time() - t0
            # GIANT-HARDENING FIX 2 (exception capture): the actual API exception
            # was never logged (only "FAIL: API error: <str>"), so each transient
            # MiniMax dip's true cause had to be re-inferred. Log the exception
            # TYPE + message + HTTP status (when the SDK attached one) so the next
            # dip is diagnosable. One line; control flow is unchanged (still return
            # None on failure). The SDK has already exhausted its bounded retries
            # (FIX 1) by the time we land here, so this is a real, non-transient fail.
            status = getattr(e, "status_code", None)
            status_str = f" status={status}" if status is not None else ""
            print(f"    FAIL: API error [{type(e).__name__}]{status_str}: {e}")
            # FIX 3: record the failed billed attempt too (cost_basis carries the
            # status); a failure still consumed a call slot and is attribution signal.
            _record_evaluate_cost(backend, "error", elapsed, usage,
                                  manuscript_id)
            return None
        elapsed = time.time() - t0
        # FIX 3 (evaluate cost-ledger): close the observability gap — emit a
        # cost_ledger.jsonl row for this billed MiniMax call. Local backend is
        # priced $0 by the ledger's gpu_amortized basis (mapped below); no-op if
        # the shared cost_ledger module is somehow absent. Best-effort by contract.
        _record_evaluate_cost(backend, "ok", elapsed, usage, manuscript_id)
        (cdir / "raw_response.txt").write_text(raw, encoding="utf-8")
        try:
            think, parsed = parse_editorial_response(raw)
            break
        except ValueError as e:
            if attempt < max_attempts:
                print(f"    attempt {attempt}/{max_attempts}: {e} — retrying")
            else:
                print(f"    FAIL after {max_attempts} attempts: {e}")
    if parsed is None:
        return None
    problems = validate_evaluation_set(parsed)
    qt_fixes = verify_quoted_text(parsed, manuscript_id, chapter)
    return {
        "manuscript_id": manuscript_id,
        "chapter_index": chapter["index"],
        "chapter_title": chapter["title"],
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "api_elapsed_seconds": round(elapsed, 2),
        "schema_problems": problems,
        "quoted_text_corrections": qt_fixes,
        "think_chars": len(think) if think else 0,
        "text_hash": _chapter_text_hash(manuscript_id, chapter),
        "response": parsed,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    env = load_env()
    backend = getattr(args, "backend", "minimax")
    # Honor COUNCIL_LOCAL_ONLY for standalone invocations (mirrors what
    # pipeline.py does at run --local-only). A direct `COUNCIL_LOCAL_ONLY=1
    # mio_clerk.py evaluate` should route to the $0 loopback backend, not fail
    # — call_editorial_clerk still fail-closes if anything reaches cloud.
    if backend != "local" and os.environ.get("COUNCIL_LOCAL_ONLY") == "1":
        print("  COUNCIL_LOCAL_ONLY=1 → forcing --backend local "
              f"(was '{backend}'; refusing cloud editorial egress)")
        backend = "local"
    if backend != "local" and "MINIMAX_API_KEY" not in env:
        sys.exit("MINIMAX_API_KEY not found in the clerk .env, os.environ, "
                 "or ~/.config/openclaw/credentials.env "
                 "(or run with --backend local for a $0 evaluation)")
    system_prompt = load_system_prompt()
    manifest = load_manifest(args.manuscript_id)
    chapters = manifest["chapters"]

    if args.chapter is not None:
        chapters = [c for c in chapters if c["index"] == args.chapter]
        if not chapters:
            sys.exit(f"Chapter #{args.chapter} not found in manifest.")

    use_auto_context = not args.context and not getattr(args, "parallel", 0)
    changed_only = getattr(args, "changed_only", False)
    parallel = getattr(args, "parallel", 0)

    # Filter chapters
    to_evaluate = []
    for c in chapters:
        reason = _should_skip(args.manuscript_id, c, args.force, changed_only)
        if reason:
            tag = "--force to re-run" if reason == "already evaluated" else reason
            print(f"  skip #{c['index']} '{c['title']}' ({tag})")
            continue
        to_evaluate.append(c)

    if not to_evaluate:
        print("Nothing to evaluate.")
        return 0

    processed = 0
    failed_chapters: list[int] = []

    if parallel and parallel > 1:
        print(f"  parallel mode: {parallel} workers (auto-context disabled)")

        def _worker(c):
            print(f"  evaluate #{c['index']} '{c['title']}' "
                  f"({c['word_count']} words)...", flush=True)
            return c, _evaluate_one(env, system_prompt, args.manuscript_id,
                                    c, args.context, backend)

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=parallel) as pool:
            futures = {pool.submit(_worker, c): c for c in to_evaluate}
            for future in concurrent.futures.as_completed(futures):
                c, record = future.result()
                if record is None:
                    failed_chapters.append(c["index"])
                    continue
                cdir = manuscript_dir(args.manuscript_id) / "chapters" / c["slug"]
                (cdir / "evaluation.json").write_text(
                    json.dumps(record, indent=2))
                c["evaluated_at"] = record["evaluated_at"]
                parsed = record["response"]
                elapsed = record["api_elapsed_seconds"]
                if parsed.get("type") == "evaluation_set":
                    n = len(parsed.get("evaluations", []))
                    print(f"    ok #{c['index']} ({elapsed:.1f}s): "
                          f"findings={n} schema_problems="
                          f"{len(record['schema_problems'])}")
                else:
                    print(f"    ok #{c['index']} ({elapsed:.1f}s): "
                          f"type={parsed.get('type')}")
                processed += 1
    else:
        # Sequential mode — supports auto-context
        for c in to_evaluate:
            print(f"  evaluate #{c['index']} '{c['title']}' "
                  f"({c['word_count']} words)...", flush=True)
            context = args.context
            if use_auto_context:
                auto = build_auto_context(args.manuscript_id, c["index"])
                if auto:
                    context = auto
            record = _evaluate_one(env, system_prompt, args.manuscript_id,
                                   c, context, backend)
            if record is None:
                failed_chapters.append(c["index"])
                continue
            cdir = manuscript_dir(args.manuscript_id) / "chapters" / c["slug"]
            (cdir / "evaluation.json").write_text(json.dumps(record, indent=2))
            c["evaluated_at"] = record["evaluated_at"]
            parsed = record["response"]
            elapsed = record["api_elapsed_seconds"]
            if parsed.get("type") == "evaluation_set":
                n = len(parsed.get("evaluations", []))
                print(f"    ok ({elapsed:.1f}s): type=evaluation_set "
                      f"findings={n} schema_problems="
                      f"{len(record['schema_problems'])}")
            else:
                print(f"    ok ({elapsed:.1f}s): type={parsed.get('type')} "
                      f"schema_problems={len(record['schema_problems'])}")
            processed += 1

    save_manifest(args.manuscript_id, manifest)
    print(f"\nEvaluated {processed} chapter(s); "
          f"results under {manuscript_dir(args.manuscript_id)}/chapters/")

    # PC(3): partial success must exit nonzero — the silent `continue` on a
    # failed chapter previously left processed < expected invisible to the
    # orchestrator (exit 0 = "complete"). The exit code attests execution;
    # processed == expected attests completion. Re-runs heal per-chapter via
    # _should_skip (only chapters without an evaluation.json re-fire).
    expected = len(to_evaluate)
    shortfall = expected - processed
    if shortfall > 0:
        print(f"FAIL: {shortfall}/{expected} chapter evaluation(s) did not "
              f"complete (chapters: {sorted(failed_chapters)})",
              file=sys.stderr)

    if processed > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
        label = ("**Evaluation PARTIAL**" if shortfall > 0
                 else "**Evaluation complete**")
        post_as_webhook("Manuscript I/O Clerk",
             f"{label} for `{args.manuscript_id}`: "
             f"{processed}/{expected} chapters evaluated")

    return 1 if shortfall > 0 else 0


# ---------------------------------------------------------------------------
# List / status / show
# ---------------------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> int:
    if not MANUSCRIPTS_ROOT.exists():
        print("(no manuscripts ingested yet)")
        return 0
    ids = sorted(p.name for p in MANUSCRIPTS_ROOT.iterdir() if p.is_dir())
    if not ids:
        print("(no manuscripts ingested yet)")
        return 0
    for mid in ids:
        try:
            m = json.loads((manuscript_dir(mid) / "manifest.json").read_text())
        except FileNotFoundError:
            print(f"{mid}  (no manifest.json)")
            continue
        chapters = m.get("chapters", [])
        chapter_count = m.get("chapter_count") or m.get("deterministic", {}).get("chapter_count", len(chapters))
        total_words = m.get("total_word_count") or m.get("deterministic", {}).get("word_count", "?")
        ingested = m.get("ingested_at") or m.get("_meta", {}).get("generated_at", "?")
        n_eval = sum(1 for c in chapters if c.get("evaluated_at"))
        print(f"{mid}  chapters={chapter_count} "
              f"evaluated={n_eval}/{chapter_count}  "
              f"words={total_words}  ingested={ingested}")
    return 0


_PIPELINE_STAGES = (
    # (stage_name, sentinel_path_relative_to_mdir, kind: "file" or "dir-has-content")
    ("worldbuilding",   "worldbuilding/world_model.json", "file"),
    ("continuity",      "continuity",                     "dir"),
    ("characters",      "characters/cumulative.json",     "file"),
    ("voice",           "voice",                          "dir"),
    ("style",           "style",                          "dir"),
    ("themes",          "themes",                         "dir"),
    ("outline",         "outline",                        "dir"),
    ("pacing",          "pacing",                         "dir"),
    ("plot_integrity",  "integrity",                      "dir"),
    ("editorial_brief", "editorial_brief.md",             "file"),
    ("findings_sidecar","editorial_findings.json",        "file"),
    ("annotated_docx",  "annotated.docx",                 "file"),
)


def _pipeline_stage_status(mid: str) -> list[tuple[str, bool]]:
    """Derive completion of each pipeline stage from artifact existence.

    Returns [(stage_name, complete), ...] in pipeline order. F34 fix
    2026-05-02: per-chapter `evaluated_at` in manifest.json is unwired
    (analysis clerks don't update it), so Production Manager bailed in Run
    #8 thinking nothing had run. Artifact-on-disk is ground truth; metadata
    is at-best-stale. Same diagnostic-vs-artifact pattern as F25.
    """
    base = manuscript_dir(mid)
    out: list[tuple[str, bool]] = []
    for stage, rel, kind in _PIPELINE_STAGES:
        target = base / rel
        if kind == "file":
            done = target.is_file() and target.stat().st_size > 0
        else:
            done = target.is_dir() and any(target.rglob("*.json")) or (
                target.is_dir() and any(target.rglob("*.md")))
        out.append((stage, done))
    return out


def cmd_status(args: argparse.Namespace) -> int:
    m = load_manifest(args.manuscript_id)
    mid = m.get("manuscript_id") or m.get("identity", {}).get("manuscript_id", args.manuscript_id)
    source = m.get("source_file") or m.get("identity", {}).get("original_file", "?")
    source_size = m.get("source_size_bytes", "?")
    ingested = m.get("ingested_at") or m.get("_meta", {}).get("generated_at", "?")
    chapters = m.get("chapters", [])
    chapter_count = m.get("chapter_count") or m.get("deterministic", {}).get("chapter_count", len(chapters))
    total_words = m.get("total_word_count") or m.get("deterministic", {}).get("word_count", "?")
    print(f"Manuscript: {mid}")
    print(f"Source: {source} ({source_size} bytes)")
    print(f"Ingested: {ingested}")
    print(f"Chapters: {chapter_count}  Words: {total_words}")
    print()
    stages = _pipeline_stage_status(mid)
    n_done = sum(1 for _, ok in stages if ok)
    print(f"Pipeline stages: {n_done}/{len(stages)} complete (derived from artifacts on disk)")
    for name, done in stages:
        marker = "OK" if done else "--"
        print(f"  [{marker}] {name}")
    print()
    print(f"{'#':>3}  {'title':<40} {'words':>6}  {'evaluated_at':<25}")
    for c in chapters:
        title = c["title"][:38] + ".." if len(c["title"]) > 40 else c["title"]
        print(f"{c['index']:>3}  {title:<40} {c['word_count']:>6}  "
              f"{c.get('evaluated_at') or '(pending)':<25}"
              f"{'  [oversized]' if c.get('exceeds_soft_limit') else ''}")
    print()
    print("Note: per-chapter `evaluated_at` is not wired to analysis clerks; trust the")
    print("Pipeline-stages section above for whether downstream stages can proceed.")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    m = load_manifest(args.manuscript_id)
    chapters = m["chapters"]
    if args.chapter is not None:
        chapters = [c for c in chapters if c["index"] == args.chapter]
        if not chapters:
            sys.exit(f"Chapter #{args.chapter} not found.")
    for c in chapters:
        cdir = manuscript_dir(args.manuscript_id) / "chapters" / c["slug"]
        ep = cdir / "evaluation.json"
        print(f"\n=== Chapter {c['index']}: {c['title']} ===")
        if not ep.exists():
            print("  (not evaluated)")
            continue
        rec = json.loads(ep.read_text())
        r = rec["response"]
        if r.get("type") != "evaluation_set":
            print(f"  type={r.get('type')}")
            if r.get("type") == "direct_answer":
                print(f"  answer: {r.get('answer')}")
            continue
        evs = r.get("evaluations", [])
        print(f"  summary: {r.get('summary', '')}")
        print(f"  findings: {len(evs)}")
        for ev in evs:
            print(f"    [{ev.get('id')}] {ev.get('category')}/"
                  f"{ev.get('severity')}/{ev.get('confidence')}: "
                  f"{ev.get('finding')[:90]}")
            if ev.get("suggested_correction"):
                print(f"        -> {ev['suggested_correction'][:90]}")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mio_clerk",
                                 description="Manuscript I/O Clerk (MVP).")
    sub = ap.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest",
                           help="Ingest a manuscript (.docx, .md, .pdf, "
                                ".epub, .html).")
    p_ing.add_argument("path")
    p_ing.add_argument("--id", help="Manuscript ID (default: slug of filename).")
    p_ing.add_argument("--author",
                       help="Author attribution string. Required for per-author segregation; "
                            "leave null only if author is unknown and the user has not yet specified.")
    p_ing.add_argument("--force", action="store_true",
                       help="Overwrite existing manuscript directory.")
    p_ing.set_defaults(func=cmd_ingest)

    p_list = sub.add_parser("list", help="List ingested manuscripts.")
    p_list.set_defaults(func=cmd_list)

    p_stat = sub.add_parser("status", help="Show chapter statuses for a manuscript.")
    p_stat.add_argument("manuscript_id")
    p_stat.set_defaults(func=cmd_status)

    p_eval = sub.add_parser("evaluate",
                            help="Run Editorial Clerk on each unevaluated chapter.")
    p_eval.add_argument("manuscript_id")
    p_eval.add_argument("--chapter", type=int,
                        help="Evaluate only this chapter index.")
    p_eval.add_argument("--force", action="store_true",
                        help="Re-evaluate chapters that already have evaluation.json.")
    p_eval.add_argument("--context",
                        help="Short context note prepended to each chapter "
                             "(e.g., established character facts). Overrides "
                             "auto-context.")
    p_eval.add_argument("--parallel", type=int, default=0, metavar="N",
                        help="Evaluate N chapters concurrently (disables "
                             "auto-context). Default: sequential with "
                             "auto-context.")
    p_eval.add_argument("--changed-only", action="store_true",
                        dest="changed_only",
                        help="Only evaluate chapters whose text has changed "
                             "since last evaluation (based on text hash).")
    p_eval.add_argument("--backend", default="minimax",
                        choices=["minimax", "local"],
                        help="Editorial Clerk backend (default: minimax, paid). "
                             "'local' routes to the local GPU host Ollama endpoint "
                             "(MIO_LOCAL_MODEL, default qwen2.5:14b) for a $0 run.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_show = sub.add_parser("show",
                            help="Print stored evaluation summaries.")
    p_show.add_argument("manuscript_id")
    p_show.add_argument("--chapter", type=int)
    p_show.set_defaults(func=cmd_show)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
