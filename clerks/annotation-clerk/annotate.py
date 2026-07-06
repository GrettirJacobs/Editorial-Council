#!/usr/bin/env python3
"""Annotation Clerk — MVP.

Consumes the per-chapter `evaluation.json` files produced by the
Manuscript I/O Clerk and injects inline Word comments at each finding's
`quoted_text` anchor in a source `.docx`. Produces a single annotated
`.docx` (all chapters, all findings) that the user can open in LibreOffice
Writer or Word.

Source: Track A #3 of Handoff_April_16_2026_Evening. Consumes the
schema defined in the project's design notes: Editorial_Clerk_Output_Schema.md.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from docx.enum.text import WD_BREAK

CLERK_ROOT = Path(__file__).resolve().parent
MANUSCRIPTS_ROOT = Path(os.environ.get("MANUSCRIPTS_ROOT",
                                       Path.home() / "council" / "manuscripts"))
BRIEFING_CLERK_SCRIPT = (Path.home() / "council" / "clerks"
                         / "briefing-clerk" / "briefing_clerk.py")

COMMENT_AUTHOR = "Editorial Clerk"
COMMENT_INITIALS = "EC"

HEADING_RE = re.compile(r"^\s*(chapter|CHAPTER)\s+[IVXLCDM\d]+\b.*$")


def manuscript_dir(manuscript_id: str) -> Path:
    return MANUSCRIPTS_ROOT / manuscript_id


def load_manifest(manuscript_id: str) -> dict:
    mpath = manuscript_dir(manuscript_id) / "manifest.json"
    if not mpath.exists():
        sys.exit(f"Unknown manuscript: {manuscript_id}")
    return json.loads(mpath.read_text())


# ---------------------------------------------------------------------------
# md → docx helper (for test manuscripts ingested as .md)
# ---------------------------------------------------------------------------

def cmd_md_to_docx(args: argparse.Namespace) -> int:
    mdir = manuscript_dir(args.manuscript_id)
    md_path = mdir / "source.md"
    if not md_path.exists():
        sys.exit(f"source.md not found at {md_path}")
    out_path = mdir / "source.docx"
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} already exists; pass --force to overwrite.")

    doc = Document()
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            doc.add_paragraph("")
            continue
        m1 = re.match(r"^#\s+(.+)$", line)
        m2 = re.match(r"^##\s+(.+)$", line)
        if m1:
            doc.add_heading(m1.group(1).strip(), level=1)
        elif m2:
            doc.add_heading(m2.group(1).strip(), level=2)
        elif HEADING_RE.match(line):
            doc.add_heading(line.strip(), level=1)
        else:
            doc.add_paragraph(line)
    doc.save(str(out_path))
    print(f"Wrote {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Run splitting — split a run into prefix/middle/suffix at text offsets
# ---------------------------------------------------------------------------

def _clone_run_after(src_run: Run, text: str) -> Run:
    """Create a new run with the same formatting as `src_run` containing `text`,
    and insert it immediately after `src_run` in its parent paragraph."""
    new_element = copy.deepcopy(src_run._element)
    # Strip existing w:t children and write the new text
    w_t_qname = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
    for t in list(new_element.findall(w_t_qname)):
        new_element.remove(t)
    src_run._element.addnext(new_element)
    new_run = Run(new_element, src_run._parent)
    new_run.text = text
    return new_run


def split_run_at(run: Run, start: int, end: int) -> tuple[Run | None, Run, Run | None]:
    """Split `run` so the characters [start:end] live in a standalone run.

    Returns (prefix_run_or_None, middle_run, suffix_run_or_None). Formatting on
    `run` is preserved on all resulting runs. `middle_run` is always returned;
    prefix/suffix are None if zero-length. `run` may be mutated in place.
    """
    text = run.text
    prefix, middle, suffix = text[:start], text[start:end], text[end:]

    # Build in reverse insertion order (addnext pushes existing forward), so
    # insert suffix first (right after run), then middle, then mutate run.
    suffix_run = _clone_run_after(run, suffix) if suffix else None
    middle_run = _clone_run_after(run, middle)
    run.text = prefix
    prefix_run = run if prefix else None

    # If the prefix ended up empty, the original run is effectively unused.
    # We don't remove it (it's safe as an empty run); the important return
    # value is `middle_run` which is what commenting anchors to.
    return prefix_run, middle_run, suffix_run


# ---------------------------------------------------------------------------
# Locating quoted_text across a paragraph's runs
# ---------------------------------------------------------------------------

_QUOTE_CHARS = "\"\u201c\u201d"
_APOS_CHARS = "'\u2018\u2019"
_DASH_CHARS = "-\u2013\u2014"
_SPACE_CHARS = " \t\n\r\xa0"


def _build_flexible_pattern(quoted: str) -> re.Pattern:
    """Build a regex that tolerates PDF-conversion artifacts: collapsed or
    expanded whitespace runs (including non-breaking spaces), interchangeable
    straight/curly quotes, and interchangeable hyphen/en-dash/em-dash."""
    parts: list[str] = []
    for c in quoted:
        if c in _SPACE_CHARS:
            parts.append(r"\s+")
        elif c in _QUOTE_CHARS:
            parts.append(f"[{re.escape(_QUOTE_CHARS)}]")
        elif c in _APOS_CHARS:
            parts.append(f"[{re.escape(_APOS_CHARS)}]")
        elif c in _DASH_CHARS:
            parts.append(f"[{re.escape(_DASH_CHARS)}]")
        else:
            parts.append(re.escape(c))
    pattern = "".join(parts)
    # Collapse adjacent \s+ patterns (can arise when input has consecutive spaces)
    pattern = re.sub(r"(?:\\s\+)+", r"\\s+", pattern)
    return re.compile(pattern)


def find_span_in_paragraph(para: Paragraph, quoted: str) -> list[Run] | None:
    """Find `quoted` within `para`'s concatenated run text and return the
    sequence of runs containing it, splitting runs as necessary. Returns the
    list of runs that together cover the matched span, in order. Returns None
    if `quoted` not found in this paragraph.

    Matching strategy is layered: exact substring first, then flexible regex
    (whitespace-tolerant + typographic normalization)."""
    full = "".join(r.text for r in para.runs)
    idx = full.find(quoted)
    if idx >= 0:
        end = idx + len(quoted)
    else:
        m = _build_flexible_pattern(quoted).search(full)
        if not m:
            return None
        idx, end = m.start(), m.end()

    # Walk runs, tracking cumulative text offset
    offset = 0
    matching_runs: list[Run] = []
    # Copy into a list because we mutate the paragraph's runs structure below
    runs_snapshot = list(para.runs)
    for run in runs_snapshot:
        run_start = offset
        run_end = offset + len(run.text)
        # Does this run overlap [idx, end)?
        if run_end <= idx or run_start >= end:
            offset = run_end
            continue
        # Compute the local slice of this run that falls inside [idx, end)
        local_start = max(idx - run_start, 0)
        local_end = min(end - run_start, len(run.text))
        if local_start == 0 and local_end == len(run.text):
            matching_runs.append(run)
        else:
            _, middle, _ = split_run_at(run, local_start, local_end)
            matching_runs.append(middle)
        offset = run_end
    return matching_runs if matching_runs else None


def find_span_in_document(doc, quoted: str) -> tuple[list[Run] | None, str | None]:
    """Search all paragraphs in the document for the first occurrence of
    `quoted`. Returns (matching_runs, effective_quoted) — `effective_quoted`
    is the substring actually located, which may differ from `quoted` after
    punctuation-boundary stripping. Returns (None, None) if nothing matched."""
    for para in doc.paragraphs:
        runs = find_span_in_paragraph(para, quoted)
        if runs:
            return runs, quoted

    # Fallback: strip wrapping punctuation/quotes/whitespace and retry.
    _PUNCT_STRIP = ' \t"\'\u201c\u201d\u2018\u2019()[]'
    stripped = quoted.strip(_PUNCT_STRIP)
    if stripped and stripped != quoted:
        for para in doc.paragraphs:
            runs = find_span_in_paragraph(para, stripped)
            if runs:
                return runs, stripped

    # Fuzzy matching: find the best-matching substring across all paragraphs
    # using difflib.SequenceMatcher. Catches model paraphrasing and minor
    # word-order drift that the regex and punctuation fallbacks can't handle.
    FUZZY_THRESHOLD = 0.75
    target = stripped or quoted
    if len(target) < 10:
        return None, None
    target_lower = target.lower()
    best_ratio = 0.0
    best_para = None
    best_start = 0
    best_end = 0
    for para in doc.paragraphs:
        full = "".join(r.text for r in para.runs)
        if not full or len(full) < len(target) * 0.5:
            continue
        sm = difflib.SequenceMatcher(None, full.lower(), target_lower,
                                     autojunk=False)
        for match in sm.get_matching_blocks():
            if match.size < len(target) * 0.3:
                continue
            window_start = max(0, match.a - len(target) // 3)
            window_end = min(len(full), match.a + match.size + len(target) // 3)
            candidate = full[window_start:window_end]
            ratio = difflib.SequenceMatcher(
                None, candidate.lower(), target_lower, autojunk=False
            ).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_para = para
                best_start = window_start
                best_end = window_end
        if best_ratio >= 0.95:
            break
    if best_ratio >= FUZZY_THRESHOLD and best_para is not None:
        para_text = "".join(r.text for r in best_para.runs)
        fuzzy_quoted = para_text[best_start:best_end]
        runs = find_span_in_paragraph(best_para, fuzzy_quoted)
        if runs:
            return runs, f"~fuzzy({best_ratio:.2f})~ {fuzzy_quoted}"

    return None, None


# ---------------------------------------------------------------------------
# Comment body formatting
# ---------------------------------------------------------------------------

def _sanitize(text: str) -> str:
    """Strip control characters that could corrupt OOXML."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text) if text else ""


def build_comment_body(ev: dict) -> list[str]:
    """Return a list of paragraph strings to populate the comment with."""
    header = f"[{_sanitize(ev.get('category','?'))} / " \
             f"{_sanitize(ev.get('severity','?'))} / " \
             f"{_sanitize(ev.get('confidence','?'))} confidence] " \
             f"{_sanitize(ev.get('id',''))}"
    paras = [header, _sanitize(ev.get("finding", ""))]
    correction = ev.get("suggested_correction")
    if correction:
        paras.append(f"Suggested: {_sanitize(correction)}")
    rationale = ev.get("rationale")
    if rationale:
        paras.append(f"Rationale: {_sanitize(rationale)}")
    nc = ev.get("narrative_context")
    if nc:
        paras.append(f"Narrative context: {_sanitize(nc)}")
    return paras


def build_comment_body_from_sidecar(finding: dict) -> list[str]:
    """F23 fix (2026-04-30): comment body for a sidecar finding emitted by
    the Briefing Clerk. Schema differs from the per-chapter evaluation.json
    shape; map explicitly rather than reusing build_comment_body."""
    clerk = _sanitize(finding.get("source_clerk", "?"))
    severity = _sanitize(finding.get("severity", "?"))
    rule = _sanitize(finding.get("rule", ""))
    fid = _sanitize(finding.get("id", ""))
    header = f"[{clerk} / {severity}] {fid}"
    paras = [header, _sanitize(finding.get("message", ""))]
    if rule:
        paras.append(f"Rule: {rule}")
    return paras


# ---------------------------------------------------------------------------
# Apply annotations
# ---------------------------------------------------------------------------

def _generate_brief_text(manuscript_id: str) -> str | None:
    """Generate editorial brief text via the Briefing Clerk."""
    brief_path = manuscript_dir(manuscript_id) / "editorial_brief.md"
    # Regenerate via Briefing Clerk (includes Athena's assessment).
    if BRIEFING_CLERK_SCRIPT.exists():
        try:
            import subprocess
            subprocess.run(
                [sys.executable, str(BRIEFING_CLERK_SCRIPT), manuscript_id],
                capture_output=True, timeout=120,  # longer — includes one LLM call
            )
        except (subprocess.TimeoutExpired, OSError):
            pass
    if brief_path.exists():
        return brief_path.read_text()
    return None


def _insert_brief(doc: Document, brief_text: str) -> None:
    """Insert editorial brief pages at the front of the document."""
    # We insert paragraphs at position 0, so we build in reverse order
    # and insert each at index 0. Simpler: collect all the content,
    # then insert a page break after the brief.

    # Parse the markdown brief into simple lines.
    lines = brief_text.strip().split("\n")

    # We need to insert before all existing content. python-docx
    # doesn't have insert_paragraph_before, so we manipulate the XML.
    from docx.oxml.ns import qn
    body = doc.element.body

    # Collect elements to insert (built as OPC XML).
    brief_paragraphs = []
    for line in lines:
        p = doc.add_paragraph()
        stripped = line.strip()

        if stripped.startswith("# "):
            # Title
            run = p.add_run(stripped[2:])
            run.bold = True
            run.font.size = Pt(16)
        elif stripped.startswith("## "):
            # Section header
            run = p.add_run(stripped[3:])
            run.bold = True
            run.font.size = Pt(12)
        elif stripped.startswith("- **"):
            # Bold list item
            run = p.add_run(stripped[2:])  # keep the **markup** as-is for now
            run.font.size = Pt(10)
        elif stripped.startswith("---"):
            # Horizontal rule — skip or render as empty line
            pass
        elif stripped == "":
            pass  # empty paragraph for spacing
        else:
            run = p.add_run(stripped)
            run.font.size = Pt(10)

        brief_paragraphs.append(p)

    # Add page break after the brief.
    page_break_p = doc.add_paragraph()
    page_break_p.add_run().add_break(WD_BREAK.PAGE)
    brief_paragraphs.append(page_break_p)

    # Move all brief paragraphs to the front of the body.
    # We remove them from their current position (end) and insert at the top.
    first_existing = body[0] if len(body) > 0 else None
    for p in brief_paragraphs:
        body.remove(p._element)
        if first_existing is not None:
            first_existing.addprevious(p._element)
        else:
            body.append(p._element)


def cmd_apply(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manuscript_id)
    mdir = manuscript_dir(args.manuscript_id)
    src_path = mdir / "source.docx"
    if not src_path.exists():
        sys.exit(f"source.docx not found at {src_path}. For .md sources, run "
                 f"`annotate md-to-docx {args.manuscript_id}` first.")

    out_path = mdir / args.output
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} already exists; pass --force to overwrite.")

    doc = Document(str(src_path))

    # Insert editorial brief at the front.
    import docx.shared
    brief_text = _generate_brief_text(args.manuscript_id)
    if brief_text and not args.no_brief:
        print("Inserting editorial brief...")
        _insert_brief(doc, brief_text)
    elif args.no_brief:
        print("Skipping editorial brief (--no-brief)")
    else:
        print("No editorial brief available (skipping)")

    total_findings = 0
    placed = 0
    missed = 0
    miss_log: list[str] = []

    for chapter in manifest["chapters"]:
        cdir = mdir / "chapters" / chapter["slug"]
        epath = cdir / "evaluation.json"
        if not epath.exists():
            continue
        rec = json.loads(epath.read_text())
        response = rec.get("response", {})
        if response.get("type") != "evaluation_set":
            continue
        evs = response.get("evaluations", [])
        for ev in evs:
            total_findings += 1
            loc = ev.get("location") or {}
            quoted = loc.get("quoted_text") or ""
            if not quoted:
                miss_log.append(f"  ch{chapter['index']} {ev.get('id')}: empty quoted_text")
                missed += 1
                continue
            runs, effective = find_span_in_document(doc, quoted)
            if not runs:
                # Structural finding fallback: if quoted_text looks like
                # fabricated metadata, anchor on the chapter title paragraph
                is_structural = bool(re.match(
                    r"^(Chapter|Ch\.?)[:\s]+[\dIVXLCDM]+", quoted,
                    re.IGNORECASE))
                if is_structural:
                    title = chapter.get("title", "")
                    for para in doc.paragraphs:
                        if para.text.strip() == title and para.runs:
                            runs = [para.runs[0]]
                            effective = f"~structural~ {title}"
                            break
                if not runs:
                    miss_log.append(f"  ch{chapter['index']} {ev.get('id')}: "
                                    f"quoted_text not found in source.docx")
                    missed += 1
                    continue
            if effective != quoted:
                if effective and effective.startswith("~structural~"):
                    miss_log.append(f"  ch{chapter['index']} {ev.get('id')}: "
                                    f"anchored on chapter title (structural finding)")
                elif effective and effective.startswith("~fuzzy("):
                    miss_log.append(f"  ch{chapter['index']} {ev.get('id')}: "
                                    f"anchored via fuzzy match {effective[:15]}")
                else:
                    miss_log.append(f"  ch{chapter['index']} {ev.get('id')}: "
                                    f"anchored via punctuation-stripped fallback "
                                    f"(quoted_text drifted from verbatim)")
            body_paras = build_comment_body(ev)
            first_run = runs[0]
            last_run = runs[-1]
            comment = doc.add_comment(
                runs=[first_run] if first_run is last_run else [first_run, last_run],
                text=body_paras[0],
                author=COMMENT_AUTHOR,
                initials=COMMENT_INITIALS,
            )
            for extra in body_paras[1:]:
                comment.add_paragraph(extra)
            placed += 1

    # F23 fix (2026-04-30): also consume editorial_findings.json sidecar
    # (Briefing Clerk aggregates anchor-able findings from individual clerk
    # JSONs into this file). Without it, the only findings annotate.py reads
    # are the per-chapter evaluation.json files produced by Manuscript I/O
    # Clerk's optional per-chapter LLM step — when that step is skipped, the
    # .docx ends up with 0 inline comments despite hundreds of clerk-level
    # findings. The sidecar bridges that gap.
    sidecar_path = mdir / "editorial_findings.json"
    sidecar_placed = 0
    sidecar_missed = 0
    if sidecar_path.exists():
        try:
            sidecar = json.loads(sidecar_path.read_text())
        except json.JSONDecodeError:
            sidecar = None
        if sidecar:
            sidecar_findings = sidecar.get("findings", [])
            print(f"Sidecar findings to place: {len(sidecar_findings)} "
                  f"(scope: {sidecar.get('source_scope_mvp', '?')})")
            for f in sidecar_findings:
                quoted = f.get("quoted_text") or ""
                if not quoted:
                    sidecar_missed += 1
                    continue
                runs, effective = find_span_in_document(doc, quoted)
                if not runs:
                    sidecar_missed += 1
                    continue
                body_paras = build_comment_body_from_sidecar(f)
                first_run = runs[0]
                last_run = runs[-1]
                comment = doc.add_comment(
                    runs=[first_run] if first_run is last_run else [first_run, last_run],
                    text=body_paras[0],
                    author=COMMENT_AUTHOR,
                    initials=COMMENT_INITIALS,
                )
                for extra in body_paras[1:]:
                    comment.add_paragraph(extra)
                sidecar_placed += 1

    doc.save(str(out_path))
    print(f"Annotated document written to {out_path}")
    print(f"  findings in source: {total_findings}")
    print(f"  comments placed:    {placed}")
    print(f"  findings missed:    {missed}")
    if sidecar_path.exists():
        print(f"  sidecar placed:     {sidecar_placed}")
        print(f"  sidecar missed:     {sidecar_missed}")
    if miss_log:
        print("Misses (quoted_text not located):")
        for line in miss_log:
            print(line)
    return 0 if missed == 0 else 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="annotate",
                                 description="Annotation Clerk (MVP).")
    sub = ap.add_subparsers(dest="command", required=True)

    p_md = sub.add_parser("md-to-docx",
                          help="Convert source.md to source.docx for a manuscript "
                               "(helper for .md-sourced test manuscripts).")
    p_md.add_argument("manuscript_id")
    p_md.add_argument("--force", action="store_true")
    p_md.set_defaults(func=cmd_md_to_docx)

    p_app = sub.add_parser("apply",
                           help="Inject comments from evaluation.json files "
                                "into source.docx, producing annotated.docx.")
    p_app.add_argument("manuscript_id")
    p_app.add_argument("--output", default="annotated.docx",
                       help="Output filename within the manuscript dir "
                            "(default: annotated.docx).")
    p_app.add_argument("--force", action="store_true")
    p_app.add_argument("--no-brief", action="store_true", dest="no_brief",
                       help="Skip inserting the editorial brief at the front.")
    p_app.set_defaults(func=cmd_apply)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
