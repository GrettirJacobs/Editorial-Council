#!/usr/bin/env python3
"""Heuristic scene-break detection for the Outline Clerk.

Scans chapter text for visual separators (asterisk rows, dashes, blank-line
clusters) and returns provisional scene boundaries as character offsets.
The LLM in Phase 2 confirms, adjusts, or adds scene breaks.

Deterministic — no LLM calls.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SceneBoundary:
    """A detected scene break within a chapter."""
    char_offset: int       # character position of the break marker
    line_number: int       # 1-based line number
    marker_type: str       # what triggered the detection
    marker_text: str       # the actual text of the break marker


# Patterns ordered by specificity (most specific first).
_SEPARATOR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("asterisk_row",    re.compile(r"^\*{3,}\s*$")),
    ("spaced_asterisks", re.compile(r"^\*(\s+\*){2,}\s*$")),
    ("hash_row",        re.compile(r"^#\s*#\s*#\s*$")),
    ("dash_row",        re.compile(r"^-{3,}\s*$")),
    ("section_mark",    re.compile(r"^§\s*$")),
    ("tilde_row",       re.compile(r"^~{3,}\s*$")),
]

# Minimum consecutive blank lines to count as a scene break when no
# explicit separator is present.
_BLANK_LINE_THRESHOLD = 3


def detect_scene_breaks(text: str) -> list[SceneBoundary]:
    """Return a list of scene breaks detected in *text*.

    The returned list is sorted by ``char_offset``.  An empty list means
    the chapter has no detected internal scene breaks (i.e., it is one
    scene).
    """
    lines = text.split("\n")
    breaks: list[SceneBoundary] = []
    seen_offsets: set[int] = set()

    char_offset = 0
    for line_idx, line in enumerate(lines):
        stripped = line.strip()

        # Check explicit separator patterns.
        for marker_type, pattern in _SEPARATOR_PATTERNS:
            if pattern.match(stripped):
                if char_offset not in seen_offsets:
                    breaks.append(SceneBoundary(
                        char_offset=char_offset,
                        line_number=line_idx + 1,
                        marker_type=marker_type,
                        marker_text=stripped,
                    ))
                    seen_offsets.add(char_offset)
                break

        char_offset += len(line) + 1  # +1 for the newline

    # Detect blank-line clusters (only if no explicit separators found).
    if not breaks:
        blank_run_start: int | None = None
        blank_count = 0
        char_offset = 0
        for line_idx, line in enumerate(lines):
            if line.strip() == "":
                if blank_run_start is None:
                    blank_run_start = char_offset
                blank_count += 1
            else:
                if (blank_count >= _BLANK_LINE_THRESHOLD
                        and blank_run_start is not None
                        # Don't flag leading/trailing blanks.
                        and line_idx > blank_count
                        and line_idx < len(lines) - 1):
                    if blank_run_start not in seen_offsets:
                        breaks.append(SceneBoundary(
                            char_offset=blank_run_start,
                            line_number=line_idx - blank_count + 1,
                            marker_type="blank_cluster",
                            marker_text=f"({blank_count} blank lines)",
                        ))
                        seen_offsets.add(blank_run_start)
                blank_run_start = None
                blank_count = 0
            char_offset += len(line) + 1

    breaks.sort(key=lambda b: b.char_offset)
    return breaks


def split_into_scenes(text: str,
                      breaks: list[SceneBoundary]) -> list[str]:
    """Split *text* into scene bodies using the detected breaks.

    Returns a list of scene texts (the break markers are stripped).
    If *breaks* is empty, returns the entire text as a single scene.
    """
    if not breaks:
        stripped = text.strip()
        return [stripped] if stripped else []

    scenes: list[str] = []
    prev_end = 0
    lines = text.split("\n")

    for brk in breaks:
        # Scene text runs from prev_end to the break marker line.
        scene_text = "\n".join(lines[prev_end:brk.line_number - 1]).strip()
        if scene_text:
            scenes.append(scene_text)
        # Skip past the break marker itself.
        prev_end = brk.line_number  # line_number is 1-based; this skips it

    # Remaining text after the last break.
    remainder = "\n".join(lines[prev_end:]).strip()
    if remainder:
        scenes.append(remainder)

    return scenes
