"""Canonical chapter splitter for manuscript ingestion.

For most of Phase 2 two chapter splitters existed and diverged:
  * the **fan-out** path used a comprehensive splitter (the heading-format
    coverage in `gold_claim_bank/tests/validate_offsets.py`) — Roman / Arabic /
    English-word chapter numbers, a bare-centered-Roman fallback (The Scarlet
    Letter), and PART/BOOK/EPILOGUE dividers (War and Peace) — which is why the
    fan-out sweep split dorian_gray→20, war_peace→365, scarlet_letter→24,
    madame_bovary→35; and
  * the **pipeline ingest** path (`mio_clerk.split_markdown`) used a narrow
    `^chapter [IVXLCDM\\d]+` matcher that fell back to one "Full manuscript"
    chapter for everything else — so the same works ingested as 1 chapter and the
    pipeline could never process them.

This module is the **single source of truth** the pipeline ingest path now uses
(`mio_clerk` imports it), porting the proven patterns. It is line-based
and returns `(title, body)` pairs (what ingest needs to write chapter files),
numbering chapters by POSITION — so part-restarting Roman numerals (Book I Ch I,
Book II Ch I, …) never collide. (The fan-out `validate_offsets` splitter still
has its own copy keyed by offset; deduping the two onto this module is a tracked
follow-up — see the handoff.) Drama is split by ACT (with numbered SCENE as a
secondary fallback) when a source has no Chapter/markdown/bare-Roman heading.
BOOK/PART/VOLUME-structured works are handled last by ``_bookpart_boundaries``
( mode-(c)): per-part restarting chapters (My Ántonia) or book-as-leaf
epics (Homer). Works whose sections are *named* rather than numbered (e.g.
Jekyll & Hyde's "Story of the Door"), nested PART>BOOK hierarchies (Toilers of
the Sea), and chains broken by an OCR typo (Treasure Island's "XXVII" for "XVII")
still ingest as one chapter — those gaps are tracked separately.
"""
from __future__ import annotations

import re

# A chapter heading: "Chapter I", "CHAPTER 12", "Chapter One", "Chapter Twenty-Three".
# Number token ordered Roman | Arabic | English-word; Roman-first so all-caps
# Roman headings match identically to the old narrow matcher (no regression).
_CHAPTER_RE = re.compile(r"^\s*(?:Chapter|CHAPTER)\s+([IVXLCDM]+|\d+|[A-Za-z][A-Za-z-]*)\.?.*$")
# Markdown headings (# / ##) — for .md sources and converted .docx/.epub/.pdf.
_MARKDOWN_RE = re.compile(r"^(#{1,2})\s+(.+)$")
# Fallback for sources with NO "Chapter"-prefixed heading: a bare numeral alone
# on a line. Two forms — Roman ("II." centered, "I." flush-left, OR no-period
# "II" — many Gutenberg novels number chapters by a bare Roman with no trailing
# dot) and Arabic ("1" on its own line, often with a title on the next
# line — A Little Princess). The trailing period is OPTIONAL for Roman.
# The false-positive surface this opens (a lone stray "I"/"D", a TOC list, a
# restarting PART/BOOK sequence) is fenced by _bare_numeral_chain: standalone
# line + TOC-cluster exclusion + a consecutive 1,2,3… chain + a no-leftover guard
# (a second/restarting run → defer, never partial-split). Consulted ONLY when
# nothing else matched, so Chapter-prefixed sources never reach it (no regression).
_BARE_ROMAN_RE = re.compile(r"^[ \t]*([IVXLCDM]+)\.?[ \t]*$")
# Period-REQUIRED Roman ("I.", "XVI.") — the pre- fallback. Kept as a
# distinct, earlier pass so the no-period extension is purely ADDITIVE: works that
# already split via this exact pattern (The Time Machine, War of the Worlds, ~9
# others) keep their prior behavior byte-for-byte, and the looser no-period /
# Arabic path below only ever runs for sources still stuck at one chapter.
_BARE_ROMAN_DOT_RE = re.compile(r"^[ \t]*([IVXLCDM]+)\.[ \t]*$")
# Arabic: 1-3 digits alone on a line (caps out at 999 so a stray year like 1906
# can't anchor a sequence; chapter numbers never need 4 digits).
_BARE_ARABIC_RE = re.compile(r"^[ \t]*([0-9]{1,3})[ \t]*$")

# Drama fallback (consulted only when no Chapter/markdown/bare-Roman heading
# exists — plays have neither). ACT headings split a play into acts; numbered
# SCENE headings are a secondary fallback for scene-only plays. The forms are
# heterogeneous in the real corpus: "ACT I", "ACT THE FIRST", and "FIRST ACT"
# (The Importance of Being Earnest). Each must match the WHOLE line (anchored,
# number/ordinal required) so a stage direction like "ACT DROP" — DROP is not a
# number — and a bare setting marker "SCENE" never match.
_ORDINALS = ("first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
             "|eleventh|twelfth")
_ACT_RE = re.compile(
    rf"^(?:ACT\s+(?:[IVXLCDM]+|\d+)|ACT\s+THE\s+(?:{_ORDINALS})"
    rf"|(?:{_ORDINALS})\s+ACT)\.?$", re.IGNORECASE)
_SCENE_RE = re.compile(r"^SCENE\s+(?:[IVXLCDM]+|\d+)\.?$", re.IGNORECASE)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

# BOOK/PART/VOLUME divider (the mode-(c) increment). The keyword must be
# followed IMMEDIATELY by a numeral token (Roman / Arabic / number-word / ordinal).
# That numeral requirement is the load-bearing guard: it rejects the mid-paragraph
# false-positive surface the bare keyword opens ("Part of her life…", "book may
# make…", "part in the fact…") because 'of'/'may'/'in' are not numerals.
_DIV_WORDS = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
              r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
              r"eleventh|twelfth")
# Keyword is BOOK / PART / VOLUME spelled out — NOT the "Vol." abbreviation, which
# in the real corpus is overwhelmingly a citation ("vol. viii. p. 244") not a
# divider; genuine volume dividers spell it out (Tristram Shandy: "Volume I.").
_DIVIDER_RE = re.compile(
    rf"^(?:BOOK|PART|VOLUME)\.?\s+(?:THE\s+)?([IVXLCDM]+|\d{{1,3}}|{_DIV_WORDS})\b",
    re.IGNORECASE)
_DIV_CARDINALS = {w: i + 1 for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split())}
_DIV_ORDINALS = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth "
    "eleventh twelfth".split())}
# A divider-as-leaf section (Type C) shorter than this is a TOC-only match, not a
# real book/part → defer (see _bookpart_boundaries). A genuine leaf (an epic book,
# a novella part) runs to thousands of characters; 500 is a wide safety margin.
_MIN_LEAF_CHARS = 500


def _divider_value(token: str) -> int | None:
    """Map a divider numeral token (Roman/Arabic/number-word/ordinal) to its int,
    or None if it isn't a numeral."""
    r = _roman_to_int(token.upper())
    if r is not None:
        return r
    if token.isdigit():
        return int(token)
    low = token.lower()
    return _DIV_CARDINALS.get(low) or _DIV_ORDINALS.get(low)


def _is_number_token(token: str, allow_lc_roman: bool = False) -> bool:
    """True if a Chapter-heading token is a chapter NUMBER (Roman/Arabic/word),
    so a line like 'Chapter of Accidents' (a title, not a number) is skipped.

    ``allow_lc_roman`` additionally accepts a LOWERCASE Roman token ("Chapter i",
    "Chapter xiii" — Tom Jones). It is OFF at the top level (so a stray
    standalone "chapter iv …" line can't anchor a false boundary and a per-chapter
    TOC that mirrors the body isn't double-counted) and turned ON only for the
    per-section recursion inside the BOOK/PART handler, where the TOC has already
    been excluded by divider dedup. The round-trip guard (_roman_to_int) keeps a
    lowercase word that is all-Roman-letters but malformed (e.g. 'did') out."""
    # NOTE (Phase-3 audit 2026-06-19): an UPPERCASE Roman token is accepted WITHOUT a
    # round-trip-validity check on purpose. The splitter numbers chapters by POSITION,
    # so a non-canonical Roman heading is still a real boundary — and the real corpus
    # contains them: "CHAPTER VIIII" (archaic additive 9, Michael Brother of Jerry) and
    # "CHAPTER IVI" (an OCR garble, Elmer Gantry). Round-trip-validating here drops
    # those real chapters (a measured 2-work regression), so we keep the position-based
    # accept. (Lowercase Roman below IS validated — it only runs in the per-section
    # recursion where a stray malformed lowercase word must not anchor a false split.)
    if re.fullmatch(r"[IVXLCDM]+", token):
        return True
    if allow_lc_roman and re.fullmatch(r"[ivxlcdm]+", token) and _roman_to_int(token.upper()) is not None:
        return True
    if token.isdigit():
        return True
    return all(part in _NUM_WORDS for part in re.split(r"[\s-]+", token.strip().lower()) if part)


def _int_to_roman(n: int) -> str:
    vals = ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
            (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"),
            (4, "IV"), (1, "I"))
    out = []
    for v, sym in vals:
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)


def _roman_to_int(s: str) -> int | None:
    """Parse a WELL-FORMED Roman numeral to int; None if malformed. The round-trip
    guard rejects non-canonical strings (e.g. 'IIII', 'VV') so the bare-Roman
    sequence validator only counts real numerals."""
    total = prev = 0
    for ch in reversed(s):
        val = _ROMAN_VALUES.get(ch)
        if val is None:
            return None
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if total > 0 and _int_to_roman(total) == s else None


def _bare_numeral_chain(lines: list[str]) -> list[int]:
    """Return line indices of a bare-numeral chapter sequence, or [] if none.

    Tries Roman first, then Arabic. For each, a candidate is a standalone
    bare-numeral line. The guards (in order) make the loose regexes safe:
      * **TOC-cluster exclusion** — a candidate with a same-type candidate within
        2 lines is a table-of-contents entry (TOC romans/arabics cluster line-by-
        line; real body chapters are paragraphs apart), so it is dropped. This
        keeps a dense TOC block (My Ántonia L19-68) from being mistaken for the
        body.
      * **consecutive 1,2,3… chain** — the surviving body candidates must form a
        run starting at 1 (greedy; a lone stray "I"/"D" can't start a chain).
      * **no-leftover guard** — if any body candidate is *not* consumed by that
        chain, the work has a second/restarting sequence (PART II restarts at I;
        Cellini's per-book Roman; My Ántonia's per-BOOK Roman) → return [] and let
        the caller defer to its current behavior, rather than emit a PARTIAL split
        that silently drops the later parts. Restart-aware splitting is a separate
        (deferred) BOOK/PART increment.
    """
    for regex, to_int in ((_BARE_ROMAN_RE, _roman_to_int),
                          (_BARE_ARABIC_RE, lambda s: int(s) if s.isdigit() else None)):
        cand: list[tuple[int, int]] = []
        for i, line in enumerate(lines):
            m = regex.match(line)
            if not m:
                continue
            v = to_int(m.group(1))
            if v is not None:
                cand.append((i, v))
        if len(cand) < 2:
            continue
        idxs = [i for i, _ in cand]
        body = [(i, v) for (i, v) in cand
                if not any(0 < abs(i - j) <= 2 for j in idxs)]
        if len(body) < 2:
            continue
        chain: list[int] = []
        expected = 1
        for i, v in body:
            if v == expected:
                chain.append(i)
                expected += 1
        # complete single sequence only: every body candidate consumed, in order
        if len(chain) >= 2 and len(chain) == len(body):
            return chain
    return []


def _bookpart_boundaries(lines: list[str]) -> list[tuple[int, str]]:
    """BOOK/PART/VOLUME divider handler — the mode-(c) increment.

    Many works ingest as one chapter because their only structure is a
    BOOK/PART/VOLUME hierarchy whose chapter numbers RESTART each part (My
    Ántonia: Book I ch I-XIX, Book II ch I-…, which the single-sequence
    _bare_numeral_chain deliberately defers via its no-leftover guard), OR
    because the leaf unit *is* the book (Homer's epics: Book I-XXIV, no
    sub-chapters).

    Every guard is additive — the function returns [] (defer to the caller's
    current one-chapter behavior) whenever it is unsure, so it can only ADD
    splits to sources that are otherwise stuck at one chapter:
      1. Collect divider lines (keyword + numeral) and **dedup keeping the LAST
         occurrence per value.** Gutenberg lists the parts in a front TOC and
         then again in the body; the body copy is always later, so last-wins
         drops the TOC entry without a fragile inter-divider gap threshold.
      2. Require the deduped dividers to form a consecutive 1..N chain. A stray
         'Vol. viii' citation, a missing part, or a doubled value breaks it ⇒
         defer.
      3. For each section between consecutive dividers, detect internal chapters
         (find_boundaries on the slice, which numbers by position so a per-part
         restart never collides). If at least half the sections carry internal
         chapters ⇒ emit every internal heading (Type B). Otherwise the dividers
         themselves are the leaves ⇒ emit them (Type C, e.g. the epics).
    """
    last: dict[int, int] = {}     # divider value -> last line index (TOC-dedup)
    title: dict[int, str] = {}
    for i, line in enumerate(lines):
        s = line.strip()
        if len(s) > 120:          # a heading, not a paragraph that opens "Part …"
            continue
        m = _DIVIDER_RE.match(s)
        if not m:
            continue
        # Reject a sentence that merely opens with the keyword+numeral ("book I
        # bought at the station…"): a real divider heading is the numeral alone or
        # the numeral followed by a Title-Case/UPPERCASE title — never a lowercase
        # word continuing a sentence. (Proust's Within a Budding Grove.)
        rest = s[m.end():].lstrip(" \t.:;,-–—")
        if rest[:1].islower():
            continue
        v = _divider_value(m.group(1))
        if v is not None:
            last[v] = i
            title[v] = s
    n = len(last)
    if n < 2 or sorted(last) != list(range(1, n + 1)):
        return []
    div_lines = [last[k] for k in range(1, n + 1)]
    if div_lines != sorted(div_lines):        # values present but out of line order
        return []                             # → a stray late mention poisoned dedup; defer
    internal: list[tuple[int, str]] = []
    nonempty = 0
    for k, start in enumerate(div_lines):
        end = div_lines[k + 1] if k + 1 < n else len(lines)
        sub = find_boundaries("\n".join(lines[start + 1:end]),
                              _allow_bookpart=False, _lc_roman=True)
        if sub:
            nonempty += 1
            internal.extend((start + 1 + li, t) for li, t in sub)
    if nonempty >= (n + 1) // 2 and len(internal) >= 2:
        return sorted(internal)                                     # Type B
    # Type C — dividers are the leaves (epics, multi-part novellas). Require every
    # leaf section to carry real body text: a tiny section means the only matches
    # were TOC entries with no matching body divider (The Master and Margarita,
    # whose "BOOK ONE/TWO" appear only in the front TOC) → defer rather than emit a
    # near-empty first chapter.
    for k in range(1, n + 1):
        end = div_lines[k] if k < n else len(lines)  # next divider line, or EOF
        body = "\n".join(lines[div_lines[k - 1] + 1:end]).strip()
        if len(body) < _MIN_LEAF_CHARS:
            return []
    return [(last[k], title[k]) for k in range(1, n + 1)]           # Type C


def find_boundaries(text: str, _allow_bookpart: bool = True,
                    _lc_roman: bool = False) -> list[tuple[int, str]]:
    """Return ``[(line_index, title), ...]`` for every chapter heading in
    ``text``, in document order, using the same precedence as
    ``split_into_chapters``: markdown + ``Chapter <num>`` headings; then, only
    if none matched, the bare-centered-Roman fallback. Empty list = no headings.

    Exposed so other ingest-adjacent code (e.g. the fetcher clerk, which needs
    to locate where front matter ends and the narrative begins) reuses the ONE
    canonical heading detector instead of re-deriving it — the divergence this
    module exists to end."""
    lines = text.splitlines()
    boundaries: list[tuple[int, str]] = []  # (line_index, title)
    for i, line in enumerate(lines):
        md = _MARKDOWN_RE.match(line)
        if md:
            boundaries.append((i, md.group(2).strip()))
            continue
        cm = _CHAPTER_RE.match(line)
        if cm and _is_number_token(cm.group(1), allow_lc_roman=_lc_roman):
            boundaries.append((i, line.strip()))

    if not boundaries:  # no Chapter/markdown — period-REQUIRED bare Roman (the
        # pre- fallback, UNCHANGED). Recovers a flush-left or centered "I."
        # forming a consecutive I, II, III… run (The Time Machine); a
        # stray "D." can't form a chain. Runs FIRST so its prior behavior (incl.
        # the partial split of a restarting work like War of the Worlds) is
        # preserved exactly — the no-period/Arabic path is additive-only.
        expected = 1
        for i, line in enumerate(lines):
            m = _BARE_ROMAN_DOT_RE.match(line)
            if m and _roman_to_int(m.group(1)) == expected:
                boundaries.append((i, line.strip()))
                expected += 1
        if len(boundaries) < 2:
            boundaries = []

    if not boundaries:  # still nothing — drama: split by ACT, else numbered SCENE.
        # Kept ABOVE the no-period/Arabic path so a play (The Way of the World's
        # SCENE split) is never stolen by a loose bare-numeral chain.
        for i, line in enumerate(lines):
            if _ACT_RE.match(line.strip()):
                boundaries.append((i, line.strip()))
        if not boundaries:
            for i, line in enumerate(lines):
                if _SCENE_RE.match(line.strip()):
                    boundaries.append((i, line.strip()))

    if not boundaries:  # additive fallback — only for sources STILL stuck
        # at one chapter: no-period Roman (Gatsby) + bare Arabic (A Little
        # Princess), fenced by the TOC-exclusion + consecutive-chain + no-leftover
        # guards in _bare_numeral_chain (a restarting PART/BOOK work defers here
        # rather than partial-splitting).
        boundaries = [(i, lines[i].strip()) for i in _bare_numeral_chain(lines)]

    if not boundaries and _allow_bookpart:  # mode-(c): BOOK/PART/VOLUME
        # dividers — restarting per-part chapters (Type B) or book-as-leaf (Type
        # C). Runs LAST (only for sources still stuck at one chapter) and defers
        # on any ambiguity, so it is additive-only. _allow_bookpart=False on the
        # per-section recursion prevents nested-divider infinite recursion.
        boundaries = _bookpart_boundaries(lines)
    return boundaries


def split_into_chapters(text: str, min_body_chars: int = 0) -> list[tuple[str, str]]:
    """Split a manuscript into ``[(title, body), ...]`` by chapter heading.

    Chapters are numbered by the caller in list order. Tries, in order:
    markdown + ``Chapter <num>`` headings; then, only if none matched, the
    bare-centered-Roman fallback; then, if still nothing, the whole text as one
    "Full manuscript" chapter (drama / heading-less sources).

    EMPTY/TINY-BODY FILTER (Phase-3 audit 2026-06-19): a heading whose body is
    empty is NEVER emitted as a chapter — Gutenberg transcriber's-errata blocks
    ("Chapter 3." inside a list of corrections at end-of-file) matched the heading
    regex and produced empty chapters that broke per-chapter processing
    (pudd'nhead Wilson, In Desert and Wilderness). ``min_body_chars`` (set by the
    ingestion caller — mio passes a small floor) additionally drops a tiny
    non-empty fragment (a one-line erratum). A dropped boundary's slice is treated
    as non-chapter material (front/back-matter artifact) and is not emitted — a real
    chapter runs to thousands of characters, so a modest floor cannot drop
    legitimate content. This makes "no empty/tiny chapters" a STRUCTURAL guarantee
    of the ingestion path rather than a per-corpus snapshot; it is gated on a
    0-regression full-corpus diff (every dropped slice confirmed errata, never
    prose)."""
    lines = text.splitlines()
    boundaries = find_boundaries(text)

    if not boundaries:
        return [("Full manuscript", text.strip())]

    chapters: list[tuple[str, str]] = []
    for idx, (line_no, title) in enumerate(boundaries):
        start = line_no + 1
        end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(lines)
        body = "\n".join(lines[start:end]).strip()
        # Drop an empty body always; a sub-floor body only when the caller sets one.
        # The heading + its (tiny) body simply merge forward into the next emitted
        # chapter's preceding context — split_into_chapters keeps only post-heading
        # text, so a dropped boundary is a no-op except that its slice is not its
        # own chapter.
        if not body or len(body) < min_body_chars:
            continue
        chapters.append((title, body))
    # If the filter removed everything (pathological all-tiny source), fall back to
    # the whole text rather than returning zero chapters.
    if not chapters:
        return [("Full manuscript", text.strip())]
    return chapters
