"""Tests for the canonical chapter splitter. The unit cases pin the
patterns; the real-source cases prove the works that used to mis-split into a
single "Full manuscript" chapter now split correctly (the actual bug fixed).

Run:  python3 -m unittest test_chapter_split -v
"""
import os
import unittest

import chapter_split as cs

MANUSCRIPTS = os.environ.get(
    "MANUSCRIPTS_ROOT",
    os.path.join(os.path.expanduser("~"), "council", "manuscripts"))


class TestPatterns(unittest.TestCase):
    def test_roman(self):
        self.assertEqual(len(cs.split_into_chapters(
            "CHAPTER I\nalpha\nCHAPTER II\nbeta\nCHAPTER III\ngamma")), 3)

    def test_arabic(self):
        self.assertEqual(len(cs.split_into_chapters(
            "Chapter 1\nalpha\nChapter 2\nbeta")), 2)

    def test_word_form(self):  # madame_bovary style — was the #2a gap
        chs = cs.split_into_chapters("Chapter One\nalpha\nChapter Two\nbeta\nChapter Three\ng")
        self.assertEqual(len(chs), 3)

    def test_hyphenated_word_form(self):
        self.assertEqual(len(cs.split_into_chapters(
            "Chapter Twenty-One\nalpha\nChapter Twenty-Two\nbeta")), 2)

    def test_bare_roman_fallback(self):  # scarlet_letter style — was the #2b gap
        chs = cs.split_into_chapters("preface\n    I.\nalpha\n    II.\nbeta")
        self.assertEqual(len(chs), 2)

    def test_markdown_headings(self):
        self.assertEqual(len(cs.split_into_chapters("# A\nalpha\n## B\nbeta")), 2)

    def test_part_restarting_roman_no_collision(self):
        # Book I Ch I/II, Book II Ch I — positional numbering => 3 chapters, no collide.
        src = "BOOK ONE\nCHAPTER I\na\nCHAPTER II\nb\nBOOK TWO\nCHAPTER I\nc"
        self.assertEqual(len(cs.split_into_chapters(src)), 3)

    def test_title_not_number_is_not_a_heading(self):
        # "Chapter of Accidents" is a title, not a numbered chapter → one chapter.
        chs = cs.split_into_chapters("Chapter of Accidents\nsome prose here")
        self.assertEqual(len(chs), 1)
        self.assertEqual(chs[0][0], "Full manuscript")

    def test_headingless_single_chapter(self):
        # Genuinely heading-less text (no Chapter/markdown/Roman/ACT) → one chapter.
        self.assertEqual(cs.split_into_chapters("LANE. Yes sir.\nALGERNON. Did you?"),
                         [("Full manuscript", "LANE. Yes sir.\nALGERNON. Did you?")])

    def test_drama_ordinal_act(self):  # Importance of Being Earnest style
        src = "FIRST ACT\na\nACT DROP\nSECOND ACT\nb\nTHIRD ACT\nc"
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 3)  # 3 acts; "ACT DROP" (a curtain cue) is NOT a heading
        self.assertEqual([t for t, _ in chs], ["FIRST ACT", "SECOND ACT", "THIRD ACT"])

    def test_drama_act_roman_and_the_first(self):
        self.assertEqual(len(cs.split_into_chapters("ACT I\na\nACT II\nb")), 2)
        self.assertEqual(len(cs.split_into_chapters(
            "ACT THE FIRST\na\nACT THE SECOND\nb\nACT THE THIRD\nc")), 3)

    def test_drama_numbered_scene_fallback(self):  # scene-only play, no ACTs
        self.assertEqual(len(cs.split_into_chapters("SCENE I\na\nSCENE II\nb")), 2)

    def test_bare_scene_is_not_a_heading(self):
        # A bare "SCENE" setting marker (no number) must not split.
        chs = cs.split_into_chapters("SCENE\nMorning-room in a flat.\nsome dialogue")
        self.assertEqual(len(chs), 1)
        self.assertEqual(chs[0][0], "Full manuscript")

    def test_act_in_prose_not_split(self):
        # "ACT" mid-prose, or a word like "ACTION", must not become a boundary.
        chs = cs.split_into_chapters("He had to act fast.\nACTION was needed.")
        self.assertEqual(len(chs), 1)

    def test_bare_roman_not_used_when_chapters_present(self):
        # A book with real Chapter headings must not also pick up stray "  II." lines.
        src = "Chapter 1\n    II. a stray centered line\nbody\nChapter 2\nmore"
        self.assertEqual(len(cs.split_into_chapters(src)), 2)

    def test_bare_roman_flush_left_leading(self):  # The Time Machine
        # The first heading lands flush-left ("I."), the rest centered. The whole
        # consecutive sequence — INCLUDING chapter I — must be recovered (the bug
        # was the centered-only regex dropping chapter I into discarded preamble).
        src = "I.\nIntro body\n    II.\nbody two\n    III.\nbody three"
        chs = cs.split_into_chapters(src)
        self.assertEqual([t for t, _ in chs], ["I.", "II.", "III."])

    def test_bare_roman_stray_singleton_rejected(self):  # Euripides' Medea
        # A lone "D." that opens no I, II, III… sequence must NOT be a boundary
        # (it used to pre-empt the drama path and produce a garbage 2-way split).
        chs = cs.split_into_chapters("    D.\nsome choral line\nmore dialogue")
        self.assertEqual(len(chs), 1)
        self.assertEqual(chs[0][0], "Full manuscript")

    def test_bare_roman_stray_does_not_preempt_acts(self):
        # A stray bare roman in a play with real ACT headings → still split by ACT.
        self.assertEqual(len(cs.split_into_chapters(
            "    V.\npreamble\nACT I\na\nACT II\nb")), 2)

    def test_bare_roman_non_consecutive_rejected(self):
        # Bare romans that don't form a consecutive run from I → not chapters.
        chs = cs.split_into_chapters("    III.\nx\n    VII.\ny")
        self.assertEqual(len(chs), 1)

    def test_roman_to_int_rejects_malformed(self):
        self.assertEqual(cs._roman_to_int("IV"), 4)
        self.assertEqual(cs._roman_to_int("XVI"), 16)
        self.assertIsNone(cs._roman_to_int("IIII"))  # non-canonical
        self.assertIsNone(cs._roman_to_int("VV"))

    # ---: no-period bare Roman + bare Arabic, additive-only ---

    def test_no_period_bare_roman(self):  # The Great Gatsby style
        # Bare Roman WITHOUT a trailing period, consecutive from I → chapters.
        src = "title\n\nI\nalpha body\n\nII\nbeta body\n\nIII\ngamma body"
        chs = cs.split_into_chapters(src)
        self.assertEqual([t for t, _ in chs], ["I", "II", "III"])

    def test_bare_arabic_with_title_line(self):  # A Little Princess style
        # Bare Arabic numeral alone on a line, each followed by a chapter title.
        src = "Cover\n\n1\nSara\nbody one\n\n2\nThe Diamond Mines\nbody two"
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 2)
        self.assertEqual([t for t, _ in chs], ["1", "2"])

    def test_toc_cluster_excluded(self):  # My Ántonia style TOC contamination
        # A dense TOC block (numerals one line apart) must NOT be counted as
        # boundaries — only the spaced-out body run is. Here TOC lists I,II,III
        # then the body has a real I,II; the split must be the 2 BODY chapters
        # (boundaries drawn at the body numerals), never 5 from TOC+body.
        toc = "Contents\nI\nII\nIII\n"
        body = "\n\nI\n" + "bodyone\n" * 8 + "\nII\n" + "bodytwo\n" * 8
        chs = cs.split_into_chapters(toc + body)
        self.assertEqual(len(chs), 2)
        self.assertIn("bodyone", chs[0][1])  # first boundary is the BODY "I", not TOC

    def test_part_framed_restart_splits_via_bookpart(self):
        # A restart FRAMED by PART/BOOK dividers is now handled by mode-(c)
        #: all parts' chapters are emitted (4), never a partial split
        # that drops the later part. (Was a deferral pre-.)
        src = ("PART I\n\nI\n" + "a\n" * 8 + "\nII\n" + "b\n" * 8 +
               "\nPART II\n\nI\n" + "c\n" * 8 + "\nII\n" + "d\n" * 8)
        self.assertEqual(len(cs.split_into_chapters(src)), 4)

    def test_bare_restart_without_frame_defers(self):
        # A bare-Roman run that RESTARTS with NO BOOK/PART frame still defers to
        # one chapter (the _bare_numeral_chain no-leftover guard), never a partial.
        src = ("I\n" + "a\n" * 8 + "II\n" + "b\n" * 8 +
               "I\n" + "c\n" * 8 + "II\n" + "d\n" * 8)
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 1)
        self.assertEqual(chs[0][0], "Full manuscript")

    def test_period_required_path_unchanged_is_additive(self):
        # A work that split via the period-required path keeps that behavior; the
        # no-period path never reduces it. "I." ... restart "I." → partial (the
        # pre- behavior), NOT collapsed to one chapter by the new guard.
        src = ("I.\n" + "a\n" * 5 + "II.\n" + "b\n" * 5 +
               "III.\n" + "c\n" * 5 + "I.\n" + "d\n" * 5)
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 3)  # I.,II.,III. (period path, restart ignored)

    def test_no_period_roman_not_used_when_drama_present(self):
        # A play whose acts/scenes split via the drama path must NOT be stolen by a
        # loose no-period bare-numeral chain (The Way of the World regression).
        src = "SCENE I\na\nSCENE II\nb\nSCENE III\nc"
        self.assertEqual(len(cs.split_into_chapters(src)), 3)

    def test_bare_arabic_year_does_not_anchor(self):  # stray "1906" guard
        src = "Published 1906\n\n1906\nnot a chapter\nmore prose"
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 1)


def _min_leaf():
    return cs._MIN_LEAF_CHARS - 1


class TestBookPartDivider(unittest.TestCase):
    """mode-(c) BOOK/PART/VOLUME divider handler. Every guard defers on
    doubt, so these pin both the splits it SHOULD make and the noise it must not."""

    BODY = "prose line\n" * 80  # > _MIN_LEAF_CHARS so Type-C leaf sections qualify

    def test_type_c_leaf_epic(self):
        # Homer-style: BOOK is the leaf unit, no sub-chapters → split by dividers.
        src = f"BOOK I.\n{self.BODY}\nBOOK II.\n{self.BODY}\nBOOK III.\n{self.BODY}"
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 3)
        self.assertEqual([t for t, _ in chs], ["BOOK I.", "BOOK II.", "BOOK III."])

    def test_type_b_restarting_bare_roman_chapters(self):
        # My Ántonia: BOOK I ch I-III, BOOK II ch I-II — chapters RESTART per book;
        # numbered positionally across the whole work (5 chapters, no collision).
        book1 = "BOOK I\n\nI\n" + "a\n" * 6 + "\nII\n" + "b\n" * 6 + "\nIII\n" + "c\n" * 6
        book2 = "\nBOOK II\n\nI\n" + "d\n" * 6 + "\nII\n" + "e\n" * 6
        chs = cs.split_into_chapters(book1 + book2)
        self.assertEqual(len(chs), 5)

    def test_type_b_lowercase_roman_chapters_only_in_sections(self):
        # Tom Jones: "Chapter i", "Chapter ii" (lowercase Roman) inside each BOOK.
        book1 = "BOOK I\n\nChapter i\n" + "a\n" * 6 + "\nChapter ii\n" + "b\n" * 6
        book2 = "\nBOOK II\n\nChapter i\n" + "c\n" * 6 + "\nChapter ii\n" + "d\n" * 6
        self.assertEqual(len(cs.split_into_chapters(book1 + book2)), 4)

    def test_lowercase_roman_chapter_alone_does_not_split(self):
        # Without a BOOK/PART frame, a bare "Chapter i" must NOT split at the top
        # level (lc-Roman is section-scoped) — a stray "chapter iv" can't anchor.
        src = "Chapter i\nalpha\nChapter ii\nbeta"
        self.assertEqual(len(cs.split_into_chapters(src)), 1)

    def test_toc_repeat_uses_body_not_toc(self):
        # Gutenberg lists the parts in a front TOC then again in the body; dedup
        # keeps the LAST (body) occurrence, so the split lands on the body.
        toc = "PART I\nPART II\nPART III\n"
        body = f"PART I\n{self.BODY}\nPART II\n{self.BODY}\nPART III\n{self.BODY}"
        chs = cs.split_into_chapters(toc + body)
        self.assertEqual(len(chs), 3)
        self.assertGreater(len(chs[0][1]), _min_leaf())  # body prose, not a TOC stub

    def test_sentence_opening_with_keyword_numeral_not_a_divider(self):
        # "book I bought at the station…" — keyword+numeral that continues as a
        # lowercase sentence is prose, not a heading (Proust, Within a Budding Grove).
        src = (f"PART I\n{self.BODY}\nPART II\n{self.BODY}\n"
               "book I bought at the station that day was dull")
        self.assertEqual(len(cs.split_into_chapters(src)), 2)  # sentence didn't poison value 1

    def test_toc_only_dividers_defer(self):
        # The Master and Margarita: "BOOK ONE/TWO" appear ONLY in the front TOC,
        # no matching body divider → a near-empty leaf → defer to one chapter.
        src = "BOOK ONE\nBOOK TWO\n" + "the whole novel body with no further dividers\n" * 200
        self.assertEqual(len(cs.split_into_chapters(src)), 1)

    def test_prose_part_of_is_not_a_divider(self):
        # "Part of her life…" / "book may make…" — keyword followed by a non-numeral
        # word is never a divider (the numeral requirement is the guard).
        src = ("Part of her life was spent here.\n" + "x\n" * 50 +
               "book may make them wiser.\n" + "y\n" * 50)
        self.assertEqual(len(cs.split_into_chapters(src)), 1)

    def test_nested_part_book_defers(self):
        # Toilers of the Sea: PART I > Book I-VII, PART II > Book I-IV … the two
        # keyword levels interleave and collide on value → defer (no garbage split).
        src = ("PART I\nBook I\n" + "a\n" * 30 + "Book II\n" + "b\n" * 30 +
               "PART II\nBook I\n" + "c\n" * 30 + "Book II\n" + "d\n" * 30)
        self.assertEqual(len(cs.split_into_chapters(src)), 1)


class TestRealSources(unittest.TestCase):
    """The works that mis-split to 1 chapter under the old narrow matcher. Counts
    are lower-bounded (positional numbering may differ slightly from the fan-out
    splitter's offset-keyed counts); the point is many-not-one."""
    CASES = {
        "madame_bovary": 30,   # word-form "Chapter One" (~35)
        "scarlet_letter": 20,  # bare centered Roman (~24)
        "dorian_gray": 18,     # "Chapter I" roman (~20)
        "white_fang": 20,      # "CHAPTER I" roman (~25)
        "call_of_the_wild": 5, # "Chapter I." roman (~7)
    }

    def test_real_sources_split_many(self):
        ran = 0
        for work, lower in self.CASES.items():
            src = os.path.join(MANUSCRIPTS, work, "source.txt")
            if not os.path.exists(src):
                continue
            ran += 1
            with open(src, encoding="utf-8") as f:
                n = len(cs.split_into_chapters(f.read()))
            self.assertGreaterEqual(
                n, lower, f"{work}: split into {n} chapters, expected >= {lower}")
        if ran == 0:
            self.skipTest("no real source.txt files present")


class TestEmptyBodyFilter(unittest.TestCase):
    """Phase-3 audit 2026-06-19: split_into_chapters must never emit an empty
    chapter (Gutenberg transcriber's-errata 'Chapter 3.' blocks did), and the
    ingestion caller can set a tiny-fragment floor."""

    def test_empty_body_chapter_dropped_by_default(self):
        # a trailing 'Chapter 3.' errata heading with no body must NOT become a chapter
        src = "Chapter 1\n" + "real prose " * 50 + "\nChapter 3\n"
        chs = cs.split_into_chapters(src)
        self.assertEqual(len(chs), 1)              # the empty trailing one is dropped
        self.assertEqual(chs[0][0], "Chapter 1")

    def test_min_body_chars_drops_tiny_nonempty_fragment(self):
        body1 = "real prose " * 50               # ~550 chars, a real chapter
        src = f"Chapter 1\n{body1}\nChapter 2\ntiny erratum line\n"
        self.assertEqual(len(cs.split_into_chapters(src)), 2)               # default: both kept
        self.assertEqual(len(cs.split_into_chapters(src, min_body_chars=200)), 1)  # tiny dropped

    def test_default_keeps_small_nonempty_bodies(self):
        # the structural contract: default (floor 0) keeps short synthetic bodies
        self.assertEqual(len(cs.split_into_chapters("Chapter One\na\nChapter Two\nb")), 2)

    def test_all_tiny_falls_back_to_full_manuscript(self):
        src = "Chapter 1\nx\nChapter 2\ny"
        chs = cs.split_into_chapters(src, min_body_chars=200)
        self.assertEqual(chs, [("Full manuscript", "Chapter 1\nx\nChapter 2\ny")])


if __name__ == "__main__":
    unittest.main()
