#!/usr/bin/env python3
"""A3 (S1) briefing-clerk provenance wiring — editorial findings quoted_text.

_anchor_finding re-reads the chapter and aligns the Vale match (a literal source
substring) into a release-safe anchor. Stdlib-importable -> runs in shared CI.

Run: python3 test_provenance_editorial.py   (from clerks/briefing-clerk/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

import briefing_clerk as B  # noqa: E402
from contracts import reduce_to_release_safe, verbatim_text_present  # noqa: E402

CHAPTER = (
    "The fog came on little cat feet. It sat looking over harbor and city on "
    "silent haunches and then moved on. She had said it was very unique, which "
    "made him wince.")


def _finding(quoted, ci=3, fid="style_vale_03_000"):
    return {"id": fid, "source_clerk": "style_guide_vale", "chapter_index": ci,
            "severity": "suggestion", "quoted_text": quoted,
            "rule": "FictionCraft.Redundancy", "message": "x"}


class TestAnchorFinding(unittest.TestCase):
    def test_vale_match_grounds_to_pd_span(self):
        f = B._anchor_finding(_finding("very unique"), CHAPTER, "study_scarlet")
        self.assertEqual(f["grounding_status"], "supported")
        a = f["anchor"]
        self.assertEqual(CHAPTER[a["char_start"]:a["char_end"]], "very unique")
        self.assertTrue(a["source_id"].startswith("pd:"))

    def test_missing_source_is_no_source(self):
        f = B._anchor_finding(_finding("very unique"), "", "study_scarlet")
        self.assertIsNone(f["anchor"])
        self.assertEqual(f["grounding_status"], "no_source")

    def test_finding_reduces_release_safe(self):
        f = B._anchor_finding(_finding("very unique"), CHAPTER, "study_scarlet")
        reduced = reduce_to_release_safe(f)
        self.assertNotIn("quoted_text", reduced)             # verbatim dropped
        self.assertEqual(verbatim_text_present(reduced), [])
        self.assertIn("char_start", reduced["anchor"])
        self.assertNotIn("quote", reduced["anchor"])
        # the non-quote message/rule metadata is preserved
        self.assertEqual(reduced["rule"], "FictionCraft.Redundancy")

    def test_quote_not_in_source_misses(self):
        f = B._anchor_finding(_finding("a phrase not in the poem"), CHAPTER, "study_scarlet")
        self.assertEqual(f["grounding_status"], "unsupported")
        self.assertIsNone(f["anchor"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
