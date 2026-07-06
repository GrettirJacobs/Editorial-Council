#!/usr/bin/env python3
"""A3 (S1) theme-clerk provenance wiring.

The bare-quote fields are ``evidence`` (phase2 thematic threads) and
``dialogue_excerpt`` (phase1 subtext). phase2's _anchor_threads is the
testable seam; phase1 anchors inline and phase3/subtext carry the anchor
forward into the aggregated artifacts. This suite covers the phase2 seam end to
end and asserts the carry-through SHAPE reduces release-safe. Stdlib-importable
(phase2_extract pulls no heavy deps), so it runs in the shared CI interpreter.

Run: python3 test_provenance_theme.py   (from clerks/theme-clerk/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

import phase2_extract as P2  # noqa: E402

# The theme-clerk venv lacks pydantic (the reason anchor_for_quote is
# pydantic-free); contracts needs it. The anchor-correctness assertions run
# anywhere; the release-reduce assertions skip when contracts is unavailable
# (they're covered universally by shared/test_grounding under a pydantic venv).
try:
    from contracts import reduce_to_release_safe, verbatim_text_present  # noqa: E402
    _HAVE_CONTRACTS = True
except ImportError:  # pragma: no cover - the deps-light theme venv
    _HAVE_CONTRACTS = False

CHAPTER = (
    "Buck did not read the newspapers, or he would have known that trouble was "
    "brewing. \"Answer me!\" the man cried, and the club fell again. Something "
    "broke in the dog that day, the old law of club and fang made plain.")


class TestAnchorThreads(unittest.TestCase):
    def _threads(self):
        return [
            {"thread_id": "th_violence", "name": "Violence",
             "evidence": "the club fell again"},            # verbatim -> grounds
            {"thread_id": "th_law", "name": "Law of club and fang",
             "evidence": "Buck learns survival through repeated brutality"},  # paraphrase -> miss
        ]

    def test_verbatim_evidence_grounds_paraphrase_misses(self):
        out = P2._anchor_threads(self._threads(), CHAPTER, "study_scarlet", 5)
        self.assertEqual(out[0]["grounding_status"], "supported")
        a = out[0]["anchor"]
        self.assertEqual(CHAPTER[a["char_start"]:a["char_end"]], "the club fell again")
        self.assertTrue(a["source_id"].startswith("pd:"))
        # paraphrase isn't in the source -> the grounding-rate signal the council flagged
        self.assertEqual(out[1]["grounding_status"], "unsupported")
        self.assertIsNone(out[1]["anchor"])

    @unittest.skipUnless(_HAVE_CONTRACTS, "contracts/pydantic absent (theme venv)")
    def test_threads_reduce_release_safe(self):
        out = P2._anchor_threads(self._threads(), CHAPTER, "study_scarlet", 5)
        reduced = reduce_to_release_safe({"thematic_threads": out})
        self.assertEqual(verbatim_text_present(reduced), [])  # no inline evidence/quote left
        kept = reduced["thematic_threads"][0]
        self.assertNotIn("evidence", kept)
        self.assertIn("char_start", kept["anchor"])

    @unittest.skipUnless(_HAVE_CONTRACTS, "contracts/pydantic absent (theme venv)")
    def test_aggregated_evidence_sample_shape_reduces(self):
        # phase3 copies {chapter, evidence, anchor, grounding_status} into
        # evidence_samples; that shape must reduce release-safe.
        out = P2._anchor_threads(self._threads(), CHAPTER, "study_scarlet", 5)
        sample = {"chapter": 5, "evidence": out[0]["evidence"],
                  "anchor": out[0]["anchor"],
                  "grounding_status": out[0]["grounding_status"]}
        reduced = reduce_to_release_safe({"evidence_samples": [sample]})
        self.assertEqual(verbatim_text_present(reduced), [])
        self.assertEqual(reduced["evidence_samples"][0]["anchor"]["source_id"],
                         out[0]["anchor"]["source_id"])

    def test_no_evidence_is_skipped(self):
        out = P2._anchor_threads([{"thread_id": "x", "name": "X"}], CHAPTER, "y", 1)
        self.assertNotIn("anchor", out[0])  # nothing to anchor


class TestOnTheNose(unittest.TestCase):
    """A3 (S1) on-the-nose `text` slice routes through anchor_for_quote so its
    bare verbatim slice reduces to a release-safe SpanRef (the leak)."""

    OTN_CHAPTER = (
        "She stared at the fire for a long while. \"The truth is I never loved "
        "him,\" she said at last, and the room went very still.")

    def _run(self):
        import tempfile
        from phase1_classify import detect_on_the_nose
        tmp = tempfile.mkdtemp()
        root = Path(tmp)
        # study_scarlet is a registered PD work -> chapter_source_id -> "pd:" id
        cdir = root / "study_scarlet" / "chapters" / "chapter_01"
        cdir.mkdir(parents=True)
        (cdir / "text.txt").write_text(self.OTN_CHAPTER, encoding="utf-8")
        otn = detect_on_the_nose([{"index": 1, "slug": "chapter_01"}], root, "study_scarlet")
        return otn["findings"]

    def test_slice_grounds_to_spanref(self):
        fs = self._run()
        self.assertTrue(fs, "the 'the truth is' pattern must fire")
        f = fs[0]
        self.assertEqual(f["grounding_status"], "supported")
        a = f["anchor"]
        # the slice is emitted under the registered `quote` key, not bare `text`
        self.assertIn("quote", f)
        self.assertNotIn("text", f)
        # the anchor offsets must slice the SOURCE back to the emitted quote
        self.assertEqual(self.OTN_CHAPTER[a["char_start"]:a["char_end"]], f["quote"])
        self.assertTrue(a["source_id"].startswith("pd:"))

    @unittest.skipUnless(_HAVE_CONTRACTS, "contracts/pydantic absent (theme venv)")
    def test_on_the_nose_reduces_release_safe(self):
        fs = self._run()
        reduced = reduce_to_release_safe({"on_the_nose": {"findings": fs}})
        # structural drop by name (registered `quote`), not content-redaction
        self.assertEqual(verbatim_text_present(reduced), [])
        kept = reduced["on_the_nose"]["findings"][0]
        self.assertNotIn("quote", kept)              # verbatim slice gone
        self.assertIn("char_start", kept["anchor"])  # citable SpanRef survives


if __name__ == "__main__":
    unittest.main(verbosity=2)
