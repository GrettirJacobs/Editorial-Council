#!/usr/bin/env python3
"""Tests for the grounding stack (PD(4)). Stdlib unittest — no downloads.

Run: python3 test_grounding.py   (from clerks/shared/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import grounding as G  # noqa: E402

SOURCE = (
    "It was the best of times, it was the worst of times, it was the age of "
    "wisdom, it was the age of foolishness, it was the epoch of belief.")


class TestAlignQuote(unittest.TestCase):
    def test_exact_match(self):
        al = G.align_quote("the worst of times", SOURCE)
        self.assertIsNotNone(al)
        self.assertEqual(al.method, "exact")
        self.assertEqual(al.ratio, 100.0)
        self.assertEqual(SOURCE[al.char_start:al.char_end], "the worst of times")

    def test_exact_match_offsets(self):
        al = G.align_quote("age of wisdom", SOURCE)
        self.assertEqual(SOURCE[al.char_start:al.char_end], "age of wisdom")

    def test_whitespace_trimmed_exact(self):
        al = G.align_quote("  the age of foolishness  ", SOURCE)
        self.assertIsNotNone(al)
        self.assertEqual(al.method, "exact")
        self.assertEqual(SOURCE[al.char_start:al.char_end], "the age of foolishness")

    def test_fuzzy_near_match(self):
        # one-character typo -> not exact, should fuzzy-realign at/above threshold
        al = G.align_quote("it was the worst of tixes", SOURCE)
        self.assertIsNotNone(al)
        self.assertTrue(al.method.startswith("fuzzy"))
        self.assertGreaterEqual(al.ratio, G.THRESHOLD)
        # the span must point at the RIGHT source region ("worst", not "best") —
        # guards the rapidfuzz dest_* vs src_* offset bug.
        self.assertEqual(SOURCE[al.char_start:al.char_end], "it was the worst of times")

    def test_miss(self):
        al = G.align_quote("a wholly unrelated sentence about penguins", SOURCE)
        self.assertIsNone(al)

    def test_empty_inputs(self):
        self.assertIsNone(G.align_quote("", SOURCE))
        self.assertIsNone(G.align_quote("anything", ""))

    # --- two-span recovery (debate-backlog #3) -----------------------------
    def test_two_span_concat_verbatim_recovers(self):
        # The LLM concatenated two verbatim spans, dropping the middle clause
        # "it was the age of wisdom, " — fully verbatim, must ground (fuzzy).
        # Returned None (UNSUPPORTED) before the #3 fix.
        q = "it was the worst of times, it was the age of foolishness"
        al = G.align_quote(q, SOURCE)
        self.assertIsNotNone(al)
        self.assertTrue(al.method.startswith("fuzzy"))
        span = SOURCE[al.char_start:al.char_end]
        self.assertIn("worst of times", span)
        self.assertIn("age of foolishness", span)

    def test_two_span_paraphrase_not_recovered(self):
        # Counter-assert: a paraphrase WITH internal punctuation triggers the
        # split, but neither half clears HALF_THRESHOLD -> must STILL miss.
        # Guards against the recovery loosening into paraphrase-grounding.
        q = "it was a foolish age, it was a time of great disbelief"
        self.assertIsNone(G.align_quote(q, SOURCE))

    def test_two_span_no_split_point_stays_miss(self):
        # No internal punctuation -> recovery is a no-op; a genuine miss stays a miss.
        self.assertIsNone(
            G.align_quote("a wholly unrelated clause about arctic penguins", SOURCE))

    def test_two_span_recovers_under_difflib_fallback(self):
        # The recovery must also work in clerk venvs that lack rapidfuzz.
        orig = G._HAS_RAPIDFUZZ
        G._HAS_RAPIDFUZZ = False
        try:
            q = "it was the worst of times, it was the age of foolishness"
            al = G.align_quote(q, SOURCE)
            self.assertIsNotNone(al)
            self.assertEqual(al.method, "fuzzy_difflib")
        finally:
            G._HAS_RAPIDFUZZ = orig


class TestGroundClaim(unittest.TestCase):
    def test_supported(self):
        r = G.ground_claim("c1", "style", "the age of wisdom", SOURCE,
                           chapter_id="ch01")
        self.assertEqual(r.status, G.SUPPORTED)
        self.assertTrue(r.grounded)
        self.assertIsNotNone(r.anchor)
        self.assertEqual(r.anchor.chapter_id, "ch01")
        self.assertEqual(SOURCE[r.anchor.char_start:r.anchor.char_end],
                         "the age of wisdom")

    def test_fuzzy(self):
        r = G.ground_claim("c2", "voice", "it was the worst of tixes", SOURCE)
        self.assertEqual(r.status, G.FUZZY)
        self.assertTrue(r.grounded)
        self.assertIsNotNone(r.anchor)

    def test_unsupported(self):
        r = G.ground_claim("c3", "themes", "penguins migrate at dawn", SOURCE)
        self.assertEqual(r.status, G.UNSUPPORTED)
        self.assertFalse(r.grounded)
        self.assertIsNone(r.anchor)
        self.assertEqual(r.method, "miss")

    def test_to_dict_shape(self):
        r = G.ground_claim("c4", "style", "epoch of belief", SOURCE, chapter_id="ch01")
        d = r.to_dict()
        self.assertEqual(d["status"], G.SUPPORTED)
        self.assertEqual(d["anchor"]["chapter_id"], "ch01")
        self.assertIn("ratio", d)

    def test_entailment_absent_is_none(self):
        # No HHEM weights present in the $0 scaffold -> overlay stays None,
        # grounding still succeeds on the span alone.
        r = G.ground_claim("c5", "style", "the age of wisdom", SOURCE,
                           claim_text="the narrator praises wisdom",
                           use_entailment=True)
        self.assertTrue(r.grounded)
        self.assertIsNone(r.entailment_score)


class TestAnchorForQuote(unittest.TestCase):
    """The A3 (S1) bare-quote seam: ground a raw quote -> release-reducible anchor."""

    def test_supported_returns_anchor_dict_with_source_id(self):
        anchor, status = G.anchor_for_quote(
            "the age of wisdom", SOURCE, chapter_id="ch01", source_id="pd:deadbeef")
        self.assertEqual(status, G.SUPPORTED)
        self.assertIsInstance(anchor, dict)
        self.assertEqual(anchor["source_id"], "pd:deadbeef")
        self.assertEqual(anchor["chapter_id"], "ch01")
        self.assertEqual(SOURCE[anchor["char_start"]:anchor["char_end"]],
                         "the age of wisdom")
        # shape is identical to Anchor.model_dump() (same five keys)
        self.assertEqual(set(anchor), {"quote", "char_start", "char_end",
                                       "chapter_id", "source_id"})

    def test_miss_returns_none(self):
        anchor, status = G.anchor_for_quote(
            "penguins migrate at dawn", SOURCE, chapter_id="ch01",
            source_id="pd:deadbeef")
        self.assertIsNone(anchor)
        self.assertEqual(status, G.UNSUPPORTED)

    def test_anchor_reduces_to_release_safe_spanref(self):
        # The load-bearing property: a PD-sourced bare quote, once anchored,
        # survives the public materializer as offsets+source_id (no inline text).
        from contracts import reduce_to_release_safe, verbatim_text_present
        anchor, _ = G.anchor_for_quote(
            "the age of wisdom", SOURCE, chapter_id="ch01", source_id="pd:deadbeef")
        record = {"passage": "the age of wisdom", "concern": "x", "anchor": anchor}
        reduced = reduce_to_release_safe(record)
        self.assertNotIn("passage", reduced)             # bare quote dropped
        self.assertNotIn("quote", reduced["anchor"])     # anchor text dropped
        self.assertEqual(reduced["anchor"]["source_id"], "pd:deadbeef")
        self.assertEqual(reduced["anchor"]["char_start"], anchor["char_start"])
        self.assertEqual(verbatim_text_present(reduced), [])  # nothing copyrightable left

    def test_nonpd_anchor_fails_the_release_gate(self):
        # An IC-sourced anchor must NOT pass the gate (fail-closed) even though
        # it has no inline text — its offsets dereference encumbered source.
        from contracts import reduce_to_release_safe, ReleaseTierViolation
        anchor, _ = G.anchor_for_quote(
            "the age of wisdom", SOURCE, chapter_id="ch01", source_id="ic:deadbeef")
        with self.assertRaises(ReleaseTierViolation):
            reduce_to_release_safe({"passage": "the age of wisdom", "anchor": anchor})


class TestCoverage(unittest.TestCase):
    def _results(self):
        return [
            G.ground_claim("a1", "style", "the age of wisdom", SOURCE),
            G.ground_claim("a2", "style", "penguins at dawn", SOURCE),     # miss
            G.ground_claim("b1", "voice", "epoch of belief", SOURCE),
        ]

    def test_coverage_counts(self):
        cov = G.coverage_by_dimension(self._results())
        self.assertEqual(cov["style"].total, 2)
        self.assertEqual(cov["style"].grounded, 1)
        self.assertEqual(cov["style"].unsupported_ids, ["a2"])
        self.assertEqual(cov["style"].ratio, 0.5)
        self.assertEqual(cov["voice"].grounded, 1)
        self.assertEqual(cov["voice"].ratio, 1.0)

    def test_empty_coverage_ratio_is_full(self):
        # No claims in a dimension shouldn't read as 0% (nothing to fail).
        c = G.DimensionCoverage("x")
        self.assertEqual(c.ratio, 1.0)

    def test_coverage_table_md(self):
        cov = G.coverage_by_dimension(self._results())
        lines = G.coverage_table_md(cov)
        self.assertTrue(any("Dimension" in ln for ln in lines))
        self.assertTrue(any("**All**" in ln for ln in lines))

    def test_coverage_table_empty(self):
        lines = G.coverage_table_md({})
        self.assertEqual(len(lines), 1)


class TestDistributedStatus(unittest.TestCase):
    """#3b: the thread-level DISTRIBUTED roll-up counts as grounded."""

    def test_distributed_status_is_grounded(self):
        r = G.GroundingResult("themes_t1_distributed", "themes",
                              "evidence distributed across chapters 2, 7",
                              G.DISTRIBUTED, 100.0, "distributed")
        self.assertEqual(G.DISTRIBUTED, "distributed-evidence")
        self.assertTrue(r.grounded)
        self.assertEqual(r.to_dict()["status"], "distributed-evidence")


class TestDependencyPosture(unittest.TestCase):
    def test_entailment_unavailable_on_fresh_clone(self):
        # The scaffold must not require HHEM. (If weights are later installed
        # this may flip True — the assertion documents the $0 default.)
        self.assertFalse(G.entailment_available())


if __name__ == "__main__":
    unittest.main(verbosity=2)
