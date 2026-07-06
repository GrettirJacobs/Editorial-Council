#!/usr/bin/env python3
"""Tests for provenance.py (A3 clean-room, S1) — the ingest→emit source_id seam.

Run: python3 test_provenance.py   (uses the orchestrator venv via run_all_tests;
needs pydantic for contracts). Hermetic — no network, no registry writes; the
PD/IC cases key off slug-prefix classification (``OC_``/``IC_``) so they don't
depend on registry contents.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contracts
import grounding
import provenance


class TestContentHash(unittest.TestCase):
    def test_deterministic_and_distinguishing(self):
        self.assertEqual(provenance.content_hash("alpha"),
                         provenance.content_hash("alpha"))
        self.assertNotEqual(provenance.content_hash("alpha"),
                            provenance.content_hash("beta"))

    def test_is_sha256_hex(self):
        h = provenance.content_hash("x")
        self.assertEqual(len(h), 64)
        int(h, 16)  # raises if not hex


class TestRightsTier(unittest.TestCase):
    def test_oc_prefix_is_pd(self):
        # name-is-address: OC_* is public-domain by slug-prefix (no registry).
        self.assertEqual(provenance.rights_tier_of("OC_novel_test_foo"),
                         contracts.PD)

    def test_ic_prefix_is_ic(self):
        self.assertEqual(provenance.rights_tier_of("IC_novel_test_bar"),
                         contracts.IC)

    def test_unknown_is_fail_closed_ic(self):
        # An unclassifiable slug must NOT be treated as distributable.
        self.assertEqual(
            provenance.rights_tier_of("zzz_unregistered_unknown_work_9173"),
            contracts.IC)


class TestChapterSourceId(unittest.TestCase):
    def test_pd_work_yields_pd_source_id(self):
        sid = provenance.chapter_source_id("Chapter text.", "OC_novel_test_foo")
        self.assertTrue(sid.startswith("pd:"))
        self.assertEqual(contracts.source_tier(sid), contracts.PD)

    def test_unknown_work_yields_ic_source_id(self):
        sid = provenance.chapter_source_id("Chapter text.", "mystery_work_x")
        self.assertTrue(sid.startswith("ic:"))
        self.assertEqual(contracts.source_tier(sid), contracts.IC)

    def test_source_id_carries_the_content_hash(self):
        text = "The quick brown fox."
        sid = provenance.chapter_source_id(text, "OC_novel_test_foo")
        self.assertEqual(sid, f"pd:{provenance.content_hash(text)}")


class TestEndToEndSpanRef(unittest.TestCase):
    """The structural payoff: a span tagged at ingest reduces to a release-safe
    SpanRef whose distributability follows the work's rights tier."""

    def _grounded_anchor(self, slug):
        source = "Call me Ishmael. Some years ago—never mind how long precisely."
        quote = "Call me Ishmael."
        sid = provenance.chapter_source_id(source, slug)
        res = grounding.ground_claim("c1", "theme", quote, source,
                                     chapter_id="ch_01", source_id=sid)
        self.assertIsNotNone(res.anchor)
        return res.anchor

    def test_pd_span_is_distributable(self):
        anchor = self._grounded_anchor("OC_novel_melville_moby_dick")
        ref = anchor.to_span_ref()
        self.assertTrue(ref.is_distributable)
        self.assertEqual(ref.rights_tier, contracts.PD)

    def test_ic_span_is_not_distributable(self):
        anchor = self._grounded_anchor("IC_novel_living_author_work")
        ref = anchor.to_span_ref()
        self.assertFalse(ref.is_distributable)

    def test_untagged_anchor_falls_closed(self):
        # ground_claim without source_id -> Anchor.source_id is None -> IC.
        source = "Call me Ishmael."
        res = grounding.ground_claim("c1", "theme", "Call me Ishmael.", source,
                                     chapter_id="ch_01")
        self.assertIsNone(res.anchor.source_id)
        self.assertFalse(res.anchor.to_span_ref().is_distributable)


class TestReleaseGateIntegration(unittest.TestCase):
    """assert_release_safe over artifacts built from the provenance seam."""

    def test_span_ref_artifact_passes(self):
        sid = provenance.chapter_source_id("source text here", "OC_novel_x_y")
        anchor = contracts.Anchor(quote="source text", char_start=0,
                                  char_end=11, chapter_id="ch_01",
                                  source_id=sid)
        release_artifact = {"findings": [anchor.to_span_ref().model_dump()]}
        # No inline source TEXT, PD provenance -> ships.
        contracts.assert_release_safe(release_artifact)

    def test_inline_quote_artifact_is_refused(self):
        # The internal (un-reduced) form still carries the quote -> blocked.
        internal_artifact = {"findings": [{"quote": "source text",
                                           "char_start": 0, "char_end": 11}]}
        with self.assertRaises(contracts.ReleaseTierViolation):
            contracts.assert_release_safe(internal_artifact)

    def test_pd_offsets_without_text_pass(self):
        # Bare offsets are position metadata, not expression -> allowed.
        contracts.assert_release_safe({"char_start": 0, "char_end": 11})


class TestReleaseMaterializer(unittest.TestCase):
    """reduce_to_release_safe — the public materializer's core transform."""

    def _pd_brief(self):
        sid = provenance.chapter_source_id("source", "OC_novel_x_y")
        return {"dimension": "theme",
                "findings": [{"quote": "verbatim source span", "char_start": 0,
                              "char_end": 20, "chapter_id": "ch_01",
                              "source_id": sid}],
                "summary": "a paraphrase that is OUR text, not the source"}

    def test_drops_text_keeps_spanref(self):
        out = contracts.reduce_to_release_safe(self._pd_brief())
        f = out["findings"][0]
        self.assertNotIn("quote", f)               # copyrightable text dropped
        self.assertEqual(f["char_start"], 0)       # offsets kept
        self.assertEqual(f["char_end"], 20)
        self.assertTrue(f["source_id"].startswith("pd:"))
        self.assertEqual(out["summary"], self._pd_brief()["summary"])  # our prose stays

    def test_result_passes_the_gate(self):
        contracts.assert_release_safe(contracts.reduce_to_release_safe(self._pd_brief()))

    def test_anchor_reduces_to_spanref_shape(self):
        sid = provenance.chapter_source_id("source", "OC_novel_x_y")
        anchor = {"quote": "Call me Ishmael.", "char_start": 0, "char_end": 16,
                  "chapter_id": "ch_01", "source_id": sid}
        out = contracts.reduce_to_release_safe(anchor)
        self.assertEqual(set(out), {"char_start", "char_end", "chapter_id", "source_id"})

    def test_nonpd_source_fails_closed(self):
        sid = provenance.chapter_source_id("source", "IC_novel_living_author")
        with self.assertRaises(contracts.ReleaseTierViolation):
            contracts.reduce_to_release_safe({"findings": [{"char_start": 0,
                                              "char_end": 5, "source_id": sid}]})

    def test_idempotent_and_pure(self):
        art = self._pd_brief()
        once = contracts.reduce_to_release_safe(art)
        twice = contracts.reduce_to_release_safe(once)
        self.assertEqual(once, twice)
        self.assertIn("quote", art["findings"][0])  # input not mutated


if __name__ == "__main__":
    unittest.main(verbosity=2)
