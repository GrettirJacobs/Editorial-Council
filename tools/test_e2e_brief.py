#!/usr/bin/env python3
"""Tests for the real-end-to-end-brief rung scaffolding (tools/e2e_brief.py).

Stdlib only, NO inference — this exercises the bundled-fixture invariant and the
pure assertion logic (missing_anchors), not a live pipeline run. The real run is
the opt-in ``council ci --full`` rung, deliberately not fired here. Run:
python3 test_e2e_brief.py
"""
import unittest

import e2e_brief as e


class TestFixture(unittest.TestCase):
    def test_bundled_fixture_present_and_nontrivial(self):
        self.assertTrue(e.FIXTURE.exists(), f"missing fixture {e.FIXTURE}")
        self.assertGreater(e.FIXTURE.stat().st_size, 200)

    def test_fixture_splits_into_multiple_chapters(self):
        # The fixture must exercise multi-chapter handling, not a single blob.
        body = e.FIXTURE.read_text()
        self.assertGreaterEqual(body.count("Chapter "), 2)


class TestAnchorAssertion(unittest.TestCase):
    def test_complete_brief_has_no_missing_anchors(self):
        text = "\n".join(e.CORE_ANCHORS) + "\n\nbody\n"
        self.assertEqual(e.missing_anchors(text), [])

    def test_detects_each_missing_anchor(self):
        for drop in e.CORE_ANCHORS:
            text = "\n".join(a for a in e.CORE_ANCHORS if a != drop)
            self.assertIn(drop, e.missing_anchors(text))

    def test_anchors_are_markdown_headers(self):
        self.assertTrue(all(a.startswith("#") for a in e.CORE_ANCHORS))


class TestBreadthVerdict(unittest.TestCase):
    def test_parses_breadth_complete(self):
        v, missing = e.breadth_verdict("...\n✅ Verdict: BREADTH-COMPLETE\nbye\n")
        self.assertEqual(v, "breadth-complete")
        self.assertEqual(missing, [])

    def test_parses_degraded_with_missing(self):
        v, missing = e.breadth_verdict("⚠️ Verdict: DEGRADED — missing: characters, themes")
        self.assertEqual(v, "degraded")
        self.assertEqual(missing, ["characters", "themes"])

    def test_parses_failed(self):
        v, missing = e.breadth_verdict("❌ Verdict: FAILED")
        self.assertEqual(v, "failed")

    def test_none_when_no_verdict_line(self):
        v, missing = e.breadth_verdict("just some pipeline chatter\nno verdict here\n")
        self.assertIsNone(v)
        self.assertEqual(missing, [])

    def test_takes_last_verdict_line(self):
        out = "✅ Verdict: STAGE-COMPLETE (stage: outline)\n⚠️ Verdict: DEGRADED — missing: pacing\n"
        v, missing = e.breadth_verdict(out)
        self.assertEqual(v, "degraded")
        self.assertEqual(missing, ["pacing"])

    def test_fully_degraded_drops_all_local_criticals(self):
        # A brief missing every local-critical dim => the A5 assertion must reject it.
        out = "⚠️ Verdict: DEGRADED — missing: continuity, outline, style, voice"
        _, missing = e.breadth_verdict(out)
        present = [d for d in e.LOCAL_CRITICAL_DIMS if d not in missing]
        self.assertEqual(present, [])

    def test_partial_degraded_keeps_a_local_critical(self):
        # Missing some dims but continuity still rendered => the assertion passes.
        out = "⚠️ Verdict: DEGRADED — missing: outline, worldbuilding"
        _, missing = e.breadth_verdict(out)
        present = [d for d in e.LOCAL_CRITICAL_DIMS if d not in missing]
        self.assertIn("continuity", present)


if __name__ == "__main__":
    unittest.main()
