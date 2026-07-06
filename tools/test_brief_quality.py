#!/usr/bin/env python3
"""Hermetic unit tests for brief_quality.py — the A6 deterministic brief comparator.
Covers section splitting, clerk-coverage ✅ counting, cross-clerk-tension counting,
the MIN_DIM_WORDS stub threshold, and the recommend-only "comparable" verdict
(coverage / size / synthesis checks). No live briefs / no Ollama / no API; runs
under system python3, auto-gated by run_all_tests.py."""
import json
import tempfile
import unittest
from pathlib import Path

import brief_quality as BQ

# a minimal but structurally faithful brief (the real shape, trimmed)
_DIM_BODY = "word " * 40  # comfortably above MIN_DIM_WORDS


def _brief(words_pad=0, clerks=10, tensions=3, stub_pacing=False) -> str:
    parts = ["# Editorial Brief — fixture", "", "## Manuscript Overview", _DIM_BODY]
    dims = ["Continuity", "Structural Outline", "Style Profile", "Voice Consistency",
            "Character Arcs", "Theme Threads", "Plot Structure", "Plot Integrity", "Pacing"]
    for d in dims:
        body = "x" if (stub_pacing and d == "Pacing") else _DIM_BODY
        parts += [f"## {d}", body]
    parts += ["## Cross-Clerk Tensions", ""]
    for i in range(tensions):
        parts += [f"### Tension {i}", "some body"]
    parts += ["## Clerk Coverage", "", "| Clerk | Status |", "|---|---|"]
    for i in range(clerks):
        parts.append(f"| Clerk{i} | ✅ |")
    parts.append("| Editorial | *(per-chapter)* |")  # a non-✅ row must NOT count
    if words_pad:
        parts += ["## Pad", "pad " * words_pad]
    return "\n".join(parts) + "\n"


class TestParse(unittest.TestCase):
    def _parse(self, text: str) -> dict:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "editorial_brief.md"
            p.write_text(text)
            # parse_brief reports a path relative to ROOT; tmp is outside ROOT, so
            # call the lower-level pieces by writing under a path we control.
            return BQ.parse_brief(p)

    def test_clerks_ok_counts_only_checkmarks(self):
        m = self._parse(_brief(clerks=10))
        self.assertEqual(m["clerks_ok"], 10)  # the Editorial *(per-chapter)* row excluded

    def test_cross_clerk_tensions_counted(self):
        self.assertEqual(self._parse(_brief(tensions=4))["n_cross_clerk_tensions"], 4)
        self.assertEqual(self._parse(_brief(tensions=0))["n_cross_clerk_tensions"], 0)

    def test_all_nine_dimensions_present(self):
        self.assertEqual(self._parse(_brief())["n_dimensions_present"], 9)

    def test_stub_dimension_excluded(self):
        m = self._parse(_brief(stub_pacing=True))
        self.assertEqual(m["n_dimensions_present"], 8)
        self.assertNotIn("Pacing", m["dimensions_present"])

    def test_word_count_positive(self):
        self.assertGreater(self._parse(_brief())["words"], 100)


class TestCompare(unittest.TestCase):
    def _m(self, words=1500, clerks=10, tensions=3):
        return {"words": words, "clerks_ok": clerks, "n_cross_clerk_tensions": tensions}

    def test_comparable_when_all_pass(self):
        v = BQ.compare(self._m(1600), [self._m(1400), self._m(1500)])
        self.assertTrue(v["comparable"])
        self.assertTrue(all(v["checks"].values()))

    def test_not_comparable_low_coverage(self):
        v = BQ.compare(self._m(clerks=6), [self._m(clerks=10), self._m(clerks=10)])
        self.assertFalse(v["comparable"])
        self.assertFalse(v["checks"]["coverage_ok"])

    def test_not_comparable_too_short(self):
        v = BQ.compare(self._m(words=500), [self._m(words=1500), self._m(words=1500)])
        self.assertFalse(v["comparable"])
        self.assertFalse(v["checks"]["size_ok"])

    def test_not_comparable_no_synthesis(self):
        v = BQ.compare(self._m(tensions=0), [self._m(), self._m()])
        self.assertFalse(v["comparable"])
        self.assertFalse(v["checks"]["synthesis_ok"])

    def test_no_baselines_returns_none(self):
        self.assertIsNone(BQ.compare(self._m(), [])["comparable"])

    def test_words_floor_ratio_boundary(self):
        # exactly at 0.7 * mean passes (>=)
        mean = 1000
        v = BQ.compare(self._m(words=int(BQ.WORDS_FLOOR_RATIO * mean)),
                       [self._m(words=mean), self._m(words=mean)])
        self.assertTrue(v["checks"]["size_ok"])


if __name__ == "__main__":
    unittest.main()
