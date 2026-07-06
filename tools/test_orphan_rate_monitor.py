#!/usr/bin/env python3
"""Tests for tools/orphan_rate_monitor.py — the inverse-correlation tripwire.

Kill-criterion: the hand-rolled ``pearson`` matches known ±1/zero-variance edge
cases; ``_t_critical`` looks up / clamps / nearest-at-or-below the embedded
t-table; ``is_significantly_negative`` fires ONLY when r is at-or-below the
threshold AND significant AND the sample is large enough; the on-disk readers
(``_outline_word_count`` / ``load_work_point`` / ``collect_points``) parse the
two artifact shapes and skip incomplete works; ``main`` exit-codes 2 on alert /
0 otherwise. A regression in any of these silently disarms the corpus tripwire.

Hermetic: synthetic JSON via tempfile + a mocked ``collect_points`` for the CLI
path — no live manuscripts, no LLM, no network.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orphan_rate_monitor as orm  # noqa: E402


class TestPearson(unittest.TestCase):
    def test_perfect_positive(self):
        self.assertAlmostEqual(orm.pearson([1, 2, 3], [2, 4, 6]), 1.0)

    def test_perfect_negative(self):
        self.assertAlmostEqual(orm.pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_known_value(self):
        # Classic textbook example: r ≈ 0.7746.
        r = orm.pearson([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        self.assertAlmostEqual(r, 0.7745966692, places=6)

    def test_too_few_points(self):
        self.assertIsNone(orm.pearson([1], [2]))

    def test_length_mismatch(self):
        self.assertIsNone(orm.pearson([1, 2, 3], [1, 2]))

    def test_zero_variance_x(self):
        self.assertIsNone(orm.pearson([5, 5, 5], [1, 2, 3]))

    def test_zero_variance_y(self):
        self.assertIsNone(orm.pearson([1, 2, 3], [7, 7, 7]))


class TestTCritical(unittest.TestCase):
    def test_nonpositive_df_is_inf(self):
        self.assertEqual(orm._t_critical(0), float("inf"))
        self.assertEqual(orm._t_critical(-3), float("inf"))

    def test_exact_table_lookup(self):
        self.assertEqual(orm._t_critical(2), 4.303)
        self.assertEqual(orm._t_critical(8), 2.306)

    def test_beyond_table_clamps_to_densest(self):
        # df past the largest tabulated key clamps to the 120-row (≈ z asymptote).
        self.assertEqual(orm._t_critical(500), 1.980)

    def test_nearest_at_or_below(self):
        # df=22 is not tabulated → use 20 (the largest key <= 22), not 25.
        self.assertEqual(orm._t_critical(22), orm._T_CRIT_05[20])


class TestIsSignificantlyNegative(unittest.TestCase):
    def test_none_correlation(self):
        self.assertFalse(orm.is_significantly_negative(None, 10))

    def test_sample_too_small(self):
        # Strong negative but n below MIN_SAMPLE_SIZE => never alerts.
        self.assertFalse(orm.is_significantly_negative(-0.9, orm.MIN_SAMPLE_SIZE - 1))

    def test_above_threshold_not_negative_enough(self):
        # r above the -0.5 threshold => not flagged regardless of significance.
        self.assertFalse(orm.is_significantly_negative(-0.4, 100))

    def test_perfect_negative_is_significant(self):
        # |r| >= 1.0 short-circuits the divide-by-zero t-test as significant.
        self.assertTrue(orm.is_significantly_negative(-1.0, 5))

    def test_strong_negative_large_n(self):
        # r=-0.99, n=10: t ≈ -19.8 >> t_crit(8)=2.306 => significant.
        self.assertTrue(orm.is_significantly_negative(-0.99, 10))

    def test_below_threshold_but_not_significant_small_n(self):
        # r=-0.6, n=4: meets the magnitude gate but t≈-1.06 < t_crit(2)=4.303.
        self.assertFalse(orm.is_significantly_negative(-0.6, 4))


class TestOutlineWordCount(unittest.TestCase):
    def test_dict_chapters(self):
        outline = {"chapters": {"ch1": {"word_count": 100}, "ch2": {"word_count": 200}}}
        self.assertEqual(orm._outline_word_count(outline), 300)

    def test_list_chapters(self):
        outline = {"chapters": [{"word_count": 100}, {"word_count": 200}]}
        self.assertEqual(orm._outline_word_count(outline), 300)

    def test_metadata_fallback_word_count(self):
        outline = {"chapters": {}, "metadata": {"word_count": 500}}
        self.assertEqual(orm._outline_word_count(outline), 500)

    def test_metadata_fallback_total_word_count(self):
        outline = {"chapters": [], "metadata": {"total_word_count": 700}}
        self.assertEqual(orm._outline_word_count(outline), 700)

    def test_nothing_known_is_zero(self):
        self.assertEqual(orm._outline_word_count({}), 0)

    def test_null_word_counts_coerce_to_zero(self):
        outline = {"chapters": [{"word_count": None}, {"word_count": 50}]}
        self.assertEqual(orm._outline_word_count(outline), 50)


class TestOnDiskReaders(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _write_work(self, mid, orphaned_setups, chapters):
        d = os.path.join(self.base, mid)
        os.makedirs(os.path.join(d, "integrity"))
        os.makedirs(os.path.join(d, "outline"))
        with open(os.path.join(d, "integrity", "analysis.json"), "w") as f:
            json.dump({"seed_audit": {"orphaned_setups": orphaned_setups}}, f)
        with open(os.path.join(d, "outline", "outline.json"), "w") as f:
            json.dump({"chapters": chapters}, f)

    def test_load_work_point_full(self):
        self._write_work("alpha", [{"id": 1}, {"id": 2}, {"id": 3}],
                         [{"word_count": 50_000}, {"word_count": 50_000}])
        pt = orm.load_work_point("alpha", base_dir=self.base)
        self.assertEqual(pt["word_count"], 100_000)
        self.assertEqual(pt["promise_orphans"], 3)
        self.assertAlmostEqual(pt["orphan_rate"], 3.0)  # 3 / 100k * 100k

    def test_load_work_point_missing_files(self):
        os.makedirs(os.path.join(self.base, "ghost"))  # no integrity/outline
        self.assertIsNone(orm.load_work_point("ghost", base_dir=self.base))

    def test_load_work_point_zero_words_is_none(self):
        self._write_work("empty", [{"id": 1}], [])  # no chapters, no metadata
        self.assertIsNone(orm.load_work_point("empty", base_dir=self.base))

    def test_collect_points_skips_incomplete_and_discovers_all(self):
        self._write_work("a", [{"x": 1}], [{"word_count": 10_000}])
        self._write_work("b", [], [{"word_count": 20_000}])
        os.makedirs(os.path.join(self.base, "incomplete"))
        pts = orm.collect_points(None, base_dir=self.base)  # discover-all
        self.assertEqual({p["manuscript_id"] for p in pts}, {"a", "b"})

    def test_collect_points_explicit_ids(self):
        self._write_work("a", [{"x": 1}], [{"word_count": 10_000}])
        self._write_work("b", [], [{"word_count": 20_000}])
        pts = orm.collect_points(["a"], base_dir=self.base)
        self.assertEqual([p["manuscript_id"] for p in pts], ["a"])


class TestEvaluate(unittest.TestCase):
    def _pt(self, mid, words, orphans):
        return {"manuscript_id": mid, "word_count": words,
                "promise_orphans": orphans,
                "orphan_rate": orphans / words * 100_000}

    def test_inverse_correlation_alerts(self):
        # Counts [5,8,9,8,5] over words [10k..50k] yield rates [50,40,30,20,10] —
        # perfectly linear-decreasing => r=-1.0, n=5 => significant => alert.
        pts = [self._pt("a", 10_000, 5), self._pt("b", 20_000, 8),
               self._pt("c", 30_000, 9), self._pt("d", 40_000, 8),
               self._pt("e", 50_000, 5)]
        result = orm.evaluate(pts)
        self.assertEqual(result["n"], 5)
        self.assertAlmostEqual(result["correlation"], -1.0)
        self.assertTrue(result["alert"])

    def test_flat_corpus_no_alert(self):
        # constant orphan_rate => zero variance in y => correlation None => no alert.
        pts = [self._pt("a", 10_000, 1), self._pt("b", 20_000, 2),
               self._pt("c", 30_000, 3), self._pt("d", 40_000, 4)]
        result = orm.evaluate(pts)
        self.assertIsNone(result["correlation"])
        self.assertFalse(result["alert"])


class TestMainCli(unittest.TestCase):
    def _run(self, points, argv):
        captured = {}

        def fake_collect(ids, base_dir=orm.MANUSCRIPTS_DIR):
            captured["ids"] = ids
            return points

        orig = orm.collect_points
        orm.collect_points = fake_collect
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = orm.main(argv)
        finally:
            orm.collect_points = orig
        return rc, buf.getvalue(), captured

    def _alerting_points(self):
        # Perfect negative linear correlation (r=-1.0) at n=5 => unambiguously alerts.
        words = [10_000, 20_000, 30_000, 40_000, 50_000]
        rates = [50.0, 40.0, 30.0, 20.0, 10.0]
        return [{"manuscript_id": f"w{i}", "word_count": w,
                 "promise_orphans": int(r), "orphan_rate": r}
                for i, (w, r) in enumerate(zip(words, rates))]

    def test_alert_exits_2(self):
        rc, out, _ = self._run(self._alerting_points(), [])
        self.assertEqual(rc, 2)
        self.assertIn("ALERT", out)

    def test_ok_exits_0(self):
        pts = [{"manuscript_id": "a", "word_count": 10_000,
                "promise_orphans": 1, "orphan_rate": 10.0}]
        rc, out, _ = self._run(pts, [])
        self.assertEqual(rc, 0)
        self.assertIn("OK", out)

    def test_json_flag_emits_parseable(self):
        rc, out, _ = self._run(self._alerting_points(), ["--json"])
        self.assertEqual(rc, 2)
        parsed = json.loads(out)
        self.assertTrue(parsed["alert"])
        self.assertEqual(parsed["n"], 5)

    def test_explicit_ids_passed_through(self):
        _, _, captured = self._run([], ["x1", "x2"])
        self.assertEqual(captured["ids"], ["x1", "x2"])

    def test_no_ids_passes_none(self):
        _, _, captured = self._run([], [])
        self.assertIsNone(captured["ids"])


if __name__ == "__main__":
    unittest.main()
