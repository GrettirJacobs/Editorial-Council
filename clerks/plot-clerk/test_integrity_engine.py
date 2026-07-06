#!/usr/bin/env python3
"""Regression tests for the plot-integrity seed audit (promise/texture split).

Covers the TICKET #7 fix:
  * red_herrings are routed out of the orphan count (134 -> 132 reconciliation)
  * the HEADLINE orphan figure counts ONLY narrative-promise types
    (chekhov_gun / setup_payoff); texture (foreshadowing / callback) goes to
    results['texture_setups']
  * the dead 'intentional' severity gate is replaced by a real promise-type gate
  * integration_engine._compact_seeds agrees with the audit headline
  * tools/orphan_rate_monitor.py fires on a negative orphan-rate correlation only

Stdlib only. Run:
    cd clerks/plot-clerk && python3 test_integrity_engine.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))

import integrity_engine
import integration_engine
import orphan_rate_monitor


def _seed(planted=None, paid=None, stype="foreshadowing", desc=""):
    return {"planted": planted, "paid": paid, "type": stype, "description": desc}


def _mixed_outline():
    """A tagged mix exercising every branch of audit_seeds."""
    return {
        "chapters": {},
        "seeds": {
            # promise-type planted-unpaid -> headline orphans
            "s_cg": _seed(planted="ch_02", stype="chekhov_gun", desc="loaded rifle on the wall"),
            "s_sp": _seed(planted="ch_03", stype="setup_payoff", desc="the unsigned letter"),
            # texture-type planted-unpaid -> texture_setups (NOT orphaned)
            "s_fs": _seed(planted="ch_01", stype="foreshadowing", desc="a storm is mentioned"),
            "s_cb": _seed(planted="ch_05", stype="callback", desc="echo of an earlier line"),
            # red_herring planted-unpaid -> red_herrings (NOT orphaned)
            "s_rh": _seed(planted="ch_04", stype="red_herring", desc="the suspicious butler"),
            # healthy planted+paid promises
            "s_ok1": _seed(planted="ch_01", paid="ch_10", stype="chekhov_gun", desc="paid gun"),
            "s_ok2": _seed(planted="ch_02", paid="ch_06", stype="setup_payoff", desc="paid letter"),
            # unearned payoff (paid without plant) -> unearned_payoffs
            "s_up": _seed(paid="ch_09", stype="setup_payoff", desc="resolution from nowhere"),
        },
    }


class TestAuditSeedsHeadlineSplit(unittest.TestCase):
    def setUp(self):
        self.results = integrity_engine.audit_seeds(_mixed_outline())

    def test_headline_orphans_are_promise_types_only(self):
        ids = {o["seed_id"] for o in self.results["orphaned_setups"]}
        self.assertEqual(ids, {"s_cg", "s_sp"})

    def test_texture_unpaid_routed_to_texture_setups_not_orphaned(self):
        texture_ids = {t["seed_id"] for t in self.results["texture_setups"]}
        self.assertEqual(texture_ids, {"s_fs", "s_cb"})
        orphan_ids = {o["seed_id"] for o in self.results["orphaned_setups"]}
        self.assertNotIn("s_fs", orphan_ids)
        self.assertNotIn("s_cb", orphan_ids)

    def test_red_herring_routed_to_red_herrings_not_orphaned(self):
        rh_ids = {r["seed_id"] for r in self.results["red_herrings"]}
        self.assertEqual(rh_ids, {"s_rh"})
        orphan_ids = {o["seed_id"] for o in self.results["orphaned_setups"]}
        self.assertNotIn("s_rh", orphan_ids)
        texture_ids = {t["seed_id"] for t in self.results["texture_setups"]}
        self.assertNotIn("s_rh", texture_ids)

    def test_texture_severity_is_minor(self):
        for t in self.results["texture_setups"]:
            self.assertEqual(t["severity"], "minor")

    def test_promise_severity_is_non_minor(self):
        for o in self.results["orphaned_setups"]:
            self.assertIn(o["severity"], ("moderate", "critical"))
            self.assertNotEqual(o["severity"], "minor")

    def test_chekhov_gun_is_critical_setup_payoff_is_moderate(self):
        sev = {o["seed_id"]: o["severity"] for o in self.results["orphaned_setups"]}
        self.assertEqual(sev["s_cg"], "critical")
        self.assertEqual(sev["s_sp"], "moderate")


class TestAuditSeedsStillFlagsRealDefects(unittest.TestCase):
    """COUNTER-ASSERTS: the fix must not blanket-suppress genuine integrity defects."""

    def setUp(self):
        self.results = integrity_engine.audit_seeds(_mixed_outline())

    def test_real_unpaid_chekhov_gun_still_orphaned_non_minor(self):
        orphans = {o["seed_id"]: o for o in self.results["orphaned_setups"]}
        self.assertIn("s_cg", orphans)
        self.assertNotEqual(orphans["s_cg"]["severity"], "minor")

    def test_real_unpaid_setup_payoff_still_orphaned(self):
        orphan_ids = {o["seed_id"] for o in self.results["orphaned_setups"]}
        self.assertIn("s_sp", orphan_ids)

    def test_paid_without_plant_still_unearned(self):
        unearned_ids = {u["seed_id"] for u in self.results["unearned_payoffs"]}
        self.assertIn("s_up", unearned_ids)

    def test_healthy_seeds_not_flagged(self):
        flagged = (
            {o["seed_id"] for o in self.results["orphaned_setups"]}
            | {t["seed_id"] for t in self.results["texture_setups"]}
            | {u["seed_id"] for u in self.results["unearned_payoffs"]}
        )
        self.assertNotIn("s_ok1", flagged)
        self.assertNotIn("s_ok2", flagged)
        self.assertEqual(self.results["healthy_seeds"], 2)

    def test_intentional_string_is_not_the_severity_gate(self):
        # The dead 'intentional' gate is gone: a seed typed 'intentional' is
        # out-of-vocab, so it must NOT be a critical orphan — it falls to texture.
        outline = {"chapters": {}, "seeds": {
            "s_int": _seed(planted="ch_01", stype="intentional", desc="legacy tag"),
        }}
        res = integrity_engine.audit_seeds(outline)
        self.assertEqual(len(res["orphaned_setups"]), 0)
        self.assertEqual({t["seed_id"] for t in res["texture_setups"]}, {"s_int"})


class TestCompactSeedsParity(unittest.TestCase):
    """integration_engine._compact_seeds must agree with the audit headline."""

    def test_compact_orphan_count_matches_audit_headline(self):
        outline = _mixed_outline()
        audit = integrity_engine.audit_seeds(outline)
        compact = integration_engine._compact_seeds(outline)
        self.assertEqual(compact["orphaned_setups"], len(audit["orphaned_setups"]))

    def test_compact_excludes_red_herring_and_texture(self):
        outline = _mixed_outline()
        compact = integration_engine._compact_seeds(outline)
        # only s_cg + s_sp -> 2
        self.assertEqual(compact["orphaned_setups"], 2)


class TestOrphanRateMonitorTripwire(unittest.TestCase):
    def test_pearson_matches_known_value(self):
        # perfectly negative
        r = orphan_rate_monitor.pearson([1, 2, 3, 4], [4, 3, 2, 1])
        self.assertAlmostEqual(r, -1.0, places=6)
        # perfectly positive
        r = orphan_rate_monitor.pearson([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(r, 1.0, places=6)

    def test_negative_corpus_alerts(self):
        # Deliberately strong inverse trend: as word_count rises, orphan_rate
        # falls in a near-linear slope — the extraction-noise signature.
        points = [
            {"manuscript_id": "a", "word_count": 50_000, "promise_orphans": 30, "orphan_rate": 60.0},
            {"manuscript_id": "b", "word_count": 150_000, "promise_orphans": 75, "orphan_rate": 50.0},
            {"manuscript_id": "c", "word_count": 300_000, "promise_orphans": 120, "orphan_rate": 40.0},
            {"manuscript_id": "d", "word_count": 450_000, "promise_orphans": 135, "orphan_rate": 30.0},
            {"manuscript_id": "e", "word_count": 600_000, "promise_orphans": 120, "orphan_rate": 20.0},
            {"manuscript_id": "f", "word_count": 800_000, "promise_orphans": 64, "orphan_rate": 8.0},
        ]
        result = orphan_rate_monitor.evaluate(points)
        self.assertLess(result["correlation"], orphan_rate_monitor.CORR_ALERT_THRESHOLD)
        self.assertTrue(result["alert"])

    def test_flat_corpus_no_alert(self):
        # Same orphan_rate regardless of length -> no correlation, no alert.
        points = [
            {"manuscript_id": m, "word_count": w, "promise_orphans": 5,
             "orphan_rate": 5.0}
            for m, w in [("a", 50_000), ("b", 120_000), ("c", 250_000),
                         ("d", 500_000), ("e", 900_000)]
        ]
        result = orphan_rate_monitor.evaluate(points)
        self.assertIsNone(result["correlation"])  # zero variance in rate
        self.assertFalse(result["alert"])

    def test_positive_corpus_no_alert(self):
        # Orphan_rate RISES with length -> positive correlation, must not alert.
        points = [
            {"manuscript_id": m, "word_count": w, "promise_orphans": int(w / 1000),
             "orphan_rate": w / 1000 / w * 100_000}
            for m, w in [("a", 50_000), ("b", 120_000), ("c", 250_000),
                         ("d", 500_000), ("e", 900_000)]
        ]
        # Force a clean positive slope.
        points = [
            {"manuscript_id": "a", "word_count": 50_000, "promise_orphans": 2, "orphan_rate": 4.0},
            {"manuscript_id": "b", "word_count": 120_000, "promise_orphans": 12, "orphan_rate": 10.0},
            {"manuscript_id": "c", "word_count": 250_000, "promise_orphans": 50, "orphan_rate": 20.0},
            {"manuscript_id": "d", "word_count": 500_000, "promise_orphans": 150, "orphan_rate": 30.0},
            {"manuscript_id": "e", "word_count": 900_000, "promise_orphans": 360, "orphan_rate": 40.0},
        ]
        result = orphan_rate_monitor.evaluate(points)
        self.assertGreater(result["correlation"], 0)
        self.assertFalse(result["alert"])

    def test_small_negative_corpus_below_min_sample_no_alert(self):
        # Negative slope but too few works -> not significant, no alert.
        points = [
            {"manuscript_id": "a", "word_count": 50_000, "promise_orphans": 40, "orphan_rate": 80.0},
            {"manuscript_id": "b", "word_count": 800_000, "promise_orphans": 40, "orphan_rate": 5.0},
        ]
        result = orphan_rate_monitor.evaluate(points)
        self.assertFalse(result["alert"])

    def test_weak_negative_above_threshold_no_alert(self):
        # Mildly negative (above the -0.5 magnitude threshold) -> no alert.
        points = [
            {"manuscript_id": "a", "word_count": 50_000, "promise_orphans": 5, "orphan_rate": 10.0},
            {"manuscript_id": "b", "word_count": 120_000, "promise_orphans": 14, "orphan_rate": 12.0},
            {"manuscript_id": "c", "word_count": 250_000, "promise_orphans": 22, "orphan_rate": 9.0},
            {"manuscript_id": "d", "word_count": 500_000, "promise_orphans": 55, "orphan_rate": 11.0},
            {"manuscript_id": "e", "word_count": 900_000, "promise_orphans": 81, "orphan_rate": 9.0},
        ]
        result = orphan_rate_monitor.evaluate(points)
        self.assertGreater(result["correlation"], orphan_rate_monitor.CORR_ALERT_THRESHOLD)
        self.assertFalse(result["alert"])


class TestWindowedCausality(unittest.TestCase):
    """ (Gemini-audit plot_12scene → A11): validate_causality must window
    over ALL pivotal scenes, not just the first 12 in document order, so long
    works get exhaustive late-act causality coverage and scenes_analyzed is
    honest. call_llm is stubbed — no network, deterministic."""

    def setUp(self):
        import re as _re
        import json as _json
        self._orig = integrity_engine.call_llm
        self.calls = []

        def _stub(prompt, max_tokens=None):
            self.calls.append(prompt)
            ids = _re.findall(r"\[(s_\d+)\]", prompt)
            # mark a coincidental+late assessment only in the window holding the
            # LAST scene, to prove late-act coverage reaches the detector.
            late = "s_29" in ids
            assessment = {
                "scene_id": ids[0] if ids else "?",
                "causal_status": "coincidental" if late else "earned",
                "position_in_manuscript": "late" if late else "early",
            }
            return _json.dumps({
                "causal_assessments": [assessment],
                "information_asymmetry_violations": [],
                "summary": f"window-{len(self.calls)}",
            })

        integrity_engine.call_llm = _stub

    def tearDown(self):
        integrity_engine.call_llm = self._orig
        os.environ.pop("CAUSALITY_MAX_WINDOWS", None)

    def _outline(self, n):
        # n high-tension scenes → all pivotal, in document order s_00..s_(n-1)
        return {"scenes": {
            f"s_{i:02d}": {"chapter": i, "tension": "climax",
                           "summary": f"scene {i}", "characters_present": []}
            for i in range(n)}}

    def test_all_pivotal_scenes_windowed_not_just_first_12(self):
        res = integrity_engine.validate_causality(self._outline(30))
        # 30 pivotal scenes / window 12 → 3 windows (3 LLM calls)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(res["causality_windows"], 3)
        # the LATE scene was actually sent (the old [:12] slice never reached it)
        self.assertTrue(any("s_29" in p for p in self.calls))
        # assessments merged across all windows
        self.assertEqual(len(res["causal_assessments"]), 3)
        # the late coincidence from the final window is captured
        self.assertEqual(len(res["late_plot_coincidences"]), 1)

    def test_scenes_analyzed_is_honest(self):
        res = integrity_engine.validate_causality(self._outline(30))
        # honest count = all 30 sent, not the old over-reported / under-sent value
        self.assertEqual(res["scenes_analyzed"], 30)
        self.assertEqual(res["pivotal_scenes"], 30)

    def test_max_windows_truncation_is_bounded_and_logged(self):
        os.environ["CAUSALITY_MAX_WINDOWS"] = "1"
        res = integrity_engine.validate_causality(self._outline(30))
        self.assertEqual(len(self.calls), 1)           # only 1 window analyzed
        self.assertEqual(res["scenes_analyzed"], 12)
        self.assertEqual(res["causality_windows_truncated"], 2)

    def test_short_work_single_window(self):
        res = integrity_engine.validate_causality(self._outline(5))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(res["scenes_analyzed"], 5)
        self.assertNotIn("causality_windows_truncated", res)

    def test_malformed_max_windows_falls_back_to_unlimited(self):
        # the cost safety-valve must never become a crash footgun
        os.environ["CAUSALITY_MAX_WINDOWS"] = "abc"
        res = integrity_engine.validate_causality(self._outline(30))
        self.assertEqual(len(self.calls), 3)           # treated as unlimited
        self.assertEqual(res["scenes_analyzed"], 30)
        self.assertNotIn("causality_windows_truncated", res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
