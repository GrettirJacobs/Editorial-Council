#!/usr/bin/env python3
"""Hermetic tests for the render fixes (Build C, Diffs 1-4).

Covers the three importable helpers that carry the subtle render logic:
  * ``_pov_pole`` / ``_reconcile_pov``  — Diff 1+3 (POV pole reconcile, B3)
  * ``_primary_resists_template``       — Diff 2 (resist-primary secondary relabel, S2)
  * ``_framework_coherence_flag``       — Diff 4 (journey-descent broaden)

The drama POV/tense suppression (the inline render-loop branch in generate_brief)
is covered corpus-wide by the read-side gate ``tools/brief_render_validator.py
--all --deep --strict`` (the way_of_the_world brief goes CLEAN on re-render), so it
is not re-asserted hermetically here. Stdlib-only. Run:  python3 test_briefing_render_fixes.py
"""
import unittest

import briefing_clerk as bc


class TestPovPole(unittest.TestCase):
    def test_decided_poles(self):
        self.assertEqual(bc._pov_pole("first-person"), "first")
        self.assertEqual(bc._pov_pole("third-limited"), "third")

    def test_indeterminate(self):
        self.assertIsNone(bc._pov_pole("third then first"))  # both poles → None
        self.assertIsNone(bc._pov_pole(""))
        self.assertIsNone(bc._pov_pole("omniscient"))


class TestReconcilePov(unittest.TestCase):
    def test_override_when_strong(self):
        # decided opposite pole, no shifts, >=60% majority → OVERRIDE (corrected)
        out = bc._reconcile_pov(
            "third-limited",
            {"dominant": "first", "shifts": False, "distribution": {"first": 18}})
        self.assertIn("first-person (corrected", out)

    def test_annotate_when_shifts(self):
        # frankenstein-like: genuine POV shift → ANNOTATE, never silently overridden
        out = bc._reconcile_pov(
            "third-limited",
            {"dominant": "first", "shifts": True, "distribution": {"first": 18}})
        self.assertIn("first-person", out)
        self.assertIn("verify", out)
        self.assertNotIn("corrected", out)

    def test_annotate_when_below_majority(self):
        # decided opposite pole but <60% majority → ANNOTATE, not override
        out = bc._reconcile_pov(
            "third-limited",
            {"dominant": "first", "shifts": False, "distribution": {"first": 5, "third": 10}})
        self.assertIn("verify", out)
        self.assertNotIn("corrected", out)

    def test_agree_unchanged(self):
        out = bc._reconcile_pov(
            "third-limited",
            {"dominant": "third", "shifts": False, "distribution": {"third": 18}})
        self.assertEqual(out, "third-limited")

    def test_indeterminate_llm_pole_unchanged(self):
        out = bc._reconcile_pov(
            "mixed", {"dominant": "first", "shifts": False, "distribution": {"first": 18}})
        self.assertEqual(out, "mixed")

    def test_absent_or_unknown_narration_unchanged(self):
        self.assertEqual(bc._reconcile_pov("third-limited", None), "third-limited")
        self.assertEqual(bc._reconcile_pov("third-limited", {"dominant": "unknown"}), "third-limited")
        self.assertEqual(bc._reconcile_pov("third-limited", {}), "third-limited")


class TestPrimaryResistsTemplate(unittest.TestCase):
    def test_true_cases(self):
        self.assertTrue(bc._primary_resists_template({"name": "none — resists template structure"}))
        self.assertTrue(bc._primary_resists_template({"name": "Resists a single template"}))

    def test_false_cases(self):
        self.assertFalse(bc._primary_resists_template({"name": "Hero's Journey"}))
        self.assertFalse(bc._primary_resists_template({"name": ""}))
        self.assertFalse(bc._primary_resists_template({}))


class TestFrameworkCoherenceFlag(unittest.TestCase):
    def _redemptive(self, shape, desc, archetypes=None):
        return {
            "primary_framework": {"name": "Hero's Journey", "confidence": "high"},
            "emotional_arc": {"shape": shape, "description": desc},
            "archetypes": archetypes or [],
        }

    def test_dorian_gray_like_destruction_final_sentence(self):
        # redemptive HIGH + recovery shape + destruction final sentence, NO tragedy
        # archetype → branch (b) fires (the case the HIGH-conf-only guard missed).
        pd = self._redemptive(
            "Man in Hole",
            "He rises in society and gains everything he desires. "
            "In the end he is destroyed, dying in ruin.")
        flag = bc._framework_coherence_flag(pd)
        self.assertIsNotNone(flag)
        self.assertIn("mis-register", flag)

    def test_frankenstein_like_moderate_tragedy_archetype(self):
        # redemptive HIGH + recovery shape + Tragedy archetype at MODERATE confidence
        # → branch (a) fires (any-confidence tragedy archetype), even though the arc
        # text contains a recovery word.
        pd = self._redemptive(
            "Rags to Riches",
            "A hopeful ascent toward knowledge.",
            archetypes=[{"name": "Tragedy", "confidence": "moderate"}])
        self.assertIsNotNone(bc._framework_coherence_flag(pd))

    def test_tragic_shape_escapes(self):
        # producer already labelled the arc a tragedy → self-consistent → NOT flagged
        pd = self._redemptive(
            "Tragedy", "A doomed descent.",
            archetypes=[{"name": "Tragedy", "confidence": "high"}])
        self.assertIsNone(bc._framework_coherence_flag(pd))

    def test_happy_ending_no_flag(self):
        # redemptive HIGH + recovery shape + recovery final sentence, no tragedy → clean
        pd = self._redemptive(
            "Rags to Riches",
            "She struggles but ultimately triumphs and finds peace.")
        self.assertIsNone(bc._framework_coherence_flag(pd))

    def test_low_confidence_primary_no_flag(self):
        pd = self._redemptive("Man in Hole", "He is destroyed in ruin.")
        pd["primary_framework"]["confidence"] = "moderate"
        self.assertIsNone(bc._framework_coherence_flag(pd))

    def test_non_redemptive_primary_no_flag(self):
        pd = self._redemptive("Man in Hole", "He is destroyed in ruin.")
        pd["primary_framework"]["name"] = "Tragedy"
        self.assertIsNone(bc._framework_coherence_flag(pd))

    def test_non_dict_input(self):
        self.assertIsNone(bc._framework_coherence_flag(None))
        self.assertIsNone(bc._framework_coherence_flag("not a dict"))


if __name__ == "__main__":
    unittest.main()
