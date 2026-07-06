#!/usr/bin/env python3
"""TICKET #8 — era/provenance awareness in the style-guide clerk.

The clerk used to apply modern show-don't-tell/repetition norms to PERIOD
(public-domain / pre-modern) prose: 'suddenly'/'began to'/'as if'/filtering
verbs + aphoristic tell were framed as craft lapses. These tests pin the
deterministic period path:
  - summarize_vale_findings splits period-signature rules under a DESCRIPTIVE
    header when is_period (corrective for non-period rules / non-period works);
  - compile_style_profile routes assessment=="period-signature" into trade_offs
    WITHOUT swallowing genuine concerns;
  - _period_signal reuses the LOCAL PD classification (OC_*->PD, IC_*->IC);
  - the extraction prompt carries the period-signature + aphorism/retrospective
    carve-out (and still asks for mostly-show on dramatized scene).

Stdlib, hermetic — NO LLM, NO network. Mirrors test_provenance_style.py's shim.

Run: python3 test_period_signature_style.py   (from clerks/style-guide-clerk/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

import style_guide_clerk as S  # noqa: E402


def _vale(check: str, line: int, match: str) -> dict:
    return {"Check": check, "Line": line, "Match": match}


class TestSummarizeValePeriodSplit(unittest.TestCase):
    """Period-signature rules become descriptive; everything else corrective."""

    PERIOD_FINDINGS = [
        _vale("FictionCraft.Suddenly", 5, "suddenly"),
        _vale("FictionCraft.BeganStarted", 6, "began to"),
        _vale("FictionCraft.AsIfConstructions", 7, "as if"),
    ]
    DESCRIPTIVE_HEADER = "PERIOD-SIGNATURE CONSTRUCTIONS"
    CORRECTIVE_HEADER = "VALE CRAFT FINDINGS:"

    def test_period_findings_render_descriptive_not_corrective(self):
        out = S.summarize_vale_findings(self.PERIOD_FINDINGS, is_period=True)
        # The three period-signature rules sit under the DESCRIPTIVE header.
        self.assertIn(self.DESCRIPTIVE_HEADER, out)
        self.assertIn("Suddenly (1)", out)
        self.assertIn("BeganStarted (1)", out)
        self.assertIn("AsIfConstructions (1)", out)
        # Counts preserved.
        self.assertIn('L5: "suddenly"', out)
        # No corrective header at all when every rule is period-signature.
        self.assertNotIn(self.CORRECTIVE_HEADER, out)

    def test_counter_is_period_false_keeps_legacy_corrective_framing(self):
        out = S.summarize_vale_findings(self.PERIOD_FINDINGS, is_period=False)
        # The SAME findings stay under the corrective header (legacy behavior).
        self.assertIn(self.CORRECTIVE_HEADER, out)
        self.assertNotIn(self.DESCRIPTIVE_HEADER, out)
        self.assertIn("Suddenly (1)", out)

    def test_counter_non_period_rule_stays_corrective_even_when_period(self):
        # AdverbAttribution is a genuine modern-or-period craft note; it must NOT
        # be demoted to descriptive just because the work is period.
        findings = self.PERIOD_FINDINGS + [
            _vale("FictionCraft.AdverbAttribution", 8, "said loudly")]
        out = S.summarize_vale_findings(findings, is_period=True)
        self.assertIn(self.CORRECTIVE_HEADER, out)
        self.assertIn(self.DESCRIPTIVE_HEADER, out)
        # AdverbAttribution appears in the corrective block, not the descriptive.
        corrective_block = out.split(self.DESCRIPTIVE_HEADER, 1)[0]
        self.assertIn("AdverbAttribution (1)", corrective_block)
        self.assertNotIn("AdverbAttribution", out.split(self.DESCRIPTIVE_HEADER, 1)[1])

    def test_default_is_period_false(self):
        # Back-compat: the new kwarg defaults off -> legacy single-header output.
        out = S.summarize_vale_findings(self.PERIOD_FINDINGS)
        self.assertIn(self.CORRECTIVE_HEADER, out)
        self.assertNotIn(self.DESCRIPTIVE_HEADER, out)


class TestCompileProfileTradeOffs(unittest.TestCase):
    """period-signature -> trade_offs; concern -> craft_concerns (not swallowed)."""

    def _per_chapter(self):
        return [{
            "craft_patterns": {},
            "style_decisions": [],
            "deliberate_choices": [
                {"pattern": "habitual 'suddenly'", "assessment": "period-signature",
                 "reason": "period-typical pacing marker, descriptive frequency"},
                {"pattern": "head-hopping POV breaks", "assessment": "concern",
                 "reason": "unintentional psychic-distance whiplash mid-scene"},
                {"pattern": "British spelling throughout", "assessment": "deliberate",
                 "reason": "consistent authorial voice choice"},
            ],
        }]

    def test_routes_each_assessment_to_its_bucket(self):
        profile = S.compile_style_profile(self._per_chapter())
        self.assertIn("trade_offs", profile)
        self.assertEqual(len(profile["trade_offs"]), 1)
        self.assertEqual(profile["trade_offs"][0]["pattern"], "habitual 'suddenly'")
        self.assertEqual(len(profile["deliberate_choices"]), 1)
        self.assertEqual(profile["deliberate_choices"][0]["pattern"],
                         "British spelling throughout")

    def test_counter_genuine_concern_still_lands_in_craft_concerns(self):
        # The carve-out must NOT blanket-suppress real concerns into trade_offs.
        profile = S.compile_style_profile(self._per_chapter())
        self.assertEqual(len(profile["craft_concerns"]), 1)
        self.assertEqual(profile["craft_concerns"][0]["pattern"],
                         "head-hopping POV breaks")
        # And the concern is NOT in trade_offs.
        self.assertNotIn("head-hopping POV breaks",
                         [c.get("pattern") for c in profile["trade_offs"]])

    def test_trade_offs_initialized_even_when_empty(self):
        profile = S.compile_style_profile([{"deliberate_choices": [
            {"pattern": "x", "assessment": "concern", "reason": "y"}]}])
        self.assertEqual(profile["trade_offs"], [])

    def test_render_emits_period_section(self):
        profile = S.compile_style_profile(self._per_chapter())
        md = S.render_style_guide(profile, {})
        self.assertIn("## Period-Signature Trade-offs (descriptive frequency, not defects)",
                      md)
        self.assertIn("habitual 'suddenly'", md)


class TestPeriodSignal(unittest.TestCase):
    """_period_signal reuses the LOCAL PD classification (name-is-address)."""

    def test_oc_prefix_is_period_pd(self):
        sig = S._period_signal("OC_novel_test_foo")
        self.assertTrue(sig["is_period"])
        self.assertEqual(sig["rights_tier"], "PD")

    def test_ic_prefix_is_not_period(self):
        sig = S._period_signal("IC_novel_test_bar")
        self.assertFalse(sig["is_period"])
        self.assertEqual(sig["rights_tier"], "IC")

    def test_unknown_fails_closed_to_ic(self):
        sig = S._period_signal("zzz_unregistered_unknown_work_9173")
        self.assertFalse(sig["is_period"])
        self.assertEqual(sig["rights_tier"], "IC")

    def test_era_century_key_present_and_int_or_none(self):
        sig = S._period_signal("OC_novel_test_foo")
        self.assertIn("era_century", sig)
        self.assertTrue(sig["era_century"] is None
                        or isinstance(sig["era_century"], int))


class TestPromptContract(unittest.TestCase):
    """The prompt carries the period-signature + aphorism/retrospective carve-out."""

    @classmethod
    def setUpClass(cls):
        cls.prompt = (Path(__file__).resolve().parent
                      / "extraction_prompt.txt").read_text()

    def test_period_signature_assessment_value_present(self):
        self.assertIn("period-signature", self.prompt)

    def test_aphorism_retrospective_rule_present(self):
        self.assertIn("aphoristic", self.prompt.lower())
        self.assertIn("retrospective", self.prompt.lower())

    def test_all_tell_is_mostly_tell_string_present(self):
        # The exact carve-out spec string.
        self.assertIn(
            "A passage that is ALL retrospective/confessional tell is "
            "mostly-tell, never balanced/mostly-show",
            self.prompt)

    def test_counter_still_instructs_mostly_show_for_dramatized_scene(self):
        # The carve-out must not delete the legitimate mostly-show guidance.
        self.assertIn("mostly-show", self.prompt)
        # Specifically the dramatized-scene path is still reserved for mostly-show.
        self.assertIn("dramatized scene", self.prompt)


class TestStyleGuideContractTradeOffs(unittest.TestCase):
    """The StyleGuide contract accepts trade_offs additively (no floor change)."""

    def test_trade_offs_field_accepted(self):
        from contracts import StyleGuide
        sg = StyleGuide(
            manuscript_voice="plain",
            settled_decisions=[{"pattern": "x"}],
            trade_offs=[{"pattern": "habitual 'suddenly'",
                         "assessment": "period-signature"}],
        )
        self.assertEqual(len(sg.trade_offs), 1)

    def test_floor_unchanged_requires_settled_decisions(self):
        from contracts import StyleGuide
        # trade_offs does not relax the existing >=1 settled_decisions floor.
        issues = StyleGuide.floor_issues({"settled_decisions": [], "trade_offs": []})
        self.assertTrue(issues)


if __name__ == "__main__":
    unittest.main(verbosity=2)
