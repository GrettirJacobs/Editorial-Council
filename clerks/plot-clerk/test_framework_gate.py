#!/usr/bin/env python3
"""Framework label-deletion gate — deterministic post-process on detection.json.

The detect prompt asks the LLM to return primary="none — resists template
structure" for non-template works, default to low confidence, and avoid
anachronistic modern screenwriting labels — but the LLM ignores its own
instructions. Live defects this gate repairs:
  - My Ántonia / Moby-Dick: primary="none"(high) WITH Hero's-Journey / Truby
    secondaries (a primary that contradicts its own secondaries).
  - Dorian Gray (1890 Gothic, era 19): a Dan-Harmon Story-Circle secondary.

These are $0 deterministic tests (no LLM, no Neo4j). plot_clerk pulls neo4j at
module load → run under the plot venv:
    venv/bin/python -m pytest test_framework_gate.py -q
On a deps-light interpreter the import fails and the suite SKIPS rather than
erroring (mirrors test_narrative_structure_plot.py's guard).
"""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

try:  # plot_clerk imports neo4j at module load
    import plot_clerk as pl
    _HAVE_PL = True
except Exception as _e:  # pragma: no cover - deps-light interpreter
    _HAVE_PL = False
    _IMPORT_ERR = _e


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class _EraPatchBase(unittest.TestCase):
    """Saves/restores the real _work_era_century so monkeypatching one test never
    leaks into another (esp. the live-registry test)."""

    def setUp(self):
        self._orig_era = pl._work_era_century

    def tearDown(self):
        pl._work_era_century = self._orig_era

    def _patch_era(self, era):
        pl._work_era_century = lambda mid: era


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestNonePrimarySuppressesSecondaries(_EraPatchBase):
    """Rule (1): primary='none — resists template' demotes ALL secondaries."""

    def test_none_primary_demotes_secondaries(self):
        self._patch_era(20)  # My Ántonia is 20thC — proves rule (1) is era-independent
        parsed = {
            "primary_framework": {"name": "none — resists template structure",
                                  "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Hero's Journey", "confidence": "low"},
                {"name": "Truby's 22 Building Blocks", "confidence": "low"},
            ],
        }
        out = pl._apply_framework_gate(parsed, "my_antonia")
        for sec in out["secondary_frameworks"]:
            self.assertEqual(sec["confidence"], "not applicable")
            self.assertIn("contradicts", sec["gate_note"])
        # primary itself is untouched.
        self.assertEqual(out["primary_framework"]["confidence"], "high")

    def test_loose_none_variants_match(self):
        self._patch_era(None)
        for name in ("none", "None", "no template", "resists template (per thread)"):
            parsed = {
                "primary_framework": {"name": name, "confidence": "high"},
                "secondary_frameworks": [{"name": "Three-Act Structure",
                                          "confidence": "moderate"}],
            }
            out = pl._apply_framework_gate(parsed, "x")
            self.assertEqual(out["secondary_frameworks"][0]["confidence"],
                             "not applicable", msg=f"variant: {name!r}")


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestModernTemplateDemotedPre20thC(_EraPatchBase):
    """Rule (2): a modern screenwriting template is anachronistic pre-1900."""

    def test_modern_template_demoted_on_19thc_work(self):
        self._patch_era(19)  # Dorian Gray = 1890, era 19
        parsed = {
            "primary_framework": {"name": "Hero's Journey (Campbell/Vogler)",
                                  "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Three-Act Structure", "confidence": "high"},
                {"name": "Dan Harmon's Story Circle", "confidence": "moderate"},
            ],
        }
        out = pl._apply_framework_gate(parsed, "dorian_gray")
        secs = {s["name"]: s for s in out["secondary_frameworks"]}
        # Modern template demoted; classical Three-Act preserved.
        self.assertEqual(secs["Dan Harmon's Story Circle"]["confidence"],
                         "not applicable")
        self.assertIn("anachronistic", secs["Dan Harmon's Story Circle"]["gate_note"])
        self.assertEqual(secs["Three-Act Structure"]["confidence"], "high")
        # A legitimate (non-none) primary is left intact.
        self.assertEqual(out["primary_framework"]["confidence"], "high")

    def test_save_the_cat_and_truby_caught(self):
        self._patch_era(19)
        parsed = {
            "primary_framework": {"name": "Freytag's Pyramid", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Save the Cat Beat Sheet", "confidence": "moderate"},
                {"name": "Truby's 22 Building Blocks (modern)", "confidence": "low"},
            ],
        }
        out = pl._apply_framework_gate(parsed, "x")
        for sec in out["secondary_frameworks"]:
            self.assertEqual(sec["confidence"], "not applicable")


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestLegitimateFrameworkPreserved(_EraPatchBase):
    """Counter-asserts: the gate does NOT over-fire."""

    def test_modern_template_kept_on_modern_work(self):
        # call_of_the_wild is 20thC; a Story-Circle reading is era-legitimate.
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Hero's Journey", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Dan Harmon's Story Circle", "confidence": "moderate"},
                {"name": "Three-Act Structure", "confidence": "high"},
            ],
        }
        out = pl._apply_framework_gate(parsed, "cotw")
        for sec in out["secondary_frameworks"]:
            self.assertNotEqual(sec["confidence"], "not applicable")
            self.assertNotIn("gate_note", sec)

    def test_classical_framework_kept_pre20thc(self):
        # Pre-1900 classical structures are NOT anachronisms — not demoted.
        self._patch_era(19)
        parsed = {
            "primary_framework": {"name": "Three-Act Structure", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Hero's Journey (Campbell/Vogler)", "confidence": "high"},
                {"name": "Freytag's Pyramid (classical)", "confidence": "moderate"},
                {"name": "Kishōtenketsu", "confidence": "low"},
            ],
        }
        out = pl._apply_framework_gate(parsed, "jane_eyre")
        for sec in out["secondary_frameworks"]:
            self.assertNotEqual(sec["confidence"], "not applicable")

    def test_no_demotion_when_era_unavailable(self):
        # Rule (2) needs an era; absent it, a non-none primary leaves modern
        # templates UNCHANGED (conservative — rule (1) only).
        self._patch_era(None)
        parsed = {
            "primary_framework": {"name": "Hero's Journey", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Save the Cat Beat Sheet", "confidence": "moderate"},
            ],
        }
        out = pl._apply_framework_gate(parsed, "unknown_slug")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "moderate")

    def test_missing_secondaries_is_graceful_noop(self):
        self._patch_era(19)
        parsed = {"primary_framework": {"name": "none", "confidence": "high"}}
        out = pl._apply_framework_gate(parsed, "x")
        self.assertNotIn("secondary_frameworks", out)


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestTragedyDemotesAscentSecondaries(_EraPatchBase):
    """Rule (3): a HIGH-confidence Tragedy archetype demotes ascent/return-shaped
    SECONDARY frameworks — the crime_and_punishment / martin_eden case the render-side
    guards miss (they fire only on a redemptive PRIMARY)."""

    def test_high_tragedy_demotes_hero_journey_secondary(self):
        self._patch_era(19)  # era-independent; pre-1900 to prove it is not rule (2)
        parsed = {
            "primary_framework": {"name": "Freytag's Pyramid", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Hero's Journey (Campbell/Vogler)", "confidence": "moderate"},
                {"name": "Three-Act Structure", "confidence": "high"},
            ],
            "archetypes": [{"name": "Tragedy", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "crime_and_punishment")
        secs = {s["name"]: s for s in out["secondary_frameworks"]}
        self.assertEqual(secs["Hero's Journey (Campbell/Vogler)"]["confidence"],
                         "not applicable")
        self.assertIn("Tragedy", secs["Hero's Journey (Campbell/Vogler)"]["gate_note"])
        # a non-ascent classical secondary is preserved.
        self.assertEqual(secs["Three-Act Structure"]["confidence"], "high")
        # the primary is untouched.
        self.assertEqual(out["primary_framework"]["confidence"], "high")

    def test_high_tragedy_demotes_rags_to_riches(self):
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Three-Act Structure", "confidence": "high"},
            "secondary_frameworks": [{"name": "Rags to Riches", "confidence": "moderate"}],
            "archetypes": [{"name": "Tragedy (terminal descent)", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "martin_eden")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "not applicable")

    def test_icarus_archetype_demotes_ascent(self):
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Freytag's Pyramid", "confidence": "high"},
            "secondary_frameworks": [{"name": "Monomyth", "confidence": "low"}],
            "archetypes": [{"name": "Icarus", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "x")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "not applicable")


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestTragedyGateDoesNotOverfire(_EraPatchBase):
    """Counter-asserts for rule (3): it must NOT over-fire."""

    def test_moderate_tragedy_keeps_ascent(self):
        # Gated on 'high' — a moderate/low Tragedy reading never demotes.
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Three-Act Structure", "confidence": "high"},
            "secondary_frameworks": [{"name": "Hero's Journey", "confidence": "high"}],
            "archetypes": [{"name": "Tragedy", "confidence": "moderate"}],
        }
        out = pl._apply_framework_gate(parsed, "x")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "high")
        self.assertNotIn("gate_note", out["secondary_frameworks"][0])

    def test_no_tragedy_keeps_hero_journey(self):
        # call_of_the_wild: a legitimate Hero's Journey with no Tragedy archetype.
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Hero's Journey", "confidence": "high"},
            "secondary_frameworks": [{"name": "Story Circle", "confidence": "moderate"}],
            "archetypes": [{"name": "Overcoming the Monster", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "cotw")
        self.assertNotEqual(out["secondary_frameworks"][0]["confidence"], "not applicable")

    def test_high_tragedy_keeps_non_ascent_secondary(self):
        # Only ascent/return structures are incompatible; Freytag/Three-Act stay.
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Hero's Journey", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Freytag's Pyramid", "confidence": "moderate"},
                {"name": "Three-Act Structure", "confidence": "high"},
            ],
            "archetypes": [{"name": "Tragedy", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "x")
        for sec in out["secondary_frameworks"]:
            self.assertNotEqual(sec["confidence"], "not applicable")

    def test_inverted_tragedy_keeps_ascent(self):
        # An 'inverted' tragedy is an ASCENT shape — its rags-to-riches / monomyth
        # secondaries are coherent and must NOT be demoted (mirrors the render guards'
        # self-consistency escape).
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Three-Act Structure", "confidence": "high"},
            "secondary_frameworks": [{"name": "Rags to Riches", "confidence": "high"}],
            "archetypes": [{"name": "Tragedy (Inverted)", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "x")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "high")

    def test_inverted_ascent_secondary_kept(self):
        # An explicitly 'inverted' Hero's Journey secondary is itself a descent —
        # coherent with the tragedy, must NOT be demoted (the LLM emits '— inverted').
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "Freytag's Pyramid", "confidence": "high"},
            "secondary_frameworks": [
                {"name": "Hero's Journey (Campbell/Vogler) — inverted",
                 "confidence": "moderate"},
            ],
            "archetypes": [{"name": "Tragedy", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "x")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "moderate")

    def test_rule3_does_not_break_none_primary(self):
        # When primary is 'none', rule (1) still demotes everything — confirm no
        # interaction breakage when a Tragedy archetype is also present.
        self._patch_era(20)
        parsed = {
            "primary_framework": {"name": "none — resists template structure",
                                  "confidence": "high"},
            "secondary_frameworks": [{"name": "Hero's Journey", "confidence": "low"}],
            "archetypes": [{"name": "Tragedy", "confidence": "high"}],
        }
        out = pl._apply_framework_gate(parsed, "x")
        self.assertEqual(out["secondary_frameworks"][0]["confidence"], "not applicable")
        self.assertIn("contradicts", out["secondary_frameworks"][0]["gate_note"])


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestEraLookupFromLiveRegistry(unittest.TestCase):
    """The era source is the real corpus registry, keyed by slug == manuscript_id."""

    def test_live_eras(self):
        # These are the three diagnosed works; eras come from the on-disk registry.
        self.assertEqual(pl._work_era_century("dorian_gray"), 19)
        self.assertEqual(
            pl._work_era_century("OC_novel_melville_moby_dick_or_the_whale"), 19)
        self.assertEqual(
            pl._work_era_century("OC_novel_cather_my_antonia"), 20)

    def test_unknown_slug_returns_none(self):
        self.assertIsNone(pl._work_era_century("does_not_exist_xyz"))


if __name__ == "__main__":
    if not _HAVE_PL:
        print(f"SKIP: plot_clerk import unavailable ({_IMPORT_ERR})")
    unittest.main(verbosity=2)
