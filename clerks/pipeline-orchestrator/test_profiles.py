"""A11 Inc-1 — tests for the (form & scale) profile router (profiles.py).

Pins the MECHANISM (selection + the novel==full invariant + the subset/required
invariants), NOT the provisional thresholds/memberships — those are REPORT_4
§5/§6 tunables. The novel==pipeline.STAGES test is the zero-regression tripwire:
if a stage is added/removed in pipeline.py and _NOVEL_STAGES isn't updated, it
fails loudly here.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profiles
import pipeline


class TestSelectProfile(unittest.TestCase):
    def test_novel_for_medium_and_giant(self):
        # The whole live corpus (smallest extant manifest ~20k words) must route
        # to novel — no drain regression.
        for wc in (20_574, 184_376, 561_754):
            self.assertEqual(
                profiles.select_profile({"total_word_count": wc}).name,
                "novel", f"wc={wc} should be novel")

    def test_short_story_for_sub_threshold(self):
        self.assertEqual(
            profiles.select_profile({"total_word_count": 5_000}).name,
            "short_story")

    def test_fable_for_tiny(self):
        self.assertEqual(
            profiles.select_profile({"total_word_count": 500}).name, "fable")

    def test_missing_or_zero_wordcount_defaults_novel(self):
        # Unknown/zero scale must FAIL SAFE to the full set — never prune a work
        # we can't size.
        self.assertEqual(profiles.select_profile({}).name, "novel")
        self.assertEqual(
            profiles.select_profile({"total_word_count": 0}).name, "novel")
        self.assertEqual(
            profiles.select_profile({"total_word_count": None}).name, "novel")

    def test_threshold_boundaries_round_up(self):
        # Strict `<`: a value exactly at a threshold lands in the LARGER profile.
        self.assertEqual(
            profiles.select_profile(
                {"total_word_count": profiles.FABLE_MAX_WORDS}).name,
            "short_story")
        self.assertEqual(
            profiles.select_profile(
                {"total_word_count": profiles.SHORT_MAX_WORDS}).name, "novel")

    def test_override_wins_over_inference(self):
        self.assertEqual(
            profiles.select_profile(
                {"total_word_count": 500}, override="drama").name, "drama")
        self.assertEqual(
            profiles.select_profile(
                {"total_word_count": 500_000}, override="fable").name, "fable")

    def test_unknown_override_raises(self):
        with self.assertRaises(ValueError):
            profiles.select_profile({}, override="nonesuch")


class TestFormAxis(unittest.TestCase):
    """ — the FORM axis (the mio ``form`` manifest field). Precedence:
    override > form > scale. A non-novel form routes by FORM regardless of size;
    a "novel"/absent/unknown form falls through to SCALE (zero-regression)."""

    def test_drama_form_routes_to_drama_regardless_of_size(self):
        for wc in (500, 50_000, 5_000_000):
            self.assertEqual(
                profiles.select_profile({"form": "drama", "total_word_count": wc}).name,
                "drama", wc)

    def test_play_and_screenplay_aliases_route_to_drama(self):
        for form in ("play", "screenplay", "DRAMA", " Play "):
            self.assertEqual(
                profiles.select_profile({"form": form, "total_word_count": 60_000}).name,
                "drama", form)

    def test_novel_form_falls_through_to_scale(self):
        # an explicit form="novel" must NOT pin novel — SCALE still routes a tiny work
        self.assertEqual(
            profiles.select_profile({"form": "novel", "total_word_count": 500}).name,
            "fable")

    def test_absent_form_is_byte_identical_to_scale(self):
        # the whole pre- corpus (no form field) keeps the old behavior
        self.assertEqual(profiles.select_profile({"total_word_count": 60_000}).name, "novel")
        self.assertEqual(profiles.select_profile({"total_word_count": 500}).name, "fable")

    def test_unknown_form_does_not_raise_falls_to_scale(self):
        # mio is the writer, not a human — an unrecognised form falls through, never raises
        self.assertEqual(
            profiles.select_profile({"form": "haiku", "total_word_count": 60_000}).name,
            "novel")

    def test_override_beats_form(self):
        self.assertEqual(
            profiles.select_profile({"form": "drama"}, override="fable").name, "fable")

    def test_fable_and_short_story_forms_are_forward_compatible(self):
        self.assertEqual(
            profiles.select_profile({"form": "fable", "total_word_count": 60_000}).name,
            "fable")
        self.assertEqual(
            profiles.select_profile({"form": "short_story", "total_word_count": 60_000}).name,
            "short_story")


class TestProfileInvariants(unittest.TestCase):
    def test_novel_equals_full_stage_set(self):
        # Zero-regression anchor: novel MUST be exactly pipeline.STAGES. If this
        # fails, a stage was added/removed in pipeline.py — update _NOVEL_STAGES
        # deliberately (and reconsider whether each small-form profile wants it).
        self.assertEqual(
            set(profiles.PROFILES["novel"].stages), set(pipeline.STAGES))

    def test_every_profile_is_a_subset_of_novel(self):
        full = set(pipeline.STAGES)
        for name, p in profiles.PROFILES.items():
            extra = set(p.stages) - full
            self.assertFalse(
                extra, f"{name} has stages not in pipeline.STAGES: {extra}")

    def test_every_profile_keeps_ingest_evaluate_briefing(self):
        # briefing produces editorial_brief.md (the point of a run); ingest +
        # evaluate are the universal front of the DAG. No profile may drop them.
        for name, p in profiles.PROFILES.items():
            for required in ("ingest", "evaluate", "briefing"):
                self.assertIn(
                    required, p.stages,
                    f"{name} is missing the required stage {required!r}")

    def test_small_form_profiles_are_strict_subsets(self):
        # A small-form profile must omit at least one novel stage (else it is
        # pointless) — proves the memberships actually prune something.
        full = set(pipeline.STAGES)
        for name in ("short_story", "fable", "drama"):
            self.assertLess(
                set(profiles.PROFILES[name].stages), full,
                f"{name} should be a strict subset of the novel stage set")

    def test_profile_is_frozen(self):
        with self.assertRaises(Exception):
            profiles.PROFILES["novel"].name = "mutated"


if __name__ == "__main__":
    unittest.main()
