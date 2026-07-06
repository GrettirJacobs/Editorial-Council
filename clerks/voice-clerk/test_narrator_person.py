#!/usr/bin/env python3
"""Hermetic tests for the deterministic narrator-person signal.

Pure pronoun-ratio detection — no spaCy/model needed (importing feature_extractor
loads spaCy lazily, and these functions never call it). Runs under the voice-clerk
venv via run_all_tests. The signal exists to GROUND the LLM POV reading: the debate
loop mislabeled the first-person Jane Eyre as "third-limited" (9-voice support)."""
import unittest

from feature_extractor import detect_narrator_person, aggregate_narration

FIRST = ("I walked to the window and I looked out. We had waited so long, and now I "
         "felt the day belonged to me. My sister called to us, but I did not turn. "
         "I knew what I wanted, and we would take it together. Give it to me, I said.")
# third-person narration WITH a dialogue 'I' — must NOT flip to first
THIRD = ("He walked to the window and he looked out. She had waited so long, and now he "
         "felt the day belonged to them. His sister called to her, but he did not turn. "
         "He said, 'I will not turn.' He knew what he wanted, and they would take it; "
         "give it to her, he thought.")
MIXED = ("He said, 'I will go.' I watched him leave. She told me they were waiting. "
         "We knew he would come. I gave it to her, and he thanked me. They left us there.")


class TestDetectNarratorPerson(unittest.TestCase):
    def test_first_person_dominates(self):
        self.assertEqual(detect_narrator_person(FIRST)["narrator_person"], "first")

    def test_third_person_tolerates_dialogue_I(self):
        # a dialogue 'I' inside third-person narration must NOT flip it to first
        r = detect_narrator_person(THIRD)
        self.assertEqual(r["narrator_person"], "third")
        self.assertGreaterEqual(r["fp"], 1)  # the dialogue 'I' WAS counted

    def test_balanced_is_mixed(self):
        self.assertEqual(detect_narrator_person(MIXED)["narrator_person"], "mixed")

    def test_empty_is_unknown(self):
        self.assertEqual(detect_narrator_person("")["narrator_person"], "unknown")

    def test_too_few_pronouns_is_unknown(self):
        # below the evidence floor -> don't call it
        self.assertEqual(
            detect_narrator_person("The rain fell on the quiet town at dusk.")["narrator_person"],
            "unknown")


class TestAggregateNarration(unittest.TestCase):
    def test_all_first_no_shift(self):
        a = aggregate_narration([{"narrator_person": "first"}] * 5)
        self.assertEqual(a["dominant"], "first")
        self.assertFalse(a["shifts"])
        self.assertEqual(a["chapters"], 5)

    def test_two_poles_flags_shift(self):
        a = aggregate_narration([{"narrator_person": "first"}] * 4 + [{"narrator_person": "third"}])
        self.assertEqual(a["dominant"], "first")
        self.assertTrue(a["shifts"])

    def test_unknowns_and_missing_ignored(self):
        a = aggregate_narration([{"narrator_person": "unknown"}, {}, {"foo": 1}])
        self.assertEqual(a["dominant"], "unknown")
        self.assertEqual(a["chapters"], 0)

    def test_all_mixed_is_not_a_pole_shift(self):
        # 'mixed' is decided (counts) but is not a pole, so all-'mixed' is no SHIFT
        a = aggregate_narration([{"narrator_person": "mixed"}] * 3)
        self.assertEqual(a["dominant"], "mixed")
        self.assertFalse(a["shifts"])


if __name__ == "__main__":
    unittest.main()
