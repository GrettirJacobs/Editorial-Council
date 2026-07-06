#!/usr/bin/env python3
"""Regression guard for L2 backlog #1 (plot-structure framework classifier).

The detection prompt forced a primary framework for every manuscript with no
"none-of-the-above" exit and no confidence floor, so every work (incl. a 1916
children's novel) was mapped onto a commercial beat sheet at "high" confidence.
The fix is a prompt edit; its behavioral effect needs a live LLM, so this $0
guard asserts the producer still carries the NONE-option + confidence-floor +
per-framework-confidence instructions (catches an accidental revert). Reads the
source as text — no import, no venv. Run: python3 test_detect_prompt.py
"""
import unittest
from pathlib import Path

SRC = (Path(__file__).resolve().parent / "plot_clerk.py").read_text()


class TestDetectPromptHasNoneExit(unittest.TestCase):
    def test_none_of_the_above_option_present(self):
        self.assertIn("resists template structure", SRC)

    def test_confidence_floor_present(self):
        self.assertIn("CONFIDENCE FLOOR", SRC)
        self.assertIn('do NOT default to "high"', SRC)

    def test_per_framework_confidence_instruction(self):
        self.assertIn("Confidence is PER framework", SRC)

    def test_anachronism_caveat_present(self):
        self.assertIn("anachronism", SRC.lower())


if __name__ == "__main__":
    unittest.main()
