#!/usr/bin/env python3
"""Tests for the A11 form-aware voice cue ( regressor fix).

The form detector stamps ``manifest['form']``; for a stage play the
script format and the register variation between characters/acts are CRAFT, not
voice drift. ``form_voice_cue`` is the soft prompt-injection that tells the LLM
this (mirroring the existing ``narrative_structure_summary`` seam). Pins the
MECHANISM: drama emits a non-drift cue, every other/absent form emits nothing
(so prose is bit-for-bit unchanged). Runs under the voice-clerk venv."""
import unittest

import voice_clerk as vc


class TestFormVoiceCue(unittest.TestCase):
    def test_drama_emits_cue(self):
        cue = vc.form_voice_cue("drama")
        self.assertTrue(cue)
        self.assertIn("STAGE PLAY", cue)

    def test_drama_cue_frames_register_variation_as_craft(self):
        # the cue must explicitly tell the LLM NOT to read character/act register
        # shifts (or the script format) as drift — that is the regressor it fixes
        cue = vc.form_voice_cue("drama").lower()
        self.assertIn("drift", cue)
        self.assertIn("not", cue)
        self.assertIn("register", cue)

    def test_novel_emits_nothing(self):
        # COUNTER-ASSERT: prose form → no injected cue → unchanged behaviour
        self.assertEqual(vc.form_voice_cue("novel"), "")

    def test_absent_form_emits_nothing(self):
        self.assertEqual(vc.form_voice_cue(None), "")

    def test_unknown_form_emits_nothing(self):
        # any non-"drama" value (incl. an unexpected one) is treated as prose
        self.assertEqual(vc.form_voice_cue("poetry"), "")


if __name__ == "__main__":
    unittest.main()
