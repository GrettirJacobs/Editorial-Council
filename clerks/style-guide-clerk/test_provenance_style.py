#!/usr/bin/env python3
"""A3 (S1) style-guide-clerk provenance wiring — _anchor_style.

Anchors the bare ``evidence`` (voice_observations[]) and ``examples``
(style_decisions[], a string list) quotes. Stdlib-importable -> runs in shared CI.

Run: python3 test_provenance_style.py   (from clerks/style-guide-clerk/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

import style_guide_clerk as S  # noqa: E402
from contracts import reduce_to_release_safe, verbatim_text_present  # noqa: E402

CHAPTER = (
    "He had read the books, all of them, and still the sea told him nothing. "
    "The mast groaned; she said, \"We are not lost,\" though both of them knew "
    "the stars had gone out one by one behind the fog.")


def _parsed():
    return {
        "voice_observations": [
            {"category": "psychic_distance", "observation": "close third",
             "evidence": "the sea told him nothing", "consistency": "consistent"},
            {"category": "diction", "observation": "plain register",
             "evidence": "an abstract claim not present in the prose",
             "consistency": "consistent"},
        ],
        "style_decisions": [
            {"category": "punctuation", "pattern": "em-dash for interruption",
             "examples": ["The mast groaned", "not a quote from this chapter"],
             "settled": True},
        ],
    }


class TestAnchorStyle(unittest.TestCase):
    def test_evidence_anchors_verbatim_misses_paraphrase(self):
        out = S._anchor_style(_parsed(), CHAPTER, "sea_wolf", 7)
        obs = out["voice_observations"]
        self.assertEqual(obs[0]["evidence_grounding_status"], "supported")
        a = obs[0]["evidence_anchor"]
        self.assertEqual(CHAPTER[a["char_start"]:a["char_end"]], "the sea told him nothing")
        self.assertTrue(a["source_id"].startswith("pd:"))
        self.assertEqual(obs[1]["evidence_grounding_status"], "unsupported")
        self.assertIsNone(obs[1]["evidence_anchor"])

    def test_examples_get_parallel_anchor_list(self):
        out = S._anchor_style(_parsed(), CHAPTER, "sea_wolf", 7)
        dec = out["style_decisions"][0]
        self.assertEqual(len(dec["examples_anchors"]), len(dec["examples"]))
        self.assertIsNotNone(dec["examples_anchors"][0])      # verbatim
        self.assertEqual(dec["examples_grounding_status"][0], "supported")
        self.assertIsNone(dec["examples_anchors"][1])         # not in source

    def test_artifact_reduces_release_safe(self):
        out = S._anchor_style(_parsed(), CHAPTER, "sea_wolf", 7)
        reduced = reduce_to_release_safe(out)
        self.assertEqual(verbatim_text_present(reduced), [])  # evidence/examples/observation gone
        # the parallel anchor lists + their offsets survive
        kept_dec = reduced["style_decisions"][0]
        self.assertIn("examples_anchors", kept_dec)
        self.assertIn("char_start", kept_dec["examples_anchors"][0])
        self.assertNotIn("quote", kept_dec["examples_anchors"][0])

    def test_no_examples_skipped(self):
        out = S._anchor_style(
            {"style_decisions": [{"pattern": "x", "examples": []}]},
            CHAPTER, "sea_wolf", 1)
        self.assertNotIn("examples_anchors", out["style_decisions"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
