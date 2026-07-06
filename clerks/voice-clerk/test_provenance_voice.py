#!/usr/bin/env python3
"""A3 (S1) voice-clerk provenance wiring — _anchor_flagged_passages.

The shared route-through-grounding seam (shared/test_grounding.py) covers the
align->anchor->release-reduce logic universally. This suite exercises the
voice-clerk's own bare-``passage`` wiring END TO END, so it imports voice_clerk
(which pulls spacy via feature_extractor). On a host without the voice venv
(e.g. the shared-CI system interpreter) the import is unavailable -> the suite
SKIPS rather than failing; under the live voice venv it runs the real function.

Run: venv/bin/python3 test_provenance_voice.py   (from clerks/voice-clerk/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

try:  # heavy import (spacy) — present only under the voice venv
    import voice_clerk as VC
    _HAVE_VC = True
except Exception as _e:  # pragma: no cover - exercised on the deps-light interpreter
    _HAVE_VC = False
    _IMPORT_ERR = _e

from contracts import reduce_to_release_safe, verbatim_text_present  # noqa: E402

CHAPTER = (
    "The wolf paused at the treeline. \"You should not have come here,\" she "
    "said, and the snow took her words. He felt the old fear move in him like "
    "water under ice, patient and certain.")


@unittest.skipUnless(_HAVE_VC, "voice venv (spacy) not importable on this interpreter")
class TestAnchorFlaggedPassages(unittest.TestCase):
    def _parsed(self):
        # An exact-match passage, a near (one-typo) passage, and a hallucinated one.
        return {"flagged_passages": [
            {"passage": "the old fear move in him like water under ice",
             "concern": "telling-not-showing"},
            {"passage": "You should not have come hare",   # typo -> fuzzy
             "concern": "dialogue"},
            {"passage": "a dragon circled the burning keep",  # not in source -> miss
             "concern": "continuity"},
        ]}

    def test_exact_and_fuzzy_get_pd_anchors_miss_gets_none(self):
        out = VC._anchor_flagged_passages(self._parsed(), CHAPTER, "study_scarlet", "ch_03")
        flags = out["flagged_passages"]
        # exact
        self.assertEqual(flags[0]["grounding_status"], "supported")
        self.assertIsNotNone(flags[0]["anchor"])
        a = flags[0]["anchor"]
        self.assertEqual(CHAPTER[a["char_start"]:a["char_end"]],
                         "the old fear move in him like water under ice")
        self.assertTrue(a["source_id"].startswith("pd:"))  # PD work -> distributable
        # fuzzy
        self.assertEqual(flags[1]["grounding_status"], "fuzzy")
        self.assertIsNotNone(flags[1]["anchor"])
        # miss
        self.assertEqual(flags[2]["grounding_status"], "unsupported")
        self.assertIsNone(flags[2]["anchor"])

    def test_per_chapter_artifact_reduces_release_safe(self):
        # The whole parsed artifact (what the per-chapter JSON file holds) must
        # reduce to a release-safe projection: no inline source text survives,
        # PD anchors keep their offsets+source_id.
        out = VC._anchor_flagged_passages(self._parsed(), CHAPTER, "study_scarlet", "ch_03")
        reduced = reduce_to_release_safe(out)
        self.assertEqual(verbatim_text_present(reduced), [])
        kept = reduced["flagged_passages"][0]
        self.assertNotIn("passage", kept)
        self.assertIn("char_start", kept["anchor"])
        self.assertNotIn("quote", kept["anchor"])

    def test_empty_flags_is_noop(self):
        out = VC._anchor_flagged_passages({"flagged_passages": []}, CHAPTER, "x", "ch_01")
        self.assertEqual(out["flagged_passages"], [])


@unittest.skipUnless(_HAVE_VC, "voice venv (spacy) not importable on this interpreter")
class TestNarrativeStructureReadSeam(unittest.TestCase):
    """L2 #5 — read seam + soft prompt-injection summary in the voice clerk."""

    def _patch_root(self, root):
        # voice_clerk.load_narrative_structure routes through the imported
        # manuscript_dir, whose module global lives in llm_backends.
        VC.manuscript_dir.__globals__["MANUSCRIPTS_ROOT"] = root

    def test_load_returns_dict_when_present(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._patch_root(root)
            ns = {"narrator_count": 2, "frame_detected": True, "source": "outline"}
            d = root / "mid" / "outline"
            d.mkdir(parents=True)
            (d / "narrative_structure.json").write_text(json.dumps(ns))
            self.assertEqual(VC.load_narrative_structure("mid"), ns)

    def test_load_returns_empty_when_absent(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._patch_root(Path(td))
            self.assertEqual(VC.load_narrative_structure("nope"), {})

    def test_summary_mentions_narrator_when_multi(self):
        s = VC.narrative_structure_summary(
            {"narrator_count": 2, "frame_detected": True})
        self.assertIn("narrator", s)

    def test_summary_empty_for_single_narrator(self):
        # COUNTER-ASSERT: flat structure → no injected cue.
        self.assertEqual(
            VC.narrative_structure_summary(
                {"narrator_count": 1, "frame_detected": False}), "")


if __name__ == "__main__":
    if not _HAVE_VC:
        print(f"SKIP: voice_clerk import unavailable ({_IMPORT_ERR})")
    unittest.main(verbosity=2)
