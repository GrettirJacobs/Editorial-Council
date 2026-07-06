#!/usr/bin/env python3
"""Isolated unit tests for pacing-clerk's pure logic (A5 coverage).

Covers the deterministic Layer-1 (statistical) and Layer-2 (Boyd arc) surface —
dialogue ratio, scene splitting, arc scoring, and manuscript-level anomaly
detection — without spaCy, TextDescriptives, or the LLM. spaCy/TextDescriptives
are now imported lazily inside get_nlp(), so this module imports stdlib-only and
runs under system python (no clerk venv needed). The NLP measurement
(measure_chapter) and Layer-3 LLM judgment are not unit-tested here.

Run: python3 test_pacing_clerk.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pacing_clerk as pc


class TestMeasureDialogueRatio(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(pc._measure_dialogue_ratio(""), 0.0)

    def test_no_dialogue(self):
        self.assertEqual(pc._measure_dialogue_ratio("He walked across the room."), 0.0)

    def test_quoted_dialogue_counted(self):
        # 4 dialogue words out of 8 total → 0.5
        text = 'He said "come here now please" loudly today.'
        self.assertAlmostEqual(pc._measure_dialogue_ratio(text), 4 / 8)

    def test_ratio_capped_at_one(self):
        self.assertLessEqual(pc._measure_dialogue_ratio('"all of it is spoken"'), 1.0)

    def test_curly_quoted_dialogue_counted(self):
        # Project Gutenberg uses curly quotes; the prior regex had lost its curly
        # chars → 0.0 on every PD manuscript. 4 dialogue words / 8 → 0.5.
        text = "He said “come here now please” loudly today."
        self.assertAlmostEqual(pc._measure_dialogue_ratio(text), 4 / 8)

    def test_apostrophes_not_counted_as_dialogue(self):
        # U+2019 doubles as the apostrophe in Gutenberg texts; contractions must NOT
        # register as dialogue (the over-count the dropped single-quote alternation caused).
        text = "She couldn’t believe he’d gone without saying a word."
        self.assertEqual(pc._measure_dialogue_ratio(text), 0.0)


class TestSplitScenes(unittest.TestCase):
    def test_split_on_asterisk_break(self):
        s1 = " ".join(["alpha"] * 12)
        s2 = " ".join(["bravo"] * 12)
        scenes = pc._split_scenes(f"{s1}\n * * *\n{s2}")
        self.assertEqual(len(scenes), 2)

    def test_short_fragments_filtered(self):
        # a <10-word fragment is dropped
        long = " ".join(["word"] * 15)
        scenes = pc._split_scenes(f"{long}\n\n\ntoo short")
        self.assertEqual(len(scenes), 1)


class TestComputeArcScores(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(pc._compute_arc_scores(""), (0.0, 0.0, 0.0))

    def test_tension_words_register(self):
        # "felt", "knew", "wondered" are cognitive-tension words
        staging, progression, tension = pc._compute_arc_scores("felt knew wondered")
        self.assertGreater(tension, 0.0)
        self.assertEqual(tension, round(tension, 4))  # rounded to 4 places

    def test_scores_are_fractions(self):
        for v in pc._compute_arc_scores("the cat sat on the mat and felt warm"):
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)


class TestDetectManuscriptAnomalies(unittest.TestCase):
    def _ch(self, num, words, dialogue=0.5, tension=0.1):
        return pc.ChapterPacing(chapter_id=f"ch{num}", chapter_num=num,
                                word_count=words, scene_count=1,
                                dialogue_ratio=dialogue, arc_tension=tension)

    def test_no_chapters_no_anomalies(self):
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=0, total_words=0)
        self.assertEqual(pc._detect_manuscript_anomalies(mp), [])

    def test_outlier_long_chapter_flagged(self):
        chs = [self._ch(i, 1000) for i in range(1, 6)]
        chs.append(self._ch(6, 9000))  # far above mean+2std
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=6,
                                 total_words=14000, chapters=chs)
        anomalies = pc._detect_manuscript_anomalies(mp)
        self.assertTrue(any("Chapter 6" in a and "longer" in a for a in anomalies))

    def test_low_dialogue_with_low_tension_flags_sag(self):
        #: a low-dialogue run only counts as a sag when momentum also drops.
        # 3 normal high-tension chapters raise the mean; 3 low-dialogue + low-tension
        # chapters are a genuine sag.
        chs = [self._ch(i, 1000, dialogue=0.5, tension=0.4) for i in range(1, 4)]
        chs += [self._ch(i, 1000, dialogue=0.0, tension=0.05) for i in range(4, 7)]
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=6,
                                 total_words=6000, chapters=chs)
        anomalies = pc._detect_manuscript_anomalies(mp)
        self.assertTrue(any("pacing sag" in a for a in anomalies))

    def test_low_dialogue_but_held_tension_not_flagged(self):
        # Interiority/epistolary/atmospheric prose: low dialogue but tension holds —
        # must NOT be flagged as a sag (the context-blindness the debate caught).
        chs = [self._ch(i, 1000, dialogue=0.5, tension=0.1) for i in range(1, 4)]
        chs += [self._ch(i, 1000, dialogue=0.0, tension=0.5) for i in range(4, 7)]
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=6,
                                 total_words=6000, chapters=chs)
        anomalies = pc._detect_manuscript_anomalies(mp)
        self.assertFalse(any("pacing sag" in a for a in anomalies))


class TestFormAwareness(unittest.TestCase):
    """A11 — form-aware anomaly detection (drama suppresses novel-baseline flags)."""

    def _ch(self, num, words, dialogue=0.5, tension=0.1):
        return pc.ChapterPacing(chapter_id=f"ch{num}", chapter_num=num,
                                word_count=words, scene_count=1,
                                dialogue_ratio=dialogue, arc_tension=tension)

    def _drama_corpus(self):
        # The shape that tripped Congreve: short scenes, low dialogue ratio (the
        # _DIALOGUE_RE under-counts script-format speech), low tension — under the
        # NOVEL baseline this fires both length-outliers and "sag" runs.
        chs = [self._ch(i, 1000, dialogue=0.5, tension=0.4) for i in range(1, 4)]
        chs += [self._ch(i, 1000, dialogue=0.0, tension=0.05) for i in range(4, 7)]
        chs.append(self._ch(7, 9000, dialogue=0.0, tension=0.05))  # length outlier
        return chs

    def test_novel_default_still_flags_sag(self):
        # CONTROL: the same corpus under the default (novel) path flags sag —
        # proving the suppression below is form-gated, not a blanket removal.
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=7,
                                 total_words=15000, chapters=self._drama_corpus())
        anomalies = pc._detect_manuscript_anomalies(mp)  # default form="novel"
        self.assertTrue(any("pacing sag" in a for a in anomalies))

    def test_drama_suppresses_novel_baseline_flags(self):
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=7,
                                 total_words=15000, chapters=self._drama_corpus())
        anomalies = pc._detect_manuscript_anomalies(mp, form="drama")
        # No novel-specific flags survive...
        self.assertFalse(any("pacing sag" in a for a in anomalies))
        self.assertFalse(any("longer than baseline" in a for a in anomalies))
        self.assertFalse(any("momentum loss" in a for a in anomalies))
        # ...and a single form-appropriate observation replaces them.
        self.assertEqual(len(anomalies), 1)
        self.assertIn("Dramatic form", anomalies[0])
        self.assertIn("7 scenes", anomalies[0])

    def test_drama_no_chapters_no_anomalies(self):
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=0, total_words=0)
        self.assertEqual(pc._detect_manuscript_anomalies(mp, form="drama"), [])

    def test_unknown_form_runs_novel_path(self):
        # any non-"drama" form (incl. an unexpected value) takes the prose path
        mp = pc.ManuscriptPacing(manuscript_id="m", total_chapters=7,
                                 total_words=15000, chapters=self._drama_corpus())
        anomalies = pc._detect_manuscript_anomalies(mp, form="poetry")
        self.assertTrue(any("pacing sag" in a for a in anomalies))


class TestLoadManifestForm(unittest.TestCase):
    """A11 — manifest form read seam (defaults to novel when absent)."""

    def _patch_root(self, root):
        pc.manuscript_dir.__globals__["MANUSCRIPTS_ROOT"] = root

    def _write_manifest(self, root, mid, payload):
        d = root / mid
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(payload))

    def test_reads_drama(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._patch_root(root)
            self._write_manifest(root, "play", {"form": "drama"})
            self.assertEqual(pc.load_manifest_form("play"), "drama")

    def test_absent_manifest_defaults_novel(self):
        with tempfile.TemporaryDirectory() as td:
            self._patch_root(Path(td))
            self.assertEqual(pc.load_manifest_form("nope"), "novel")

    def test_absent_field_defaults_novel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._patch_root(root)
            self._write_manifest(root, "book", {"author": "x"})
            self.assertEqual(pc.load_manifest_form("book"), "novel")

    def test_null_field_defaults_novel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._patch_root(root)
            self._write_manifest(root, "book", {"form": None})
            self.assertEqual(pc.load_manifest_form("book"), "novel")


class TestNarrativeStructureReadSeam(unittest.TestCase):
    """L2 #5 — read seam + soft prompt-injection summary in the pacing clerk."""

    def _patch_root(self, root):
        # load_narrative_structure routes through the imported manuscript_dir.
        pc.manuscript_dir.__globals__["MANUSCRIPTS_ROOT"] = root

    def test_load_returns_dict_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._patch_root(root)
            ns = {"narrator_count": 3, "frame_detected": True, "source": "outline"}
            d = root / "mid" / "outline"
            d.mkdir(parents=True)
            (d / "narrative_structure.json").write_text(json.dumps(ns))
            self.assertEqual(pc.load_narrative_structure("mid"), ns)

    def test_load_returns_empty_when_absent(self):
        with tempfile.TemporaryDirectory() as td:
            self._patch_root(Path(td))
            self.assertEqual(pc.load_narrative_structure("nope"), {})

    def test_summary_mentions_narrator_when_multi(self):
        s = pc.narrative_structure_summary(
            {"narrator_count": 3, "frame_detected": True})
        self.assertIn("narrator", s)

    def test_summary_empty_for_single_narrator(self):
        # COUNTER-ASSERT: flat structure → no injected cue.
        self.assertEqual(
            pc.narrative_structure_summary(
                {"narrator_count": 1, "frame_detected": False}), "")


if __name__ == "__main__":
    unittest.main()
