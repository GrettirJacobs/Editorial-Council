#!/usr/bin/env python3
"""Tests for the brief-side evidence grounding (PD(4)) — the quote extractor
is the non-obvious piece (apostrophe-possessives + ellipsis elision corrupt
naive single-quote pairing). Stdlib unittest, no manuscript/LLM dependency.

Run: python3 test_grounding_brief.py   (from clerks/briefing-clerk/)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

import briefing_clerk as B  # noqa: E402
import grounding as G  # noqa: E402
import llm_backends  # noqa: E402


class TestExtractEvidenceQuotes(unittest.TestCase):
    def test_simple_quote(self):
        ev = "Basil says 'I am afraid that there is too much of myself in it'."
        q = B._extract_evidence_quotes(ev)
        self.assertEqual(q, [["I am afraid that there is too much of myself in it"]])

    def test_possessive_dropped(self):
        # "Sibyl's parentage" -> naive pairing would capture "s parentage";
        # the possessive-prefix + min-length filters drop it.
        ev = "The narrator hints at Sibyl's parentage and her mother's fear."
        q = B._extract_evidence_quotes(ev)
        self.assertEqual(q, [])

    def test_ellipsis_splits_into_fragments(self):
        ev = ("She muses 'A beautiful woman risking everything... Months of "
              "vows and promises' in the scene.")
        q = B._extract_evidence_quotes(ev)
        self.assertEqual(len(q), 1)
        self.assertEqual(len(q[0]), 2)  # two fragments must each ground
        self.assertTrue(q[0][0].startswith("A beautiful woman"))

    def test_short_noise_dropped(self):
        ev = "He said 'no' and 'and later feels' nothing more."
        q = B._extract_evidence_quotes(ev)
        # 'no' too short; 'and later feels' (14 chars) kept
        self.assertEqual(q, [["and later feels"]])


class TestChapterTextsMissing(unittest.TestCase):
    def test_missing_manuscript_returns_empty(self):
        self.assertEqual(B._chapter_texts("__nonexistent_manuscript__"), {})


class TestGroundEvidenceNoThemes(unittest.TestCase):
    def test_no_themes_file_returns_empty(self):
        self.assertEqual(B._ground_evidence("__nonexistent_manuscript__"), [])


class TestEmitSectionEmpty(unittest.TestCase):
    def test_empty_results_emits_nothing(self):
        lines: list[str] = []
        B._emit_grounding_section(lines, [])
        self.assertEqual(lines, [])


# Two synthetic chapters whose evidence we ground against. The verbatim phrases
# below are substrings of these — bare (no single quotes) on purpose.
_CH2 = ("The harbor lay still under a grey dawn. Marlow leaned on the rail and "
        "spoke of the heart of an immense darkness that he had seen.")
_CH7 = ("Far inland the river coiled through the trees. They moved like sleep-"
        "walkers, oppressed by a thing monstrous and free, toward the station.")


class TestGroundEvidenceFixture(unittest.TestCase):
    """Real-fixture exercise of _ground_evidence: a tmp manuscript with chapter
    text + themes.json, so the #3a fallback and #3b roll-up run end-to-end."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "g_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        self._orig_root = llm_backends.MANUSCRIPTS_ROOT
        llm_backends.MANUSCRIPTS_ROOT = self.root
        self._write_chapter(2, _CH2)
        self._write_chapter(7, _CH7)

    def tearDown(self):
        llm_backends.MANUSCRIPTS_ROOT = self._orig_root
        self._tmp.cleanup()

    def _write_chapter(self, idx: int, text: str):
        d = self.base / "chapters" / f"chapter_{idx:02d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "text.txt").write_text(text)

    def _write_themes(self, threads: dict):
        p = self.base / "themes" / "themes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"thematic_threads": threads}))

    def _by_id(self, results, cid):
        for r in results:
            if r.claim_id == cid:
                return r
        return None

    # --- FIX-3a: bare/double-quoted verbatim evidence is grounded, not dropped -
    def test_bare_verbatim_evidence_grounds(self):
        # No single quotes anywhere — the old extractor yielded [] and the
        # sample silently vanished. Now the whole string falls back to grounding.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "the heart of an immense darkness"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r, "bare-quoted sample must not vanish from coverage")
        self.assertTrue(r.grounded)
        # anchor is a whitespace-normalized verbatim substring of the cited chapter
        norm_anchor = " ".join(r.anchor.quote.split())
        self.assertIn(norm_anchor, " ".join(_CH2.split()))

    def test_double_quoted_verbatim_evidence_grounds(self):
        # Double quotes (not the single quotes the extractor recognizes) -> the
        # extractor parses nothing -> the whole string still grounds via fallback.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 7,
             "evidence": 'a thing monstrous and free'}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertTrue(r.grounded)

    def test_absent_evidence_not_grounded(self):
        # COUNTER-ASSERT: the fallback must not blanket-pass. Genuinely-absent
        # evidence (in the cited chapter) is NOT grounded. (Post FIX-1: this is
        # bare scene-description evidence — no claimed quote — so a miss is
        # INTERPRETIVE/non-penalizing, not UNSUPPORTED; the result is still kept
        # and still not grounded, which is what the no-blanket-pass guard needs.)
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "penguins migrate at dawn"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertFalse(r.grounded)
        self.assertEqual(r.status, G.INTERPRETIVE)

    # --- FIX-3b: thread-level DISTRIBUTED roll-up across distinct chapters ------
    def test_distributed_across_two_chapters(self):
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "the heart of an immense darkness"},
            {"chapter": 7, "evidence": "a thing monstrous and free"}]}})
        results = B._ground_evidence(self.mid)
        dist = self._by_id(results, "themes_t1_distributed")
        self.assertIsNotNone(dist, "two grounded samples in 2 chapters -> distributed")
        self.assertEqual(dist.status, "distributed-evidence")
        self.assertTrue(dist.grounded)

    def test_same_chapter_not_distributed(self):
        # COUNTER-ASSERT: two grounded samples in the SAME chapter -> no roll-up.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "the heart of an immense darkness"},
            {"chapter": 2, "evidence": "spoke of the heart of an immense"}]}})
        results = B._ground_evidence(self.mid)
        self.assertIsNone(self._by_id(results, "themes_t1_distributed"))

    def test_one_grounded_one_missing_not_distributed(self):
        # COUNTER-ASSERT: a grounded sample + a missing one (different chapters)
        # is NOT distributed — DISTRIBUTED only counts chapters that grounded.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "the heart of an immense darkness"},
            {"chapter": 7, "evidence": "penguins migrate at dawn"}]}})
        results = B._ground_evidence(self.mid)
        self.assertIsNone(self._by_id(results, "themes_t1_distributed"))

    # --- C2: phantom miss-only sibling suppression -------------------
    def test_phantom_miss_sibling_suppressed(self):
        # One sample, two parsed quote-groups: a real verbatim quote (grounds) +
        # a phantom analytic phrase (misses). The single-quote extractor mis-pairs
        # around possessives in the wild; here the behaviour under test is the
        # reconciliation — a miss-only sibling of a grounded group is dropped.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2,
             "evidence": ("Marlow speaks of 'the heart of an immense darkness' "
                          "which the critic glosses as 'a phantom analytic "
                          "phrase absent from the source'")}]}})
        results = B._ground_evidence(self.mid)
        real = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(real)
        self.assertTrue(real.grounded)
        self.assertIsNone(self._by_id(results, "themes_t1_0_1"),
                          "miss-only sibling of a grounded group must be suppressed")
        self.assertFalse(any(not r.grounded for r in results
                             if r.dimension == "themes"))

    def test_lone_miss_still_flags(self):
        # COUNTER-ASSERT: when the sample's ONLY group misses, it is NOT
        # suppressed — a genuine paraphrase/misquote still flags honestly.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2,
             "evidence": "the critic calls it 'a phrase wholly absent here'"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertFalse(r.grounded)
        self.assertEqual(r.status, G.UNSUPPORTED)

    def test_two_grounded_groups_both_kept(self):
        # Suppression only ever drops MISS groups: two grounded siblings stay.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2,
             "evidence": ("'the heart of an immense darkness' and also "
                          "'spoke of the heart of an immense darkness'")}]}})
        results = B._ground_evidence(self.mid)
        self.assertTrue(self._by_id(results, "themes_t1_0_0").grounded)
        self.assertTrue(self._by_id(results, "themes_t1_0_1").grounded)

    def test_distinct_uppercase_miss_preserved(self):
        # review: a sentence-cased DISTINCT quote that misses is NOT an
        # apostrophe artifact -> it must survive as an honest UNSUPPORTED flag
        # even alongside a grounded sibling (only artifact-shaped misses drop).
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2,
             "evidence": ("'the heart of an immense darkness' and 'Yes he is "
                          "altogether happy and content in this place'")}]}})
        results = B._ground_evidence(self.mid)
        self.assertTrue(self._by_id(results, "themes_t1_0_0").grounded)
        kept = self._by_id(results, "themes_t1_0_1")
        self.assertIsNotNone(kept, "a sentence-cased distinct miss must NOT be suppressed")
        self.assertFalse(kept.grounded)
        self.assertEqual(kept.status, G.UNSUPPORTED)

    # --- Property: no UNSUPPORTED while the quote is a normalized substring -----
    def test_no_unsupported_when_quote_is_substring(self):
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "the heart of an immense darkness"},
            {"chapter": 7, "evidence": "a thing monstrous and free"},
            {"chapter": 2, "evidence": "penguins migrate at dawn"}]}})
        results = B._ground_evidence(self.mid)
        chtext = {2: _CH2, 7: _CH7}
        for r in results:
            if r.status != G.UNSUPPORTED or not r.anchor:
                continue
            norm_q = " ".join(r.quote.split())
            in_any = any(norm_q in " ".join(t.split()) for t in chtext.values())
            self.assertFalse(
                in_any,
                f"{r.claim_id} is UNSUPPORTED but its quote is a substring")

    # --- FIX-1: scene-description (no claimed quote) misses are non-penalizing -
    def test_scene_description_miss_is_interpretive_not_unsupported(self):
        # Evidence with NO quote marks is a scene description; a grounding miss
        # there is expected, not a misquote. It must be INTERPRETIVE (held out of
        # the denominator), NOT UNSUPPORTED.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2,
             "evidence": "The narrator reflects on a darkness he once saw."}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertFalse(r.grounded)
        self.assertEqual(r.status, G.INTERPRETIVE)
        # and it is excluded from the coverage denominator
        cov = G.coverage_by_dimension(results)
        self.assertEqual(cov["themes"].total, 0)
        self.assertEqual(cov["themes"].interpretive, 1)

    def test_claimed_quote_miss_still_unsupported(self):
        # COUNTER-ASSERT to FIX-1: a CLAIMED verbatim quote (wrapped in quote
        # marks) that misses IS a real misquote -> UNSUPPORTED, in the denom.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2,
             "evidence": "The critic notes 'a phrase wholly absent from here'."}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertFalse(r.grounded)
        self.assertEqual(r.status, G.UNSUPPORTED)
        cov = G.coverage_by_dimension(results)
        self.assertEqual(cov["themes"].total, 1)
        self.assertEqual(cov["themes"].interpretive, 0)

    # --- FIX-2: absence-mechanism / absent-development threads excluded --------
    def test_absence_mechanism_thread_excluded(self):
        # mechanism 'absence' (what the author chooses NOT to show) -> the sample
        # can never ground a quote; it must not enter the coverage table at all.
        self._write_themes({"t1": {
            "mechanisms": ["absence"],
            "evidence_samples": [
                {"chapter": 2, "evidence": "penguins migrate at dawn here"}]}})
        results = B._ground_evidence(self.mid)
        self.assertEqual(results, [])

    def test_absent_development_chapter_excluded(self):
        # development 'absent' for the CITED chapter -> excluded (FIX-2).
        self._write_themes({"t1": {
            "chapter_developments": [{"chapter": 2, "development": "absent"}],
            "evidence_samples": [
                {"chapter": 2, "evidence": "penguins migrate at dawn here"}]}})
        results = B._ground_evidence(self.mid)
        self.assertEqual(results, [])

    def test_absent_development_other_chapter_not_excluded(self):
        # COUNTER-ASSERT: development 'absent' for a DIFFERENT chapter does not
        # exclude a sample cited in chapter 2 (the absence is chapter-specific).
        self._write_themes({"t1": {
            "chapter_developments": [{"chapter": 5, "development": "absent"}],
            "evidence_samples": [
                {"chapter": 2, "evidence": "the heart of an immense darkness"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertTrue(r.grounded)

    # --- FIX-3 (C2 option a): thematic_reading unsupported suppression --------
    def test_thematic_reading_unsupported_suppressed(self):
        # An EXPLICIT lowest-tier reading whose CLAIMED quote misses is dropped
        # entirely (its "quote" is an interpretive gloss, not an authorial line).
        self._write_themes({"t1": {
            "confidence_tier": "thematic_reading",
            "evidence_samples": [
                {"chapter": 2,
                 "evidence": "The critic calls it 'a phrase wholly absent here'"}]}})
        results = B._ground_evidence(self.mid)
        self.assertIsNone(self._by_id(results, "themes_t1_0_0"),
                          "thematic_reading unsupported claim must be suppressed")
        self.assertFalse(any(r.status == G.UNSUPPORTED for r in results))

    def test_thematic_reading_grounded_kept(self):
        # COUNTER-ASSERT: suppression only drops UNSUPPORTED misses — a
        # thematic_reading whose quote DOES ground is kept.
        self._write_themes({"t1": {
            "confidence_tier": "thematic_reading",
            "evidence_samples": [
                {"chapter": 2,
                 "evidence": "Marlow spoke of 'the heart of an immense darkness'"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertTrue(r.grounded)

    def test_missing_confidence_tier_keeps_unsupported(self):
        # CRITICAL guard: a MISSING confidence_tier must NOT trigger FIX-3
        # suppression — a claimed-quote miss is still flagged (this is exactly
        # the shape test_absent_evidence_still_unsupported relies on).
        self._write_themes({"t1": {  # no confidence_tier key
            "evidence_samples": [
                {"chapter": 2,
                 "evidence": "The critic calls it 'a phrase wholly absent here'"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r, "missing-tier claimed-quote miss must be KEPT")
        self.assertEqual(r.status, G.UNSUPPORTED)

    def test_higher_tier_unsupported_not_suppressed(self):
        # COUNTER-ASSERT: a higher tier (thematic_thread) with a claimed-quote
        # miss is NOT suppressed — FIX-3 targets the lowest tier only.
        self._write_themes({"t1": {
            "confidence_tier": "thematic_thread",
            "evidence_samples": [
                {"chapter": 2,
                 "evidence": "The critic calls it 'a phrase wholly absent here'"}]}})
        results = B._ground_evidence(self.mid)
        r = self._by_id(results, "themes_t1_0_0")
        self.assertIsNotNone(r)
        self.assertEqual(r.status, G.UNSUPPORTED)

    # ---: negative-assertion (absence) samples are skipped entirely ----
    def test_negative_assertion_skipped(self):
        # "No reference to X in this chapter" asserts a theme is ABSENT — not a
        # quotable claim. It must produce NO grounding result (so it can't pollute
        # the unsupported-claims list); the real sibling sample still grounds.
        self._write_themes({"t1": {"evidence_samples": [
            {"chapter": 2, "evidence": "No reference to gambling in this chapter."},
            {"chapter": 2, "evidence": "the heart of an immense darkness"}]}})
        results = B._ground_evidence(self.mid)
        # the absence-assertion (j=0) produced nothing at all
        self.assertIsNone(self._by_id(results, "themes_t1_0_0"))
        self.assertFalse(any("gambling" in r.quote for r in results))
        # the real sibling (j=1) still grounds honestly
        real = self._by_id(results, "themes_t1_1_0")
        self.assertIsNotNone(real)
        self.assertTrue(real.grounded)


class TestIsNegativeAssertion(unittest.TestCase):
    def test_absence_assertions_match(self):
        for ev in ["No reference to gambling in this chapter.",
                   "No reference to courtship or marriage in this chapter.",
                   "No mention of La or any scorned woman in this chapter.",
                   "No direct reference to the Diamond, India, or colonial themes.",
                   "No evidence of this thread in this chapter — Jane is passive.",
                   "There is no allusion to death in this chapter.",
                   "No references to drinking or alcohol appear in this chapter."]:
            self.assertTrue(B._is_negative_assertion(ev), ev)

    def test_real_evidence_not_matched(self):
        # leading-anchored: an internal "no" or a name beginning with "No" is safe.
        for ev in ["the heart of an immense darkness",
                   "Nora reflects on her marriage with quiet despair",
                   "Pierre says 'I have no quarrel with you' and leaves",
                   "He felt no reference was needed for the point to land",
                   "Notable references to gambling recur in this chapter"]:
            self.assertFalse(B._is_negative_assertion(ev), ev)


class TestFrameworkCoherence(unittest.TestCase):
    def _det(self, fw_name, fw_conf, archetypes):
        return {"primary_framework": {"name": fw_name, "confidence": fw_conf},
                "archetypes": archetypes}

    def test_redemptive_high_plus_tragedy_high_flags(self):
        # the live dorian_gray sev-5: Hero's Journey (high) + Tragedy (high).
        det = self._det("Hero's Journey (Campbell/Vogler)", "high",
                        [{"name": "Rebirth", "confidence": "high"},
                         {"name": "Tragedy", "confidence": "high"}])
        note = B._framework_coherence_flag(det)
        self.assertIsNotNone(note)
        # Diff 4 reworded the note to mirror the read-side validator
        # (was "a Tragedy archetype is also high-confidence" → now "mis-registers an
        # un-redeemed fall — verify the framework assignment").
        self.assertIn("verify", note.lower())

    def test_redemptive_high_no_tragedy_clean(self):
        det = self._det("Hero's Journey (Campbell/Vogler)", "high",
                        [{"name": "Rebirth", "confidence": "high"},
                         {"name": "The Quest", "confidence": "high"}])
        self.assertIsNone(B._framework_coherence_flag(det))

    def test_inverted_tragedy_arc_is_coherent(self):
        # review: when the emotional-arc SHAPE is itself a tragedy/explicit
        # inversion, the producer recognized a tragic monomyth (coherent) -> no flag
        # (drops the 4 inverted-tragedy false positives).
        for shape in ["Tragedy (Inverted Voyage and Return)",
                      "Tragedy (Man in Hole, inverted)",
                      "Man in a Hole (inverted, no recovery)"]:
            det = self._det("Hero's Journey", "high",
                            [{"name": "Tragedy", "confidence": "high"}])
            det["emotional_arc"] = {"shape": shape, "description": "ends in defeat"}
            self.assertIsNone(B._framework_coherence_flag(det), shape)

    def test_recovery_arc_on_tragedy_still_flags(self):
        # The live dorian_gray sev-5: bare "Man in Hole" (recovery) SHAPE + HIGH
        # Tragedy archetype + redemptive framework. Its DESCRIPTION mentions
        # "tragedy" but the shape does not, so the escape must NOT fire here.
        det = self._det("Hero's Journey (Campbell/Vogler)", "high",
                        [{"name": "Rebirth", "confidence": "high"},
                         {"name": "Tragedy", "confidence": "high"}])
        det["emotional_arc"] = {
            "shape": "Man in Hole",
            "description": "attempts to climb out but ultimately fails, "
                           "leading to tragedy"}
        note = B._framework_coherence_flag(det)
        self.assertIsNotNone(note)
        self.assertIn("verify", note.lower())

    def test_tragedy_archetype_any_confidence_flags(self):
        # Diff 4 (, the user-approved) BROADENED the rule: a Tragedy archetype at
        # ANY confidence under a redemptive-high framework now flags — the frankenstein
        # case (Tragedy only `moderate`) the HIGH-conf-only guard missed.
        # (Was test_tragedy_only_moderate_not_flagged, which asserted the old behavior.)
        det = self._det("Hero's Journey", "high",
                        [{"name": "Tragedy", "confidence": "moderate"}])
        note = B._framework_coherence_flag(det)
        self.assertIsNotNone(note)
        self.assertIn("verify", note.lower())

    def test_non_redemptive_framework_not_flagged(self):
        # a genuinely tragic framework + a tragedy archetype is coherent: no flag.
        det = self._det("Tragedy (Booker)", "high",
                        [{"name": "Tragedy", "confidence": "high"}])
        self.assertIsNone(B._framework_coherence_flag(det))

    def test_redemptive_moderate_not_flagged(self):
        # the council complaint is HIGH-confidence mis-assignment; moderate passes.
        det = self._det("Hero's Journey", "moderate",
                        [{"name": "Tragedy", "confidence": "high"}])
        self.assertIsNone(B._framework_coherence_flag(det))

    def test_empty_or_malformed_safe(self):
        self.assertIsNone(B._framework_coherence_flag({}))
        self.assertIsNone(B._framework_coherence_flag(None))
        self.assertIsNone(B._framework_coherence_flag(
            {"primary_framework": None, "archetypes": None}))


class TestIsPhantomArtifact(unittest.TestCase):
    def test_artifact_shapes(self):
        for q in ["while she is distressed about Sir James; Dorothea",  # lowercase
                  ") versus Dorothea",                                   # punct lead
                  "— the text describes his flirtation as",             # em-dash lead
                  "reported by Celia, met with Mrs. Cadwallader",       # lowercase
                  "the bargain made with Dorothea'"]:                   # possessive end
            self.assertTrue(B._is_phantom_artifact(q), q)

    def test_distinct_quotes_not_artifacts(self):
        for q in ["Yes, he is happy and content",          # sentence-cased
                  "We are all afraid of the dark within",   # sentence-cased
                  "“the heart of an immense darkness”"]:  # opening curly quote
            self.assertFalse(B._is_phantom_artifact(q), q)


if __name__ == "__main__":
    unittest.main(verbosity=2)
