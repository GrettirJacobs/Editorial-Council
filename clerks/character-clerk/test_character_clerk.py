#!/usr/bin/env python3
"""Isolated unit tests for character-clerk's pure logic (A5 coverage).

Covers the deterministic chapter-range parser (the CLI's --chapters surface)
without touching the LLM/coref/filesystem paths. Stdlib only, so it runs under
system python (no clerk venv). The LLM-bound cmd_* paths are exercised by the
e2e brief rung, not here. Run: python3 test_character_clerk.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import character_clerk as ch
import extraction
import health
import cumulative
import synthesis


class TestComputeChapterBlockP1b(unittest.TestCase):
    """P1b: `_compute_chapter_block` was factored out of cmd_extract's loop so the
    serial path AND the parallel pre-extract build the labeled extraction block
    identically. With dsc_directive=None (the common case, and what every PD corpus
    run uses) it is exactly structure_block — so the serial path is byte-preserved."""

    def test_no_dsc_returns_structure_block(self):
        out = ch._compute_chapter_block(
            "mid", {"index": 1, "slug": "ch01"}, 1,
            dsc_directive=None, structure_block="STRUCT", pdir=Path("/tmp"))
        self.assertEqual(out, "STRUCT")

    def test_no_dsc_empty_structure_is_none(self):
        out = ch._compute_chapter_block(
            "mid", {"index": 1, "slug": "ch01"}, 1,
            dsc_directive=None, structure_block="", pdir=Path("/tmp"))
        self.assertIsNone(out)


class TestParseChapterRanges(unittest.TestCase):
    def test_mixed_ranges_and_singletons(self):
        self.assertEqual(ch.parse_chapter_ranges("1-5,10,20-22", total=25),
                         [1, 2, 3, 4, 5, 10, 20, 21, 22])

    def test_single_value(self):
        self.assertEqual(ch.parse_chapter_ranges("3", total=10), [3])

    def test_clamps_to_total(self):
        self.assertEqual(ch.parse_chapter_ranges("1-100", total=4), [1, 2, 3, 4])

    def test_out_of_range_filtered(self):
        self.assertEqual(ch.parse_chapter_ranges("0,11,5", total=10), [5])

    def test_whitespace_tolerated(self):
        self.assertEqual(ch.parse_chapter_ranges(" 1 - 3 , 7 ", total=10),
                         [1, 2, 3, 7])


class TestArcSynthesisNoneValence(unittest.TestCase):
    """Regression: the LLM may emit ``"valence": null``; _classify_reagan's
    moving-average ``sum(window)`` then hit ``None + float`` (TypeError at
    synthesis.py:143) and crashed the character stage on every giant — an
    LLM-output-shape-fragility instance. valence None is coalesced to 0.0."""

    def test_classify_reagan_handles_none_valence(self):
        # The exact crash site, deterministic (no LLM): must return a shape, not raise.
        self.assertIsInstance(
            synthesis._classify_reagan([0.1, None, -0.2, None, 0.3]), str)

    def test_classify_arc_handles_none_valence(self):
        # The real call path: a None valence in the trajectory reaches _classify_reagan.
        orig = synthesis._generate_arc_summary
        synthesis._generate_arc_summary = lambda *a, **k: ""  # no LLM in the unit test
        try:
            traj = [
                {"valence": 0.2, "direction": "ascending", "chapter": 1},
                {"valence": None, "direction": "static", "chapter": 2},
                {"valence": -0.3, "direction": "descending", "chapter": 3},
            ]
            entry = {"state_trajectory": traj, "reader_knows": {},
                     "chapters_with_state": [1, 2, 3]}
            arc = synthesis._classify_arc("Heidi", entry, total_chapters=3)
        finally:
            synthesis._generate_arc_summary = orig
        self.assertIsInstance(arc["arc_classification"]["reagan_shape"], str)


class TestContinuityContext(unittest.TestCase):
    """Regression: continuity emits relationship dicts keyed by `target` (not
    `name`); a hard r['name'] crashed Pass-1 extraction → silently dropped the
    character dimension across the corpus (11 done works, see)."""

    def _continuity(self, relationships):
        return {"characters": {"Heidi": {
            "chapters_seen": [1, 2],
            "details": ["a Swiss orphan girl"],
            "relationships": relationships,
        }}}

    def test_target_keyed_dicts_do_not_crash(self):
        # The real continuity shape: {relation, target, type}, no `name` key.
        cont = self._continuity([
            {"target": "Peter", "type": "befriends", "relation": "friend"},
            {"target": "Grandfather", "type": "lives with"},
        ])
        out = extraction._continuity_context(cont, ch_idx=2)
        self.assertIn("Peter", out)
        self.assertIn("Grandfather", out)
        self.assertIn("befriends", out)

    def test_name_keyed_dicts_still_supported(self):
        cont = self._continuity([{"name": "Clara", "type": "friend"}])
        self.assertIn("Clara", extraction._continuity_context(cont, ch_idx=2))

    def test_string_relationships_tolerated(self):
        cont = self._continuity(["knows Peter"])
        self.assertIn("knows Peter", extraction._continuity_context(cont, ch_idx=2))

    def test_dict_missing_both_keys_uses_placeholder(self):
        cont = self._continuity([{"type": "vague bond"}])
        # No crash; placeholder rather than KeyError.
        out = extraction._continuity_context(cont, ch_idx=2)
        self.assertIn("vague bond", out)


class TestArcHealthReversals(unittest.TestCase):
    """Regression for the debate finding: the arc-health detector flagged
    every close-in direction reversal as a severity='error' on the direction-flip
    alone (Gothic oscillation, decadent swings, social entrapment, the murder
    fulcrum). The typed classifier downgrades intentional patterns to info and keeps
    a lone unmotivated reversal as a (downgraded) warning — never a blanket error."""

    def _findings(self, beats, total_chapters=4):
        traj = [{"chapter": c, "direction": d} for c, d in beats]
        arcs = {"arcs": {"C": {"arc_classification": {"weiland_type": "flat"}}}}
        cumulative = {"characters": {"C": {
            "state_trajectory": traj,
            "chapters_with_state": [c for c, _ in beats],
        }}}
        return health.run_health_assessment(arcs, cumulative, {}, total_chapters)["findings"]

    def test_two_reversals_are_oscillation_info_not_error(self):
        f = self._findings([(1, "ascending"), (2, "descending"), (3, "ascending")])
        self.assertEqual([x for x in f if x["severity"] == "error"], [])
        osc = [x for x in f if x["type"] == "arc_oscillation"]
        self.assertEqual(len(osc), 2)
        self.assertTrue(all(x["severity"] == "info" for x in osc))
        self.assertFalse(any(x["type"] == "contradictory_arc" for x in f))

    def test_reversal_at_pivot_beat_is_pivot_info(self):
        f = self._findings([(1, "ascending"), (2, "descending"), (3, "crisis")])
        piv = [x for x in f if x["type"] == "arc_pivot"]
        self.assertEqual(len(piv), 1)
        self.assertEqual(piv[0]["severity"], "info")
        self.assertFalse(any(x["type"] == "contradictory_arc" for x in f))
        self.assertEqual([x for x in f if x["severity"] == "error"], [])

    def test_lone_unmotivated_reversal_still_flags_as_warning(self):
        # Counter-assert: the fix must not blanket-suppress a genuine isolated reversal.
        f = self._findings([(1, "ascending"), (2, "descending")], total_chapters=2)
        ca = [x for x in f if x["type"] == "contradictory_arc"]
        self.assertEqual(len(ca), 1)
        self.assertEqual(ca[0]["severity"], "warning")  # downgraded from error, not gone
        self.assertEqual([x for x in f if x["severity"] == "error"], [])

    def test_no_reversal_no_reversal_findings(self):
        f = self._findings([(1, "ascending"), (2, "ascending"), (3, "ascending")])
        self.assertFalse(any(x["type"] in ("contradictory_arc", "arc_oscillation", "arc_pivot")
                             for x in f))


class TestCumulativeNullFields(unittest.TestCase):
    """Regression: the LLM emits character fields as JSON null (present key,
    null value), e.g. `"actions_under_pressure": null`. `dict.get(k, [])`
    returns the default only when the key is ABSENT, so a present-but-null
    field returned None and `for x in None` crashed update_cumulative ->
    the whole character stage failed with TypeError, leaving briefs degraded
    (cooper_the_pathfinder/lewis_main_street/verne, see cumulative.py:93)."""

    def _extract(self, char_overrides):
        char = {"char_id": "c1"}
        char.update(char_overrides)
        return {"characters": [char]}

    def test_null_actions_under_pressure_does_not_crash(self):
        cum = cumulative.empty_cumulative()
        # The exact field that crashed the live corpus.
        cumulative.update_cumulative(
            cum, self._extract({"actions_under_pressure": None}), 1, "ts")
        self.assertIn("c1", cum["characters"])

    def test_all_iterable_fields_null_do_not_crash(self):
        cum = cumulative.empty_cumulative()
        cumulative.update_cumulative(cum, self._extract({
            "emotional_state": None,
            "internal_change": None,
            "relationships_active": None,
            "psychological_drivers": None,
            "actions_under_pressure": None,
        }), 1, "ts")
        self.assertIn("c1", cum["characters"])

    def test_null_characters_list_does_not_crash(self):
        cum = cumulative.empty_cumulative()
        cumulative.update_cumulative(cum, {"characters": None}, 1, "ts")
        self.assertEqual(cum["characters"], {})

    def test_null_element_in_characters_skipped(self):
        cum = cumulative.empty_cumulative()
        cumulative.update_cumulative(cum, {"characters": [None]}, 1, "ts")
        self.assertEqual(cum["characters"], {})

    def test_well_formed_fields_still_recorded(self):
        # Counter-assert: the fix must not blanket-drop real data.
        cum = cumulative.empty_cumulative()
        cumulative.update_cumulative(cum, self._extract({
            "emotional_state": {"primary": "fear", "valence": -0.5},
            "internal_change": {"direction": "descending", "mechanism": "loss"},
            "relationships_active": [{"with": "c2", "dynamic": "rivalry"}],
            "psychological_drivers": ["revenge"],
            "actions_under_pressure": [{"reveals": "cowardice"}],
        }), 1, "ts")
        rk = cum["characters"]["c1"]["reader_knows"]
        self.assertIn("revenge", rk["unresolved_tensions"])
        self.assertIn("cowardice", rk["established_patterns"])
        self.assertTrue(any("c2" in r for r in rk["key_relationships"]))


class TestExtractChapterShapeVariance(unittest.TestCase):
    """ crash-class (HIT 1): extract_chapter normalizes the LLM's
    `characters` payload before returning. The model may emit `characters` as
    JSON null, with non-dict elements, or with a non-str char_id — any of which
    crashed the `.lower()` / list-comprehension normalize step. Drive the real
    function with a stubbed LLM + a temp manuscript text file."""

    def _run(self, parsed_payload, tmp):
        root = Path(tmp)
        ch_dir = root / "mid1" / "chapters" / "ch01"
        ch_dir.mkdir(parents=True)
        (ch_dir / "text.txt").write_text("Some chapter prose.", encoding="utf-8")
        chapter = {"index": 1, "slug": "ch01", "title": "One"}
        orig_call, orig_parse = extraction.call_llm, extraction.parse_json_fence
        extraction.call_llm = lambda *a, **k: "RAW"
        extraction.parse_json_fence = lambda raw: parsed_payload
        try:
            return extraction.extract_chapter(
                "mid1", chapter, root, {}, {}, {})
        finally:
            extraction.call_llm, extraction.parse_json_fence = orig_call, orig_parse

    def test_null_characters_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            # present-but-null `characters` -> retry loop, not a TypeError crash.
            out = self._run({"characters": None}, tmp)
            self.assertIsNotNone(out)
            self.assertEqual(out["characters"], [])

    def test_non_dict_element_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self._run({"characters": ["junk", None, {"char_id": "Ahab"}]}, tmp)
            self.assertIsNotNone(out)
            self.assertEqual(len(out["characters"]), 1)
            self.assertEqual(out["characters"][0]["char_id"], "char_ahab")

    def test_non_str_char_id_coerced(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self._run({"characters": [{"char_id": 42}]}, tmp)
            self.assertIsNotNone(out)
            # int char_id coerced via str() then prefixed; no .lower() crash.
            self.assertEqual(out["characters"][0]["char_id"], "char_42")

    def test_well_formed_characters_preserved(self):
        # Counter-assert: real character dicts pass through fully, normalized.
        with tempfile.TemporaryDirectory() as tmp:
            out = self._run(
                {"characters": [{"char_id": "Ishmael", "emotional_state": "x"},
                                {"char_id": "char_queequeg"}]}, tmp)
            self.assertEqual(len(out["characters"]), 2)
            self.assertEqual(out["characters"][0]["char_id"], "char_ishmael")
            self.assertEqual(out["characters"][0]["emotional_state"], "x")
            # already-prefixed id is left untouched.
            self.assertEqual(out["characters"][1]["char_id"], "char_queequeg")


class TestContinuityContextNullFields(unittest.TestCase):
    """ crash-class (HIT 2): continuity character `details` /
    `relationships` may arrive present-but-null; `dict.get(k, [])[:n]` returns
    None on a null value -> `for x in None` crash. The `or []` idiom tolerates it."""

    def _cont(self, **fields):
        base = {"chapters_seen": [1, 2]}
        base.update(fields)
        return {"characters": {"Heidi": base}}

    def test_null_details_does_not_crash(self):
        out = extraction._continuity_context(self._cont(details=None), ch_idx=2)
        self.assertIn("Heidi", out)

    def test_null_relationships_does_not_crash(self):
        out = extraction._continuity_context(
            self._cont(relationships=None), ch_idx=2)
        self.assertIn("Heidi", out)

    def test_well_formed_details_and_rels_still_rendered(self):
        out = extraction._continuity_context(
            self._cont(details=["a Swiss orphan"],
                       relationships=[{"target": "Peter", "type": "friend"}]),
            ch_idx=2)
        self.assertIn("a Swiss orphan", out)
        self.assertIn("Peter", out)


class TestOutlineContextNullCharacters(unittest.TestCase):
    """ crash-class (HIT 3): scene `characters_present` may be null or
    contain non-str elements; the join coerces + tolerates both."""

    def _outline(self, present):
        return {"scenes": {"sc1": {"chapter": "ch_02",
                                   "characters_present": present,
                                   "tension": "high"}}}

    def test_null_characters_present_does_not_crash(self):
        out = extraction._outline_context(self._outline(None), ch_idx=2)
        self.assertIn("Scene sc1", out)

    def test_non_str_elements_coerced(self):
        out = extraction._outline_context(self._outline([1, "Clara"]), ch_idx=2)
        self.assertIn("Clara", out)
        self.assertIn("1", out)

    def test_well_formed_characters_present_rendered(self):
        out = extraction._outline_context(
            self._outline(["Heidi", "Peter"]), ch_idx=2)
        self.assertIn("Heidi", out)
        self.assertIn("Peter", out)


class TestNarrativeStructureReadSeam(unittest.TestCase):
    """L2 #5 — read seam + soft prompt-injection summary in the character clerk."""

    def test_load_returns_dict_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ch.MANUSCRIPTS_ROOT = root
            ns = {"narrator_count": 3, "frame_detected": True, "source": "outline"}
            d = root / "mid" / "outline"
            d.mkdir(parents=True)
            (d / "narrative_structure.json").write_text(json.dumps(ns))
            self.assertEqual(ch.load_narrative_structure("mid"), ns)

    def test_load_returns_empty_when_absent(self):
        with tempfile.TemporaryDirectory() as td:
            ch.MANUSCRIPTS_ROOT = Path(td)
            self.assertEqual(ch.load_narrative_structure("nope"), {})

    def test_summary_mentions_narrator_when_multi(self):
        s = ch.narrative_structure_summary(
            {"narrator_count": 3, "frame_detected": True})
        self.assertIn("narrator", s)

    def test_summary_empty_for_single_narrator(self):
        # COUNTER-ASSERT: flat structure → no injected cue.
        self.assertEqual(
            ch.narrative_structure_summary(
                {"narrator_count": 1, "frame_detected": False}), "")


class TestDeterministicNewPrefixMerges(unittest.TestCase):
    """The no-LLM `new_`-prefix artifact collapse wired into cmd_synthesize. Guards: it catches the certain artifact, refuses the parent/
    child and ambiguous cases, folds trajectories correctly, and never calls
    the LLM backend (it must be safe to run on an occupied local lane)."""

    @staticmethod
    def _cum(*cids):
        return {"characters": {
            c: {"state_trajectory": [], "chapters_with_state": [1],
                "reader_knows": {}} for c in cids}}

    def test_detects_new_prefix_artifact(self):
        import coreference
        groups = coreference.deterministic_new_prefix_merges(
            self._cum("char_aunt_march", "char_new_aunt_march", "char_jo"))
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["canonical_char_id"], "char_aunt_march")
        self.assertEqual(groups[0]["duplicate_char_ids"], ["char_new_aunt_march"])

    def test_does_not_merge_parent_child(self):
        # char_simone vs char_simone_father differ by a real token, not `new`.
        import coreference
        self.assertEqual(coreference.deterministic_new_prefix_merges(
            self._cum("char_simone", "char_simone_father")), [])

    def test_no_base_means_no_merge(self):
        # char_new_X with no char_X present → nothing certain to merge.
        import coreference
        self.assertEqual(coreference.deterministic_new_prefix_merges(
            self._cum("char_new_safie")), [])

    def test_ambiguous_base_skipped(self):
        # two non-`new` ids share the base token set → ambiguous, never auto-merge.
        import coreference
        self.assertEqual(coreference.deterministic_new_prefix_merges(
            self._cum("char_aunt_march", "char_march_aunt",
                      "char_new_aunt_march")), [])

    def test_apply_collapses_and_folds_trajectory(self):
        import coreference
        cum = {"characters": {
            "char_aunt_march": {"state_trajectory": [{"chapter": 1, "valence": 0.1}],
                                "chapters_with_state": [1], "reader_knows": {}},
            "char_new_aunt_march": {"state_trajectory": [{"chapter": 5, "valence": 0.4}],
                                    "chapters_with_state": [5], "reader_knows": {}},
        }}
        groups = coreference.deterministic_new_prefix_merges(cum)
        remap = coreference.apply_merge_groups(cum, groups)
        self.assertEqual(remap, {"char_new_aunt_march": "char_aunt_march"})
        self.assertNotIn("char_new_aunt_march", cum["characters"])
        traj = cum["characters"]["char_aunt_march"]["state_trajectory"]
        self.assertEqual([t["chapter"] for t in traj], [1, 5])

    def test_no_llm_call(self):
        # The deterministic pass must not touch the LLM backend (lane-free, $0).
        import coreference
        orig = coreference.call_llm

        def _boom(*a, **k):
            raise AssertionError("deterministic pass must not call the LLM")

        coreference.call_llm = _boom
        try:
            coreference.deterministic_new_prefix_merges(
                self._cum("char_x", "char_new_x"))
        finally:
            coreference.call_llm = orig


if __name__ == "__main__":
    unittest.main()
