#!/usr/bin/env python3
"""Isolated unit tests for outline-clerk's pure logic (A5 coverage).

Covers the deterministic, dependency-free surface — slug normalization, the
character index, and the three prompt-context builders (character / fact /
registry / targeted) — without touching the LLM, the event store, or the
filesystem. Stdlib only, so it runs under system python (the module imports
cleanly without a venv). The LLM-bound paths (extract_chapter, enrich, render)
are exercised by the e2e brief rung, not here.

Run: python3 test_outline_clerk.py
"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outline_clerk as oc
import llm_backends


class TestSlugify(unittest.TestCase):
    def test_multiword_name(self):
        self.assertEqual(oc._slugify("Elena De Vries"), "char_elena_de_vries")

    def test_punctuation_and_case_collapse(self):
        self.assertEqual(oc._slugify("  O'Brien-Smith! "), "char_o_brien_smith")

    def test_empty_name_falls_back(self):
        self.assertEqual(oc._slugify("   "), "char_unknown")
        self.assertEqual(oc._slugify("!!!"), "char_unknown")


class TestBuildCharacterIndex(unittest.TestCase):
    def test_full_name_and_long_parts_indexed(self):
        inv = {"characters": {"Elena De Vries": {}}}
        idx = oc.build_character_index(inv)
        self.assertEqual(idx["elena de vries"], "char_elena_de_vries")
        # long name parts get short-form entries
        self.assertEqual(idx["elena"], "char_elena_de_vries")
        self.assertEqual(idx["vries"], "char_elena_de_vries")

    def test_short_parts_skipped(self):
        # "De" (2 chars) is an initial-ish short form and must not be indexed
        inv = {"characters": {"Elena De Vries": {}}}
        idx = oc.build_character_index(inv)
        self.assertNotIn("de", idx)

    def test_first_writer_wins_for_shared_short_form(self):
        inv = {"characters": {"Anna Smith": {}, "Anna Jones": {}}}
        idx = oc.build_character_index(inv)
        # setdefault → the first "Anna" registered keeps the slot
        self.assertEqual(idx["anna"], "char_anna_smith")


class TestBuildCharacterContext(unittest.TestCase):
    def test_sorted_by_first_seen_with_details(self):
        inv = {"characters": {
            "Buck": {"first_seen": 2, "details": ["a sled dog", "grows wild", "x", "ignored4th"]},
            "Curly": {"first_seen": 1, "details": []},
        }}
        out = oc.build_character_context(inv)
        self.assertTrue(out.startswith("KNOWN CHARACTERS:"))
        # Curly (first_seen 1) precedes Buck (first_seen 2)
        self.assertLess(out.index("Curly"), out.index("Buck"))
        # only first 3 details rendered
        self.assertIn("a sled dog; grows wild; x", out)
        self.assertNotIn("ignored4th", out)

    def test_truncated_to_max_chars(self):
        inv = {"characters": {f"Name{i}": {"first_seen": i} for i in range(50)}}
        self.assertLessEqual(len(oc.build_character_context(inv, max_chars=120)), 120)


class TestBuildFactContext(unittest.TestCase):
    def test_only_facts_before_chapter_included(self):
        inv = {"established_facts": [
            {"fact": "Set in the Yukon", "source_chapter": 1},
            {"fact": "A future reveal", "source_chapter": 5},
        ]}
        out = oc.build_fact_context(inv, up_to_chapter=3)
        self.assertIn("Set in the Yukon", out)
        self.assertNotIn("A future reveal", out)

    def test_timeline_events_rendered_and_capped(self):
        inv = {"timeline": [
            {"event": f"event {i}", "source_chapter": 1} for i in range(20)
        ]}
        out = oc.build_fact_context(inv, up_to_chapter=2)
        self.assertIn("TIMELINE EVENTS:", out)
        # only the last 15 are kept → "event 0" drops out
        self.assertNotIn("event 0:", out)


class TestBuildCompactRegistry(unittest.TestCase):
    def test_threads_themes_open_seeds(self):
        outline = {
            "plot_threads": {"pt1": {"name": "Escape", "resolved": True}},
            "themes": {"th1": {"name": "Survival"}},
            "seeds": {"s1": {"description": "a hidden knife", "planted": "ch1"},
                      "s2": {"description": "paid off", "paid": True}},
        }
        out = oc.build_compact_registry(outline)
        self.assertIn("pt1 (Escape, resolved)", out)
        self.assertIn("th1 (Survival)", out)
        self.assertIn("s1 (planted ch1", out)
        self.assertNotIn("s2", out)  # paid seeds excluded


class TestBuildTargetedContext(unittest.TestCase):
    def test_open_seed_details_always_included(self):
        outline = {"seeds": {"s1": {"description": "a hidden knife",
                                    "planted": "ch1", "plot_thread": "pt1"}}}
        out = oc.build_targeted_context(outline, chapter_text="", char_index={},
                                        prev_chapters=[])
        self.assertIn("OPEN SEED DETAILS:", out)
        self.assertIn("a hidden knife", out)

    def test_active_thread_from_adjacent_scene(self):
        outline = {
            "scenes": {"sc1": {"chapter": "ch1", "plot_threads": ["pt1"]}},
            "plot_threads": {"pt1": {"name": "Escape", "summary": "the long run"}},
        }
        out = oc.build_targeted_context(outline, chapter_text="", char_index={},
                                        prev_chapters=["ch1"])
        self.assertIn("ACTIVE THREAD DETAILS:", out)
        self.assertIn("pt1: Escape", out)


def _minimal_extraction(ch_idx: int) -> dict:
    """A schema-shaped per-chapter extraction (the per_chapter/*.json payload),
    minimal but sufficient for _merge_extraction_into_outline."""
    return {
        "scenes": [{
            "sequence": 1, "confirmed_break": True,
            "location": f"loc{ch_idx}", "time_marker": "",
            "characters_present": ["Anna"], "plot_threads": [],
            "themes": [], "continuity_refs": [], "seeds_planted": [],
            "seeds_paid": [], "tension": "rising",
            "summary": f"scene in chapter {ch_idx}",
        }],
        "chapter_pov": None,
        "chapter_summary": f"summary {ch_idx}",
        "new_plot_threads": [], "new_themes": [], "character_arc_beats": [],
    }


class TestA6ResumeCheckpoint(unittest.TestCase):
    """A6 long-narrative robustness: per_chapter/*.json is the resume key.

    A build re-run (the pipeline's redispatch-after-timeout path) must reload
    existing per-chapter checkpoints WITHOUT re-calling the LLM, so a giant
    finishes across attempts instead of restarting from scratch. These tests
    drive the real cmd_build against a synthesized manuscript, stubbing only the
    network seams (phase2 extraction + the Discord webhook)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._orig_root = llm_backends.MANUSCRIPTS_ROOT
        llm_backends.MANUSCRIPTS_ROOT = self.root  # manuscript_dir reads this
        # Stub the Discord webhook so a test never emits an outbound message.
        mod = types.ModuleType("shared.discord_post")
        mod.post_as_webhook = lambda *a, **k: True
        mod.post = lambda *a, **k: True
        sys.modules["shared.discord_post"] = mod
        self.mid = "TEST_a6_resume_work"
        self.n = 6

    def tearDown(self):
        llm_backends.MANUSCRIPTS_ROOT = self._orig_root
        sys.modules.pop("shared.discord_post", None)
        self._tmp.cleanup()

    def _make_manuscript(self, checkpoint_indices):
        mdir = self.root / self.mid
        (mdir / "chapters").mkdir(parents=True)
        chapters = []
        for i in range(1, self.n + 1):
            slug = f"chapter_{i:02d}"
            (mdir / "chapters" / slug).mkdir()
            (mdir / "chapters" / slug / "text.txt").write_text(
                f"Body of chapter {i}. " * 20, encoding="utf-8")
            chapters.append({"index": i, "title": f"Chapter {i}",
                             "slug": slug, "word_count": 60})
        (mdir / "manifest.json").write_text(json.dumps({
            "manuscript_id": self.mid, "author": "Test",
            "chapter_count": self.n, "chapters": chapters}))
        per_ch = mdir / "outline" / "per_chapter"
        per_ch.mkdir(parents=True)
        for i in checkpoint_indices:
            (per_ch / f"chapter_{i:02d}.json").write_text(
                json.dumps(_minimal_extraction(i)))
        return mdir

    def _args(self, force=False, parallel=0):
        return oc.argparse.Namespace(
            manuscript_id=self.mid, model="qwen", chapters=None, force=force,
            parallel=parallel)

    def _outline(self):
        return json.loads(
            (self.root / self.mid / "outline" / "outline.json").read_text())

    def test_p1b_parallel_output_matches_serial(self):
        # P1b: --parallel N pre-extracts pending chapters concurrently, then the
        # sequential loop merges them in CHAPTER order. With a state-independent stub
        # (as here), the merged outline is identical to the serial path — proving the
        # plumbing (concurrent dispatch + order-preserving merge) is correct. The
        # reverse-staggered sleep makes completion order the REVERSE of chapter order,
        # so a pass proves order-independence, not merely that it ran. (NOTE: a REAL
        # state-dependent extractor would differ — that's the documented faithfulness
        # trade; the stub isolates the plumbing.)
        import time as _time
        self._make_manuscript([])

        def _make_stub(log):
            def _stub(sk, *a, **k):
                log.append(sk["index"])
                _time.sleep(0.01 * (self.n + 1 - sk["index"]))
                return _minimal_extraction(sk["index"])
            return _stub

        orig = oc.phase2_extract_chapter
        try:
            s_log = []
            oc.phase2_extract_chapter = _make_stub(s_log)
            self.assertEqual(oc.cmd_build(self._args(force=True)), 0)
            outline_s = self._outline()

            p_log = []
            oc.phase2_extract_chapter = _make_stub(p_log)
            self.assertEqual(oc.cmd_build(self._args(force=True, parallel=4)), 0)
            outline_p = self._outline()
        finally:
            oc.phase2_extract_chapter = orig

        self.assertEqual(outline_s["chapters"], outline_p["chapters"])
        self.assertEqual(outline_s["scenes"], outline_p["scenes"])
        # Every pending chapter was dispatched to the pool.
        self.assertEqual(sorted(p_log), list(range(1, self.n + 1)))

    def test_p1b_parallel_one_is_serial(self):
        # COUNTER-ASSERT: --parallel<=1 (the default, and what the pipeline + in-flight
        # giants invoke) takes the inline serial path, never the pool → non-disruptive.
        self._make_manuscript([])
        log = []
        orig = oc.phase2_extract_chapter

        def _stub(sk, *a, **k):
            log.append(sk["index"])
            return _minimal_extraction(sk["index"])
        oc.phase2_extract_chapter = _stub
        try:
            self.assertEqual(oc.cmd_build(self._args(parallel=1)), 0)
        finally:
            oc.phase2_extract_chapter = orig
        self.assertEqual(log, list(range(1, self.n + 1)))  # strictly in-order

    def test_full_resume_makes_no_extraction_call(self):
        # All 6 checkpoints present → a re-run must call the LLM zero times and
        # still produce a complete outline (validates the resumed-counts-as-yield
        # guard: extracted==0, resumed==6).
        self._make_manuscript(range(1, self.n + 1))
        calls = []
        orig = oc.phase2_extract_chapter
        def _boom(*a, **k):
            calls.append(1)
            raise AssertionError("LLM extraction called during full resume")
        oc.phase2_extract_chapter = _boom
        try:
            rc = oc.cmd_build(self._args())
        finally:
            oc.phase2_extract_chapter = orig
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [])
        self.assertEqual(len(self._outline()["chapters"]), self.n)

    def test_partial_resume_extracts_only_missing_in_order(self):
        # Checkpoints 1-3 present, 4-6 missing → only 4,5,6 get extracted, in
        # order, and all 6 end up checkpointed.
        self._make_manuscript([1, 2, 3])
        extracted_idx = []
        orig = oc.phase2_extract_chapter
        def _stub(sk, *a, **k):
            extracted_idx.append(sk["index"])
            return _minimal_extraction(sk["index"])
        oc.phase2_extract_chapter = _stub
        try:
            rc = oc.cmd_build(self._args())
        finally:
            oc.phase2_extract_chapter = orig
        self.assertEqual(rc, 0)
        self.assertEqual(extracted_idx, [4, 5, 6])
        per_ch = self.root / self.mid / "outline" / "per_chapter"
        self.assertEqual(len(list(per_ch.glob("chapter_*.json"))), self.n)
        self.assertEqual(len(self._outline()["chapters"]), self.n)

    def test_force_ignores_checkpoints(self):
        # --force re-extracts every chapter even when all checkpoints exist.
        self._make_manuscript(range(1, self.n + 1))
        extracted_idx = []
        orig = oc.phase2_extract_chapter
        def _stub(sk, *a, **k):
            extracted_idx.append(sk["index"])
            return _minimal_extraction(sk["index"])
        oc.phase2_extract_chapter = _stub
        try:
            rc = oc.cmd_build(self._args(force=True))
        finally:
            oc.phase2_extract_chapter = orig
        self.assertEqual(rc, 0)
        self.assertEqual(extracted_idx, list(range(1, self.n + 1)))

    def test_corrupt_checkpoint_is_re_extracted(self):
        # A truncated/corrupt checkpoint must not wedge the build — it falls
        # back to a fresh extraction for that chapter only.
        self._make_manuscript(range(1, self.n + 1))
        bad = self.root / self.mid / "outline" / "per_chapter" / "chapter_03.json"
        bad.write_text("{not valid json")
        extracted_idx = []
        orig = oc.phase2_extract_chapter
        def _stub(sk, *a, **k):
            extracted_idx.append(sk["index"])
            return _minimal_extraction(sk["index"])
        oc.phase2_extract_chapter = _stub
        try:
            rc = oc.cmd_build(self._args())
        finally:
            oc.phase2_extract_chapter = orig
        self.assertEqual(rc, 0)
        self.assertEqual(extracted_idx, [3])  # only the corrupt one re-extracted


class TestA6CheckpointValidity(unittest.TestCase):
    """A6 hardening (Codex/Claude-wf findings): a resumable checkpoint must be
    shape-valid AND, if it carries identity, match this chapter — so a garbage
    `{}` can't overwrite a good outline and a re-split can't silently merge a
    stale extraction under the wrong chapter."""

    def _sk(self, index=1, text="chapter one text"):
        return {"index": index, "title": f"c{index}", "slug": f"c{index}",
                "text": text, "word_count": 3, "scene_count": 1}

    def test_real_extraction_shape_is_valid(self):
        self.assertTrue(oc._checkpoint_valid({"scenes": [{"x": 1}]}, self._sk()))
        self.assertTrue(oc._checkpoint_valid({"scenes": []}, self._sk()))  # empty but real shape

    def test_garbage_is_rejected(self):
        for bad in ({}, None, [], "scenes", 7, {"not_scenes": 1},
                    {"scenes": "nope"}):
            self.assertFalse(oc._checkpoint_valid(bad, self._sk()),
                             f"{bad!r} must be rejected")

    def test_identity_envelope_must_match(self):
        sk = self._sk(index=5, text="the real chapter five")
        good = {"scenes": [], "_ckpt": {
            "schema": oc.CHECKPOINT_SCHEMA, "index": 5,
            "source_sha": oc._source_sha("the real chapter five")}}
        self.assertTrue(oc._checkpoint_valid(good, sk))
        # wrong chapter index (a re-split shifted positions)
        wrong_idx = {"scenes": [], "_ckpt": {
            "schema": oc.CHECKPOINT_SCHEMA, "index": 4,
            "source_sha": oc._source_sha("the real chapter five")}}
        self.assertFalse(oc._checkpoint_valid(wrong_idx, sk))
        # wrong source hash (the chapter text changed under the same position)
        wrong_src = {"scenes": [], "_ckpt": {
            "schema": oc.CHECKPOINT_SCHEMA, "index": 5,
            "source_sha": oc._source_sha("DIFFERENT TEXT")}}
        self.assertFalse(oc._checkpoint_valid(wrong_src, sk))
        # stale schema
        wrong_schema = {"scenes": [], "_ckpt": {
            "schema": oc.CHECKPOINT_SCHEMA + 1, "index": 5,
            "source_sha": oc._source_sha("the real chapter five")}}
        self.assertFalse(oc._checkpoint_valid(wrong_schema, sk))

    def test_legacy_checkpoint_without_envelope_is_accepted_on_shape(self):
        # the existing on-disk giant per_chapter sets have no _ckpt envelope; they
        # must still resume (only shape is checked when identity is absent).
        legacy = {"scenes": [{"a": 1}], "chapter_summary": "s"}
        self.assertTrue(oc._checkpoint_valid(legacy, self._sk()))


class TestMergeNullSafety(unittest.TestCase):
    """ crash-class (sweep HIT 5/6): the LLM emits list fields as null or
    a non-dict element; _merge_extraction_into_outline must skip/tolerate AND
    still record well-formed data."""

    def _ro(self):
        return {"seeds": {}, "scenes": {}, "chapters": {}, "plot_threads": {},
                "themes": {}, "character_arcs": {}}

    def test_null_iterable_fields_do_not_crash(self):
        ro = self._ro()
        oc._merge_extraction_into_outline(
            {"scenes": None, "new_plot_threads": None, "new_themes": None,
             "character_arc_beats": None}, 1, "Ch1", 1, ro)
        self.assertIn("ch_01", ro["chapters"])  # chapter still registered

    def test_non_dict_elements_skipped(self):
        ro = self._ro()
        oc._merge_extraction_into_outline({
            "scenes": ["not a dict",
                       {"sequence": 1, "seeds_planted": None, "seeds_paid": None}],
            "new_plot_threads": ["bad", {"slug": "quest"}],
            "new_themes": [None, {"slug": "loss"}],
            "character_arc_beats": ["x", {"char_id": "char_a", "position": "rise"}],
        }, 2, "Ch2", 1, ro)
        self.assertIn("quest", ro["plot_threads"])
        self.assertIn("loss", ro["themes"])
        self.assertIn("char_a", ro["character_arcs"])

    def test_well_formed_still_recorded(self):
        # counter-assert: the guards must not blanket-drop real data.
        ro = self._ro()
        oc._merge_extraction_into_outline({
            "scenes": [{"sequence": 1,
                        "seeds_planted": [{"slug": "gun", "type": "foreshadowing"}]}],
        }, 3, "Ch3", 1, ro)
        self.assertIn("gun", ro["seeds"])


class TestNarrativeStructure(unittest.TestCase):
    """L2 #5 — deterministic frame/multi-narrator detection (the producer)."""

    @staticmethod
    def _outline(chapters, plot_threads=None):
        return {"chapters": chapters,
                "plot_threads": plot_threads or {}}

    def _frankenstein(self):
        # walton×1, victor×18 + 1 misspelling-variant, creature×6 + a typed
        # framing thread (the real-data shape the ticket calls out).
        chapters = {}
        i = 0
        chapters[f"ch_{i:02d}"] = {"pov": "Robert Walton"}; i += 1
        for _ in range(18):
            chapters[f"ch_{i:02d}"] = {"pov": "Victor Frankenstein"}; i += 1
        chapters[f"ch_{i:02d}"] = {"pov": "Victor Frankestein"}; i += 1  # misspelling
        for _ in range(6):
            chapters[f"ch_{i:02d}"] = {"pov": "The Creature"}; i += 1
        return self._outline(chapters, {"walton_frame": {"type": "framing"}})

    def test_frankenstein_three_narrators_frame_multipov(self):
        ns = oc.compute_narrative_structure(self._frankenstein())
        self.assertEqual(ns["narrator_count"], 3)
        self.assertTrue(ns["frame_detected"])
        self.assertTrue(ns["multi_pov"])
        self.assertEqual(ns["source"], "outline")
        self.assertEqual(ns["framing_threads"], ["walton_frame"])
        # the misspelling-variant folded into Victor (19 chapters), not a 4th.
        victor = next(n for n in ns["narrators"] if n["pov_id"] == "Victor Frankenstein")
        self.assertEqual(victor["chapter_count"], 19)

    def test_jane_eyre_single_narrator_not_overcounted(self):
        # COUNTER-ASSERT (over-suppression guard works the OTHER way too): nine
        # misspelling-variant pov values for ONE narrator must normalize to a
        # single narrator with NO frame — proves the producer doesn't false-
        # positive a frame on spelling noise.
        variants = ["Jane Eyre", "Jane Eyer", "Jane Erye", "Jane Ayre",
                    "Jane Eayre", "jane eyre", "Jane  Eyre", "JANE EYRE",
                    "Jane Eyre "]
        chapters = {f"ch_{j:02d}": {"pov": variants[j % len(variants)]}
                    for j in range(38)}
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 1)
        self.assertFalse(ns["frame_detected"])
        self.assertFalse(ns["multi_pov"])

    def test_real_slug_misspelling_variants_fold_to_one(self):
        # REAL-DATA shape: outline pov values are char_* slugs, not display
        # names. The prior tests only used space-separated names, so the slug
        # form (where `\w` keeps underscores → a whole slug is one token) went
        # uncaught and the real Jane Eyre over-counted to 4 narrators. Nine
        # char_* misspelling variants of ONE narrator must fold to a single
        # narrator with no frame.
        variants = ["char_jane_eyre", "char_i_jane_eyre", "char_i_jane_ideyre",
                    "char_miss_eyre", "char_i_jane_yeir", "char_jane_ye_re",
                    "char_i_jane_yeire", "char_i_jane_ye_re", "char_i_jane_ide"]
        # weight the real distribution so each variant clears/floors as in prod.
        counts = [9, 12, 1, 7, 1, 3, 1, 1, 1]
        chapters, j = {}, 0
        for v, c in zip(variants, counts):
            for _ in range(c):
                chapters[f"ch_{j:02d}"] = {"pov": v}
                j += 1
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 1)
        self.assertFalse(ns["frame_detected"])

    def test_same_surname_family_members_stay_separate(self):
        # The dangerous case the underscore split risks: two DISTINCT people who
        # share a family/given name must NOT collapse into one narrator. Gould
        # spouses (Nostromo) + Rostov siblings (War & Peace) + two Georges all
        # share a token but are different characters. A bare shared-token fold
        # would wrongly merge them to 1; the _ns_same_narrator discriminator
        # (distinctive remainder must be a spelling variant, not a different name)
        # keeps them apart.
        chapters, j = {}, 0
        for v, c in [("char_charles_gould", 10), ("char_emilia_gould", 8),
                     ("char_nicholas_rostov", 6), ("char_petya_rostov", 5)]:
            for _ in range(c):
                chapters[f"ch_{j:02d}"] = {"pov": v}
                j += 1
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 4)  # none of the four fold

    def test_short_form_and_variant_fold_but_distinct_name_does_not(self):
        # Directly pin the discriminator: "Huckleberry Finn"/"Huck Finn" (short
        # form) fold; "Eyre"/"Eyer" (misspelling) fold; "Gould"-sharing spouses
        # do not.
        self.assertTrue(oc._ns_same_narrator(
            frozenset({"huckleberry", "finn"}), frozenset({"huck", "finn"})))
        self.assertTrue(oc._ns_same_narrator(
            frozenset({"jane", "eyre"}), frozenset({"jane", "eyer"})))
        self.assertFalse(oc._ns_same_narrator(
            frozenset({"charles", "gould"}), frozenset({"emilia", "gould"})))
        # subset (a short form with no extra token) folds; no shared token does not
        self.assertTrue(oc._ns_same_narrator(
            frozenset({"huck"}), frozenset({"huck", "finn"})))
        self.assertFalse(oc._ns_same_narrator(
            frozenset({"victor"}), frozenset({"creature"})))

    def test_single_pov_homogeneous(self):
        chapters = {f"ch_{j:02d}": {"pov": "Ishmael"} for j in range(20)}
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 1)
        self.assertFalse(ns["frame_detected"])

    def test_orphan_single_chapter_pov_floored_when_no_frame(self):
        # A lone one-off misspelling that shares no token with the main cluster
        # and anchors no framing thread is below the coverage floor → dropped.
        chapters = {f"ch_{j:02d}": {"pov": "Pip"} for j in range(20)}
        chapters["ch_99"] = {"pov": "Zxqv"}  # orphan, 1 chapter, no frame
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 1)

    def test_multi_pov_without_framing_thread_still_frame_detected(self):
        # narrator_count>=2 alone sets frame_detected/multi_pov (the producer
        # must work even when no plot_thread is typed "framing").
        chapters = {}
        for _ in range(10):
            chapters[f"ch_{len(chapters):02d}"] = {"pov": "Alice"}
        for _ in range(10):
            chapters[f"ch_{len(chapters):02d}"] = {"pov": "Bob"}
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 2)
        self.assertTrue(ns["frame_detected"])
        self.assertTrue(ns["multi_pov"])

    def test_omniscient_label_suppresses_count_based_frame(self):
        # War & Peace shape: many focalization POVs under one omniscient voice +
        # an explicit "omniscient" pov label, NO typed framing thread. The
        # omniscient label is narration, not a character-narrator: it is dropped
        # from the narrator list/count, and its presence suppresses the
        # count-based frame false-positive. multi_pov stays true (it IS multi-POV).
        chapters, j = {}, 0
        for v, c in [("char_pierre", 12), ("char_andrew", 10),
                     ("char_natasha", 6), ("omniscient", 5)]:
            for _ in range(c):
                chapters[f"ch_{j:03d}"] = {"pov": v}
                j += 1
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 3)  # omniscient dropped
        self.assertNotIn("omniscient",
                         [n["pov_id"] for n in ns["narrators"]])
        self.assertFalse(ns["frame_detected"])     # the false positive is gone
        self.assertTrue(ns["multi_pov"])

    def test_omniscient_with_real_framing_thread_keeps_frame(self):
        # A typed framing thread always wins, even with an omniscient label.
        chapters, j = {}, 0
        for v, c in [("char_a", 8), ("char_b", 8), ("omniscient", 4)]:
            for _ in range(c):
                chapters[f"ch_{j:03d}"] = {"pov": v}
                j += 1
        ns = oc.compute_narrative_structure(
            self._outline(chapters, {"frame_thread": {"type": "framing"}}))
        self.assertTrue(ns["frame_detected"])

    def test_compound_omniscient_narrator_label_detected(self):
        # The label appears in the wild as a compound slug too
        # ("char_narrator_omniscient", "char_omniscient_narrator").
        chapters, j = {}, 0
        for v, c in [("char_hester", 10), ("char_dimmesdale", 8),
                     ("char_narrator_omniscient", 6)]:
            for _ in range(c):
                chapters[f"ch_{j:03d}"] = {"pov": v}
                j += 1
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertEqual(ns["narrator_count"], 2)
        self.assertFalse(ns["frame_detected"])

    def test_multiple_label_is_not_treated_as_omniscient(self):
        # NON-REGRESSION guard (Dracula): a genuine multi-narrator frame whose
        # extractor wrote a "multiple" pov must KEEP its frame — only the literal
        # "omniscient" marker suppresses. "multiple" stays a narrator.
        chapters, j = {}, 0
        for v, c in [("char_seward", 11), ("char_jonathan", 7),
                     ("mina_murray", 4), ("multiple", 2)]:
            for _ in range(c):
                chapters[f"ch_{j:03d}"] = {"pov": v}
                j += 1
        ns = oc.compute_narrative_structure(self._outline(chapters))
        self.assertTrue(ns["frame_detected"])
        self.assertTrue(ns["multi_pov"])
        self.assertEqual(ns["narrator_count"], 4)  # "multiple" not dropped
        self.assertEqual(ns["framing_threads"], [])

    def test_save_writes_narrative_structure_json(self):
        # Producer path is wired into the build → narrative_structure.json lands
        # next to outline.json with a narrator_count.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            llm_backends.MANUSCRIPTS_ROOT = root  # manuscript_dir reads this
            ns = oc.compute_narrative_structure(self._frankenstein())
            oc.save_narrative_structure("mid_x", ns)
            p = root / "mid_x" / "outline" / "narrative_structure.json"
            self.assertTrue(p.exists())
            saved = json.loads(p.read_text())
            self.assertEqual(saved["narrator_count"], 3)
            self.assertEqual(saved["source"], "outline")


class TestNarratorOvercountFold(unittest.TestCase):
    """FIX A — collapse focalized-character POVs under one omniscient narrator,
    gated on the voice clerk's narration signal (third-dominant, no real
    person-shift). Genuine multi-narrator frames must survive."""

    @staticmethod
    def _outline(chapters, plot_threads=None):
        return {"chapters": chapters, "plot_threads": plot_threads or {}}

    @staticmethod
    def _omni_third(chapters, plot_threads=None):
        """Multi-focalization third-person book: many char_* POVs, all third."""
        out = {}
        for v, c in chapters:
            for _ in range(c):
                out[f"ch_{len(out):03d}"] = {"pov": v}
        return {"chapters": out, "plot_threads": plot_threads or {}}

    def test_madame_bovary_shape_collapses_to_one(self):
        # Real Madame Bovary shape: char_emma×23 + char_charles×7, narration
        # third-dominant with NO person-shift → one omniscient narrator, no frame.
        ol = self._omni_third([("char_emma", 23), ("char_charles", 7)])
        narration = {"dominant": "third", "shifts": False,
                     "distribution": {"third": 30}, "chapters": 30}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 1)
        self.assertFalse(ns["frame_detected"])
        self.assertFalse(ns["multi_pov"])
        # collapsed narrator keeps the head (highest-count) label + summed chapters
        self.assertEqual(ns["narrators"][0]["pov_id"], "char_emma")
        self.assertEqual(ns["narrators"][0]["chapter_count"], 30)

    def test_anna_karenina_negligible_first_person_still_collapses(self):
        # Real Anna Karenina shape: many focalized POVs, narration third-dominant
        # but shifts=True because 6/239 chapters read first-person (stray dialogue
        # `I`, ~2.5% — below the noise floor). The fold still fires → 1 narrator.
        ol = self._omni_third([
            ("char_levin", 95), ("char_anna", 33), ("char_vronsky", 30),
            ("char_dolly", 16), ("char_karenin", 16), ("char_kitty", 15),
        ])
        narration = {"dominant": "third", "shifts": True,
                     "distribution": {"mixed": 75, "third": 158, "first": 6},
                     "chapters": 239}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 1)
        self.assertFalse(ns["frame_detected"])

    def test_substantial_first_person_stratum_stays_multi(self):
        # Person-SHIFT guard: a third-dominant book with a SUBSTANTIAL first-person
        # stratum (above the noise floor) is a genuine embedded-narrator frame and
        # must NOT collapse.
        ol = self._omni_third([("char_a", 30), ("char_b", 20)])
        narration = {"dominant": "third", "shifts": True,
                     "distribution": {"third": 30, "first": 20}, "chapters": 50}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 2)

    def test_first_person_dominant_frame_not_collapsed(self):
        # Frankenstein-like: first/mixed-dominant narration (each narrator speaks
        # first-person) is a genuine multi-narrator frame → never collapsed.
        ol = self._omni_third([("char_walton", 4), ("char_victor", 18),
                               ("char_creature", 6)])
        narration = {"dominant": "first", "shifts": True,
                     "distribution": {"first": 20, "third": 8}, "chapters": 28}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 3)
        self.assertTrue(ns["frame_detected"])

    def test_typed_framing_thread_blocks_collapse(self):
        # A typed framing thread always wins — even with third-dominant narration
        # the fold must NOT erase a genuine frame.
        ol = self._omni_third(
            [("char_a", 10), ("char_b", 8)],
            plot_threads={"the_frame": {"type": "framing"}})
        narration = {"dominant": "third", "shifts": False,
                     "distribution": {"third": 18}, "chapters": 18}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 2)
        self.assertTrue(ns["frame_detected"])

    def test_single_pov_first_person_retrospective_is_noop(self):
        # My Ántonia edge case: a first-person-retrospective novel can read
        # 'third'-dominant by pronoun ratio, but it already has ONE pov
        # (char_i_...). The <=1 guard makes the fold a no-op — no fabricated merge.
        ol = self._omni_third([("char_i_jim_burden", 20)])
        narration = {"dominant": "third", "shifts": False,
                     "distribution": {"third": 20}, "chapters": 20}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 1)
        self.assertFalse(ns["frame_detected"])

    def test_absent_narration_is_noop(self):
        # No voice signal yet → conservative no-op (must not collapse a possibly
        # genuine multi-narrator book on absent evidence). Same result as the
        # pre-fix behavior.
        ol = self._omni_third([("char_a", 10), ("char_b", 8)])
        ns = oc.compute_narrative_structure(ol, narration=None)
        self.assertEqual(ns["narrator_count"], 2)

    def test_mixed_dominant_narration_does_not_collapse(self):
        # Middlemarch's voice signal is mixed-dominant (not third) — the fold's
        # precondition (dominant=='third') is not met, so the count is unchanged.
        ol = self._omni_third([("char_a", 30), ("char_b", 16), ("char_c", 8)])
        narration = {"dominant": "mixed", "shifts": True,
                     "distribution": {"first": 4, "mixed": 54, "third": 28},
                     "chapters": 86}
        ns = oc.compute_narrative_structure(ol, narration=narration)
        self.assertEqual(ns["narrator_count"], 3)

    def test_helper_single_omniscient_predicate(self):
        # Pin the discriminator directly.
        self.assertTrue(oc._narration_is_single_omniscient(
            {"dominant": "third", "shifts": False}))
        self.assertTrue(oc._narration_is_single_omniscient(
            {"dominant": "third", "shifts": True,
             "distribution": {"third": 158, "first": 6, "mixed": 75}}))
        self.assertFalse(oc._narration_is_single_omniscient(
            {"dominant": "third", "shifts": True,
             "distribution": {"third": 30, "first": 20}}))
        self.assertFalse(oc._narration_is_single_omniscient(
            {"dominant": "first", "shifts": False}))
        self.assertFalse(oc._narration_is_single_omniscient(None))
        self.assertFalse(oc._narration_is_single_omniscient({}))


class TestDramaNarratorCount(unittest.TestCase):
    """FIX B — A11 dramatic form: a play has no narrator → narrator_count None,
    not a category-error 0."""

    @staticmethod
    def _outline(chapters, plot_threads=None):
        return {"chapters": chapters, "plot_threads": plot_threads or {}}

    def test_drama_emits_none_not_zero(self):
        # A drama outline with no pov values would yield 0 narrators; form='drama'
        # turns that into None (the brief renders 'n/a — dramatic form').
        chapters = {f"ch_{j:02d}": {"pov": None} for j in range(5)}
        ns = oc.compute_narrative_structure(
            self._outline(chapters), form="drama")
        self.assertIsNone(ns["narrator_count"])
        self.assertEqual(ns["narrators"], [])
        self.assertFalse(ns["frame_detected"])
        self.assertFalse(ns["multi_pov"])

    def test_drama_with_pov_labels_still_none(self):
        # Even if the extractor wrote character povs, dramatic form has no narrator.
        chapters = {f"ch_{j:02d}": {"pov": "char_someone"} for j in range(8)}
        ns = oc.compute_narrative_structure(
            self._outline(chapters), form="drama")
        self.assertIsNone(ns["narrator_count"])

    def test_absent_form_defaults_to_prose(self):
        # form absent (old works) → prose path, narrator_count is an int.
        chapters = {f"ch_{j:02d}": {"pov": "Ishmael"} for j in range(20)}
        ns = oc.compute_narrative_structure(self._outline(chapters), form=None)
        self.assertEqual(ns["narrator_count"], 1)

    def test_prose_form_explicit_unchanged(self):
        chapters = {f"ch_{j:02d}": {"pov": "Ishmael"} for j in range(20)}
        ns = oc.compute_narrative_structure(self._outline(chapters), form="prose")
        self.assertEqual(ns["narrator_count"], 1)


if __name__ == "__main__":
    unittest.main()
