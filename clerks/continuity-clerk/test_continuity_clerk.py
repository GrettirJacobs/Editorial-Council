#!/usr/bin/env python3
"""Isolated unit tests for continuity-clerk's pure logic (A5 coverage).

Covers the deterministic, dependency-free surface — JSON-fence parsing and the
running-inventory merge — without touching Ollama or the filesystem. Stdlib only,
so it runs under system python (no clerk venv needed). The LLM-bound paths
(extract_chapter, cmd_*) are exercised by the e2e brief rung — except the
hermetic cmd_build parallel-equivalence test below, which stubs extract_chapter
(no Ollama) and the Discord webhook (no network).

Run: python3 test_continuity_clerk.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continuity_clerk as cc


class TestParseJsonFence(unittest.TestCase):
    def test_fenced_json_block(self):
        self.assertEqual(cc.parse_json_fence('```json\n{"a": 1}\n```'), {"a": 1})

    def test_fence_without_lang_tag(self):
        self.assertEqual(cc.parse_json_fence('```\n{"b": 2}\n```'), {"b": 2})

    def test_bare_json(self):
        self.assertEqual(cc.parse_json_fence('{"c": 3}'), {"c": 3})

    def test_fence_with_surrounding_prose(self):
        raw = 'Here is the result:\n```json\n{"d": 4}\n```\nThanks!'
        self.assertEqual(cc.parse_json_fence(raw), {"d": 4})

    def test_unparseable_returns_none(self):
        self.assertIsNone(cc.parse_json_fence("no json here at all"))
        self.assertIsNone(cc.parse_json_fence('{"oops": '))


class TestMergeInventory(unittest.TestCase):
    def test_new_character_recorded_with_first_seen(self):
        inv = cc.merge_inventory({}, {
            "chapter_index": 1,
            "characters": [{"name": "Buck", "details": ["a sled dog"],
                            "relationships": ["owned by Thornton"]}],
        })
        buck = inv["characters"]["Buck"]
        self.assertEqual(buck["first_seen"], 1)
        self.assertEqual(buck["chapters_seen"], [1])
        self.assertEqual(buck["details"], ["a sled dog"])
        self.assertEqual(buck["relationships"], ["owned by Thornton"])

    def test_second_chapter_dedups_details_and_appends_chapter(self):
        inv = cc.merge_inventory({}, {
            "chapter_index": 1,
            "characters": [{"name": "Buck", "details": ["a sled dog"]}],
        })
        inv = cc.merge_inventory(inv, {
            "chapter_index": 2,
            "characters": [{"name": "Buck",
                            "details": ["a sled dog", "grows wild"]}],
        })
        buck = inv["characters"]["Buck"]
        self.assertEqual(buck["chapters_seen"], [1, 2])
        self.assertEqual(buck["details"], ["a sled dog", "grows wild"])  # deduped
        self.assertEqual(buck["first_seen"], 1)

    def test_string_character_is_coerced(self):
        inv = cc.merge_inventory({}, {"chapter_index": 1, "characters": ["Curly"]})
        self.assertIn("Curly", inv["characters"])

    def test_nameless_character_skipped(self):
        inv = cc.merge_inventory({}, {"chapter_index": 1,
                                      "characters": [{"name": "  "}, {"x": 1}]})
        self.assertEqual(inv["characters"], {})

    def test_timeline_dedups_by_event_and_chapter(self):
        ext = {"chapter_index": 1, "timeline_events": ["Buck is stolen",
                                                       "Buck is stolen"]}
        inv = cc.merge_inventory({}, ext)
        self.assertEqual(len(inv["timeline"]), 1)
        self.assertEqual(inv["timeline"][0]["source_chapter"], 1)

    def test_established_facts_recorded_once(self):
        inv = cc.merge_inventory({}, {"chapter_index": 3,
                                      "established_facts": ["Set in the Yukon"]})
        inv = cc.merge_inventory(inv, {"chapter_index": 3,
                                       "established_facts": ["Set in the Yukon"]})
        self.assertEqual(len(inv["established_facts"]), 1)
        self.assertEqual(inv["established_facts"][0]["source_chapter"], 3)

    def test_returns_the_mutated_inventory(self):
        existing = {}
        out = cc.merge_inventory(existing, {"chapter_index": 1})
        self.assertIs(out, existing)
        self.assertIn("last_updated", out)


class TestRebuildFromCheckpoints(unittest.TestCase):
    """A6: per_chapter/*.json is the canonical resume key (root-cause fix).

    The old skip key was inferred from inventory.json facts+characters, so a
    chapter whose checkpoint yielded only timeline/settings/summary (0 facts, 0
    characters) was invisible and re-extracted every redispatch — the reason
    continuity never converged on a giant. These lock in the new behaviour.
    """
    def _write(self, pdir, idx, payload):
        import json
        (pdir / f"chapter_{idx:02d}.json").write_text(json.dumps(payload))

    def test_factless_checkpoint_is_still_resumed(self):
        import tempfile
        from pathlib import Path
        chapters = [{"index": i, "title": f"c{i}"} for i in (1, 2, 3)]
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            # ch1: factless — only a timeline event (the old key MISSED this)
            self._write(pdir, 1, {"chapter_index": 1, "characters": [],
                                  "established_facts": [],
                                  "timeline_events": [{"event": "dawn breaks"}],
                                  "settings": [], "chapter_summary": "s1"})
            # ch2: has a character (old key would have caught it)
            self._write(pdir, 2, {"chapter_index": 2,
                                  "characters": [{"name": "Bob"}],
                                  "established_facts": [], "timeline_events": [],
                                  "settings": []})
            # ch3: no checkpoint → must NOT be marked resumed
            inv, resumed = cc.rebuild_from_checkpoints(chapters, pdir)
        self.assertEqual(resumed, {1, 2}, "factless ch1 must be recognised as done")
        self.assertIn("Bob", inv["characters"])
        self.assertTrue(any(e.get("event") == "dawn breaks"
                            for e in inv.get("timeline", [])))

    def test_corrupt_or_nondict_checkpoint_is_skipped_not_wedged(self):
        import tempfile
        from pathlib import Path
        chapters = [{"index": i, "title": f"c{i}"} for i in (1, 2, 3)]
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "chapter_01.json").write_text("{ truncated json")   # torn
            (pdir / "chapter_02.json").write_text("[]")                  # non-dict
            self._write(pdir, 3, {"chapter_index": 3,
                                  "characters": [{"name": "Zed"}],
                                  "established_facts": [], "timeline_events": [],
                                  "settings": []})
            inv, resumed = cc.rebuild_from_checkpoints(chapters, pdir)
        self.assertEqual(resumed, {3}, "only the valid checkpoint counts as done")
        self.assertIn("Zed", inv["characters"])

    def test_rebuild_is_deterministic_and_idempotent(self):
        import tempfile
        from pathlib import Path
        chapters = [{"index": i, "title": f"c{i}"} for i in (1, 2)]
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            self._write(pdir, 1, {"chapter_index": 1,
                                  "characters": [{"name": "A", "details": ["x"]}],
                                  "established_facts": ["f1"],
                                  "timeline_events": [], "settings": []})
            self._write(pdir, 2, {"chapter_index": 2,
                                  "characters": [{"name": "A", "details": ["x", "y"]}],
                                  "established_facts": ["f2"],
                                  "timeline_events": [], "settings": []})
            inv1, _ = cc.rebuild_from_checkpoints(chapters, pdir)
            inv2, _ = cc.rebuild_from_checkpoints(chapters, pdir)
        self.assertEqual(inv1["characters"]["A"]["chapters_seen"], [1, 2])
        self.assertEqual(inv1["characters"]["A"]["details"], ["x", "y"])
        self.assertEqual(len(inv1["characters"]), len(inv2["characters"]))
        self.assertEqual(len(inv1["established_facts"]),
                         len(inv2["established_facts"]))


class TestMergeInventoryNullSafety(unittest.TestCase):
    """Crash-class guard ( sweep HIT 4): the LLM emits an iterable field
    as JSON null (present key, null value). `extraction.get(k, [])` returns the
    default only when the key is ABSENT, so a present-but-null field returned
    None and `for x in None` crashed merge_inventory → the whole continuity stage
    failed on the actively-draining giant path. Guards must skip/tolerate AND
    keep recording well-formed data."""

    def test_null_top_level_fields_do_not_crash(self):
        inv = cc.merge_inventory({}, {
            "chapter_index": 1,
            "characters": None, "timeline_events": None,
            "settings": None, "established_facts": None,
        })
        self.assertEqual(inv["characters"], {})
        self.assertEqual(inv["timeline"], [])

    def test_null_nested_character_fields_do_not_crash(self):
        inv = cc.merge_inventory({}, {
            "chapter_index": 1,
            "characters": [{"name": "Pierre", "details": None,
                            "relationships": None, "aliases": None}],
        })
        self.assertIn("Pierre", inv["characters"])
        self.assertEqual(inv["characters"]["Pierre"]["details"], [])

    def test_well_formed_data_still_recorded(self):
        # Counter-assert: the null-guard must not blanket-drop real data.
        inv = cc.merge_inventory({}, {
            "chapter_index": 2,
            "characters": [{"name": "Natasha", "details": ["young countess"],
                            "relationships": ["loves Andrei"]}],
            "timeline_events": [{"event": "the ball"}],
            "established_facts": ["set in 1805"],
        })
        nat = inv["characters"]["Natasha"]
        self.assertEqual(nat["details"], ["young countess"])
        self.assertEqual(len(inv["timeline"]), 1)
        self.assertEqual(len(inv["established_facts"]), 1)

    def test_per_chapter_aliases_captured(self):
        # L2 #6: alias forms carried onto the entry for the finalize coref pass.
        inv = cc.merge_inventory({}, {
            "chapter_index": 1,
            "characters": [{"name": "Raskolnikov",
                            "aliases": ["Rodion", "Rodya", "Raskolnikov"]}],
        })
        al = inv["characters"]["Raskolnikov"].get("aliases", [])
        self.assertIn("Rodion", al)
        self.assertIn("Rodya", al)
        self.assertNotIn("Raskolnikov", al)  # the name itself is not its own alias


class TestAliasResolver(unittest.TestCase):
    """L2 backlog #6: conservative character coreference. Collapses provable
    fragments of one entity WITHOUT over-merging distinct people. The counter-
    asserts are load-bearing — a naive fuzzy/first-name merge would fail them."""

    def setUp(self):
        import alias_resolver
        self.canon = alias_resolver.canonicalize_characters

    def _chars(self, *names, **withalias):
        d = {n: {"details": [], "relationships": [], "chapters_seen": [1],
                 "first_seen": 1} for n in names}
        for n, al in withalias.items():
            d.setdefault(n, {"details": [], "relationships": [],
                             "chapters_seen": [1], "first_seen": 1})["aliases"] = al
        return d

    def test_exact_and_whitespace_variants_merge(self):
        canon, amap = self.canon(self._chars("Anna  Karenina", "Anna Karenina"))
        self.assertEqual(len(canon), 1)

    def test_transliteration_variants_merge(self):
        canon, amap = self.canon(self._chars("Alexey Alexandrovitch",
                                             "Alexey Alexandrovich"))
        self.assertEqual(len(canon), 1)

    def test_unique_subset_short_form_merges_into_full_name(self):
        canon, amap = self.canon(self._chars("Anna Karenina", "Karenina"))
        self.assertEqual(len(canon), 1)
        self.assertIn("Karenina", amap)

    def test_explicit_alias_links_distinct_keys(self):
        chars = self._chars("Rodya")
        chars["Raskolnikov"] = {"details": [], "relationships": [],
                                "chapters_seen": [2], "first_seen": 2,
                                "aliases": ["Rodya"]}
        canon, amap = self.canon(chars)
        self.assertEqual(len(canon), 1)

    # --- counter-asserts: must NOT over-merge ---
    def test_shared_given_name_not_merged(self):
        canon, amap = self.canon(self._chars("Anna Karenina", "Anna Pavlovna"))
        self.assertEqual(len(canon), 2)  # different people sharing only "Anna"

    def test_bare_given_name_is_ambiguous_not_merged(self):
        canon, amap = self.canon(self._chars("Anna", "Anna Karenina",
                                             "Anna Pavlovna"))
        self.assertIn("Anna", canon)  # ambiguous → kept distinct, not folded

    def test_relatives_sharing_surname_not_merged(self):
        canon, amap = self.canon(self._chars("Konstantin Levin", "Nikolay Levin",
                                             "Levin"))
        # all three distinct: Nikolay must never collapse into Konstantin, and
        # bare "Levin" is ambiguous between them.
        self.assertEqual(len(canon), 3)

    def test_relational_descriptors_never_merged(self):
        canon, amap = self.canon(self._chars("Vronsky", "Alexey Vronsky",
                                             "Vronsky's mother",
                                             "Countess Vronskaya"))
        self.assertIn("Vronsky's mother", canon)
        self.assertNotIn("Vronsky's mother", amap)

    def test_clean_inventory_is_noop(self):
        chars = self._chars("Pierre Bezukhov", "Andrei Bolkonsky", "Natasha")
        canon, amap = self.canon(chars)
        self.assertEqual(len(canon), 3)
        self.assertEqual(amap, {})

    def test_real_anna_karenina_inventory_reduces_conservatively(self):
        # §8 smoke: the live 196-fragment inventory collapses to fewer keys with
        # zero over-merge (Anna Pavlovna / Nikolay Levin / relational descriptors
        # stay distinct — verified at build time). Skips if the artifact is absent.
        import json
        from pathlib import Path
        p = (Path.home() / "council" / "manuscripts" / "anna_karenina"
             / "continuity" / "inventory.json")
        if not p.exists():
            self.skipTest("anna_karenina inventory not present")
        chars = json.loads(p.read_text()).get("characters", {})
        if len(chars) < 50:
            self.skipTest("inventory too small to exercise the bug")
        canon, amap = self.canon(chars)
        self.assertLess(len(canon), len(chars))      # reduced fragmentation
        self.assertGreater(len(canon), len(chars) // 2)  # but conservative
        from alias_resolver import _normalize
        canon_norm = {_normalize(k) for k in canon}
        # Anna Pavlovna and Nikolay Levin must survive as distinct entities.
        self.assertIn("anna pavlovna", canon_norm)
        self.assertTrue(any("nikolay levin" == _normalize(k) for k in canon))


class TestNarrativeStructureReadSeam(unittest.TestCase):
    """L2 #5 — the read seam + soft prompt-injection summary."""

    def test_load_returns_dict_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cc.MANUSCRIPTS_ROOT = root
            ns = {"narrator_count": 3, "frame_detected": True, "source": "outline"}
            d = root / "mid" / "outline"
            d.mkdir(parents=True)
            (d / "narrative_structure.json").write_text(json.dumps(ns))
            self.assertEqual(cc.load_narrative_structure("mid"), ns)

    def test_load_returns_empty_when_absent(self):
        with tempfile.TemporaryDirectory() as td:
            cc.MANUSCRIPTS_ROOT = Path(td)
            self.assertEqual(cc.load_narrative_structure("nope"), {})

    def test_summary_mentions_narrator_when_multi(self):
        s = cc.narrative_structure_summary(
            {"narrator_count": 3, "frame_detected": True})
        self.assertIn("narrator", s)
        self.assertIn("3", s)

    def test_summary_empty_for_single_narrator(self):
        # COUNTER-ASSERT: a flat (single-narrator, no-frame) structure injects
        # NOTHING, so the soft cue never fires on ordinary single-POV works.
        self.assertEqual(
            cc.narrative_structure_summary(
                {"narrator_count": 1, "frame_detected": False}), "")
        self.assertEqual(cc.narrative_structure_summary({}), "")


class TestParallelExtractionEquivalence(unittest.TestCase):
    """P1 (giant-pipeline): `--parallel N` must produce output identical to the
    serial path. extract_chapter is stateless (each chapter conditions only on its
    own text + the fixed structure_summary), so concurrent extraction followed by a
    chapter-order merge yields the same inventory + per_chapter checkpoints. Fully
    hermetic — extract_chapter is stubbed (no Ollama) and the Discord webhook is
    stubbed via sys.modules (no network). The reverse-staggered stub sleep makes
    completion order the REVERSE of chapter order, so a passing test proves the
    merge is order-independent, not merely that it ran."""

    def _run_build(self, root, parallel, call_log):
        import argparse
        import time as _time
        import types
        # cmd_build does `post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build` on
        # processed>0 — stub it so the test never touches the network.
        shared = types.ModuleType("shared")
        shared.__path__ = []  # mark as a package for the dotted import
        sys.modules["shared"] = shared
        dp = types.ModuleType("shared.discord_post")
        dp.post_as_webhook = lambda *a, **k: None
        sys.modules["shared.discord_post"] = dp

        cc.MANUSCRIPTS_ROOT = root
        mid = "tw"
        mdir = root / mid
        mdir.mkdir(parents=True, exist_ok=True)
        chapters = [{"index": i, "title": f"Chapter {i}", "slug": f"ch{i:02d}",
                     "word_count": 1000 + i} for i in range(1, 6)]
        (mdir / "manifest.json").write_text(json.dumps({"chapters": chapters}))

        def fake_extract(_mid, c, structure_summary=""):
            call_log.append(c["index"])
            _time.sleep(0.01 * (6 - c["index"]))  # ch5 finishes first, ch1 last
            return {"chapter_index": c["index"], "chapter_title": c["title"],
                    "characters": [{"name": f"Char{c['index']}",
                                    "details": [f"d{c['index']}"]}],
                    "established_facts": [f"fact{c['index']}"],
                    "timeline_events": [], "settings": []}

        orig = cc.extract_chapter
        cc.extract_chapter = fake_extract
        try:
            cc.cmd_build(argparse.Namespace(
                manuscript_id=mid, chapter=None, force=True, parallel=parallel))
        finally:
            cc.extract_chapter = orig

        inv = json.loads((mdir / "continuity" / "inventory.json").read_text())
        ckpts = sorted(p.name for p in
                       (mdir / "continuity" / "per_chapter").glob("*.json"))
        return inv, ckpts

    def test_parallel_output_matches_serial(self):
        with tempfile.TemporaryDirectory() as td_s, \
                tempfile.TemporaryDirectory() as td_p:
            serial_log, par_log = [], []
            inv_s, ck_s = self._run_build(Path(td_s), 0, serial_log)
            inv_p, ck_p = self._run_build(Path(td_p), 4, par_log)

        # Merge happens in chapter order in BOTH modes → identical inventory,
        # despite the parallel run completing chapters in reverse order.
        self.assertEqual(inv_s["characters"], inv_p["characters"])
        self.assertEqual(inv_s["established_facts"], inv_p["established_facts"])
        self.assertEqual(ck_s, ck_p)
        self.assertEqual(len(ck_p), 5)
        self.assertEqual(set(inv_p["characters"]),
                         {f"Char{i}" for i in range(1, 6)})
        # The parallel path really did dispatch every pending chapter.
        self.assertEqual(sorted(par_log), [1, 2, 3, 4, 5])

    def test_parallel_one_is_serial(self):
        # COUNTER-ASSERT: --parallel<=1 (the default, and what in-flight runs use)
        # must take the inline serial path, never the thread pool → non-disruptive.
        with tempfile.TemporaryDirectory() as td:
            log = []
            inv, ck = self._run_build(Path(td), 1, log)
        self.assertEqual(len(ck), 5)
        self.assertEqual(sorted(log), [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
