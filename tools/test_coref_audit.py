#!/usr/bin/env python3
"""Hermetic tests for coref_audit.py.

No corpus, no git, no docker, no network: the pure detector runs on synthetic
char_id lists drawn from the real anna_karenina roster; discovery + report run
over a tmp manuscripts tree with an INJECTED pd_set. The cases pin the three
properties that make the audit trustworthy: high-confidence subset merges fire,
the bare-surname/brother collision is flagged AMBIGUOUS (never auto-merged), and
honorific differences (prince vs princess) are NOT fuzzy-merged.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coref_audit as ca  # noqa: E402


class TestDetectorCore(unittest.TestCase):
    def test_given_name_subset_is_high(self):
        # bare given-name ⊊ full name (first token anchored) → high
        r = ca.find_dup_candidates(["char_anna", "char_anna_karenina",
                                    "char_stiva", "char_stiva_oblonsky"])
        highs = {(h["duplicate"], h["canonical"]) for h in r["high"]}
        self.assertIn(("char_anna", "char_anna_karenina"), highs)
        self.assertIn(("char_stiva", "char_stiva_oblonsky"), highs)
        self.assertEqual(r["surname_subset"], [])
        self.assertEqual(r["ambiguous"], [])
        self.assertEqual(r["fuzzy"], [])

    def test_bare_surname_demoted_not_high(self):
        # the Beaufort trap: char_beaufort ⊊ char_caroline_beaufort but they are
        # FATHER and daughter — a non-first (surname) token → surname_subset, NOT high
        r = ca.find_dup_candidates(["char_beaufort", "char_caroline", "char_caroline_beaufort"])
        highs = {h["duplicate"] for h in r["high"]}
        self.assertIn("char_caroline", highs)                 # given name → high
        self.assertNotIn("char_beaufort", highs)              # surname → demoted
        self.assertEqual({h["duplicate"] for h in r["surname_subset"]}, {"char_beaufort"})

    def test_new_prefix_is_artifact_tier(self):
        r = ca.find_dup_candidates(["char_safie", "char_new_safie",
                                    "char_aunt_march", "char_new_aunt_march"])
        arts = {(h["duplicate"], h["canonical"]) for h in r["artifact"]}
        self.assertEqual(arts, {("char_safie", "char_new_safie"),
                                ("char_aunt_march", "char_new_aunt_march")})
        self.assertEqual(r["high"], [])

    def test_bare_surname_collision_is_ambiguous_not_merged(self):
        # the nikolay_levin trap: bare 'levin' is a subset of TWO distinct people
        r = ca.find_dup_candidates(["char_levin", "char_konstantin_levin",
                                    "char_nikolay_levin"])
        # never silently merged into one canonical
        self.assertNotIn("char_levin", {h["duplicate"] for h in r["high"]})
        self.assertEqual(len(r["ambiguous"]), 1)
        amb = r["ambiguous"][0]
        self.assertEqual(amb["member"], "char_levin")
        self.assertEqual(set(amb["candidates"]),
                         {"char_konstantin_levin", "char_nikolay_levin"})

    def test_fuzzy_transliteration_merges_but_honorifics_do_not(self):
        r = ca.find_dup_candidates([
            "char_prince_shtcherbatsky", "char_prince_shcherbatsky",   # translit → fuzzy
            "char_princess_shtcherbatsky",                              # wife → NOT a dup
        ])
        pairs = {frozenset((f["a"], f["b"])) for f in r["fuzzy"]}
        self.assertIn(frozenset(("char_prince_shtcherbatsky",
                                 "char_prince_shcherbatsky")), pairs)
        # prince vs princess (same surname) must stay apart (ratio 0.75 < 0.85)
        self.assertNotIn(frozenset(("char_prince_shtcherbatsky",
                                    "char_princess_shtcherbatsky")), pairs)
        self.assertEqual(r["high"], [])

    def test_clean_roster_no_false_positives(self):
        r = ca.find_dup_candidates(["char_vronsky", "char_karenin",
                                    "char_kitty", "char_dolly"])
        self.assertEqual(r["artifact"], [])
        self.assertEqual(r["high"], [])
        self.assertEqual(r["surname_subset"], [])
        self.assertEqual(r["ambiguous"], [])
        self.assertEqual(r["fuzzy"], [])

    def test_handles_garbage_and_empty(self):
        self.assertEqual(ca.find_dup_candidates([]),
                         {"artifact": [], "high": [], "surname_subset": [],
                          "ambiguous": [], "fuzzy": []})
        # non-strings / empties coerced away, no crash
        r = ca.find_dup_candidates(["char_anna", "char_anna_karenina", None, "", 7])
        self.assertEqual(len(r["high"]), 1)


class TestReportOverTmpTree(unittest.TestCase):
    def _write_work(self, root: Path, slug: str, arc_ids):
        d = root / slug / "characters"
        d.mkdir(parents=True)
        (d / "arcs.json").write_text(json.dumps(
            {"arcs": {cid: {"arc_classification": {}} for cid in arc_ids}}))

    def test_pd_guard_and_rollup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_work(root, "anna_karenina",
                             ["char_anna", "char_anna_karenina", "char_levin",
                              "char_konstantin_levin", "char_nikolay_levin",
                              "char_vronsky"])
            self._write_work(root, "clean_work", ["char_a", "char_b"])
            self._write_work(root, "secret_work", ["char_x", "char_x_full"])  # not PD

            d = ca.build_report(manuscripts_root=root,
                                pd_set={"anna_karenina", "clean_work"})
            self.assertEqual(d["n_works"], 2)                 # secret_work excluded
            self.assertIn("anna_karenina", d["works_with_certain_dups"])
            self.assertNotIn("clean_work", d["works_with_certain_dups"])
            ak = next(r for r in d["works"] if r["slug"] == "anna_karenina")
            self.assertEqual(ak["n_certain"], 1)              # anna→anna_karenina (high)
            self.assertEqual(ak["n_ambiguous"], 1)            # levin collision
            self.assertEqual(ak["min_distinct"], ak["n_arcs"] - 1)
            self.assertTrue(any("secret_work" in n for n in d["notes"]))

    def test_fail_closed_without_pd_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = ca.build_report(manuscripts_root=Path(tmp), pd_set=set())
            self.assertIn("error", d)
            self.assertEqual(d["works"], [])


if __name__ == "__main__":
    unittest.main()
