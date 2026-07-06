#!/usr/bin/env python3
""" crash-class sweep (drain-safe half) — theme-clerk output-shape variance.

The theme clerk hard-trusted the model's JSON shape in several deterministic
field-access chokepoints; the model emits present-but-null fields (`"k": null`),
values-as-lists where a str/dict was expected, and non-dict thread elements.
`dict.get(k, default)` only substitutes the default when the key is ABSENT, so a
present-but-null value crashed `for x in None` / `.items()` on None. These tests
prove the `or []` / `or {}` / `isinstance` guards (HITs 7 + 8) tolerate the
variance AND that well-formed data is still fully processed (no blanket drop).

Stdlib-importable (phase2_extract + phase3_synthesize pull no heavy deps that
block import), so it runs in the shared CI interpreter.

Run: python3 test_theme_extraction.py   (from clerks/theme-clerk/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

import phase2_extract as P2  # noqa: E402
import phase3_synthesize as P3  # noqa: E402


class TestPhase2AnchorThreads(unittest.TestCase):
    """HIT 7: _anchor_threads iterates the model's thematic_threads; a non-dict
    element (model emitted a bare string) crashed `tt.get(...)`."""

    CHAPTER = "He fought the wolves through the long night."

    def test_non_dict_thread_element_skipped(self):
        threads = ["a bare string the model wrongly emitted",
                   {"thread_id": "survival", "evidence": "fought the wolves"}]
        out = P2._anchor_threads(threads, self.CHAPTER, "mid1", 1)
        # No crash; the well-formed dict is still anchored in place.
        dicts = [t for t in out if isinstance(t, dict)]
        self.assertEqual(len(dicts), 1)
        self.assertIn("anchor", dicts[0])
        self.assertIn("grounding_status", dicts[0])

    def test_well_formed_threads_all_anchored(self):
        threads = [{"thread_id": "a", "evidence": "fought the wolves"},
                   {"thread_id": "b", "evidence": "the long night"}]
        out = P2._anchor_threads(threads, self.CHAPTER, "mid1", 1)
        self.assertEqual(len(out), 2)
        self.assertTrue(all("grounding_status" in t for t in out))


class TestPhase2OutlineThemes(unittest.TestCase):
    """HIT 7: _get_outline_themes does `outline.get("themes", {}).items()`;
    a present-but-null `themes` -> None.items() crash."""

    def test_null_themes_does_not_crash(self):
        self.assertEqual(P2._get_outline_themes({"themes": None}), [])

    def test_missing_themes_does_not_crash(self):
        self.assertEqual(P2._get_outline_themes({}), [])

    def test_well_formed_themes_returned(self):
        out = P2._get_outline_themes(
            {"themes": {"t1": {"name": "freedom"}, "t2": {"name": "duty"}}})
        self.assertIn("freedom", out)
        self.assertIn("duty", out)


class TestPhase2MotifContext(unittest.TestCase):
    """HIT 7: _motif_context joins `possible_thematic_association`; present-but-
    null or non-str elements crashed the join."""

    def _motif_map(self, assoc):
        return {"motifs": {"sea": {"occurrences": 3, "distribution": "even",
                                   "possible_thematic_association": assoc}}}

    def test_null_association_does_not_crash(self):
        out = P2._motif_context(self._motif_map(None))
        self.assertIn("sea", out)

    def test_non_str_association_coerced(self):
        out = P2._motif_context(self._motif_map([1, "isolation"]))
        self.assertIn("isolation", out)
        self.assertIn("1", out)

    def test_well_formed_association_rendered(self):
        out = P2._motif_context(self._motif_map(["isolation", "fate"]))
        self.assertIn("isolation", out)
        self.assertIn("fate", out)


class TestPhase3AggregateThreads(unittest.TestCase):
    """HIT 8: _aggregate_threads iterates each extraction's thematic_threads and
    each thread's characters_involved; present-but-null or non-dict elements
    crashed the aggregation, failing the whole synthesis stage."""

    def test_null_thematic_threads_does_not_crash(self):
        out = P3._aggregate_threads([{"chapter_index": 1, "thematic_threads": None}], 5)
        self.assertEqual(out, {})

    def test_non_dict_thread_element_skipped(self):
        out = P3._aggregate_threads(
            [{"chapter_index": 1,
              "thematic_threads": ["junk", {"thread_id": "t1", "name": "Freedom"}]}], 5)
        self.assertIn("t1", out)
        self.assertEqual(len(out), 1)

    def test_null_characters_involved_does_not_crash(self):
        out = P3._aggregate_threads(
            [{"chapter_index": 1,
              "thematic_threads": [{"thread_id": "t1", "characters_involved": None}]}], 5)
        self.assertIn("t1", out)
        self.assertEqual(out["t1"]["characters_involved"], [])

    def test_well_formed_aggregation_records_everything(self):
        # Counter-assert: real data flows through to the aggregated inventory.
        out = P3._aggregate_threads([
            {"chapter_index": 1, "thematic_threads": [
                {"thread_id": "t1", "name": "Freedom",
                 "characters_involved": ["Buck"], "mechanism": "symbol",
                 "evidence": "the call"}]},
            {"chapter_index": 2, "thematic_threads": [
                {"thread_id": "t1", "characters_involved": ["John"],
                 "evidence": "the wild"}]},
        ], 5)
        self.assertIn("t1", out)
        self.assertEqual(out["t1"]["chapters_active"], [1, 2])
        self.assertIn("Buck", out["t1"]["characters_involved"])
        self.assertIn("John", out["t1"]["characters_involved"])
        self.assertEqual(len(out["t1"]["evidence_samples"]), 2)


class TestPhase3IdentifyControllingIdeas(unittest.TestCase):
    """HIT 8: _identify_controlling_ideas returned parsed["candidates"]; when the
    model emitted `{"candidates": null}` that returned None downstream. The
    `or []` idiom returns an empty list instead."""

    def test_null_candidates_returns_empty_list(self):
        orig_call, orig_parse = P3.call_llm, P3.parse_json_fence
        P3.call_llm = lambda *a, **k: "RAW"
        P3.parse_json_fence = lambda raw: {"candidates": None}
        try:
            out = P3._identify_controlling_ideas({}, {}, {}, "fiction")
            self.assertEqual(out, [])
        finally:
            P3.call_llm, P3.parse_json_fence = orig_call, orig_parse

    def test_well_formed_grounded_candidate_returned(self):
        # A candidate whose statement lexically overlaps the thread inventory
        # survives the grounding filter (concept hit on "freedom").
        threads = {"th_freedom": {"name": "Freedom"}}
        orig_call, orig_parse = P3.call_llm, P3.parse_json_fence
        P3.call_llm = lambda *a, **k: "RAW"
        P3.parse_json_fence = lambda raw: {
            "candidates": [{"statement": "Freedom redeems"}]}
        try:
            out = P3._identify_controlling_ideas(threads, {}, {}, "fiction")
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["statement"], "Freedom redeems")
            self.assertIn("freedom", out[0]["grounding"]["concept_hits"])
        finally:
            P3.call_llm, P3.parse_json_fence = orig_call, orig_parse


# Thread inventory shared by the grounding-filter tests below: vocabulary is
# {loyalty, betrayal, power, corruption, isolation, belonging, sacrifice}.
_GROUNDING_THREADS = {
    "th_loyalty": {"name": "Loyalty"},
    "th_betrayal": {"name": "Betrayal"},
    "th_power": {"name": "Power"},
    "th_corruption": {"name": "Corruption"},
    "th_isolation": {"name": "Isolation"},
    "th_belonging": {"name": "Belonging"},
    "th_sacrifice": {"name": "Sacrifice"},
}


class TestPhase3GroundControllingIdeas(unittest.TestCase):
    """TICKET #9: _ground_controlling_ideas is a deterministic post-LLM filter
    that drops candidates grounded by neither lexical overlap with the thread
    inventory nor a real supporting thread (the Dorian Gray "Revenge"
    hallucination tripwire), without blanket-suppressing real candidates."""

    def test_revenge_tripwire_dropped_grounded_retained(self):
        candidates = [
            {"value": "betrayal corrupts", "statement": "Betrayal corrupts power",
             "supporting_threads": ["th_betrayal"]},
            {"value": "revenge", "statement": "Revenge consumes the avenger",
             "supporting_threads": []},
        ]
        out = P3._ground_controlling_ideas(candidates, _GROUNDING_THREADS, k=1)
        # Revenge has no concept overlap and no valid support -> dropped.
        for c in out:
            blob = f"{c.get('value', '')} {c.get('statement', '')}".lower()
            self.assertNotIn("revenge", blob)
        # The grounded betrayal candidate survives intact.
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["statement"], "Betrayal corrupts power")

    def test_grounded_candidate_ranks_first(self):
        # Counter-assert: a strongly-grounded candidate outranks a Revenge
        # hallucination AND keeps its statement (no over-suppression).
        candidates = [
            {"value": "revenge", "statement": "Revenge consumes the avenger",
             "supporting_threads": []},
            {"value": "betrayal corruption", "statement": "Betrayal breeds corruption",
             "supporting_threads": ["th_betrayal"]},
        ]
        out = P3._ground_controlling_ideas(candidates, _GROUNDING_THREADS, k=1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["statement"], "Betrayal breeds corruption")

    def test_three_real_candidates_all_survive(self):
        # Counter-assert (guards over-suppression): a real 3-candidate set all
        # overlap the inventory and must all be retained.
        candidates = [
            {"value": "betrayal", "statement": "Betrayal undoes loyalty",
             "supporting_threads": ["th_betrayal"]},
            {"value": "isolation", "statement": "Isolation breeds despair",
             "supporting_threads": ["th_isolation"]},
            {"value": "corruption", "statement": "Power yields corruption",
             "supporting_threads": ["th_corruption"]},
        ]
        out = P3._ground_controlling_ideas(candidates, _GROUNDING_THREADS, k=1)
        self.assertEqual(len(out), 3)
        survivors = {c["statement"] for c in out}
        self.assertEqual(survivors, {
            "Betrayal undoes loyalty",
            "Isolation breeds despair",
            "Power yields corruption",
        })

    def test_phantom_support_demoted_then_rejected(self):
        # Zero concept overlap but a REAL supporting thread -> retained, but
        # confidence demoted to "low".
        cand = {"value": "xyzzy", "statement": "Plugh frobnicates",
                "supporting_threads": ["th_loyalty"], "confidence": "high"}
        out = P3._ground_controlling_ideas([dict(cand)], _GROUNDING_THREADS, k=1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["confidence"], "low")
        # Zero overlap + a NONEXISTENT supporting thread -> rejected.
        cand2 = {"value": "xyzzy", "statement": "Plugh frobnicates",
                 "supporting_threads": ["th_nonexistent"]}
        out2 = P3._ground_controlling_ideas([cand2], _GROUNDING_THREADS, k=1)
        self.assertEqual(out2, [])

    def test_shape_tolerance_non_dict_and_missing_keys(self):
        # A non-dict element is skipped; a candidate missing value/statement keys
        # does not crash (it is simply ungrounded -> dropped).
        candidates = [
            "not-a-dict",
            {"supporting_threads": ["th_power"]},  # no value/statement keys
            {},  # empty dict, no keys at all
        ]
        out = P3._ground_controlling_ideas(candidates, _GROUNDING_THREADS, k=1)
        # The dict with a real supporting thread survives; the rest drop.
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["grounding"]["valid_supporting_threads"], ["th_power"])

    def test_end_to_end_excludes_revenge(self):
        # Through _identify_controlling_ideas: model returns one grounded + one
        # Revenge candidate; the routed filter excludes Revenge.
        orig_call, orig_parse = P3.call_llm, P3.parse_json_fence
        P3.call_llm = lambda *a, **k: "RAW"
        P3.parse_json_fence = lambda raw: [
            {"value": "betrayal", "statement": "Betrayal corrupts",
             "supporting_threads": ["th_betrayal"]},
            {"value": "revenge", "statement": "Revenge consumes all",
             "supporting_threads": []},
        ]
        try:
            out = P3._identify_controlling_ideas(_GROUNDING_THREADS, {}, {}, "fiction")
            self.assertEqual(len(out), 1)
            self.assertNotIn(
                "revenge", out[0]["statement"].lower())
        finally:
            P3.call_llm, P3.parse_json_fence = orig_call, orig_parse


class TestPhase3GeneratorJoins(unittest.TestCase):
    """HIT 8: _generate_readings / _generate_thematic_question join an aggregated
    thread's evidence_samples / characters_involved; these are normally built as
    lists by _aggregate_threads, but a hand-built / partial thread dict with a
    null field crashed the slice+join. The `or []` idiom tolerates it (no LLM
    call needed — the prep happens before call_llm)."""

    def test_generate_readings_null_fields_does_not_crash(self):
        # Stub call_llm so the function returns without firing an LLM.
        orig = P3.call_llm
        P3.call_llm = lambda *a, **k: ""
        try:
            thread = {"name": "Freedom", "evidence_samples": None,
                      "characters_involved": None}
            self.assertEqual(P3._generate_readings("t1", thread, {}), [])
        finally:
            P3.call_llm = orig

    def test_generate_thematic_question_null_fields_does_not_crash(self):
        orig = P3.call_llm
        P3.call_llm = lambda *a, **k: ""
        try:
            thread = {"name": "Freedom", "characters_involved": None,
                      "mechanisms": ["symbol"]}
            # call_llm stubbed empty -> returns a fallback string, no crash.
            out = P3._generate_thematic_question("t1", thread)
            self.assertIsInstance(out, str)
        finally:
            P3.call_llm = orig


if __name__ == "__main__":
    unittest.main()
