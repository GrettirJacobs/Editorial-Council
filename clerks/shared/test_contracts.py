#!/usr/bin/env python3
"""Tests for contracts.py (PD(1) / CV-9).

Run: python3 test_contracts.py   (non-strict; the strict path is exercised
in a subprocess so the import-time COUNCIL_CONTRACTS_STRICT switch is honored)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content_contracts
import contracts

# Minimal golden fixtures — the smallest artifact each contract accepts.
VALID: dict[str, dict] = {
    "continuity/inventory.json": {"characters": {"char_a": {}}},
    "outline/outline.json": {"metadata": {}, "chapters": {"ch_1": {}},
                             "scenes": {"s1": {}, "s2": {}}},
    "characters/arcs.json": {"metadata": {}, "arcs": {"char_a": {}}},
    "characters/health.json": {"overall_health": {}, "findings": []},
    "themes/themes.json": {"metadata": {}, "thematic_threads": {"t": {}}},
    "themes/subtext.json": {"summary": {}, "findings": []},
    "plot/detection.json": {"primary_framework": {"name": "three_act"}},
    "style/style_guide.json": {"manuscript_voice": "spare",
                               "settled_decisions": ["serial comma"]},
    "voice/voice_profile.json": {"voice_observations": ["obs"],
                                 "chapters_analyzed": 3},
    "pacing/pacing_analysis.json": {"chapters": [{"chapter_num": 1}]},
    "integrity/analysis.json": {"seed_audit": {"orphaned_setups": []}},
}

# (rel, mutation producing a floor failure, expected issue substring)
FLOOR_FAILS = [
    ("outline/outline.json",
     {"metadata": {}, "chapters": {}, "scenes": {}},
     "cardinality: 0 chapters"),
    ("outline/outline.json",
     {"metadata": {}, "chapters": {"a": {}, "b": {}}, "scenes": {"s": {}}},
     "1 scenes < 2 chapters"),
    ("characters/arcs.json", {"metadata": {}, "arcs": {}},
     "cardinality: 0 arcs"),
    ("plot/detection.json", {"primary_framework": {}},
     "empty primary_framework"),
    ("style/style_guide.json",
     {"manuscript_voice": "v", "settled_decisions": []},
     "cardinality: 0 settled_decisions"),
    ("voice/voice_profile.json",
     {"voice_observations": [], "chapters_analyzed": 0},
     "cardinality: 0 voice_observations"),
    ("pacing/pacing_analysis.json", {"chapters": []},
     "cardinality: 0 pacing chapters"),
]


class TestValidFixtures(unittest.TestCase):
    def test_all_models_have_a_valid_fixture(self):
        self.assertEqual(set(VALID), set(contracts.MODELS))

    def test_valid_fixtures_pass(self):
        for rel, data in VALID.items():
            self.assertEqual(contracts.validate_artifact(rel, data), [],
                             msg=rel)


class TestFloors(unittest.TestCase):
    def test_floor_failures(self):
        for rel, data, expected in FLOOR_FAILS:
            issues = contracts.validate_artifact(rel, data)
            self.assertTrue(any(expected in i for i in issues),
                            msg=f"{rel}: {issues}")

    def test_plot_detection_graceful_neo4j_marker(self):
        # EG-3: a graceful-Neo4j marker is a valid degraded artifact in
        # BOTH systems (no "missing/empty primary_framework" issue).
        marker = {"graph_store": "not_configured", "note": "skipped"}
        self.assertEqual(
            contracts.validate_artifact("plot/detection.json", marker), [])
        self.assertEqual(
            content_contracts.validate_artifact("plot/detection.json", marker), [])

    def test_voice_double_floor(self):
        issues = contracts.validate_artifact(
            "voice/voice_profile.json",
            {"voice_observations": [], "chapters_analyzed": 0})
        self.assertEqual(len(issues), 2)

    def test_missing_keys_reported(self):
        issues = contracts.validate_artifact("outline/outline.json", {})
        self.assertEqual(issues, ["missing key: metadata",
                                  "missing key: chapters",
                                  "missing key: scenes"])


class TestParityWithContentContracts(unittest.TestCase):
    """contracts.py must agree with the PC(3) predicates on every artifact
    both register — same verdicts, same issue strings."""

    def shared_rels(self):
        return sorted(set(content_contracts.CONTRACTS) & set(contracts.MODELS))

    def test_parity_on_valid(self):
        for rel in self.shared_rels():
            self.assertEqual(contracts.validate_artifact(rel, VALID[rel]),
                             content_contracts.validate_artifact(rel, VALID[rel]),
                             msg=rel)

    def test_parity_on_empty(self):
        for rel in self.shared_rels():
            self.assertEqual(contracts.validate_artifact(rel, {}),
                             content_contracts.validate_artifact(rel, {}),
                             msg=rel)

    def test_parity_on_floor_failures(self):
        for rel, data, _ in FLOOR_FAILS:
            if rel not in content_contracts.CONTRACTS:
                continue
            self.assertEqual(contracts.validate_artifact(rel, data),
                             content_contracts.validate_artifact(rel, data),
                             msg=rel)


class TestSurface(unittest.TestCase):
    def test_unknown_rel_passes(self):
        self.assertEqual(contracts.validate_artifact("nope/x.json", {}), [])

    def test_validate_known_matches_rel(self):
        p = Path("/tmp/ms/outline/outline.json")
        self.assertEqual(contracts.validate_known(p, {}),
                         ["missing key: metadata", "missing key: chapters",
                          "missing key: scenes"])

    def test_validate_known_ignores_unregistered_and_nondict(self):
        self.assertEqual(
            contracts.validate_known(Path("/tmp/ms/manifest.json"), {}), [])
        self.assertEqual(
            contracts.validate_known(
                Path("/tmp/ms/outline/outline.json"), ["not", "a", "dict"]), [])

    def test_extra_key_ignored_in_prod(self):
        data = dict(VALID["themes/subtext.json"], novel_key=1)
        self.assertEqual(
            contracts.validate_artifact("themes/subtext.json", data), [])

    def test_anchor(self):
        contracts.Anchor(quote="q", char_start=0, char_end=1,
                         chapter_id="ch_1")
        with self.assertRaises(Exception):
            contracts.Anchor(quote="q")


class TestVerbatimFieldRegistry(unittest.TestCase):
    """S2 — the declarative verbatim-field registry + detector.
    Declarative-only: these assert the surface is catalogued, not enforced."""

    def test_anchor_verbatim_fields_are_registered(self):
        # The one verbatim model defined here must be a subset of the registry,
        # so the declaration cannot silently drift from the code.
        anchor_verbatim = {"quote", "char_start", "char_end"}
        self.assertTrue(anchor_verbatim <= contracts.VERBATIM_FIELDS)

    def test_known_bypass_fields_registered(self):
        # The §3 bypass table of the Fork_Boundary research must be covered.
        for f in ("evidence_spans", "offset_start", "offset_end", "gstart",
                  "gend", "claim_text", "scene_text", "quoted_text",
                  "dialogue_excerpt", "examples", "observation"):
            self.assertIn(f, contracts.VERBATIM_FIELDS, msg=f)

    def test_detector_finds_nested_verbatim(self):
        data = {"settled_decisions": [{"rule": "x",
                                       "examples": ["a verbatim quote"]}],
                "evidence_spans": [{"quote": "q", "offset_start": 0}]}
        found = contracts.verbatim_fields_present(data)
        self.assertIn("settled_decisions.[0].examples", found)
        self.assertIn("evidence_spans", found)
        self.assertIn("evidence_spans.[0].quote", found)
        self.assertIn("evidence_spans.[0].offset_start", found)

    def test_detector_clean_artifact_is_empty(self):
        data = {"metadata": {}, "thematic_threads": {"t": {"name": "loss"}}}
        self.assertEqual(contracts.verbatim_fields_present(data), [])

    def test_detector_does_not_raise_on_scalars(self):
        self.assertEqual(contracts.verbatim_fields_present("str"), [])
        self.assertEqual(contracts.verbatim_fields_present(7), [])

    def test_known_verbatim_text_fields_registered(self):
        # A3/ audit-established verbatim *text* fields across the clerks.
        for f in ("extraction_text", "passage", "quoted_text",
                  "dialogue_excerpt"):
            self.assertIn(f, contracts.VERBATIM_FIELDS, msg=f)

    # Bases (the "<base>start/<base>end" prefix) that are chapter-index or
    # time-window ranges, NOT character offsets into source text — so they do
    # NOT carry source expression and need not be registered. A lexical scan
    # can't tell these from a real source offset, so they're enumerated here;
    # every other emitted offset pair must be in VERBATIM_FIELDS. Adding a new
    # NON-source range here is a deliberate, auditable one-liner; adding a new
    # SOURCE offset forces a VERBATIM_FIELDS entry (the A3 rot forcing function).
    _NON_SOURCE_RANGE_BASES = frozenset({
        "valid_chapter_",   # worldbuilding fact validity span (chapter ids)
        "stall_",           # character-health arc-stall gap (chapter ids)
        "window_",          # voice rolling-delta window (chapter ids)
        "v",                # worldbuilding vstart/vend = valid-chapter range (chapter ids)
    })

    def test_emitted_offset_key_pairs_are_registered(self):
        # Rot guard (A3/): any "<base>start"/"<base>end" pair emitted as a
        # dict key in first-party clerk code is a candidate source-char offset.
        # Minus the enumerated non-source ranges, each MUST be registered. This
        # is the open-ended growth vector that produced the cstart/cend gap;
        # catching it in CI replaces the manual audit.
        import re

        clerks_root = Path(__file__).resolve().parents[1]   # .../clerks
        skip_parts = {"venv", ".venv", "site-packages", "__pycache__",
                      "node_modules"}
        key_re = re.compile(r"""['"]([a-z][a-z_]*?(?:start|end))['"]\s*:""")
        seen: set[str] = set()
        for p in clerks_root.rglob("*.py"):
            if p.name == Path(__file__).name:
                continue
            if skip_parts & set(p.parts):
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            seen.update(key_re.findall(text))
        bases = ({k[:-5] for k in seen if k.endswith("start")}
                 & {k[:-3] for k in seen if k.endswith("end")})
        bases = {b for b in bases if b and b not in self._NON_SOURCE_RANGE_BASES}
        offset_keys = {b + "start" for b in bases} | {b + "end" for b in bases}
        missing = offset_keys - contracts.VERBATIM_FIELDS
        self.assertFalse(
            missing,
            msg=f"unregistered offset field pair(s) emitted in clerks/: "
                f"{sorted(missing)} — register in VERBATIM_FIELDS (source "
                f"offset) or _NON_SOURCE_RANGE_BASES (chapter/time range)")


class TestStrictMode(unittest.TestCase):
    """extra='forbid' is fixed at import time — exercise it in a subprocess."""

    def test_strict_flags_extra_key(self):
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "import contracts\n"
            "issues = contracts.validate_artifact("
            "'themes/subtext.json', {'summary': {}, 'findings': [], 'zzz': 1})\n"
            "print('|'.join(issues))\n" % str(Path(__file__).resolve().parent))
        out = subprocess.run(
            [sys.executable, "-c", code],
            env=dict(os.environ, COUNCIL_CONTRACTS_STRICT="1"),
            capture_output=True, text=True, check=True)
        self.assertIn("unexpected key: zzz", out.stdout)


class TestSchemaPin(unittest.TestCase):
    def test_schemas_match_pin(self):
        if contracts.STRICT:
            self.skipTest("pin is generated in non-strict mode")
        pin = json.loads(contracts._PIN_PATH.read_text())
        self.assertEqual(
            contracts.current_schemas(), pin,
            msg="model schemas drifted from contracts_schema_pin.json — "
                "if intentional, regenerate via `python3 contracts.py --pin` "
                "and review the diff in the commit")


class TestProvenanceContract(unittest.TestCase):
    """A3 S1: SpanRef / source_id / taint + the release-tier write gate."""

    def test_combine_rights_taint_fail_closed(self):
        self.assertEqual(contracts.combine_rights("pd", "pd"), contracts.PD)
        self.assertEqual(contracts.combine_rights("pd", "ic"), contracts.IC)
        self.assertEqual(contracts.combine_rights("pd", "unknown"), contracts.IC)
        self.assertEqual(contracts.combine_rights(), contracts.IC)  # no provenance → IC

    def test_make_source_id_and_tier(self):
        self.assertEqual(contracts.make_source_id("abc", "pd"), "pd:abc")
        self.assertEqual(contracts.make_source_id("abc", "bogus"), "ic:abc")  # fail-closed
        self.assertEqual(contracts.source_tier("pd:abc"), contracts.PD)
        self.assertEqual(contracts.source_tier("ic:abc"), contracts.IC)
        self.assertEqual(contracts.source_tier("garbage"), contracts.IC)
        self.assertEqual(contracts.source_tier(None), contracts.IC)

    def test_spanref_distributable(self):
        self.assertTrue(contracts.SpanRef(source_id="pd:h", char_start=0, char_end=5).is_distributable)
        self.assertFalse(contracts.SpanRef(source_id="ic:h", char_start=0, char_end=5).is_distributable)

    def test_anchor_to_span_ref_drops_quote(self):
        a = contracts.Anchor(quote="some text", char_start=2, char_end=11,
                             chapter_id="ch1", source_id="pd:h")
        sr = a.to_span_ref()
        self.assertEqual(sr.char_start, 2)
        self.assertEqual(sr.char_end, 11)
        self.assertEqual(sr.source_id, "pd:h")
        self.assertNotIn("quote", sr.model_dump())  # no inline source text survives

    def test_untagged_anchor_falls_closed_to_ic(self):
        a = contracts.Anchor(quote="x", char_start=0, char_end=1, chapter_id="ch1")
        self.assertFalse(a.to_span_ref().is_distributable)  # no source_id → IC

    def test_anchor_backward_compatible(self):
        # the 4-field emit every clerk uses must still validate unchanged
        a = contracts.Anchor(quote="x", char_start=0, char_end=1, chapter_id="ch1")
        self.assertIsNone(a.source_id)

    def test_text_fields_are_a_subset_of_the_registry(self):
        # the release gate's text subset must stay inside the full verbatim registry
        self.assertTrue(contracts.VERBATIM_TEXT_FIELDS <= contracts.VERBATIM_FIELDS)

    def test_assert_release_safe_raises_on_verbatim_field(self):
        with self.assertRaises(contracts.ReleaseTierViolation):
            contracts.assert_release_safe({"findings": [{"quote": "verbatim source"}]})

    def test_assert_release_safe_raises_on_nonpd_source(self):
        with self.assertRaises(contracts.ReleaseTierViolation):
            contracts.assert_release_safe({"refs": [{"source_id": "ic:h",
                                                     "char_start": 0, "char_end": 5}]})

    def test_assert_release_safe_passes_clean_pd_spanref(self):
        # a quote-free SpanRef to a PD source is releasable — no raise
        artifact = {"refs": [contracts.SpanRef(source_id="pd:h", char_start=0,
                                               char_end=5).model_dump()]}
        contracts.assert_release_safe(artifact)  # must not raise

    def test_nonpd_source_ids_finds_only_nonpd(self):
        data = {"a": {"source_id": "pd:h1"}, "b": {"source_id": "ic:h2"},
                "c": {"source_id": "garbage"}}
        found = contracts.nonpd_source_ids(data)
        self.assertEqual(set(found), {"b.source_id", "c.source_id"})


class TestContentOverlapTripwire(unittest.TestCase):
    """A3 / — the by-CONTENT tripwire that closes the unregistered-text-key
    class the name denylist cannot (audit D2). k-word shingle containment."""

    SRC = ("She told me that the moment I feel the carriage start, "
           "I want to be alone with my own thoughts forever.")

    def matcher(self, k=None):
        return (contracts.SourceMatcher(self.SRC) if k is None
                else contracts.SourceMatcher(self.SRC, k=k))

    def test_flags_verbatim_run_at_or_above_k(self):
        m = self.matcher()
        hit = m.overlap("me that the moment I feel the carriage start")  # 9 words
        self.assertIsNotNone(hit)
        # the returned shingle is a genuine verbatim run of the source
        self.assertIn(hit, " ".join(contracts._normalize_words(self.SRC)))

    def test_ignores_run_shorter_than_k(self):
        # 7 verbatim words < k=8 -> the deliberate precision/recall floor
        self.assertIsNone(self.matcher().overlap("the moment I feel the carriage start"))

    def test_ignores_paraphrase(self):
        self.assertIsNone(
            self.matcher().overlap("she wanted solitude once the coach began to move away"))

    def test_normalization_is_punctuation_and_case_insensitive(self):
        # candidate differs from source only in case / punctuation / whitespace
        self.assertIsNotNone(
            self.matcher().overlap("...MOMENT   i\nFEEL the carriage start, i WANT to be"))

    def test_paths_locate_nested_leaks_only(self):
        data = {"findings": [{"label": "ok",
                              "text": "me that the moment I feel the carriage start"}],
                "clean": "wholly original analytical phrasing here"}
        hits = contracts.source_overlap_paths(data, self.matcher())
        self.assertEqual([p for p, _ in hits], ["findings.[0].text"])

    def test_clean_artifact_has_no_overlap(self):
        data = {"thematic_threads": {"t": {"name": "isolation",
                                           "summary": "she is profoundly alone"}}}
        self.assertEqual(contracts.source_overlap_paths(data, self.matcher()), [])

    def test_degenerate_short_source_never_matches(self):
        # source with < k words -> no shingles -> no false positives, no raise
        m = contracts.SourceMatcher("too short")
        self.assertIsNone(m.overlap("too short"))
        self.assertEqual(contracts.source_overlap_paths({"x": "too short"}, m), [])

    def test_k_is_the_recall_lever(self):
        # lower k -> catches a shorter verbatim run
        self.assertIsNotNone(self.matcher(k=5).overlap("the moment I feel the carriage"))

    def test_tripwire_catches_what_the_name_gate_passes(self):
        # THE audit-D2 false-green, end to end: reduce_to_release_safe drops the
        # registered `quote` but a generic `text` SURVIVES and slips the name gate
        # — only the content tripwire catches it.
        artifact = {"findings": [{"quote": "dropped by name",
                                  "text": "me that the moment I feel the carriage start"}]}
        reduced = contracts.reduce_to_release_safe(artifact)
        self.assertNotIn("quote", reduced["findings"][0])    # name gate dropped it
        contracts.assert_release_safe(reduced)               # name gate: CLEAN (the false green)
        hits = contracts.source_overlap_paths(reduced, self.matcher())
        self.assertTrue(hits)                                # content gate: CAUGHT
        self.assertEqual(hits[0][0], "findings.[0].text")

    def test_redaction_removes_all_overlap_and_leaves_clean_text(self):
        m = self.matcher()
        data = {"a": {"text": "me that the moment I feel the carriage start"},
                "b": "wholly original phrasing left intact"}
        red = contracts.redact_source_overlap(data, m)
        self.assertEqual(contracts.source_overlap_paths(red, m), [])   # idempotent-clean
        self.assertTrue(red["a"]["text"].startswith("[redacted-pd-span:"))
        self.assertEqual(red["b"], "wholly original phrasing left intact")  # untouched

    def test_redaction_is_deterministic_preserving_references(self):
        # identical leaking strings (a uid and a from_uid that quoted it) -> identical
        # placeholders, so the reference still resolves; distinct quotes stay distinct.
        m = self.matcher()
        q = "me that the moment I feel the carriage start"
        r1 = contracts.redact_source_overlap({"uid": q}, m)["uid"]
        r2 = contracts.redact_source_overlap({"from_uid": q}, m)["from_uid"]
        self.assertEqual(r1, r2)
        other = "i want to be alone with my own thoughts"   # a different verbatim run
        r3 = contracts.redact_source_overlap({"uid": other}, m)["uid"]
        self.assertNotEqual(r1, r3)


class TestProseOverlapScrub(unittest.TestCase):
    """A4 / — the SPAN-level prose analog of the JSON content tripwire, for
    the .md deliverables the public materializer ships (editorial_brief.md et al.)."""

    SRC = ("She told me that the moment I feel the carriage start, "
           "I want to be alone with my own thoughts forever.")

    def matcher(self, k=None):
        return (contracts.SourceMatcher(self.SRC) if k is None
                else contracts.SourceMatcher(self.SRC, k=k))

    def test_runs_report_line_numbers(self):
        text = ("# Brief\n\nThe author writes that the moment I feel the carriage "
                "start, which is telling.\n")
        runs = contracts.prose_overlap_runs(text, self.matcher())
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][0], 3)                      # 1-based line number
        self.assertIn("moment i feel".replace(" ", " ").lower(),
                      runs[0][1].lower())

    def test_clean_prose_has_no_runs(self):
        text = "Wholly original analytical phrasing about isolation and silence."
        self.assertEqual(contracts.prose_overlap_runs(text, self.matcher()), [])

    def test_redacts_maximal_run_only(self):
        # the verbatim run is replaced as ONE maximal span; surrounding analysis
        # (including a sub-k lead-in) survives.
        text = ('Note: she says "the moment I feel the carriage start, I want to be '
                'alone" — departure.')
        red = contracts.redact_prose_overlap(text, self.matcher())
        self.assertIn("Note: she says", red)
        self.assertIn("departure.", red)
        self.assertIn("[redacted-pd-span:", red)
        self.assertNotIn("carriage start", red)
        self.assertEqual(red.count("[redacted-pd-span:"), 1)  # one coalesced span

    def test_redaction_is_idempotent_clean(self):
        text = "x the moment I feel the carriage start, I want to be alone y"
        m = self.matcher()
        red = contracts.redact_prose_overlap(text, m)
        self.assertEqual(contracts.prose_overlap_runs(red, m), [])

    def test_redaction_is_deterministic(self):
        m = self.matcher()
        run = "the moment I feel the carriage start, I want to be"
        a = contracts.redact_prose_overlap(f"lead {run} tail", m)
        b = contracts.redact_prose_overlap(f"other {run} more", m)
        # same verbatim run -> same placeholder hash, regardless of surroundings
        ha = a[a.index("[redacted"):a.index("]") + 1]
        hb = b[b.index("[redacted"):b.index("]") + 1]
        self.assertEqual(ha, hb)

    def test_multiple_runs_redacted_independently_with_text_between(self):
        # two distinct verbatim runs (each ≥ k=8 words) separated by analysis
        text = ('A "told me that the moment I feel the carriage" mid '
                '"to be alone with my own thoughts forever" end.')
        red = contracts.redact_prose_overlap(text, self.matcher())
        self.assertEqual(red.count("[redacted-pd-span:"), 2)
        self.assertIn(" mid ", red)                          # between-run text intact

    def test_degenerate_short_source(self):
        m = contracts.SourceMatcher("too short")
        self.assertEqual(contracts.prose_overlap_runs("too short anything", m), [])
        self.assertEqual(contracts.redact_prose_overlap("too short anything", m),
                         "too short anything")


if __name__ == "__main__":
    unittest.main()
