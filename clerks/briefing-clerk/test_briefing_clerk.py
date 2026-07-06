#!/usr/bin/env python3
"""Tests for Briefing Clerk compile_status honesty (T-3.12.2a).

A *missing* core dimension (clerk never ran) must count as degraded, not just
a parse-failure. Stdlib-only. Run from this directory:  python3 test_briefing_clerk.py
"""
import json
import tempfile
import unittest
from pathlib import Path

import briefing_clerk as bc
import llm_backends


class TestCompileStatusHonesty(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "b_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        # manuscript_dir() resolves against llm_backends.MANUSCRIPTS_ROOT.
        self._orig_root = llm_backends.MANUSCRIPTS_ROOT
        llm_backends.MANUSCRIPTS_ROOT = self.root
        # No real LLM call for Athena's assessment.
        self._orig_ds = bc.call_deepseek
        bc.call_deepseek = lambda *a, **k: None

    def tearDown(self):
        llm_backends.MANUSCRIPTS_ROOT = self._orig_root
        bc.call_deepseek = self._orig_ds
        self._tmp.cleanup()

    def _write(self, rel, obj):
        p = self.base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))

    def test_partial_run_marks_missing_core_sections(self):
        # Only continuity + outline ran; the other 7 core dims never produced data.
        self._write("manifest.json", {"chapter_count": 3, "total_word_count": 100})
        self._write("continuity/inventory.json", {"characters": {}})
        self._write("outline/outline.json",
                    {"metadata": {}, "chapters": {"ch_1": {}},
                     "scenes": {"s1": {}}})

        bc.generate_brief(self.mid)
        present = dict(bc._BRIEF_PRESENT)

        self.assertTrue(present["continuity"])
        self.assertTrue(present["outline"])
        self.assertFalse(present["pacing"])
        self.assertFalse(present["voice"])

        missing = sorted(s for s in bc.CORE_SECTIONS if not present.get(s))
        degraded = bool(bc._BRIEF_FAILURES) or bool(missing)
        self.assertTrue(degraded, "a half-empty brief must be degraded")
        self.assertIn("pacing", missing)
        self.assertNotIn("continuity", missing)

    def test_full_run_is_not_degraded(self):
        self._write("manifest.json", {"chapter_count": 3, "total_word_count": 100})
        self._write("continuity/inventory.json", {"characters": {}})
        self._write("outline/outline.json",
                    {"metadata": {}, "chapters": {"ch_1": {}},
                     "scenes": {"s1": {}}})
        self._write("style/style_guide.json",
                    {"manuscript_voice": "spare",
                     "settled_decisions": ["serial comma"]})
        self._write("voice/voice_profile.json",
                    {"voice_observations": [{"dimension": "x"}],
                     "chapters_analyzed": 1})
        self._write("characters/arcs.json",
                    {"metadata": {}, "arcs": {"char_a": {}}})
        self._write("themes/themes.json",
                    {"metadata": {}, "thematic_threads": {}})
        self._write("integrity/analysis.json",
                    {"seed_audit": {"orphaned_setups": []}})
        self._write("worldbuilding/world_model.json", {"ok": True})
        self._write("pacing/pacing_analysis.json",
                    {"chapters": [{"chapter_num": 1}]})

        bc.generate_brief(self.mid)
        present = dict(bc._BRIEF_PRESENT)
        missing = sorted(s for s in bc.CORE_SECTIONS if not present.get(s))
        degraded = bool(bc._BRIEF_FAILURES) or bool(missing)
        self.assertFalse(degraded, f"complete run must not be degraded; missing={missing}")

    def test_worldbuilding_coverage_checkmark_reflects_entities(self):
        # The Clerk Coverage table must show ⬜ for a connected-but-zero-entity
        # world_model (a blank module) and ✅ only when entities were extracted —
        # the council's "green check on a blank module" finding (silas_marner /
        # tom_sawyer / several Scott works currently render a false ✅).
        # Read-side only: worldbuilding is an ENRICHMENT_DIMENSION, so the
        # write-path / redispatch loop is untouched (pipeline.py).
        self._write("manifest.json", {"chapter_count": 3, "total_word_count": 100})
        self._write("continuity/inventory.json", {"characters": {}})
        self._write("outline/outline.json",
                    {"metadata": {}, "chapters": {"ch_1": {}}, "scenes": {"s1": {}}})

        self._write("worldbuilding/world_model.json",
                    {"graph_store": "connected", "total_entities": 0,
                     "entity_counts": {}})
        brief = bc.generate_brief(self.mid)
        self.assertIn("| Worldbuilding | ⬜ |", brief)

        self._write("worldbuilding/world_model.json",
                    {"graph_store": "connected", "total_entities": 42,
                     "entity_counts": {"character": 42}})
        brief = bc.generate_brief(self.mid)
        self.assertIn("| Worldbuilding | ✅ |", brief)

        # graph_store="not_configured" means only Neo4j is absent — local entity
        # extraction still ran, so a high-entity no-graph work (e.g. Waverley=808)
        # must still show ✅, not ⬜ (the inverse bug).
        self._write("worldbuilding/world_model.json",
                    {"graph_store": "not_configured", "total_entities": 808,
                     "entity_counts": {"character": 808}})
        brief = bc.generate_brief(self.mid)
        self.assertIn("| Worldbuilding | ✅ |", brief)


    def test_metric_consistency_and_hit10(self):
        # L2 #11: the same metric must render ONE value across sections (the bug
        # showed e.g. 47 vs 30 arcs, 132 vs 134 orphan seeds). Authority: Character
        # Clerk for arcs, Integrity seed_audit for orphans. HIT10: a string
        # controlling-idea candidate must not crash the Athena prose.
        import re
        self._write("manifest.json", {"chapter_count": 3, "total_word_count": 100})
        self._write("continuity/inventory.json", {"characters": {}})
        # outline says 5 arcs + 3 outline-derived orphan seeds (the divergent source)
        self._write("outline/outline.json", {
            "metadata": {}, "chapters": {"ch_1": {}}, "scenes": {"s1": {}},
            "character_arcs": {f"char_{i}": {} for i in range(5)},
            "seeds": {f"sd{i}": {"type": "foreshadowing", "paid": None}
                      for i in range(3)},
        })
        # Character Clerk (authority) says 3 arcs
        self._write("characters/arcs.json",
                    {"metadata": {}, "arcs": {f"char_{i}": {} for i in range(3)}})
        # Integrity (authority) says 4 orphan seeds
        self._write("integrity/analysis.json",
                    {"seed_audit": {"orphaned_setups": [f"o{i}" for i in range(4)],
                                    "total_seeds": 10}})
        # HIT10: a bare-string candidate alongside a dict one
        self._write("themes/themes.json",
                    {"metadata": {}, "thematic_threads": {},
                     "controlling_idea_candidates": ["a bare string idea",
                                                     {"idea": "a dict idea"}]})
        self._write("voice/voice_profile.json",
                    {"voice_observations": [{"dimension": "x"}], "chapters_analyzed": 1})
        self._write("style/style_guide.json",
                    {"manuscript_voice": "spare", "settled_decisions": []})

        brief = bc.generate_brief(self.mid)  # must not crash (HIT10)

        struct_arcs = re.search(r"\*\*Character arcs:\*\*\s*(\d+)", brief)
        tracked_arcs = re.search(r"\*\*Arcs tracked:\*\*\s*(\d+)", brief)
        self.assertIsNotNone(struct_arcs)
        self.assertIsNotNone(tracked_arcs)
        # both render the canonical Character-Clerk count (3), not the outline's 5
        self.assertEqual(struct_arcs.group(1), "3")
        self.assertEqual(tracked_arcs.group(1), tracked_arcs.group(1))
        self.assertEqual(struct_arcs.group(1), tracked_arcs.group(1))
        # orphan seeds reconcile to the Integrity authority (4), not outline's 3
        struct_orphan = re.search(r"\*(\d+) orphaned seeds pending review\*", brief)
        integ_orphan = re.search(r"(\d+) orphaned,", brief)
        self.assertIsNotNone(struct_orphan)
        self.assertIsNotNone(integ_orphan)
        self.assertEqual(struct_orphan.group(1), "4")
        self.assertEqual(struct_orphan.group(1), integ_orphan.group(1))
        # canonicalized → no reconciliation warning
        self.assertNotIn("Metric Reconciliation Warning", brief)

    def _write_core(self):
        """Write a full set of core dimensions (no plot/detection.json).

        PD(1) (2026-06-12): _load_json now validates reads against the schema
        contracts (shared/contracts.py) — fixtures must be contract-valid."""
        self._write("manifest.json", {"chapter_count": 3, "total_word_count": 100})
        self._write("continuity/inventory.json", {"characters": {}})
        self._write("outline/outline.json",
                    {"metadata": {}, "chapters": {"ch_1": {}},
                     "scenes": {"s1": {}}})
        self._write("style/style_guide.json",
                    {"manuscript_voice": "spare",
                     "settled_decisions": ["serial comma"]})
        self._write("voice/voice_profile.json",
                    {"voice_observations": [{"dimension": "x"}],
                     "chapters_analyzed": 1})
        self._write("characters/arcs.json",
                    {"metadata": {}, "arcs": {"char_a": {}}})
        self._write("themes/themes.json",
                    {"metadata": {}, "thematic_threads": {}})
        self._write("integrity/analysis.json",
                    {"seed_audit": {"orphaned_setups": []}})
        self._write("worldbuilding/world_model.json", {"ok": True})
        self._write("pacing/pacing_analysis.json",
                    {"chapters": [{"chapter_num": 1}]})

    def test_plot_detection_rendered_in_brief(self):
        # T-3.12.5: plot-detection is consumed in the brief as "Plot Structure".
        self._write_core()
        self._write("plot/detection.json", {
            "primary_framework": {"name": "Hero's Journey", "confidence": "high"},
            "secondary_frameworks": [{"name": "Save the Cat", "confidence": "moderate"}],
            "archetypes": [{"name": "Voyage and Return"}],
            "devices_detected": [{"device": "Foreshadowing"}, {"device": "Irony"}],
            "structural_divergences": [{"location": "Multi-POV across 77 chapters"}],
            "emotional_arc": {"shape": "Man in Hole"},
            "summary": "A multi-POV coming-of-age epic.",
        })

        brief = bc.generate_brief(self.mid)
        self.assertIn("## Plot Structure", brief)
        self.assertIn("Hero's Journey", brief)
        self.assertIn("Voyage and Return", brief)
        self.assertIn("Man in Hole", brief)
        self.assertIn("A multi-POV coming-of-age epic.", brief)
        # Supplementary, not a CORE_SECTION → never gates the breadth verdict.
        self.assertNotIn("plot_structure", bc.CORE_SECTIONS)

    def test_plot_detection_graceful_neo4j_note(self):
        # EG-3: a not_configured marker renders the honest "graph store
        # not configured" note instead of presenting an empty analysis as real,
        # and must NOT register as a brief failure (it's a valid degraded read).
        self._write_core()
        self._write("plot/detection.json",
                    {"graph_store": "not_configured", "note": "skipped"})
        brief = bc.generate_brief(self.mid)
        self.assertIn("## Plot Structure", brief)
        self.assertIn("Graph store (Neo4j) not configured", brief)
        self.assertIsNone(bc._section_failed("plot_structure"))

    def test_missing_plot_detection_not_degraded(self):
        # A complete core run without plot/detection.json must NOT be degraded —
        # plot_structure is supplementary; plot's core dim is Plot Integrity.
        self._write_core()  # no plot/detection.json

        brief = bc.generate_brief(self.mid)
        present = dict(bc._BRIEF_PRESENT)
        missing = sorted(s for s in bc.CORE_SECTIONS if not present.get(s))
        degraded = bool(bc._BRIEF_FAILURES) or bool(missing)
        self.assertFalse(degraded, f"missing plot-detection must not degrade; missing={missing}")
        self.assertIn("## Plot Structure", brief)
        self.assertIn("*Not yet analyzed.*", brief)


    def test_narrative_structure_multi_pov_surfaced(self):
        # Ticket #5: a multi-narrator manuscript must NOT read as a single
        # narrator — the brief names narrator_count > 1.
        self._write_core()
        self._write("outline/narrative_structure.json", {
            "narrators": [{"pov_id": "a", "chapter_count": 5},
                          {"pov_id": "b", "chapter_count": 4},
                          {"pov_id": "c", "chapter_count": 3}],
            "narrator_count": 3, "frame_detected": True,
            "framing_threads": ["letters of R. Walton"],
            "multi_pov": True, "source": "outline",
        })
        brief = bc.generate_brief(self.mid)
        self.assertIn("**Narrators (POVs):** 3", brief)
        self.assertIn("multiple narrative voices", brief)
        self.assertNotIn("single narrative voice", brief)
        # frame surfaces too
        self.assertIn("Frame narrative detected", brief)
        self.assertIn("letters of R. Walton", brief)

    def test_narrative_structure_single_narrator(self):
        # COUNTER-ASSERT: a single-narrator fixture still reads single-voice and
        # does NOT claim multiple narrators.
        self._write_core()
        self._write("outline/narrative_structure.json", {
            "narrators": [{"pov_id": "a", "chapter_count": 12}],
            "narrator_count": 1, "frame_detected": False,
            "framing_threads": [], "multi_pov": False, "source": "outline",
        })
        brief = bc.generate_brief(self.mid)
        self.assertIn("**Narrators (POVs):** 1", brief)
        self.assertIn("single narrative voice", brief)
        self.assertNotIn("multiple narrative voices", brief)
        self.assertNotIn("Frame narrative detected", brief)

    def test_missing_narrative_structure_omits_narrator_lines(self):
        # Graceful absence: no narrative_structure.json -> no narrator lines,
        # and the brief is still a complete (non-degraded) run.
        self._write_core()  # no outline/narrative_structure.json
        brief = bc.generate_brief(self.mid)
        self.assertNotIn("Narrators (POVs)", brief)
        present = dict(bc._BRIEF_PRESENT)
        missing = sorted(s for s in bc.CORE_SECTIONS if not present.get(s))
        degraded = bool(bc._BRIEF_FAILURES) or bool(missing)
        self.assertFalse(degraded, "missing narrative_structure must not degrade")

    def test_drama_form_renders_dramatic_narration(self):
        # A11/ (form gap / Congreve): a play has no narrator, so a
        # narrator_count (typically 0) is a category error. With form="drama"
        # the brief renders "N/A — dramatic form, no narrator", NOT
        # "0 — single narrative voice".
        self._write_core()
        self._write("manifest.json",
                    {"chapter_count": 3, "total_word_count": 100, "form": "drama"})
        self._write("outline/narrative_structure.json", {
            "narrators": [], "narrator_count": 0, "frame_detected": False,
            "framing_threads": [], "multi_pov": False, "source": "outline",
        })
        brief = bc.generate_brief(self.mid)
        self.assertIn("N/A — dramatic form, no narrator", brief)
        self.assertNotIn("single narrative voice", brief)
        # the literal "0" narrator-count category error must not appear
        self.assertNotIn("**Narrators (POVs):** 0", brief)

    def test_prose_form_unaffected_by_drama_branch(self):
        # COUNTER-ASSERT: a prose work (manifest has no "form") still renders the
        # narrator-count line — zero regression on the pre-form corpus.
        self._write_core()  # manifest has no "form" field
        self._write("outline/narrative_structure.json", {
            "narrators": [{"pov_id": "a", "chapter_count": 12}],
            "narrator_count": 1, "frame_detected": False,
            "framing_threads": [], "multi_pov": False, "source": "outline",
        })
        brief = bc.generate_brief(self.mid)
        self.assertIn("**Narrators (POVs):** 1", brief)
        self.assertNotIn("dramatic form", brief)

    def test_athena_unavailable_backend_agnostic_wording(self):
        # BUG2 (FIX-4): when the assessment is unavailable (setUp stubs the LLM
        # to return None), the note must be backend-AGNOSTIC — not the stale
        # DeepSeek-specific string (the active backend may be e.g. fugu/glm).
        self._write_core()
        brief = bc.generate_brief(self.mid)
        self.assertIn("the active LLM backend is not configured or returned "
                      "no output", brief)
        self.assertNotIn("DeepSeek", brief)


class TestLocalEvalDemotion(unittest.TestCase):
    """EG-3: _classify_failures demotes content-floor ContractErrors
    to degraded-but-exit-0 ONLY on the no-keys/local eval path; broken-clerk
    failures never demote; production (cloud) path is byte-identical."""

    CONTRACT = {"section": "style", "error_type": "ContractError",
                "error_message": "0 settled_decisions (floor >=1)"}
    BROKEN = {"section": "voice", "error_type": "ClerkError",
              "error_message": "clerk crashed"}
    PARSE = {"section": "themes", "error_type": "JSONDecodeError",
             "error_message": "bad json"}

    def test_local_demotes_only_contract_errors(self):
        hard, demoted = bc._classify_failures(
            [self.CONTRACT, self.BROKEN, self.PARSE], local_eval=True)
        self.assertEqual(demoted, [self.CONTRACT], "only ContractError demotes")
        self.assertEqual(hard, [self.BROKEN, self.PARSE],
                         "broken-clerk + parse failures still hard-fail on local")

    def test_local_all_contract_means_exit_zero(self):
        # the actual EG-3 case: style is the lone failure on the 7b path
        hard, demoted = bc._classify_failures([self.CONTRACT], local_eval=True)
        self.assertEqual(hard, [], "exit would be 0 (no hard failures)")
        self.assertEqual(demoted, [self.CONTRACT])

    def test_cloud_path_never_demotes(self):
        hard, demoted = bc._classify_failures(
            [self.CONTRACT, self.BROKEN], local_eval=False)
        self.assertEqual(demoted, [], "production/cloud demotes nothing")
        self.assertEqual(hard, [self.CONTRACT, self.BROKEN],
                         "cloud exit semantics byte-identical to pre-EG-3")

    def test_empty_is_clean_both_paths(self):
        self.assertEqual(bc._classify_failures([], True), ([], []))
        self.assertEqual(bc._classify_failures([], False), ([], []))


class TestMetricReconciliation(unittest.TestCase):
    """L2 #11: the reconciliation tripwire is a real detector (not a silencer)."""

    def test_warns_on_mismatch(self):
        lines = []
        bc._emit_metric_reconciliation(
            lines, {"character_arcs": {"Structural Outline": 47, "Character Arcs": 30}})
        out = "\n".join(lines)
        self.assertIn("Metric Reconciliation Warning", out)
        self.assertIn("character arcs", out)
        self.assertIn("47", out)
        self.assertIn("30", out)

    def test_silent_when_consistent(self):
        lines = []
        bc._emit_metric_reconciliation(
            lines, {"character_arcs": {"Structural Outline": 30, "Character Arcs": 30},
                    "orphaned_seeds": {"a": 4, "b": 4}})
        self.assertEqual(lines, [])  # counter-assert: no false warning


class TestCrossClerkTensions(unittest.TestCase):
    """L2 #12: cross-clerk tension label sanity + the pacing_vs_voice pattern."""

    def _characters(self):
        return {"arcs": {"arcs": {"char_victor": {
            "beat_count": 12, "arc_classification": {"weiland_type": "change"}}}}}

    def _pacing(self):
        return {
            "chapters": [
                {"chapter_num": 1, "chapter_id": "chapter_01_chapter_24", "arc_tension": 0.9},
                {"chapter_num": 2, "chapter_id": "chapter_02_chapter_1", "arc_tension": 0.1},
            ],
            "anomalies": ["Chapters 1–3: three consecutive chapters with <5% "
                          "dialogue — potential pacing sag"],
        }

    def _voice(self, deliberate=True):
        obs = ([{"dimension": "rhythm",
                 "observation": "The rhythm is deliberate and measured.",
                 "comparison_to_baseline": "consistent"}]
               if deliberate else
               [{"dimension": "rhythm", "observation": "fast and choppy",
                 "comparison_to_baseline": "consistent"}])
        return {"voice_observations": obs}

    def test_no_garbled_chapter_labels(self):
        t = bc._find_cross_clerk_tensions(self._characters(), None, None, None,
                                          None, None, None, self._pacing())
        self.assertNotRegex(json.dumps(t), r"chapter_\d+_chapter_\d+")
        cliffs = [x for x in t if x["type"] == "pacing_cliff_at_arc"]
        self.assertTrue(cliffs)
        self.assertIn("ch_1", cliffs[0]["entity"])
        self.assertIn("ch_2", cliffs[0]["entity"])

    def test_non_adjacent_cliff_dropped(self):
        # counter-assert: chapters 1 & 3 (a gap) must not yield a cliff
        pac = {"chapters": [{"chapter_num": 1, "arc_tension": 0.9},
                            {"chapter_num": 3, "arc_tension": 0.1}]}
        t = bc._find_cross_clerk_tensions(self._characters(), None, None, None,
                                          None, None, None, pac)
        self.assertFalse([x for x in t if x["type"] == "pacing_cliff_at_arc"])

    def test_cliff_tradeoff_has_concrete_numbers(self):
        t = bc._find_cross_clerk_tensions(self._characters(), None, None, None,
                                          None, None, None, self._pacing())
        cliff = [x for x in t if x["type"] == "pacing_cliff_at_arc"][0]
        self.assertRegex(cliff["tradeoff"], r"\d+%")

    def test_pacing_vs_voice_fires_on_both_signals(self):
        t = bc._find_cross_clerk_tensions(None, None, None, None, None, None,
                                          self._voice(True), self._pacing())
        pv = [x for x in t if x["type"] == "pacing_vs_voice"]
        self.assertEqual(len(pv), 1)
        self.assertEqual(pv[0]["clerks"], ["Pacing Clerk", "Voice Clerk"])

    def test_pacing_vs_voice_silent_without_voice_signal(self):
        # counter-assert: no false fire when voice is not deliberate/dense
        t = bc._find_cross_clerk_tensions(None, None, None, None, None, None,
                                          self._voice(False), self._pacing())
        self.assertFalse([x for x in t if x["type"] == "pacing_vs_voice"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
