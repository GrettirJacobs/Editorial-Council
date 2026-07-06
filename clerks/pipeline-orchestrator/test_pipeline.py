#!/usr/bin/env python3
"""Tests for the pipeline orchestrator — DAG integrity, breadth verdict, and
the dry-run notify guard (T-3.12.1 / T-3.12.2 / T-3.12.3 slice).

Stdlib-only (matches pipeline.py). Run with:  python3 test_pipeline.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock
from graphlib import TopologicalSorter
from pathlib import Path

import pipeline
import profiles


class TestDAGIntegrity(unittest.TestCase):
    def test_pacing_stage_exists(self):
        self.assertIn("pacing", pipeline.STAGES)
        st = pipeline.STAGES["pacing"]
        self.assertEqual(st.clerk_dir, "pacing-clerk")
        self.assertEqual(st.deps, ["evaluate"])
        self.assertIn("pacing/pacing_analysis.json", st.outputs)
        self.assertFalse(st.critical)  # graceful: a pacing failure degrades, not fails

    def test_briefing_waits_for_all_core_dimensions(self):
        """The central blocker: briefing must depend on every core dimension's
        producing stage, not just the original 4."""
        brief_deps = set(pipeline.STAGES["briefing"].deps)
        for label, stage_name in pipeline.CORE_DIMENSIONS.items():
            self.assertIn(stage_name, brief_deps,
                          f"briefing must wait for {label} ({stage_name})")

    def test_core_dimensions_map_to_real_stages(self):
        for label, stage_name in pipeline.CORE_DIMENSIONS.items():
            self.assertIn(stage_name, pipeline.STAGES,
                          f"{label} -> {stage_name} not a real stage")

    def test_dag_has_no_cycles(self):
        dag = {n: set(s.deps) for n, s in pipeline.STAGES.items()}
        TopologicalSorter(dag).prepare()  # raises CycleError if cyclic

    def test_plot_engine_stages_forward_model(self):
        """PD(5)/SF-19 regression guard: plot_integrity + plot_integration + briefing
        (Athena) used to lack accepts_model, so --model qwen never reached them and the
        engines billed DeepSeek even on a $0 run. All must now forward the local choices
        AND build_command must actually append --model for a $0 backend. (briefing was
        the LAST SF-19 site, closed when Athena's call routed through call_llm.)"""
        for name in ("plot_integrity", "plot_integration", "briefing"):
            st = pipeline.STAGES[name]
            self.assertTrue(st.accepts_model, f"{name} must forward --model")
            for m in ("deepseek", "minimax", "gemma", "qwen"):
                self.assertIn(m, st.model_choices, f"{name} missing {m}")
            cmd = pipeline.build_command(st, "ms", "qwen", None)
            self.assertIn("--model", cmd)
            self.assertIn("qwen", cmd)


def _write_core_outputs(base: Path):
    """Create valid outputs for every core dimension so assess_breadth passes.

    PC(3): fixtures must clear the content-contract cardinality floors
    (shared/content_contracts.py), not just carry the right keys.
    PD(1) (2026-06-12): integrity + pacing gained schema contracts
    (shared/contracts.py) — their fixtures must now be contract-valid too."""
    (base / "continuity").mkdir(parents=True, exist_ok=True)
    (base / "continuity" / "inventory.json").write_text(json.dumps({"characters": {}}))
    (base / "outline").mkdir(parents=True, exist_ok=True)
    (base / "outline" / "outline.json").write_text(
        json.dumps({"metadata": {}, "chapters": {"ch_01": {}},
                    "scenes": [{"id": "sc_01"}]}))
    (base / "outline" / "outline.md").write_text("# outline\n")
    (base / "style").mkdir(parents=True, exist_ok=True)
    (base / "style" / "style_guide.json").write_text(json.dumps(
        {"manuscript_voice": "spare", "settled_decisions": [{"category": "x"}]}))
    (base / "voice").mkdir(parents=True, exist_ok=True)
    (base / "voice" / "voice_profile.json").write_text(json.dumps(
        {"voice_observations": [{"dimension": "x"}], "chapters_analyzed": 1}))
    (base / "characters").mkdir(parents=True, exist_ok=True)
    (base / "characters" / "arcs.json").write_text(
        json.dumps({"metadata": {}, "arcs": {"char_x": {}}}))
    (base / "characters" / "health.json").write_text(
        json.dumps({"overall_health": "ok", "findings": []}))
    (base / "themes").mkdir(parents=True, exist_ok=True)
    (base / "themes" / "themes.json").write_text(
        json.dumps({"metadata": {}, "thematic_threads": {}}))
    (base / "themes" / "subtext.json").write_text(
        json.dumps({"summary": "", "findings": []}))
    (base / "integrity").mkdir(parents=True, exist_ok=True)
    (base / "integrity" / "analysis.json").write_text(
        json.dumps({"seed_audit": {"orphaned_setups": []}}))
    (base / "worldbuilding").mkdir(parents=True, exist_ok=True)
    (base / "worldbuilding" / "world_model.json").write_text(json.dumps({"ok": True}))
    (base / "worldbuilding" / "lorebook.json").write_text(json.dumps({"ok": True}))
    (base / "pacing").mkdir(parents=True, exist_ok=True)
    (base / "pacing" / "pacing_analysis.json").write_text(
        json.dumps({"chapters": [{"chapter_num": 1}]}))


class TestBreadthVerdict(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "test_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        self._tmp.cleanup()

    def test_complete_run_is_breadth_complete(self):
        _write_core_outputs(self.base)
        verdict, missing = pipeline.assess_breadth(self.mid, pipeline.STAGES, False)
        self.assertEqual(verdict, "breadth-complete")
        self.assertEqual(missing, [])

    def test_missing_dimension_is_degraded_and_named(self):
        _write_core_outputs(self.base)
        # Remove pacing -> should be degraded, naming "pacing".
        (self.base / "pacing" / "pacing_analysis.json").unlink()
        verdict, missing = pipeline.assess_breadth(self.mid, pipeline.STAGES, False)
        self.assertEqual(verdict, "degraded")
        self.assertIn("pacing", missing)

    def test_empty_run_names_all_dimensions(self):
        verdict, missing = pipeline.assess_breadth(self.mid, pipeline.STAGES, False)
        self.assertEqual(verdict, "degraded")
        # Breadth is gated by BREADTH_DIMENSIONS (enrichment dims excluded), so an
        # empty run names exactly those, not the enrichment dimensions.
        self.assertEqual(set(missing), set(pipeline.BREADTH_DIMENSIONS.keys()))

    def test_worldbuilding_is_enrichment_not_breadth_gate(self):
        """ regression: worldbuilding has no local path (filled by a
        separate nemotron pass), so its absence must NOT degrade a run, become a
        redispatch candidate, or escalate — that manufactured the false
        madame_bovary worldbuilding/character escalations."""
        # Enrichment dimension is excluded from the breadth gate...
        self.assertIn("worldbuilding", pipeline.ENRICHMENT_DIMENSIONS)
        self.assertNotIn("worldbuilding", pipeline.BREADTH_DIMENSIONS)
        # ...but is still a real, conceptually-core dimension (brief coverage).
        self.assertIn("worldbuilding", pipeline.CORE_DIMENSIONS)
        # A run with every breadth dimension present but NO worldbuilding output
        # is breadth-complete, not degraded.
        _write_core_outputs(self.base)
        (self.base / "worldbuilding" / "world_model.json").unlink()
        (self.base / "worldbuilding" / "lorebook.json").unlink()
        verdict, missing = pipeline.assess_breadth(self.mid, pipeline.STAGES, False)
        self.assertEqual(verdict, "breadth-complete")
        self.assertNotIn("worldbuilding", missing)
        # A failed worldbuilding stage is not a redispatch candidate.
        status = {"failed": ["worldbuilding"], "failure_details": {},
                  "missing_dimensions": []}
        self.assertNotIn("worldbuilding", pipeline._redispatch_candidates(status))

    def test_critical_failure_overrides_to_failed(self):
        _write_core_outputs(self.base)
        verdict, _ = pipeline.assess_breadth(self.mid, pipeline.STAGES, True)
        self.assertEqual(verdict, "failed")

    # --- A11 Inc-1: assess_breadth must judge a profile on its OWN stages ----
    def _fable_active(self) -> dict:
        return {n: pipeline.STAGES[n]
                for n in profiles.PROFILES["fable"].stages
                if n in pipeline.STAGES}

    def test_profile_pruned_run_is_breadth_complete_not_degraded(self):
        # The kill-criterion: a fable profile omits continuity/character/plot/
        # pacing. assess_breadth must judge ONLY the profile's stages →
        # breadth-complete even though those novel-only dimensions have NO output
        # on disk (pre-A11 the `or STAGES.get(...)` fallback marked them missing
        # → degraded, defeating per-form analysis).
        _write_core_outputs(self.base)
        for dim in ("pacing", "characters", "continuity", "integrity"):
            for f in (self.base / dim).glob("*"):
                f.unlink()
        verdict, missing = pipeline.assess_breadth(
            self.mid, self._fable_active(), False)
        self.assertEqual(verdict, "breadth-complete")
        self.assertEqual(missing, [])

    def test_profile_still_flags_its_own_missing_dimension(self):
        # The omission is SCOPED, not a blanket pass: a dimension the profile DOES
        # include still degrades if its output is missing.
        _write_core_outputs(self.base)
        (self.base / "outline" / "outline.json").unlink()  # a fable breadth dim
        verdict, missing = pipeline.assess_breadth(
            self.mid, self._fable_active(), False)
        self.assertEqual(verdict, "degraded")
        self.assertIn("outline", missing)


class TestProfileSeam(unittest.TestCase):
    """A11 Inc-1: execute_pipeline prunes active_stages to the selected profile —
    a fable run drops the novel-only stages; a novel-scale run is unpruned
    (short-circuits → zero-regression). Exercises the seam end-to-end via a
    dry-run (no subprocess spawned)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        self._tmp.cleanup()

    def _make(self, mid, wc):
        d = self.root / mid
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({
            "manuscript_id": mid, "total_word_count": wc, "chapter_count": 3,
            "chapters": [{"index": i, "word_count": wc // 3} for i in range(3)]}))

    def _dry_run(self, mid):
        buf = io.StringIO()
        # preflight needs clerk venvs/credentials absent in this hermetic temp;
        # the profile prune runs BEFORE preflight, but mock it so the dry-run
        # still reaches a clean "dry-run" verdict.
        with mock.patch.object(pipeline, "preflight", return_value=([], [])):
            with contextlib.redirect_stdout(buf):
                verdict = pipeline.execute_pipeline(
                    mid, dry_run=True, eval_backend="local")
        return verdict, buf.getvalue()

    def test_fable_run_prunes_to_fable_stages(self):
        self._make("tiny_fable", 500)
        verdict, out = self._dry_run("tiny_fable")
        self.assertEqual(verdict, "dry-run")
        prof = [ln for ln in out.splitlines() if "A11 profile" in ln]
        self.assertTrue(prof, "expected an A11 profile line for a 500-word work")
        self.assertIn("fable", prof[0])
        # ingest is dropped (manifest present, no --source), leaving these 6:
        for kept in ("evaluate", "outline", "style_guide", "voice", "theme",
                     "briefing"):
            self.assertIn(kept, prof[0])
        # the novel-only stages must NOT survive the prune:
        for dropped in ("pacing", "character", "plot_detect", "continuity",
                        "worldbuilding"):
            self.assertNotIn(dropped, prof[0])

    def test_novel_run_is_unpruned_no_profile_line(self):
        self._make("a_novel", 184_376)
        verdict, out = self._dry_run("a_novel")
        self.assertEqual(verdict, "dry-run")
        self.assertNotIn("A11 profile", out,
                         "a novel-scale work must short-circuit (no prune)")


class TestNotifyGuard(unittest.TestCase):
    def setUp(self):
        self._orig_post = pipeline._discord_post
        self._orig_flag = pipeline._NOTIFY_ENABLED
        self.calls = []
        pipeline._discord_post = lambda *a, **k: self.calls.append(a)

    def tearDown(self):
        pipeline._discord_post = self._orig_post
        pipeline._NOTIFY_ENABLED = self._orig_flag

    def test_notify_suppressed_when_disabled(self):
        pipeline._NOTIFY_ENABLED = False
        pipeline.notify("dry-run message")
        self.assertEqual(self.calls, [])

    def test_notify_fires_when_enabled(self):
        pipeline._NOTIFY_ENABLED = True
        pipeline.notify("real message")
        self.assertEqual(len(self.calls), 1)


class TestEvaluateVerify(unittest.TestCase):
    """T-3.12.2b: a populated chapters/ dir is not proof of a usable evaluate —
    require at least one chapter evaluation.json."""
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "ev_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        self._tmp.cleanup()

    def test_chapters_dir_without_evaluations_is_flagged(self):
        ch = self.base / "chapters" / "ch01"
        ch.mkdir(parents=True)
        (ch / "text.txt").write_text("prose")  # ingest-time artifact only
        issues = pipeline.verify_outputs(self.mid, pipeline.STAGES["evaluate"])
        self.assertTrue(any("no usable chapter evaluations" in i for i in issues))

    def test_chapters_with_evaluation_pass(self):
        ch = self.base / "chapters" / "ch01"
        ch.mkdir(parents=True)
        (ch / "text.txt").write_text("prose")
        # PC(3): content-valid means carrying a parsed response, not just parsing.
        (ch / "evaluation.json").write_text(json.dumps({"response": {"ok": True}}))
        issues = pipeline.verify_outputs(self.mid, pipeline.STAGES["evaluate"])
        self.assertEqual(issues, [])


class TestPreflight(unittest.TestCase):
    """T-3.12.3b: fail fast + clearly on missing prerequisites."""
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "pf_ms"
        (self.root / self.mid).mkdir(parents=True)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        self._orig_mm = pipeline._minimax_key_available
        self._orig_oa = pipeline._ollama_reachable
        pipeline._minimax_key_available = lambda: True
        pipeline._ollama_reachable = lambda timeout=2.0: True

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline._minimax_key_available = self._orig_mm
        pipeline._ollama_reachable = self._orig_oa
        self._tmp.cleanup()

    def _eval_stage(self):
        return {"evaluate": pipeline.STAGES["evaluate"]}

    def _manifest(self):
        (self.root / self.mid / "manifest.json").write_text("{}")

    def test_missing_source_is_fatal(self):
        fatal, _ = pipeline.preflight(self.mid, "/no/such.docx",
                                      self._eval_stage(), "minimax")
        self.assertTrue(any("source manuscript not found" in f for f in fatal))

    def test_missing_manifest_no_source_is_fatal(self):
        fatal, _ = pipeline.preflight(self.mid, None, self._eval_stage(), "minimax")
        self.assertTrue(any("not ingested" in f for f in fatal))

    def test_minimax_key_missing_is_fatal(self):
        self._manifest()
        pipeline._minimax_key_available = lambda: False
        fatal, _ = pipeline.preflight(self.mid, None, self._eval_stage(), "minimax")
        self.assertTrue(any("MINIMAX_API_KEY" in f for f in fatal))

    def test_local_backend_unreachable_is_fatal(self):
        self._manifest()
        pipeline._ollama_reachable = lambda timeout=2.0: False
        fatal, _ = pipeline.preflight(self.mid, None, self._eval_stage(), "local")
        self.assertTrue(any("Ollama unreachable" in f for f in fatal))

    def test_local_backend_reachable_no_cred_fatal(self):
        self._manifest()
        fatal, _ = pipeline.preflight(self.mid, None, self._eval_stage(), "local")
        self.assertEqual(fatal, [])

    def test_missing_venv_is_warning_not_fatal(self):
        self._manifest()
        # A stage whose clerk has no venv -> warning, not fatal. Use a SYNTHETIC
        # clerk_dir guaranteed absent on disk, so the test does not depend on
        # which real clerk venvs happen to be bootstrapped. (: the EG-3
        # depth-pass bootstrap created outline-clerk/venv, which silently broke
        # the prior version that pointed at the real outline stage.)
        novenv = pipeline.Stage(
            name="outline", deps=[], clerk_dir="__no_such_clerk__",
            command=["python3", "x.py", "{id}"], outputs=[])
        fatal, warnings = pipeline.preflight(self.mid, None,
                                             {"outline": novenv}, "minimax")
        self.assertEqual(fatal, [])
        self.assertTrue(any("outline" in w for w in warnings))


class TestLocalOnlyPreflight(unittest.TestCase):
    """PD(3): --local-only preflight extensions (fail closed, no leaks)."""
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "lo_ms"
        (self.root / self.mid).mkdir(parents=True)
        (self.root / self.mid / "manifest.json").write_text("{}")
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        self._orig_mm = pipeline._minimax_key_available
        self._orig_oa = pipeline._ollama_reachable
        pipeline._minimax_key_available = lambda: True
        pipeline._ollama_reachable = lambda timeout=2.0: True

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline._minimax_key_available = self._orig_mm
        pipeline._ollama_reachable = self._orig_oa
        self._tmp.cleanup()

    def test_ollama_unreachable_is_fatal_even_without_evaluate(self):
        # Check 2 covers only the evaluate stage; --local-only must verify
        # the local endpoint for ANY stage set.
        pipeline._ollama_reachable = lambda timeout=2.0: False
        stages = {"outline": pipeline.STAGES["outline"]}
        fatal, _ = pipeline.preflight(self.mid, None, stages, "minimax",
                                      model="qwen", local_only=True)
        self.assertTrue(any("--local-only: Ollama unreachable" in f
                            for f in fatal))

    def test_no_duplicate_ollama_fatal_with_evaluate_local(self):
        pipeline._ollama_reachable = lambda timeout=2.0: False
        stages = {"evaluate": pipeline.STAGES["evaluate"]}
        fatal, _ = pipeline.preflight(self.mid, None, stages, "local",
                                      model="qwen", local_only=True)
        self.assertEqual(
            sum("Ollama unreachable" in f for f in fatal), 1,
            f"expected exactly one unreachable fatal, got: {fatal}")

    def test_model_outside_stage_choices_is_refused(self):
        # build_command would silently skip --model and the clerk would fall
        # back to its own (possibly cloud) default — preflight must refuse.
        leaky = pipeline.Stage(
            name="leaky", deps=[], clerk_dir="outline-clerk",
            command=["python3", "x.py", "{id}"], outputs=[],
            accepts_model=True, model_choices=["deepseek", "minimax"])
        fatal, _ = pipeline.preflight(self.mid, None, {"leaky": leaky},
                                      "local", model="qwen", local_only=True)
        self.assertTrue(any("would fall back to its clerk default" in f
                            for f in fatal))

    def test_clean_local_only_passes_sf19_closed(self):
        # SF-19 is now CLOSED: briefing/Athena was the last hardwired-DeepSeek
        # site; PD(5) routed it through call_llm, so a clean --local-only run no
        # longer emits the old "fails closed until PD(5)" warning. The per-stage
        # refuse (model outside choices) remains the live leak guard.
        stages = {"outline": pipeline.STAGES["outline"]}
        fatal, warnings = pipeline.preflight(self.mid, None, stages, "local",
                                             model="qwen", local_only=True)
        self.assertEqual(fatal, [])
        self.assertFalse(any("SF-19" in w for w in warnings))

    def test_inert_when_off(self):
        stages = {"outline": pipeline.STAGES["outline"]}
        fatal, warnings = pipeline.preflight(self.mid, None, stages, "minimax",
                                             model="qwen", local_only=False)
        self.assertEqual(fatal, [])
        self.assertFalse(any("--local-only" in w for w in warnings))


class TestLocalOnlyExecute(unittest.TestCase):
    """PD(3): execute_pipeline forces local model/eval + exports the env."""
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "lo_exec_ms"
        base = self.root / self.mid
        base.mkdir(parents=True)
        (base / "manifest.json").write_text(json.dumps({"chapters": []}))
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        self._orig_pf = pipeline.preflight
        pipeline.preflight = lambda *a, **k: ([], [])
        os.environ.pop(pipeline.LOCAL_ONLY_ENV, None)
        self.addCleanup(os.environ.pop, pipeline.LOCAL_ONLY_ENV, None)

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline.preflight = self._orig_pf
        self._tmp.cleanup()

    def test_forces_local_and_exports_env(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            verdict = pipeline.execute_pipeline(
                self.mid, model="minimax", dry_run=True, local_only=True)
        out = buf.getvalue()
        self.assertEqual(verdict, "dry-run")
        self.assertEqual(os.environ.get(pipeline.LOCAL_ONLY_ENV), "1")
        self.assertIn("forcing model 'minimax' → 'qwen'", out)
        self.assertIn("forcing --eval-backend local", out)
        self.assertIn("--backend local", out)  # evaluate command rewired

    def test_env_not_exported_without_flag(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.execute_pipeline(self.mid, model="minimax", dry_run=True)
        self.assertIsNone(os.environ.get(pipeline.LOCAL_ONLY_ENV))


class TestDryRunSafety(unittest.TestCase):
    """T-3.12.3a + 3c: a dry run must not delete resumability markers, and
    --eval-backend local must wire --backend into the evaluate command."""
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "dry_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        (self.base / "manifest.json").write_text(json.dumps({"chapters": []}))
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        # neutralize env-dependent preflight for determinism
        self._orig_pf = pipeline.preflight
        pipeline.preflight = lambda *a, **k: ([], [])
        # stale-hash marker for a real stage -> pre-fix is_done() would unlink it
        self.pdir = self.base / ".pipeline"
        self.pdir.mkdir()
        self.marker = self.pdir / "continuity.done"
        self.marker.write_text(json.dumps(
            {"stage": "continuity", "code_hash": "deadbeefdeadbeef"}))

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline.preflight = self._orig_pf
        self._tmp.cleanup()

    def test_dry_run_preserves_markers(self):
        verdict = pipeline.execute_pipeline(self.mid, dry_run=True)
        self.assertEqual(verdict, "dry-run")
        self.assertTrue(self.marker.exists(),
                        "dry run must not delete resumability markers")

    def test_local_eval_backend_wires_into_command(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pipeline.execute_pipeline(self.mid, dry_run=True, eval_backend="local")
        self.assertIn("--backend local", buf.getvalue())


class TestContentContracts(unittest.TestCase):
    """PC(3)/CV-10: cardinality floors — parseable-but-empty artifacts fail."""

    def setUp(self):
        from shared import content_contracts
        self.cc = content_contracts

    def test_arcs_floor(self):
        empty = {"metadata": {}, "arcs": {}}
        ok = {"metadata": {}, "arcs": {"char_x": {}}}
        self.assertTrue(self.cc.validate_artifact("characters/arcs.json", empty))
        self.assertEqual(self.cc.validate_artifact("characters/arcs.json", ok), [])

    def test_outline_scenes_floor(self):
        zero_ch = {"metadata": {}, "chapters": {}, "scenes": []}
        fewer_scenes = {"metadata": {}, "chapters": {"a": {}, "b": {}},
                        "scenes": [{}]}
        ok = {"metadata": {}, "chapters": {"a": {}, "b": {}}, "scenes": [{}, {}]}
        self.assertTrue(self.cc.validate_artifact("outline/outline.json", zero_ch))
        self.assertTrue(self.cc.validate_artifact("outline/outline.json", fewer_scenes))
        self.assertEqual(self.cc.validate_artifact("outline/outline.json", ok), [])

    def test_formerly_empty_contracts_now_gate(self):
        # plot detection: needs a non-empty primary_framework
        self.assertTrue(self.cc.validate_artifact("plot/detection.json", {}))
        self.assertTrue(self.cc.validate_artifact(
            "plot/detection.json", {"primary_framework": {}}))
        self.assertEqual(self.cc.validate_artifact(
            "plot/detection.json", {"primary_framework": {"name": "x"}}), [])
        # style guide: >=1 settled decision
        self.assertTrue(self.cc.validate_artifact(
            "style/style_guide.json",
            {"manuscript_voice": "x", "settled_decisions": []}))
        # voice profile: >=1 observation, >=1 chapter analyzed
        self.assertTrue(self.cc.validate_artifact(
            "voice/voice_profile.json",
            {"voice_observations": [], "chapters_analyzed": 0}))

    def test_evaluation_floor_math(self):
        # ceil(0.8 x 20) = 16
        self.assertEqual(self.cc.evaluation_floor(16, 20), [])
        self.assertTrue(self.cc.evaluation_floor(15, 20))
        # no manifest count -> floor no-ops (existence checks still apply)
        self.assertEqual(self.cc.evaluation_floor(0, 0), [])

    def test_evaluation_valid_requires_response(self):
        self.assertFalse(self.cc.evaluation_valid({"ok": True}))
        self.assertTrue(self.cc.evaluation_valid({"response": {}}))

    def test_unknown_artifact_passes(self):
        self.assertEqual(self.cc.validate_artifact("nope/unknown.json", {}), [])


class TestIsDoneContentGate(unittest.TestCase):
    """PC(3): marker ∧ content gate — a marker over torn/below-floor artifacts
    is stale and must invalidate itself + downstream (the lesson)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "gate_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        # voice marker + briefing marker (briefing is downstream of voice)
        pdir = pipeline.pipeline_dir(self.mid)
        pdir.mkdir(parents=True)
        for s in ("voice", "briefing"):
            pipeline.marker_path(self.mid, s).write_text(
                json.dumps({"stage": s, "code_hash": ""}))

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        self._tmp.cleanup()

    def _write_voice(self, valid: bool):
        vdir = self.base / "voice"
        vdir.mkdir(exist_ok=True)
        if valid:
            (vdir / "voice_profile.json").write_text(json.dumps(
                {"voice_observations": [{"d": "x"}], "chapters_analyzed": 1}))
        else:
            (vdir / "voice_profile.json").write_text("")  # torn write

    def test_valid_artifact_stays_done(self):
        self._write_voice(valid=True)
        self.assertTrue(pipeline.is_done(self.mid, "voice"))
        self.assertTrue(pipeline.marker_path(self.mid, "voice").exists())

    def test_torn_artifact_invalidates_marker_and_downstream(self):
        self._write_voice(valid=False)
        self.assertFalse(pipeline.is_done(self.mid, "voice"))
        self.assertFalse(pipeline.marker_path(self.mid, "voice").exists())
        self.assertFalse(pipeline.marker_path(self.mid, "briefing").exists())


class TestSF2Exits(unittest.TestCase):
    """SF-2: error paths must return 'failed' (exit 1) + leave a status file."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        self._orig_preflight = pipeline.preflight
        pipeline.preflight = lambda *a, **k: ([], [])

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline.preflight = self._orig_preflight
        self._tmp.cleanup()

    def test_not_found_returns_failed_without_creating_dir(self):
        verdict = pipeline.execute_pipeline("nope_ms")
        self.assertEqual(verdict, "failed")
        self.assertFalse((self.root / "nope_ms").exists())

    def test_bad_from_returns_failed_and_writes_status(self):
        mid = "from_ms"
        (self.root / mid).mkdir()
        (self.root / mid / "manifest.json").write_text(json.dumps({"chapters": []}))
        verdict = pipeline.execute_pipeline(mid, from_stage="bogus_stage")
        self.assertEqual(verdict, "failed")
        status = json.loads((self.root / mid / "pipeline_status.json").read_text())
        self.assertEqual(status["verdict"], "failed")
        self.assertIn("bogus_stage", status["error"])


class TestOnlyStage(unittest.TestCase):
    """EG-1: --only runs a single pass in isolation (deps must already be
    satisfied on disk; downstream is not run)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "only_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        (self.base / "manifest.json").write_text(json.dumps({"chapters": []}))
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        self._orig_pf = pipeline.preflight
        pipeline.preflight = lambda *a, **k: ([], [])

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline.preflight = self._orig_pf
        self._tmp.cleanup()

    def test_unknown_only_stage_fails_with_status(self):
        verdict = pipeline.execute_pipeline(self.mid, only_stage="bogus_stage")
        self.assertEqual(verdict, "failed")
        status = json.loads((self.base / "pipeline_status.json").read_text())
        self.assertIn("bogus_stage", status["error"])

    def test_unmet_dependencies_fail_fast(self):
        # theme depends on continuity/outline/character; none have outputs ->
        # the run must refuse before touching any clerk and name what to run.
        verdict = pipeline.execute_pipeline(self.mid, only_stage="theme")
        self.assertEqual(verdict, "failed")
        status = json.loads((self.base / "pipeline_status.json").read_text())
        self.assertTrue(status.get("preflight_failed"))
        self.assertIn("unmet dependencies", status["error"])

    def test_only_restricts_dag_to_single_stage(self):
        # With deps reported satisfied, --only theme runs theme and nothing
        # downstream (no briefing/annotation).
        import contextlib
        import io
        self._orig_vo = pipeline.verify_outputs
        pipeline.verify_outputs = lambda *a, **k: []
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                verdict = pipeline.execute_pipeline(
                    self.mid, dry_run=True, only_stage="theme")
            out = buf.getvalue()
        finally:
            pipeline.verify_outputs = self._orig_vo
        self.assertEqual(verdict, "dry-run")
        self.assertIn("theme:", out)
        self.assertNotIn("briefing", out)
        self.assertNotIn("annotation", out)

    def test_only_incompatible_with_force_and_from(self):
        with self.assertRaises(SystemExit):
            pipeline.main(["run", self.mid, "--only", "theme", "--force"])
        with self.assertRaises(SystemExit):
            pipeline.main(["run", self.mid, "--only", "theme", "--from", "outline"])


class TestRedispatch(unittest.TestCase):
    """PC(3): fixpoint redispatch — heals when a pass can make progress, caps
    at REDISPATCH_CAP, escalates to the council queue on exhaustion, auto-clears
    on recovery. execute_pipeline + the queue CLI are faked: this tests the
    loop's decisions, not the DAG."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "rd_ms"
        (self.root / self.mid).mkdir(parents=True)
        self._orig_root = pipeline.MANUSCRIPTS_ROOT
        pipeline.MANUSCRIPTS_ROOT = self.root
        self._orig_exec = pipeline.execute_pipeline
        self._orig_queue = pipeline._queue_call
        self._orig_notify_flag = pipeline._NOTIFY_ENABLED
        pipeline._NOTIFY_ENABLED = False
        self.queue_calls = []
        pipeline._queue_call = lambda args: self.queue_calls.append(args)
        self.exec_calls = 0

    def tearDown(self):
        pipeline.MANUSCRIPTS_ROOT = self._orig_root
        pipeline.execute_pipeline = self._orig_exec
        pipeline._queue_call = self._orig_queue
        pipeline._NOTIFY_ENABLED = self._orig_notify_flag
        self._tmp.cleanup()

    def _write_status(self, verdict, failed=(), missing=(), preflight=False):
        pipeline._status_path(self.mid).write_text(json.dumps({
            "manuscript_id": self.mid, "verdict": verdict,
            "failed": list(failed), "missing_dimensions": list(missing),
            "failure_details": {s: "boom" for s in failed},
            "preflight_failed": preflight,
        }))

    def test_heals_on_second_pass(self):
        def fake_exec(mid, **kw):
            self.exec_calls += 1
            if self.exec_calls == 1:
                self._write_status("degraded", failed=["voice"])
                return "degraded"
            self._write_status("breadth-complete")
            return "breadth-complete"
        pipeline.execute_pipeline = fake_exec
        verdict = pipeline.run_with_redispatch(self.mid)
        self.assertEqual(verdict, "breadth-complete")
        self.assertEqual(self.exec_calls, 2)
        status = json.loads(pipeline._status_path(self.mid).read_text())
        self.assertEqual(status["redispatch_attempts"], {"voice": 1})
        # recovery auto-clears (idempotent) pipeline rows
        self.assertTrue(any(c[0] == "clear" for c in self.queue_calls))
        self.assertFalse(any(c[0] == "assert" for c in self.queue_calls))

    def test_exhaustion_escalates_once_and_stops(self):
        def fake_exec(mid, **kw):
            self.exec_calls += 1
            self._write_status("degraded", failed=["voice"])
            return "degraded"
        pipeline.execute_pipeline = fake_exec
        verdict = pipeline.run_with_redispatch(self.mid)
        self.assertEqual(verdict, "degraded")
        # initial pass + REDISPATCH_CAP redispatches, then stop
        self.assertEqual(self.exec_calls, 1 + pipeline.REDISPATCH_CAP)
        asserts = [c for c in self.queue_calls if c[0] == "assert"]
        self.assertEqual(len(asserts), 1)
        self.assertIn(f"pipeline:{self.mid}:voice", asserts[0])
        # voice is non-critical -> normal priority
        self.assertIn("normal", asserts[0])
        status = json.loads(pipeline._status_path(self.mid).read_text())
        self.assertEqual(status["escalated"], ["voice"])

    def test_preflight_failure_never_redispatches(self):
        def fake_exec(mid, **kw):
            self.exec_calls += 1
            self._write_status("failed", preflight=True)
            return "failed"
        pipeline.execute_pipeline = fake_exec
        verdict = pipeline.run_with_redispatch(self.mid)
        self.assertEqual(verdict, "failed")
        self.assertEqual(self.exec_calls, 1)
        self.assertEqual(self.queue_calls, [])

    def test_non_core_failure_not_redispatched(self):
        def fake_exec(mid, **kw):
            self.exec_calls += 1
            self._write_status("degraded", failed=["annotation"])
            return "degraded"
        pipeline.execute_pipeline = fake_exec
        verdict = pipeline.run_with_redispatch(self.mid)
        self.assertEqual(verdict, "degraded")
        self.assertEqual(self.exec_calls, 1)  # no candidates -> no second pass
        self.assertEqual(self.queue_calls, [])


class TestManuscriptResolver(unittest.TestCase):
    """: ``paths.resolve_manuscript_dir`` must locate a work whether it is
    flat (legacy / test fixtures), nested in a category folder (name-is-address),
    findable by glob, or addressed by a legacy short slug — and return the
    intended convention path for a not-yet-created work."""

    def setUp(self):
        from shared import paths
        self.paths = paths
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "manuscripts"
        (self.root / "flatwork").mkdir(parents=True)
        (self.root / "01_OC_Out_Copyright_Manuscripts" / "OC_novel_london_cotw").mkdir(parents=True)
        (self.root / "03_JP_private_manuscripts" / "private_manuscript_v2").mkdir(parents=True)
        self.docs = self.tmp / "docs"; self.docs.mkdir()
        (self.docs / "manuscript_corpus_registry.json").write_text(json.dumps(
            {"manuscripts": [{"slug": "OC_novel_london_cotw", "legacy_slug": "cotw"}]}))
        self._orig_docs = paths.DOCS_ROOT
        paths.DOCS_ROOT = self.docs
        paths._legacy_alias_cache = None

    def tearDown(self):
        self.paths.DOCS_ROOT = self._orig_docs
        self.paths._legacy_alias_cache = None
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _r(self, mid):
        return self.paths.resolve_manuscript_dir(mid, root=self.root)

    def test_flat_fixture(self):
        self.assertEqual(self._r("flatwork"), self.root / "flatwork")

    def test_name_is_address(self):
        self.assertEqual(self._r("OC_novel_london_cotw"),
                         self.root / "01_OC_Out_Copyright_Manuscripts" / "OC_novel_london_cotw")

    def test_glob_unprefixed(self):
        self.assertEqual(self._r("private_manuscript_v2"),
                         self.root / "03_JP_private_manuscripts" / "private_manuscript_v2")

    def test_legacy_slug_alias(self):
        self.assertEqual(self._r("cotw"),
                         self.root / "01_OC_Out_Copyright_Manuscripts" / "OC_novel_london_cotw")

    def test_new_work_resolves_to_intended_path(self):
        self.assertEqual(self._r("OC_novel_new_work"),
                         self.root / "01_OC_Out_Copyright_Manuscripts" / "OC_novel_new_work")

    def test_glob_skips_infra_dirs(self):
        #: a slug that exists ONLY under an infra dir (gold_claim_bank,
        # workset, …) must NOT resolve there — the glob excludes infra dirs, so a
        # bare unprefixed slug falls through to its flat intended path instead.
        (self.root / "gold_claim_bank" / "banked").mkdir(parents=True)
        self.assertEqual(self._r("banked"), self.root / "banked")


class TestStageTimeout(unittest.TestCase):
    """: per-stage timeout scales with chapter count (+ local-backend room),
    so the largest resumable books finish within budget instead of timing out every
    window (the war_peace/anna_karenina/martin_eden straggler fix)."""

    def _timeout(self, chapters, model):
        with mock.patch.object(pipeline, "_manifest_chapter_count",
                               return_value=chapters):
            return pipeline._stage_timeout("any_id", model)

    def test_normal_book_keeps_2h_base(self):
        # <=120 chapters on a cloud backend is unchanged (the long-standing 2h cap)
        self.assertEqual(self._timeout(40, "deepseek"), pipeline.STAGE_TIMEOUT_BASE)
        self.assertEqual(self._timeout(120, "deepseek"), pipeline.STAGE_TIMEOUT_BASE)

    def test_large_book_scales_up(self):
        # 239 ch -> ceil(239/120)=2 units -> 4h ; 365 ch -> 4 units -> capped 8h
        self.assertEqual(self._timeout(239, "deepseek"),
                         pipeline.STAGE_TIMEOUT_BASE * 2)
        self.assertEqual(self._timeout(365, "deepseek"), pipeline.STAGE_TIMEOUT_MAX)

    def test_ceiling_caps_runaway(self):
        self.assertEqual(self._timeout(5000, "deepseek"), pipeline.STAGE_TIMEOUT_MAX)

    def test_local_qwen_gets_at_least_2x(self):
        # a small book on local qwen still gets >=4h (local is slower per token);
        # size still dominates when larger
        self.assertEqual(self._timeout(46, "qwen"), pipeline.STAGE_TIMEOUT_BASE * 2)
        self.assertEqual(self._timeout(365, "qwen"), pipeline.STAGE_TIMEOUT_MAX)

    def test_unknown_chapter_count_is_base(self):
        # manifest unavailable -> 0 -> 1 unit -> base (no crash, no inflation)
        self.assertEqual(self._timeout(0, "deepseek"), pipeline.STAGE_TIMEOUT_BASE)


class TestA6StrandStages(unittest.TestCase):
    """A6: the real giant strand is `continuity` (checkpointed, ~7min/ch, can't
    finish in 2x8h), NOT the outline/pacing reduce stages (they complete fresh).
    These guard the structural facts the fix depends on."""

    def test_checkpointing_stages_have_progress_glob(self):
        for name in ("continuity", "outline", "character", "evaluate"):
            self.assertTrue(pipeline.STAGES[name].progress_glob,
                            f"{name} must expose a progress_glob for the watchdog")

    def test_continuity_is_critical_and_blocks_downstream(self):
        # continuity feeds character/theme/plot_integrity/worldbuilding/briefing;
        # it being the bottleneck is why downstream "fails" on giants.
        self.assertTrue(pipeline.STAGES["continuity"].critical)
        for ds in ("character", "theme", "plot_integrity", "worldbuilding"):
            self.assertIn("continuity", pipeline.STAGES[ds].deps)

    def test_outline_now_accepts_force(self):
        # A6 fix: the pipeline can forward --force to clear stale outline checkpoints
        self.assertTrue(pipeline.STAGES["outline"].accepts_force)

    def test_continuity_now_forwards_model(self):
        # A6 throughput fix: continuity was the one heavy stage ignoring --model
        # (hardwired local Ollama) -> a global single-GPU bottleneck. It must now
        # forward --model so cloud-lane works run continuity on DeepSeek.
        st = pipeline.STAGES["continuity"]
        self.assertTrue(st.accepts_model)
        self.assertIn("deepseek", st.model_choices)
        cmd = pipeline.build_command(st, "mid", "deepseek", None)
        self.assertIn("--model", cmd)
        self.assertIn("deepseek", cmd)


class TestRedispatchMisattribution(unittest.TestCase):
    """A6: do not escalate a dimension whose stage was SKIPPED because its
    upstream (continuity) failed — that 'manufactured' the bogus les_mis
    character/theme/plot_integrity 'still failing' escalations."""

    def test_dep_skipped_stage_is_not_a_candidate(self):
        status = {
            "failed": ["continuity"],
            "skipped": ["character", "theme", "plot_integrity"],
            "missing_dimensions": ["characters", "themes", "plot"],
            "failure_details": {"continuity": "Watchdog: absolute ceiling 72h"},
        }
        cands = pipeline._redispatch_candidates(status)
        self.assertIn("continuity", cands, "the real blocker must be a candidate")
        for skipped in ("character", "theme", "plot_integrity"):
            self.assertNotIn(skipped, cands,
                             f"dep-skipped {skipped} must not be escalated")

    def test_genuinely_failed_dimension_still_a_candidate(self):
        # a missing dimension whose stage was NOT skipped (it ran and produced
        # nothing / below floor) is still picked up for redispatch.
        status = {
            "failed": [], "skipped": [],
            "missing_dimensions": ["themes"],
            "failure_details": {},
        }
        cands = pipeline._redispatch_candidates(status)
        self.assertIn(pipeline.BREADTH_DIMENSIONS["themes"], cands)


class TestProgressCount(unittest.TestCase):
    def test_counts_glob_matches(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            mid = "pc_ms"
            base = Path(td) / mid
            (base / "continuity" / "per_chapter").mkdir(parents=True)
            for i in (1, 2, 3):
                (base / "continuity" / "per_chapter" / f"chapter_{i:02d}.json").write_text("{}")
            with mock.patch.object(pipeline, "MANUSCRIPTS_ROOT", Path(td)):
                n = pipeline._progress_count(mid, "continuity/per_chapter/*.json")
            self.assertEqual(n, 3)

    def test_empty_glob_is_zero(self):
        self.assertEqual(pipeline._progress_count("nope", ""), 0)


class TestWatchdog(unittest.TestCase):
    """The no-progress watchdog: a stage that completes is left alone; a stage
    that makes no checkpoint progress within the inactivity window is killed."""

    def _stage(self, progress_glob=""):
        return pipeline.Stage(name="t", deps=[], clerk_dir="x",
                              command=[], outputs=[], progress_glob=progress_glob)

    def test_fast_command_completes_and_captures_output(self):
        st = self._stage()  # no progress_glob -> absolute ceiling only
        with mock.patch.object(pipeline, "_stage_timeout", return_value=30):
            rc, out, err, kill = pipeline._spawn_and_watch(
                [sys.executable, "-c", "print('hello-stage')"],
                Path("."), st, "mid", "qwen")
        self.assertEqual(rc, 0)
        self.assertIn("hello-stage", out)
        self.assertIsNone(kill)

    def test_inactivity_kill_on_no_progress(self):
        import tempfile
        from pathlib import Path as _P
        st = self._stage(progress_glob="continuity/per_chapter/*.json")
        with tempfile.TemporaryDirectory() as td:
            (_P(td) / "mid" / "continuity" / "per_chapter").mkdir(parents=True)
            with mock.patch.object(pipeline, "MANUSCRIPTS_ROOT", _P(td)), \
                 mock.patch.object(pipeline, "WATCHDOG_POLL_SECS", 0.2), \
                 mock.patch.object(pipeline, "STAGE_INACTIVITY_SECS", 1), \
                 mock.patch.object(pipeline, "STAGE_ABSOLUTE_CEILING_SECS", 3600):
                # sleeps 30s producing NO checkpoints -> inactivity watchdog kills it
                rc, out, err, kill = pipeline._spawn_and_watch(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    _P("."), st, "mid", "qwen")
        self.assertIsNotNone(kill)
        self.assertIn("no checkpoint progress", kill)

    def test_slow_but_progressing_stage_runs_to_completion(self):
        # THE load-bearing A6 behaviour: a stage slower than the inactivity window
        # but landing new checkpoints each poll must NOT be killed — it is exactly
        # the giant `continuity` case the fixed-timeout SIGKILLed mid-book.
        import tempfile, textwrap
        from pathlib import Path as _P
        st = self._stage(progress_glob="continuity/per_chapter/*.json")
        with tempfile.TemporaryDirectory() as td:
            pdir = _P(td) / "mid" / "continuity" / "per_chapter"
            pdir.mkdir(parents=True)
            # writes one checkpoint every 0.3s for 6 -> 1.8s total, > INACTIVITY=1s,
            # but progress resets the inactivity clock each poll so it survives.
            script = textwrap.dedent(f"""
                import time, pathlib
                d = pathlib.Path({str(pdir)!r})
                for i in range(1, 7):
                    (d / f"chapter_{{i:02d}}.json").write_text("{{}}")
                    time.sleep(0.3)
            """)
            with mock.patch.object(pipeline, "MANUSCRIPTS_ROOT", _P(td)), \
                 mock.patch.object(pipeline, "WATCHDOG_POLL_SECS", 0.2), \
                 mock.patch.object(pipeline, "STAGE_INACTIVITY_SECS", 1), \
                 mock.patch.object(pipeline, "STAGE_ABSOLUTE_CEILING_SECS", 3600):
                rc, out, err, kill = pipeline._spawn_and_watch(
                    [sys.executable, "-c", script], _P("."), st, "mid", "qwen")
            self.assertIsNone(kill, "a progressing stage must not be killed")
            self.assertEqual(rc, 0)
            self.assertEqual(len(list(pdir.glob("*.json"))), 6)

    def test_kill_group_is_safe_on_exited_process(self):
        import subprocess
        p = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        p.wait()
        pipeline._kill_group(p)  # must not raise even though the process is gone


if __name__ == "__main__":
    unittest.main(verbosity=2)
