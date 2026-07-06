#!/usr/bin/env python3
"""Tests for OPP-1 rebrief_orchestrator — the OC_-path fix + step planning.

Run: python3 test_rebrief_orchestrator.py

The load-bearing assertion is the OC_-path fix: a category-subdir work must yield a
MANUSCRIPTS_ROOT env pointing at its PARENT (the category dir), not the bare root —
that env is what lets the standalone briefing_clerk.py (bare resolver) find an OC_
work. Pure: no subprocess, no LLM, no real corpus.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebrief_orchestrator as ro


class TestOCPathFix(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        (self.tmp / "bare_work").mkdir()                       # flat layout
        (self.tmp / "01_OC_cat" / "OC_test_work").mkdir(parents=True)  # category subdir

    def test_flat_work_env_is_bare_root(self):
        env = ro.manuscript_env("bare_work", manuscripts_root=self.tmp)
        self.assertEqual(env["MANUSCRIPTS_ROOT"], str(self.tmp))

    def test_oc_work_env_points_at_category_subdir(self):
        # THE FIX: parent of the resolved dir = the category folder, NOT the bare root.
        env = ro.manuscript_env("OC_test_work", manuscripts_root=self.tmp)
        self.assertEqual(env["MANUSCRIPTS_ROOT"], str(self.tmp / "01_OC_cat"))
        self.assertNotEqual(env["MANUSCRIPTS_ROOT"], str(self.tmp))


class TestPlanCommands(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        (self.tmp / "w").mkdir()

    def _steps(self, **kw):
        return ro.plan_commands("w", manuscripts_root=self.tmp, **kw)

    def test_local_model_gets_local_only(self):
        steps = self._steps(analysis_model="qwen", synth_model="qwen")
        self.assertIn("--local-only", steps[0]["cmd"])      # analysis
        self.assertEqual([s["label"] for s in steps], ["analysis[qwen]", "synthesis[qwen]"])

    def test_cloud_analysis_omits_local_only(self):
        steps = self._steps(analysis_model="deepseek", synth_model="glm")
        self.assertNotIn("--local-only", steps[0]["cmd"])
        self.assertIn("glm", steps[1]["cmd"])               # synth honours --model

    def test_debate_adds_debate_and_extract_with_discord_flag(self):
        steps = self._steps(debate=True)
        labels = [s["label"] for s in steps]
        self.assertEqual(labels, ["analysis[qwen]", "synthesis[qwen]", "debate", "extract"])
        debate = next(s for s in steps if s["label"] == "debate")
        self.assertTrue(debate.get("discord_effect"))
        # debate runs against the RESOLVED brief path (OC_-safe), not a bare slug
        self.assertTrue(any(c.endswith("editorial_brief.md") for c in debate["cmd"]))

    def test_env_overlay_present_on_every_step(self):
        for s in self._steps(debate=True):
            self.assertIn("MANUSCRIPTS_ROOT", s["env_overlay"])


class TestCostFlagSafety(unittest.TestCase):
    """The cost banner + local-only auto-decide rest on _is_local: an UNKNOWN model
    must read as non-local (fail toward the [CLOUD $$] tag + no --local-only), never
    silently mislabel a typo as a $0 local run."""

    def test_unknown_model_is_not_local(self):
        self.assertFalse(ro._is_local("typo-not-a-real-model"))
        self.assertFalse(ro._is_local(""))

    def test_qwen_is_local(self):
        self.assertTrue(ro._is_local("qwen"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
