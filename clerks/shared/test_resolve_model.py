#!/usr/bin/env python3
"""Tests for the shared model-selection cascade (resolve_model).

Run: python3 test_resolve_model.py

Contract (community-consensus precedence): CLI > clerk-specific env > CLERK_MODEL
> default. This is the fix for the EG-3 continuity miss, where a clerk read only
its bespoke *_MODEL var and ignored the run-wide CLERK_MODEL the harness set.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_backends as lb


class TestResolveModel(unittest.TestCase):
    def setUp(self):
        # Start each test from a clean env for the vars in play.
        self._patch = mock.patch.dict(os.environ, {}, clear=False)
        self._patch.start()
        for v in ("CLERK_MODEL", "CONTINUITY_MODEL", "METRICS_MODEL",
                  "LOCAL_MODEL", "MIO_LOCAL_MODEL"):
            os.environ.pop(v, None)
        self.addCleanup(self._patch.stop)

    def test_default_when_nothing_set(self):
        self.assertEqual(lb.resolve_model("CONTINUITY_MODEL", "qwen2.5:14b"),
                         "qwen2.5:14b")

    def test_clerk_model_overrides_default(self):
        os.environ["CLERK_MODEL"] = "qwen2.5:7b"
        self.assertEqual(lb.resolve_model("CONTINUITY_MODEL", "qwen2.5:14b"),
                         "qwen2.5:7b",
                         "the EG-3 fix: an unset bespoke var honours CLERK_MODEL")

    def test_clerk_specific_beats_clerk_model(self):
        os.environ["CLERK_MODEL"] = "qwen2.5:7b"
        os.environ["CONTINUITY_MODEL"] = "qwen3.6:35b"
        self.assertEqual(lb.resolve_model("CONTINUITY_MODEL", "qwen2.5:14b"),
                         "qwen3.6:35b")

    def test_cli_wins_outright(self):
        os.environ["CLERK_MODEL"] = "qwen2.5:7b"
        os.environ["CONTINUITY_MODEL"] = "qwen3.6:35b"
        self.assertEqual(
            lb.resolve_model("CONTINUITY_MODEL", "qwen2.5:14b", cli="gemma3:27b"),
            "gemma3:27b")

    def test_empty_cli_is_ignored(self):
        os.environ["CLERK_MODEL"] = "qwen2.5:7b"
        self.assertEqual(
            lb.resolve_model("CONTINUITY_MODEL", "qwen2.5:14b", cli=""),
            "qwen2.5:7b", "an empty/None CLI value must not shadow the cascade")

    def test_ordered_clerk_env_sequence_first_wins(self):
        # mio-style ordering: LOCAL_MODEL > MIO_LOCAL_MODEL > CLERK_MODEL > default
        os.environ["CLERK_MODEL"] = "qwen2.5:7b"
        os.environ["MIO_LOCAL_MODEL"] = "qwen3.6:35b"
        os.environ["LOCAL_MODEL"] = "gemma3:27b"
        self.assertEqual(
            lb.resolve_model(("LOCAL_MODEL", "MIO_LOCAL_MODEL"), "qwen2.5:14b"),
            "gemma3:27b")

    def test_ordered_sequence_falls_to_second(self):
        os.environ["MIO_LOCAL_MODEL"] = "qwen3.6:35b"
        self.assertEqual(
            lb.resolve_model(("LOCAL_MODEL", "MIO_LOCAL_MODEL"), "qwen2.5:14b"),
            "qwen3.6:35b")

    def test_no_clerk_env_uses_clerk_model_then_default(self):
        self.assertEqual(lb.resolve_model(default="d"), "d")
        os.environ["CLERK_MODEL"] = "shared"
        self.assertEqual(lb.resolve_model(default="d"), "shared")


if __name__ == "__main__":
    unittest.main(verbosity=2)
