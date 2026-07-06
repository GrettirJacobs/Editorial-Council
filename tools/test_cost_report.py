#!/usr/bin/env python3
"""Regression test for tools/cost_report.py — the ledger aggregation (cmd_report).

The Cost Clerk's report has the most logic of the cost tools and had no test: GROUP BY
(stage/work/backend), the stage/work/backend/since filters, and the cash-vs-subscription
split (a ``subscription_credit`` row is $0 cash but contributes ``equiv_usd``). Exercised
through the ``--json`` feed (the Inference Clerk's machine-readable consumer) with
in-process stdout capture over a throwaway ledger — no network, no live ledger.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_report  # noqa: E402

# year-2033 ts so any ISO --since in tests sorts cleanly before them
T0 = 2_000_000_000
ROWS = [
    {"ts": T0 + 0, "stage": "evaluate", "work": "W1", "backend": "deepseek",
     "cost_usd": 0.10, "tokens_in": 100, "tokens_out": 50, "cost_basis": "per_token_computed"},
    {"ts": T0 + 1, "stage": "voice", "work": "W1", "backend": "deepseek",
     "cost_usd": 0.20, "tokens_in": 200, "tokens_out": 80, "cost_basis": "per_token_computed"},
    {"ts": T0 + 2, "stage": "evaluate", "work": "W2", "backend": "qwen",
     "cost_usd": 0.0, "tokens_in": 300, "tokens_out": 100, "cost_basis": "gpu_amortized"},
    {"ts": T0 + 3, "stage": "voice", "work": "W2", "backend": "anthropic",
     "cost_usd": 0.0, "equiv_usd": 5.0, "tokens_in": 400, "tokens_out": 120,
     "cost_basis": "subscription_credit"},
]


class CostReportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ledger = Path(self._tmp.name) / "cost_ledger.jsonl"
        with self.ledger.open("w") as fh:
            for r in ROWS:
                fh.write(json.dumps(r) + "\n")

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cost_report.main(["--json", "--ledger", str(self.ledger), *extra])
        self.assertEqual(rc, 0)
        return json.loads(buf.getvalue())

    def test_group_by_backend(self):
        out = self._run("--by", "backend")
        g = out["groups"]
        self.assertAlmostEqual(g["deepseek"]["cash_usd"], 0.30)
        self.assertEqual(g["deepseek"]["calls"], 2)
        self.assertEqual(g["qwen"]["cash_usd"], 0.0)
        self.assertAlmostEqual(g["anthropic"]["equiv_usd"], 5.0)
        self.assertAlmostEqual(out["total_cash_usd"], 0.30)
        self.assertAlmostEqual(out["subscription_equiv_usd"], 5.0)

    def test_group_by_work_token_sums(self):
        out = self._run("--by", "work")
        self.assertAlmostEqual(out["groups"]["W1"]["cash_usd"], 0.30)
        self.assertEqual(out["groups"]["W1"]["tokens_in"], 300)
        self.assertEqual(out["groups"]["W2"]["calls"], 2)

    def test_filter_stage(self):
        out = self._run("--by", "work", "--stage", "evaluate")
        self.assertAlmostEqual(out["total_cash_usd"], 0.10)  # rows 1 + 3 only
        self.assertEqual(set(out["groups"]), {"W1", "W2"})
        self.assertEqual(out["groups"]["W1"]["calls"], 1)

    def test_filter_work_and_backend(self):
        out = self._run("--by", "stage", "--work", "W1")
        self.assertAlmostEqual(out["total_cash_usd"], 0.30)
        out2 = self._run("--by", "stage", "--backend", "anthropic")
        self.assertAlmostEqual(out2["total_cash_usd"], 0.0)
        self.assertAlmostEqual(out2["subscription_equiv_usd"], 5.0)

    def test_filter_since(self):
        # unix ts cutoff that drops the first two rows
        out = self._run("--by", "backend", "--since", str(T0 + 2))
        self.assertEqual(set(out["groups"]), {"qwen", "anthropic"})
        self.assertAlmostEqual(out["total_cash_usd"], 0.0)

    def test_no_match_empty_groups(self):
        out = self._run("--by", "stage", "--work", "NOPE")
        self.assertEqual(out["groups"], {})


if __name__ == "__main__":
    unittest.main()
