#!/usr/bin/env python3
"""Tests for the cost agent ledger. Stdlib-only.

Run: python3 test_cost_ledger.py
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_ledger as cl


class TestCompute(unittest.TestCase):
    def test_deepseek_cache_split_is_computed(self):
        # 1000 cache-hit + 1000 cache-miss in, 500 out
        c = cl.compute("deepseek", {
            "prompt_cache_hit_tokens": 1000,
            "prompt_cache_miss_tokens": 1000,
            "completion_tokens": 500})
        self.assertEqual(c["cost_basis"], "per_token_computed")
        self.assertEqual(c["tokens_in"], 2000)
        self.assertEqual(c["tokens_out"], 500)
        self.assertEqual(c["cache_hit"], 1000)
        # verified V4 Flash rates: 1000*0.0028 + 1000*0.14 + 500*0.28, /1e6
        expect = (1000 * 0.0028 + 1000 * 0.14 + 500 * 0.28) / 1_000_000
        self.assertAlmostEqual(c["cost_usd"], round(expect, 6))

    def test_cache_discount_beats_cache_blind(self):
        # all-cache-hit must cost far less than treating it as miss (the ~50x bug)
        hit = cl.compute("deepseek", {"prompt_cache_hit_tokens": 100000,
                                      "prompt_cache_miss_tokens": 0,
                                      "completion_tokens": 0})["cost_usd"]
        miss = cl.compute("deepseek", {"prompt_cache_hit_tokens": 0,
                                       "prompt_cache_miss_tokens": 100000,
                                       "completion_tokens": 0})["cost_usd"]
        self.assertLess(hit, miss)
        self.assertAlmostEqual(miss / hit, 50.0, places=1)  # 0.14 / 0.0028

    def test_openrouter_usage_cost_is_billed(self):
        c = cl.compute("nemotron", {"prompt_tokens": 10, "completion_tokens": 5,
                                    "cost": 0.0})
        self.assertEqual(c["cost_basis"], "per_token_billed")
        self.assertEqual(c["cost_usd"], 0.0)
        c2 = cl.compute("nemotron", {"cost": 0.0123})
        self.assertEqual(c2["cost_basis"], "per_token_billed")
        self.assertAlmostEqual(c2["cost_usd"], 0.0123)

    def test_local_is_gpu_amortized_zero(self):
        c = cl.compute("qwen", {"prompt_tokens": 9999, "completion_tokens": 9999})
        self.assertEqual(c["cost_basis"], "gpu_amortized")
        self.assertEqual(c["cost_usd"], 0.0)

    def test_openai_style_cached_tokens_fallback(self):
        # no deepseek split; cached_tokens in prompt_tokens_details
        c = cl.compute("deepseek", {"prompt_tokens": 1000,
                                    "prompt_tokens_details": {"cached_tokens": 400},
                                    "completion_tokens": 0})
        self.assertEqual(c["cache_hit"], 400)
        self.assertEqual(c["cache_miss"], 600)
        # no explicit split keys → estimate basis
        self.assertEqual(c["cost_basis"], "per_token_estimate")

    def test_unknown_backend_no_crash(self):
        c = cl.compute("some_new_model", {"prompt_tokens": 100, "completion_tokens": 50})
        self.assertEqual(c["cost_basis"], "per_token_estimate")
        self.assertEqual(c["cost_usd"], 0.0)

    def test_credentials_env_providers_are_priced(self):
        # the user directive: MiniMax + every API key in credentials.env must PRICE
        # when seam-captured, not fall through to a silent $0. Each must yield >0.
        for backend in ("minimax", "anthropic", "grok", "openai", "gemini",
                        "mistral", "together"):
            c = cl.compute(backend, {"prompt_tokens": 10000, "completion_tokens": 5000})
            self.assertIn(backend, cl.RATES, f"{backend} missing from RATES")
            self.assertGreater(c["cost_usd"], 0.0, f"{backend} priced at $0")

    def test_empty_usage_no_crash(self):
        c = cl.compute("deepseek", {})
        self.assertEqual(c["tokens_in"], 0)
        self.assertEqual(c["cost_usd"], 0.0)


class TestRecord(unittest.TestCase):
    def test_record_writes_attributed_row(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "cost.jsonl"
            os.environ["COUNCIL_COST_LEDGER"] = str(ledger)
            os.environ["COUNCIL_WORK"] = "war_peace"
            os.environ["COUNCIL_STAGE"] = "continuity"
            try:
                cl.record("deepseek", "ok", 1.23, {
                    "prompt_cache_hit_tokens": 100,
                    "prompt_cache_miss_tokens": 200,
                    "completion_tokens": 50})
            finally:
                del os.environ["COUNCIL_COST_LEDGER"]
                del os.environ["COUNCIL_WORK"]
                del os.environ["COUNCIL_STAGE"]
            rows = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r["work"], "war_peace")
            self.assertEqual(r["stage"], "continuity")
            self.assertEqual(r["backend"], "deepseek")
            self.assertEqual(r["cost_basis"], "per_token_computed")
            self.assertGreater(r["cost_usd"], 0)

    def test_record_never_raises_on_bad_path(self):
        # mkdir under a regular file → NotADirectoryError, must be swallowed
        os.environ["COUNCIL_COST_LEDGER"] = "/dev/null/cannot/write.jsonl"
        try:
            cl.record("deepseek", "ok", 0.1, {"completion_tokens": 1})  # must not raise
        finally:
            del os.environ["COUNCIL_COST_LEDGER"]

    def test_disabled_when_ledger_empty(self):
        os.environ["COUNCIL_COST_LEDGER"] = ""
        try:
            cl.record("deepseek", "ok", 0.1, {"completion_tokens": 1})  # no-op
        finally:
            del os.environ["COUNCIL_COST_LEDGER"]


if __name__ == "__main__":
    unittest.main()
