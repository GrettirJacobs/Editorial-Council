"""Tests for the free OpenRouter DeepSeek lane + free-tier->paid fallback.

Covers the deepseek-or backend registration, _call_cloud's prefer-free/fall-back-to-
paid behavior, the cooldown that stops re-probing an exhausted free quota, fail-closed
behavior under COUNCIL_LOCAL_ONLY, and $0 cost-ledger attribution. No network — every
_call_openai_compat is mocked, so this suite is offline and $0.
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_backends as lb  # noqa: E402
import cost_ledger as cl  # noqa: E402


class DeepSeekORBackendTest(unittest.TestCase):
    def test_registered_as_pd_only_cloud_backend(self):
        cfg = lb.MODEL_BACKENDS["deepseek-or"]
        self.assertEqual(cfg["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(cfg["model_id"], "deepseek/deepseek-v4-flash")
        self.assertFalse(cfg["local"])
        self.assertEqual(lb.CLOUD_FALLBACK["deepseek-or"], "deepseek")
        # local=False -> never offered as a local (loopback) backend.
        self.assertNotIn("deepseek-or", lb.local_backend_choices())


class CallCloudFallbackTest(unittest.TestCase):
    def setUp(self):
        # Isolate the cooldown file to a fresh temp path (start with no cooldown).
        fd, self.cool = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.unlink(self.cool)
        self._env = mock.patch.dict(os.environ, {
            "COUNCIL_FREE_TIER_COOLDOWN": self.cool,
            "COUNCIL_LOCAL_ONLY": "",
        })
        self._env.start()
        # Make both lanes look authenticated so fallback engages.
        self._saved = {}
        for k in ("deepseek-or", "deepseek"):
            self._saved[k] = lb.MODEL_BACKENDS[k].get("api_key")
            lb.MODEL_BACKENDS[k]["api_key"] = "test-key"

    def tearDown(self):
        self._env.stop()
        for k, v in self._saved.items():
            if v is None:
                lb.MODEL_BACKENDS[k].pop("api_key", None)
            else:
                lb.MODEL_BACKENDS[k]["api_key"] = v
        if os.path.exists(self.cool):
            os.unlink(self.cool)

    def test_free_success_no_fallback(self):
        with mock.patch.object(lb, "_call_openai_compat",
                               side_effect=lambda p, s, b, **kw: f"ok:{b}") as m:
            out = lb._call_cloud("p", "s", "deepseek-or")
        self.assertEqual(out, "ok:deepseek-or")
        self.assertEqual(m.call_count, 1)
        self.assertFalse(lb._free_tier_cooling("deepseek-or"))

    def test_free_miss_falls_back_to_paid_and_marks_cooldown(self):
        calls = []

        def fake(p, s, b, **kw):
            calls.append(b)
            return None if b == "deepseek-or" else "paid-result"

        with mock.patch.object(lb, "_call_openai_compat", side_effect=fake):
            out = lb._call_cloud("p", "s", "deepseek-or")
        self.assertEqual(out, "paid-result")
        self.assertEqual(calls, ["deepseek-or", "deepseek"])
        self.assertTrue(lb._free_tier_cooling("deepseek-or"))

    def test_cooling_skips_free_goes_straight_to_paid(self):
        lb._free_tier_mark("deepseek-or")
        calls = []

        def fake(p, s, b, **kw):
            calls.append(b)
            return "paid-result"

        with mock.patch.object(lb, "_call_openai_compat", side_effect=fake):
            out = lb._call_cloud("p", "s", "deepseek-or")
        self.assertEqual(out, "paid-result")
        self.assertEqual(calls, ["deepseek"])  # free lane skipped entirely

    def test_empty_string_is_success_not_a_miss(self):
        calls = []

        def fake(p, s, b, **kw):
            calls.append(b)
            return ""  # successful empty response (not an error)

        with mock.patch.object(lb, "_call_openai_compat", side_effect=fake):
            out = lb._call_cloud("p", "s", "deepseek-or")
        self.assertEqual(out, "")
        self.assertEqual(calls, ["deepseek-or"])  # no fallback
        self.assertFalse(lb._free_tier_cooling("deepseek-or"))

    def test_non_fallback_backend_is_byte_identical_passthrough(self):
        calls = []

        def fake(p, s, b, **kw):
            calls.append(b)
            return f"r:{b}"

        with mock.patch.object(lb, "_call_openai_compat", side_effect=fake):
            out = lb._call_cloud("p", "s", "nemotron")
        self.assertEqual(out, "r:nemotron")
        self.assertEqual(calls, ["nemotron"])  # single call, no fallback path

    def test_local_only_violation_propagates_never_degrades_to_paid(self):
        def fake(p, s, b, **kw):
            raise lb.LocalOnlyViolation("non-loopback egress refused")

        with mock.patch.dict(os.environ, {"COUNCIL_LOCAL_ONLY": "1"}):
            with mock.patch.object(lb, "_call_openai_compat", side_effect=fake):
                with self.assertRaises(lb.LocalOnlyViolation):
                    lb._call_cloud("p", "s", "deepseek-or")
        # An exception must NOT have armed the cooldown (only a None return does).
        self.assertFalse(lb._free_tier_cooling("deepseek-or"))


class CostLedgerDeepSeekORTest(unittest.TestCase):
    def test_usage_cost_zero_is_billed_zero(self):
        r = cl.compute("deepseek-or",
                       {"cost": 0, "prompt_tokens": 100, "completion_tokens": 50})
        self.assertEqual(r["cost_basis"], "per_token_billed")
        self.assertEqual(r["cost_usd"], 0.0)

    def test_rates_priced_not_silently_zero_when_no_cost_field(self):
        # OpenRouter returns usage.cost (authoritative); this only exercises the
        # no-cost-field safety net -> it must be the OR list price, not a silent $0.
        self.assertIn("deepseek-or", cl.RATES)
        r = cl.compute("deepseek-or",
                       {"prompt_tokens": 100, "completion_tokens": 50})
        self.assertGreater(r["cost_usd"], 0.0)
        self.assertEqual(r["cost_basis"], "per_token_estimate")


if __name__ == "__main__":
    unittest.main()
