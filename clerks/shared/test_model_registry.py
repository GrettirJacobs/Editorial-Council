#!/usr/bin/env python3
"""Tests for the policy-tagged model registry ( INC-2).

Kill-criteria proven here:
  * the load-time validator is FAIL-CLOSED (missing/unknown data_policy raises);
  * NO cloud backend is family-eligible -> restricted content stays on loopback
    backends only, byte-for-byte preserving today's --local-only behavior (§13);
  * adding a model is ONE registry row (a valid extra row validates clean).
Pure stdlib; runs under the orchestrator venv via tools/run_all_tests.py.
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_registry as mr  # noqa: E402

# The backends the dispatch path (llm_backends.MODEL_BACKENDS) ships today. The
# registry must cover all of them; keep in sync until INC-3 unifies the two.
CURRENT_BACKENDS = frozenset({
    "qwen", "gemma", "deepseek", "deepseek-r1", "deepseek-or",
    "minimax", "nemotron", "glm", "fugu", "openai",
})


def _row(data_policy="trains-or-unknown", **over):
    row = {"type": "openai", "base_url": "https://x", "data_policy": data_policy}
    row.update(over)
    return row


class TestLoad(unittest.TestCase):
    def test_load_succeeds(self):
        reg = mr.load()
        self.assertIsInstance(reg, dict)
        self.assertTrue(reg)

    def test_validate_passes_on_live_registry(self):
        mr.validate(mr.load())  # must not raise

    def test_registry_covers_current_dispatch_backends(self):
        keys = set(mr.load())
        missing = CURRENT_BACKENDS - keys
        self.assertFalse(missing, f"registry missing live backends: {missing}")

    def test_every_backend_has_valid_data_policy(self):
        for key, row in mr.load().items():
            self.assertIn(row["data_policy"], mr.DATA_POLICIES, key)


class TestFailClosed(unittest.TestCase):
    def test_missing_data_policy_raises(self):
        bad = {"x": {"type": "openai", "base_url": "https://x"}}
        with self.assertRaises(mr.RegistryError):
            mr.validate(bad)

    def test_unknown_data_policy_raises(self):
        with self.assertRaises(mr.RegistryError):
            mr.validate({"x": _row(data_policy="totally-safe-trust-me")})

    def test_invalid_type_raises(self):
        with self.assertRaises(mr.RegistryError):
            mr.validate({"x": _row(type="anthropic")})

    def test_loopback_policy_with_cloud_host_raises(self):
        with self.assertRaises(mr.RegistryError):
            mr.validate({"x": _row(data_policy="loopback", is_loopback=False)})

    def test_empty_registry_raises(self):
        with self.assertRaises(mr.RegistryError):
            mr.validate({})


class TestRightsGate(unittest.TestCase):
    def test_family_eligible_only_loopback_or_zdr(self):
        self.assertTrue(mr.family_eligible(_row(data_policy="loopback", is_loopback=True)))
        self.assertTrue(mr.family_eligible(_row(data_policy="zdr-no-train")))
        self.assertFalse(mr.family_eligible(_row(data_policy="no-train-logs")))
        self.assertFalse(mr.family_eligible(_row(data_policy="trains-or-unknown")))

    def test_no_cloud_backend_is_family_eligible(self):
        """The §13 behavior-preservation invariant: restricted == loopback only."""
        reg = mr.load()
        restricted = set(mr.eligible_backends(reg, mr.SENSITIVITY_RESTRICTED))
        self.assertEqual(restricted, {"qwen", "gemma"})
        for key in restricted:
            self.assertTrue(reg[key].get("is_loopback"), key)

    def test_pd_allows_all_backends(self):
        reg = mr.load()
        self.assertEqual(set(mr.eligible_backends(reg, mr.SENSITIVITY_PD)), set(reg))

    def test_unknown_sensitivity_fails_closed(self):
        cloud = _row(data_policy="trains-or-unknown")
        self.assertFalse(mr.is_eligible(cloud, "weird"))
        self.assertFalse(mr.is_eligible(cloud, ""))
        self.assertFalse(mr.is_eligible(cloud, None))  # type: ignore[arg-type]

    def test_missing_policy_is_not_family_eligible(self):
        self.assertFalse(mr.family_eligible({"type": "openai"}))


class TestAddAModelIsOneRow(unittest.TestCase):
    def test_one_valid_row_validates_clean(self):
        reg = copy.deepcopy(mr.load())
        reg["gpt-oss-120b"] = _row(
            base_url="https://openrouter.ai/api/v1",
            model_id="openai/gpt-oss-120b:free",
            data_policy="trains-or-unknown",  # :free -> PD-only, fail-closed
            free_tier=True,
        )
        mr.validate(reg)  # adding a model is exactly one row
        self.assertNotIn("gpt-oss-120b", mr.eligible_backends(reg, mr.SENSITIVITY_RESTRICTED))


class TestDecideRoute(unittest.TestCase):
    """INC-3a: the inert rights gate. Proves the kill-criterion at the pure-function
    layer — a restricted job to a non-eligible backend RAISES, env-independent —
    so INC-3b's hot-path edit only has to prove the param threads through."""

    def setUp(self):
        # A tiny hand-built registry so the cases don't depend on the live JSON.
        self.reg = {
            "qwen": _row(type="ollama", data_policy="loopback", is_loopback=True),
            "zdr": _row(data_policy="zdr-no-train"),
            "logs": _row(data_policy="no-train-logs"),
            "nemotron": _row(data_policy="trains-or-unknown", free_tier=True),
        }

    def test_pd_routes_to_any_backend(self):
        for key in self.reg:
            d = mr.decide_route(key, mr.SENSITIVITY_PD, backends=self.reg)
            self.assertEqual(d.backend_key, key)
            self.assertEqual(d.content_sensitivity, mr.SENSITIVITY_PD)

    def test_restricted_allowed_only_on_family_eligible(self):
        for key in ("qwen", "zdr"):
            d = mr.decide_route(key, mr.SENSITIVITY_RESTRICTED, backends=self.reg)
            self.assertTrue(d.family_eligible, key)

    def test_restricted_to_logging_backend_raises(self):
        with self.assertRaises(mr.RightsViolation):
            mr.decide_route("logs", mr.SENSITIVITY_RESTRICTED, backends=self.reg)

    def test_restricted_to_free_cloud_backend_raises(self):
        # The B1 leak made concrete: `--model nemotron` on family content must RAISE.
        with self.assertRaises(mr.RightsViolation):
            mr.decide_route("nemotron", mr.SENSITIVITY_RESTRICTED, backends=self.reg)

    def test_unknown_backend_fails_closed(self):
        with self.assertRaises(mr.RightsViolation):
            mr.decide_route("does-not-exist", mr.SENSITIVITY_PD, backends=self.reg)

    def test_garbled_sensitivity_fails_closed_to_restricted(self):
        # Anything that isn't literally "pd" is restricted -> cloud backends raise.
        for bad in ("RESTRICTED", "", None, "weird"):
            with self.assertRaises(mr.RightsViolation):
                mr.decide_route("nemotron", bad, backends=self.reg)  # type: ignore[arg-type]

    def test_rights_violation_is_not_swallowable_like_localonly(self):
        # Mirrors LocalOnlyViolation(RuntimeError): not a ValueError/OSError that a
        # broad `except` in the dispatch path would degrade to None.
        self.assertTrue(issubclass(mr.RightsViolation, RuntimeError))
        self.assertFalse(issubclass(mr.RightsViolation, (ValueError, OSError)))

    def test_decide_route_loads_live_registry_by_default(self):
        # No `backends=` -> loads the real JSON; every cloud backend raises restricted.
        reg = mr.load()
        for key in mr.eligible_backends(reg, mr.SENSITIVITY_RESTRICTED):
            mr.decide_route(key, mr.SENSITIVITY_RESTRICTED)  # must not raise
        cloud = set(reg) - set(mr.eligible_backends(reg, mr.SENSITIVITY_RESTRICTED))
        for key in cloud:
            with self.assertRaises(mr.RightsViolation):
                mr.decide_route(key, mr.SENSITIVITY_RESTRICTED)


if __name__ == "__main__":
    unittest.main()
