#!/usr/bin/env python3
"""Tests for the A19 INC-3b in-process rights gate (the project guidelines).

Run: python3 test_llm_backends_rights.py

The gate contract (design-docs/Rights_Aware_Router_INC3b_Wiring_Spec_2026_06_27.md):
every cloud convergence point in llm_backends.py consults model_registry's per-backend
``data_policy`` against the call's ``content_sensitivity`` and RAISES
``RightsViolation`` BEFORE any network attempt if the backend may not receive that
content — and the violation propagates through the fallback chains
(call_llm_with_tools, cascade_call_llm, call_llm_batch), never degrading to a swallow.

Option B (the user): sensitivity resolves explicit-arg > COUNCIL_CONTENT_SENSITIVITY
env > RESTRICTED (fail-closed). The PD corpus pipeline exports =pd so cloud stays
byte-identical; an unconfigured standalone cloud call now raises instead of leaking.
"""
from __future__ import annotations

import os
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_backends as lb
import model_registry as mr

SENS_ENV = lb.CONTENT_SENSITIVITY_ENV


def _trap_urlopen(*args, **kwargs):
    raise AssertionError("network attempted — the rights gate did not fire first")


class TestRegistryAlignment(unittest.TestCase):
    """The gate is only complete if every dispatchable backend is registered —
    an unregistered key fail-closed-raises on every call (the `together` landmine)."""

    def test_together_is_registered(self):
        # together was added to MODEL_BACKENDS at, post-INC-2; without a
        # registry row, decide_route('together', 'pd') would raise on every call.
        reg = mr.load()
        self.assertIn("together", reg)
        self.assertEqual(mr.decide_route("together", "pd").backend_key, "together")

    def test_registry_keys_match_model_backends(self):
        # Any drift means a dispatchable backend is ungated (raises) or a phantom
        # policy row exists. They must be identical.
        self.assertEqual(set(mr.load()), set(lb.MODEL_BACKENDS))


class TestResolveSensitivity(unittest.TestCase):
    """Option B precedence: explicit arg > env > RESTRICTED (fail-closed)."""

    def setUp(self):
        self.addCleanup(os.environ.pop, SENS_ENV, None)

    def test_explicit_wins_over_env(self):
        os.environ[SENS_ENV] = "pd"
        self.assertEqual(lb._resolve_sensitivity("restricted"), "restricted")

    def test_env_used_when_no_explicit(self):
        os.environ[SENS_ENV] = "pd"
        self.assertEqual(lb._resolve_sensitivity(None), "pd")

    def test_unset_defaults_restricted(self):
        os.environ.pop(SENS_ENV, None)
        self.assertEqual(lb._resolve_sensitivity(None), mr.SENSITIVITY_RESTRICTED)

    def test_garbled_value_is_not_pd(self):
        # A typo or arbitrary value must never be read as "pd" — the gate treats
        # anything != "pd" as restricted, so it can only narrow, never widen.
        os.environ[SENS_ENV] = "PUBLIC"  # not the literal "pd"
        with self.assertRaises(lb.RightsViolation):
            lb._assert_rights("deepseek", None)


class TestGateUnit(unittest.TestCase):
    """_assert_rights / decide_route policy logic (no network involved)."""

    def test_violation_is_not_swallowable(self):
        # The call functions catch URLError/OSError to return None; RightsViolation
        # must be neither, or a §13 block would degrade silently.
        self.assertFalse(issubclass(lb.RightsViolation, OSError))
        self.assertFalse(issubclass(lb.RightsViolation, urllib.error.URLError))

    def test_cloud_blocked_under_restricted(self):
        for key in ("deepseek", "deepseek-or", "minimax", "nemotron",
                    "glm", "fugu", "together", "openai"):
            with self.assertRaises(lb.RightsViolation, msg=key):
                lb._assert_rights(key, "restricted")

    def test_loopback_allowed_under_restricted(self):
        for key in ("qwen", "gemma"):  # loopback -> family-eligible
            lb._assert_rights(key, "restricted")  # must not raise

    def test_cloud_allowed_under_pd(self):
        for key in ("deepseek", "minimax", "nemotron", "together"):
            lb._assert_rights(key, "pd")  # must not raise

    def test_unknown_backend_fail_closed(self):
        with self.assertRaises(lb.RightsViolation):
            lb._assert_rights("no-such-backend", "pd")


class TestCallSitesFailClosed(unittest.TestCase):
    """With sensitivity unset (-> RESTRICTED), every cloud call site raises BEFORE
    any network attempt (urlopen is trapped: a single packet fails the test)."""

    def setUp(self):
        os.environ.pop(SENS_ENV, None)
        os.environ.pop(lb.LOCAL_ONLY_ENV, None)  # isolate from the egress guard
        self.addCleanup(os.environ.pop, SENS_ENV, None)
        patcher = mock.patch.object(urllib.request, "urlopen", _trap_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_openai_compat_raises_for_cloud(self):
        for key in ("deepseek", "minimax", "nemotron", "together"):
            with self.assertRaises(lb.RightsViolation, msg=key):
                lb._call_openai_compat("p", backend_key=key)

    def test_call_backend_cloud_raises(self):
        with self.assertRaises(lb.RightsViolation):
            lb.call_backend("p", "s", "nemotron")

    def test_call_backend_loopback_passes_gate_reaches_network(self):
        # qwen is loopback -> the rights gate passes; _call_ollama then hits the
        # trapped network, proving the gate did NOT block the local path.
        with self.assertRaises(AssertionError):
            lb.call_backend("p", "s", "gemma")  # gemma -> cloud-compat but loopback host

    def test_call_deepseek_raises_even_without_key(self):
        # Gate fires before the api-key check: a missing key must not turn a
        # violation into a silent None.
        with mock.patch.dict(lb.MODEL_BACKENDS["deepseek"], {"api_key": ""}):
            with self.assertRaises(lb.RightsViolation):
                lb.call_deepseek("p")

    def test_call_llm_raises_on_cloud_active_backend(self):
        old = lb.get_backend()
        self.addCleanup(lb.set_backend, old)
        lb.set_backend("deepseek")
        with self.assertRaises(lb.RightsViolation):
            lb.call_llm("p")

    def test_tools_path_propagates_violation_not_fallback(self):
        # Primary minimax violates; the fallback chain (deepseek) must propagate the
        # violation, not degrade to the cloud fallback tier.
        with self.assertRaises(lb.RightsViolation):
            lb.call_llm_with_tools([{"role": "user", "content": "p"}],
                                   tools=[], backend="minimax")

    def test_tools_fallback_tier_is_also_gated(self):
        # The fallback choke point raises directly too (both pass through
        # _call_openai_compat_with_tools).
        with self.assertRaises(lb.RightsViolation):
            lb._call_openai_compat_with_tools(
                [{"role": "user", "content": "p"}], backend_key="deepseek")

    def test_cascade_halts_at_cloud_tier_zero_network(self):
        # local tier down -> escalation reaches the cloud tier -> gate halts the
        # cascade. Zero network is proven by the urlopen trap.
        with mock.patch.object(lb, "_call_ollama", return_value=None):
            with self.assertRaises(lb.RightsViolation):
                lb.cascade_call_llm(
                    "p", "s",
                    profile=[("qwen", 0.9), ("deepseek", None)],
                    confidence_fn=lambda s: 1.0)

    def test_batch_cloud_primary_raises(self):
        # The free-pool batch primary (nemotron, cloud) must raise under RESTRICTED,
        # propagating out of the worker thread via future.result().
        with self.assertRaises(lb.RightsViolation):
            lb.call_llm_batch(["p1", "p2"], primary="nemotron", fallback="qwen")


class TestPdAllows(unittest.TestCase):
    """With sensitivity=pd, cloud calls PASS the gate and reach the (trapped)
    network — proving the gate is byte-identical to today for the PD pipeline."""

    def setUp(self):
        os.environ[SENS_ENV] = "pd"
        os.environ.pop(lb.LOCAL_ONLY_ENV, None)
        self.addCleanup(os.environ.pop, SENS_ENV, None)
        patcher = mock.patch.object(urllib.request, "urlopen", _trap_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cloud_reaches_network_under_pd(self):
        with mock.patch.dict(lb.MODEL_BACKENDS["deepseek"], {"api_key": "k"}):
            with self.assertRaises(AssertionError):  # the trap, not a violation
                lb._call_openai_compat("p", backend_key="deepseek")


class TestExplicitOverride(unittest.TestCase):
    """The explicit content_sensitivity arg overrides the env both ways
    (the PD-guarded tools, e.g. extract_critique, rely on this)."""

    def setUp(self):
        patcher = mock.patch.object(urllib.request, "urlopen", _trap_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(os.environ.pop, SENS_ENV, None)

    def test_explicit_pd_passes_with_unset_env(self):
        os.environ.pop(SENS_ENV, None)
        with mock.patch.dict(lb.MODEL_BACKENDS["deepseek"], {"api_key": "k"}):
            with self.assertRaises(AssertionError):  # reaches trapped network
                lb.call_backend("p", "s", "deepseek", content_sensitivity="pd")

    def test_explicit_restricted_raises_with_pd_env(self):
        os.environ[SENS_ENV] = "pd"
        with self.assertRaises(lb.RightsViolation):
            lb.call_backend("p", "s", "minimax", content_sensitivity="restricted")


class TestEmbeddingsB3(unittest.TestCase):
    """B3: the reference_query OpenAIEmbeddings path (which bypasses llm_backends)
    is now gated by _assert_pd_only_embeddings."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                                / "world-inventor-clerk"))
        try:
            import reference_query as rq  # noqa: E402
            cls.rq = rq
        except Exception as e:  # heavy deps (neo4j_graphrag) may be absent
            raise unittest.SkipTest(f"reference_query import unavailable: {e}")

    def setUp(self):
        self.addCleanup(os.environ.pop, SENS_ENV, None)

    def test_raises_under_restricted(self):
        os.environ[SENS_ENV] = "restricted"
        with self.assertRaises(lb.RightsViolation):
            self.rq._assert_pd_only_embeddings()

    def test_passes_under_pd(self):
        os.environ[SENS_ENV] = "pd"
        self.rq._assert_pd_only_embeddings()  # must not raise

    def test_passes_when_unset_reference_default_pd(self):
        os.environ.pop(SENS_ENV, None)
        self.rq._assert_pd_only_embeddings()  # reference data -> PD default, no raise


class TestMioEditorialGate(unittest.TestCase):
    """The mio_clerk editorial path constructs its OWN OpenAI client (bypassing
    llm_backends' choke points), so the rights gate was wired directly into
    call_editorial_clerk — the canonical B1 family-text-to-MiniMax leak."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                                / "manuscript-io-clerk"))
        try:
            import mio_clerk  # noqa: E402
            cls.mio = mio_clerk
        except Exception as e:
            raise unittest.SkipTest(f"mio_clerk import unavailable: {e}")

    def setUp(self):
        os.environ.pop(SENS_ENV, None)
        os.environ.pop(lb.LOCAL_ONLY_ENV, None)
        self.addCleanup(os.environ.pop, SENS_ENV, None)

    def test_cloud_editorial_raises_under_restricted(self):
        # B1: a standalone cloud editorial call with sensitivity unset (-> RESTRICTED)
        # must raise BEFORE the OpenAI client is built / any chapter text is POSTed.
        with self.assertRaises(lb.RightsViolation):
            self.mio.call_editorial_clerk(
                {"MINIMAX_API_KEY": "k"}, "sys", "family chapter text", "minimax")

    def test_local_backend_is_exempt(self):
        # 'local' is a loopback alias, not a registry key — must NOT be rights-gated.
        try:
            self.mio.call_editorial_clerk({}, "sys", "pd chapter", "local")
        except lb.RightsViolation:
            self.fail("local editorial backend was wrongly rights-gated")
        except Exception:
            pass  # a downstream (openai/connection) error is fine — the gate didn't fire

    def test_pd_cloud_passes_gate(self):
        os.environ[SENS_ENV] = "pd"
        try:
            self.mio.call_editorial_clerk(
                {"MINIMAX_API_KEY": "k"}, "sys", "pd chapter", "minimax")
        except lb.RightsViolation:
            self.fail("PD editorial cloud call wrongly raised RightsViolation")
        except Exception:
            pass  # passed the gate; a later openai/network error is expected


if __name__ == "__main__":
    unittest.main(verbosity=2)
