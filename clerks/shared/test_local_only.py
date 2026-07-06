#!/usr/bin/env python3
"""Tests for the PD(3) --local-only egress guard (CV-2).

Run: python3 test_local_only.py

The guard contract: under COUNCIL_LOCAL_ONLY=1 every HTTP call site in
llm_backends.py raises LocalOnlyViolation BEFORE building a request to any
non-loopback host, and the violation propagates through the fallback chains
(call_llm_with_tools, cascade_call_llm) — raise, never fall back.
"""
from __future__ import annotations

import os
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_backends as lb


def _trap_urlopen(*args, **kwargs):
    raise AssertionError("network attempted under COUNCIL_LOCAL_ONLY=1")


class TestGuardUnit(unittest.TestCase):
    """_assert_egress_allowed host discrimination."""

    def setUp(self):
        os.environ[lb.LOCAL_ONLY_ENV] = "1"
        self.addCleanup(os.environ.pop, lb.LOCAL_ONLY_ENV, None)

    def test_loopback_allowed(self):
        for url in ("http://127.0.0.1:11435/api/generate",
                    "http://localhost:11435/v1",
                    "http://[::1]:8080/x",
                    "http://127.0.0.5:9999"):  # whole 127/8 is loopback
            lb._assert_egress_allowed(url)  # must not raise

    def test_cloud_and_lan_denied(self):
        for url in ("https://api.deepseek.com/chat/completions",
                    "https://api.minimax.io/v1",
                    "https://api.openai.com/v1",
                    "http://198.51.100.50:11434",   # LAN is egress too
                    "http://gpu-host.local:11434"):   # hostname: deny, no DNS
            with self.assertRaises(lb.LocalOnlyViolation, msg=url):
                lb._assert_egress_allowed(url)

    def test_inert_when_env_unset(self):
        os.environ.pop(lb.LOCAL_ONLY_ENV, None)
        lb._assert_egress_allowed("https://api.deepseek.com/chat/completions")

    def test_inert_when_env_not_exactly_1(self):
        os.environ[lb.LOCAL_ONLY_ENV] = "0"
        lb._assert_egress_allowed("https://api.deepseek.com/chat/completions")

    def test_violation_is_not_swallowable(self):
        # The call functions catch URLError/OSError to return None; the
        # violation must not be either, or it degrades silently.
        self.assertFalse(issubclass(lb.LocalOnlyViolation, OSError))
        self.assertFalse(issubclass(lb.LocalOnlyViolation, urllib.error.URLError))

    def test_local_backend_choices(self):
        self.assertEqual(set(lb.local_backend_choices()), {"qwen", "gemma"})


class TestCallSitesFailClosed(unittest.TestCase):
    """Every cloud call site raises before any network attempt (urlopen is
    trapped: a single packet's worth of attempt fails the test)."""

    def setUp(self):
        os.environ[lb.LOCAL_ONLY_ENV] = "1"
        self.addCleanup(os.environ.pop, lb.LOCAL_ONLY_ENV, None)
        patcher = mock.patch.object(urllib.request, "urlopen", _trap_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_call_deepseek_raises_even_without_key(self):
        # Guard fires before the api-key check: a missing key must not turn
        # a violation into a silent None.
        with mock.patch.dict(lb.MODEL_BACKENDS["deepseek"], {"api_key": ""}):
            with self.assertRaises(lb.LocalOnlyViolation):
                lb.call_deepseek("p")

    def test_openai_compat_raises_for_cloud_backends(self):
        for key in ("deepseek", "deepseek-r1", "minimax", "openai"):
            with self.assertRaises(lb.LocalOnlyViolation, msg=key):
                lb._call_openai_compat("p", backend_key=key)

    def test_call_llm_raises_on_cloud_active_backend(self):
        old = lb.get_backend()
        self.addCleanup(lb.set_backend, old)
        lb.set_backend("deepseek")
        with self.assertRaises(lb.LocalOnlyViolation):
            lb.call_llm("p")

    def test_tools_path_propagates_violation_not_fallback(self):
        # Primary minimax violates; the fallback chain must propagate the
        # violation, not degrade to the deepseek tier.
        with self.assertRaises(lb.LocalOnlyViolation):
            lb.call_llm_with_tools([{"role": "user", "content": "p"}],
                                   tools=[], backend="minimax")

    def test_tools_fallback_tier_is_also_guarded(self):
        # Primary local (transient failure simulated) → fallback deepseek
        # must raise, not serve the cloud tier.
        with mock.patch.object(
                lb, "_call_openai_compat_with_tools",
                side_effect=[TimeoutError("local down"),
                             AssertionError("fallback bypassed the guard")]):
            with self.assertRaises(AssertionError):
                lb.call_llm_with_tools([{"role": "user", "content": "p"}],
                                       tools=[], backend="gemma")
        # And without mocks: gemma primary passes the guard (trapped at
        # network), deepseek fallback would raise LocalOnlyViolation.
        with self.assertRaises(lb.LocalOnlyViolation):
            lb._call_openai_compat_with_tools(
                [{"role": "user", "content": "p"}], backend_key="deepseek")

    def test_cascade_stub_local_down_zero_cloud_calls_and_halt(self):
        # THE dedicated PD(3) test: local tier down → escalation reaches the
        # cloud tier → guard halts the cascade. Zero cloud calls is proven by
        # the urlopen trap (an attempt would raise AssertionError instead).
        with mock.patch.object(lb, "_call_ollama", return_value=None):
            with self.assertRaises(lb.LocalOnlyViolation):
                lb.cascade_call_llm(
                    "p", "s",
                    profile=[("qwen", 0.9), ("deepseek", None)],
                    confidence_fn=lambda s: 1.0)

    def test_local_sites_still_pass_the_guard(self):
        # Loopback sites clear the guard and reach the (trapped) network
        # layer — proves local-only doesn't block the local path. The trap's
        # AssertionError is not in any retry/except tuple, so it surfaces.
        with self.assertRaises(AssertionError):
            lb._call_ollama("p")
        with self.assertRaises(AssertionError):
            lb.call_ollama_v1_with_logprobs("p", "s")
        with self.assertRaises(AssertionError):
            lb._call_openai_compat("p", backend_key="gemma")


class TestGuardInertByDefault(unittest.TestCase):
    """Without COUNCIL_LOCAL_ONLY, the EGRESS guard is inert (call paths behave as
    before). NOTE (A19 INC-3b): the independent rights gate now also sits at these
    choke points, so we set COUNCIL_CONTENT_SENSITIVITY=pd here to isolate the
    egress-guard behavior under test — the rights gate's own matrix lives in
    test_llm_backends_rights.py (where an unset sensitivity correctly fail-closes)."""

    def setUp(self):
        os.environ.pop(lb.LOCAL_ONLY_ENV, None)
        os.environ[lb.CONTENT_SENSITIVITY_ENV] = "pd"  # let the rights gate pass
        self.addCleanup(os.environ.pop, lb.CONTENT_SENSITIVITY_ENV, None)
        patcher = mock.patch.object(urllib.request, "urlopen", _trap_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cloud_site_reaches_network_layer(self):
        # Not a guard raise — the trap fires, proving the request was built
        # and dispatch proceeded as in production.
        with mock.patch.dict(lb.MODEL_BACKENDS["deepseek"],
                             {"api_key": "test-key"}):
            with self.assertRaises(AssertionError):
                lb._call_openai_compat("p", backend_key="deepseek")


if __name__ == "__main__":
    unittest.main(verbosity=2)
