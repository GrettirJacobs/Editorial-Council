#!/usr/bin/env python3
"""Tests for the EG-3 schema-constrained-decoding passthrough.

Run: python3 test_schema_passthrough.py

Contract:
  - call_llm(schema=...) forwards the schema to the LOCAL (Ollama) backend as
    the `format` field (Ollama structured output) — the fix for small local
    models emitting clean JSON of the wrong shape.
  - call_llm(schema=...) is a NO-OP for cloud backends (they already comply):
    the openai-compat payload must be byte-identical with or without a schema.
  - schema=None preserves the exact pre- ollama payload (no `format`).
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_backends as lb


class _FakeResp:
    """Minimal context-manager stand-in for urlopen()'s response."""
    def __init__(self, body: dict):
        self._body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _capture(monkey_body: dict):
    """Patch urlopen, capture the request payload dict that call_llm sends."""
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode())
        return _FakeResp(monkey_body)

    return captured, fake_urlopen


_SCHEMA = {"type": "object",
           "properties": {"x": {"type": "string"}},
           "required": ["x"]}


class TestOllamaSchemaPassthrough(unittest.TestCase):
    def setUp(self):
        lb.set_backend("qwen")  # an ollama-type backend
        self.assertEqual(lb.MODEL_BACKENDS[lb.get_backend()]["type"], "ollama")

    def test_schema_adds_format_field(self):
        captured, fake = _capture({"response": "{}"})
        with mock.patch("urllib.request.urlopen", fake):
            lb.call_llm("p", system="s", schema=_SCHEMA)
        self.assertEqual(captured["payload"].get("format"), _SCHEMA,
                         "schema must be forwarded as Ollama's `format` field")

    def test_no_schema_omits_format_field(self):
        captured, fake = _capture({"response": "{}"})
        with mock.patch("urllib.request.urlopen", fake):
            lb.call_llm("p", system="s")
        self.assertNotIn("format", captured["payload"],
                         "no schema => payload must be byte-identical to pre-")

    def test_schema_coexists_with_max_tokens(self):
        captured, fake = _capture({"response": "{}"})
        with mock.patch("urllib.request.urlopen", fake):
            lb.call_llm("p", system="s", max_tokens=512, schema=_SCHEMA)
        self.assertEqual(captured["payload"].get("format"), _SCHEMA)
        self.assertEqual(captured["payload"]["options"]["num_predict"], 512)


class TestCloudBackendUnaffected(unittest.TestCase):
    """A schema must NOT change the cloud (openai-compat) payload — those models
    already emit correct shapes; the param is a deliberate no-op for them."""

    def setUp(self):
        # deepseek is openai-compat; give it a dummy key so the call proceeds.
        lb.MODEL_BACKENDS["deepseek"]["api_key"] = "test-key"
        lb.set_backend("deepseek")
        self.addCleanup(lb.MODEL_BACKENDS["deepseek"].__setitem__, "api_key", "")
        # A19 INC-3b: this exercises the CLOUD payload, so satisfy the rights gate
        # (deepseek is PD-only). Unrelated to the schema-passthrough under test.
        os.environ["COUNCIL_CONTENT_SENSITIVITY"] = "pd"
        self.addCleanup(os.environ.pop, "COUNCIL_CONTENT_SENSITIVITY", None)

    def _payload_with(self, **kw):
        captured, fake = _capture(
            {"choices": [{"message": {"content": "{}"}}]})
        with mock.patch("urllib.request.urlopen", fake):
            lb.call_llm("p", system="s", **kw)
        return captured["payload"]

    def test_schema_is_noop_for_cloud(self):
        with_schema = self._payload_with(schema=_SCHEMA)
        without = self._payload_with()
        self.assertEqual(with_schema, without,
                         "cloud payload must be byte-identical with/without schema")
        self.assertNotIn("format", with_schema)
        self.assertNotIn("response_format", with_schema)


if __name__ == "__main__":
    unittest.main(verbosity=2)
