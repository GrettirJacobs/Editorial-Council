#!/usr/bin/env python3
"""Tests for the Dynamic Steering Clerk HTTP wrapper (clerks/shared/dsc_client.py).

Hermetic + stdlib-only. urllib.request.urlopen is ALWAYS mocked — no test makes a
real network call, so this is safe to run while a re-brief sweep holds the DSC
service at 127.0.0.1:11436 / Ollama at :11434/:11435. Each test asserts the
module's OWN behavior (graceful-degrade-to-None on any failure; sys.exit on bad
directives; the commentary template).

Run: python3 test_dsc_client.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import unittest
import urllib.error
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsc_client as dsc  # noqa: E402


class _FakeResp:
    """Minimal stand-in for an http.client.HTTPResponse used as a context
    manager (`with urlopen(...) as resp:` then `resp.read()`)."""

    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


@contextmanager
def _patch_urlopen(side_effect=None, body: bytes | None = None):
    """Patch dsc_client's urllib.request.urlopen. Either raise side_effect or
    return a context-manager response wrapping `body`."""
    if side_effect is not None:
        patcher = mock.patch.object(
            dsc.urllib.request, "urlopen", side_effect=side_effect)
    else:
        patcher = mock.patch.object(
            dsc.urllib.request, "urlopen",
            return_value=_FakeResp(body if body is not None else b"{}"))
    with patcher as m:
        yield m


class TestCallDscCommentary(unittest.TestCase):
    def test_success_returns_prose_context(self):
        body = json.dumps({"prose_context": "observed: a recurring tide motif"}).encode()
        with _patch_urlopen(body=body) as m:
            out = dsc.call_dsc_commentary("once upon a passage", "language",
                                          "ornate", 0.3)
        self.assertEqual(out, "observed: a recurring tide motif")
        self.assertEqual(m.call_count, 1)

    def test_posts_to_dsc_url_with_clamped_passage_and_directive(self):
        captured = {}

        def _capture(req, timeout=None):
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data)
            return _FakeResp(json.dumps({"prose_context": "ok"}).encode())

        long_passage = "x" * (dsc.DSC_PASSAGE_CHARS + 500)
        with mock.patch.object(dsc.urllib.request, "urlopen", side_effect=_capture):
            dsc.call_dsc_commentary(long_passage, "storytelling", "descriptive", 0.5)

        self.assertEqual(captured["url"], dsc.DSC_URL)
        self.assertEqual(captured["method"], "POST")
        # passage is clamped to the budget cap before sending
        self.assertEqual(len(captured["payload"]["passage"]), dsc.DSC_PASSAGE_CHARS)
        self.assertEqual(captured["payload"]["directive"],
                         {"axis": "storytelling", "pole": "descriptive", "scale": 0.5})
        self.assertEqual(captured["payload"]["task"], "raw")
        self.assertEqual(captured["payload"]["max_new_tokens"], dsc.DSC_MAX_TOKENS)

    def test_timeout_degrades_to_none(self):
        with _patch_urlopen(side_effect=TimeoutError("timed out")):
            out = dsc.call_dsc_commentary("p", "language", "simple", 0.2)
        self.assertIsNone(out)

    def test_urlerror_degrades_to_none(self):
        with _patch_urlopen(side_effect=urllib.error.URLError("connection refused")):
            out = dsc.call_dsc_commentary("p", "language", "simple", 0.2)
        self.assertIsNone(out)

    def test_http_error_degrades_to_none(self):
        err = urllib.error.HTTPError(dsc.DSC_URL, 500, "boom", {}, None)
        with _patch_urlopen(side_effect=err):
            out = dsc.call_dsc_commentary("p", "language", "simple", 0.2)
        self.assertIsNone(out)

    def test_malformed_json_body_degrades_to_none(self):
        with _patch_urlopen(body=b"not json at all <<<"):
            out = dsc.call_dsc_commentary("p", "language", "simple", 0.2)
        self.assertIsNone(out)

    def test_missing_prose_context_key_degrades_to_none(self):
        # valid JSON but the expected key is absent -> KeyError -> graceful None
        with _patch_urlopen(body=json.dumps({"something_else": 1}).encode()):
            out = dsc.call_dsc_commentary("p", "language", "simple", 0.2)
        self.assertIsNone(out)

    def test_failure_prints_diagnostic(self):
        # the degrade path emits a "DSC call failed" line to stdout
        with _patch_urlopen(side_effect=TimeoutError("nope")):
            with mock.patch("sys.stdout", new=io.StringIO()) as buf:
                dsc.call_dsc_commentary("p", "language", "simple", 0.2)
        self.assertIn("DSC call failed", buf.getvalue())


class TestAddDscCliArgs(unittest.TestCase):
    def _parser(self, default_scale=0.3):
        p = argparse.ArgumentParser()
        dsc.add_dsc_cli_args(p, default_scale=default_scale)
        return p

    def test_registers_three_flags_with_scale_default(self):
        ns = self._parser().parse_args([])
        self.assertIsNone(ns.dsc_axis)
        self.assertIsNone(ns.dsc_pole)
        self.assertEqual(ns.dsc_scale, 0.3)

    def test_custom_default_scale_is_honored(self):
        ns = self._parser(default_scale=0.42).parse_args([])
        self.assertEqual(ns.dsc_scale, 0.42)

    def test_valid_axis_pole_scale_parse(self):
        ns = self._parser().parse_args(
            ["--dsc-axis", "character_focus", "--dsc-pole", "dialogue",
             "--dsc-scale", "0.5"])
        self.assertEqual(ns.dsc_axis, "character_focus")
        self.assertEqual(ns.dsc_pole, "dialogue")
        self.assertEqual(ns.dsc_scale, 0.5)

    def test_axis_choices_are_constrained(self):
        # argparse rejects an out-of-vocab axis (exits non-zero)
        with mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                self._parser().parse_args(["--dsc-axis", "not_an_axis"])

    def test_pole_choices_are_union_of_all_poles(self):
        # a pole from a DIFFERENT axis still parses at the argparse layer
        # (cross-axis validity is enforced later by parse_dsc_directive)
        ns = self._parser().parse_args(["--dsc-pole", "ornate"])
        self.assertEqual(ns.dsc_pole, "ornate")


class TestParseDscDirective(unittest.TestCase):
    def _args(self, axis=None, pole=None, scale=0.3):
        return argparse.Namespace(dsc_axis=axis, dsc_pole=pole, dsc_scale=scale)

    def test_neither_set_returns_none(self):
        self.assertIsNone(dsc.parse_dsc_directive(self._args()))

    def test_valid_directive_built(self):
        d = dsc.parse_dsc_directive(
            self._args(axis="language", pole="ornate", scale=0.4))
        self.assertEqual(d, {"axis": "language", "pole": "ornate", "scale": 0.4})

    def test_valid_at_scale_upper_bound(self):
        d = dsc.parse_dsc_directive(
            self._args(axis="language", pole="simple", scale=dsc.DSC_SCALE_MAX))
        self.assertEqual(d["scale"], dsc.DSC_SCALE_MAX)

    def test_valid_at_scale_zero(self):
        d = dsc.parse_dsc_directive(
            self._args(axis="language", pole="simple", scale=0.0))
        self.assertEqual(d["scale"], 0.0)

    def test_axis_without_pole_exits(self):
        with self.assertRaises(SystemExit):
            dsc.parse_dsc_directive(self._args(axis="language"))

    def test_pole_without_axis_exits(self):
        with self.assertRaises(SystemExit):
            dsc.parse_dsc_directive(self._args(pole="ornate"))

    def test_pole_invalid_for_axis_exits(self):
        # 'dialogue' is a valid pole vocab word but not valid for axis 'language'
        with self.assertRaises(SystemExit):
            dsc.parse_dsc_directive(self._args(axis="language", pole="dialogue"))

    def test_scale_above_max_exits(self):
        with self.assertRaises(SystemExit):
            dsc.parse_dsc_directive(
                self._args(axis="language", pole="ornate", scale=dsc.DSC_SCALE_MAX + 0.1))

    def test_scale_negative_exits(self):
        with self.assertRaises(SystemExit):
            dsc.parse_dsc_directive(
                self._args(axis="language", pole="ornate", scale=-0.01))


class TestFormatCommentaryBlock(unittest.TestCase):
    def test_renders_framing_and_markers(self):
        out = dsc.format_commentary_block("  raw note  ", "FRAMING LABEL")
        self.assertEqual(
            out,
            "FRAMING LABEL\n"
            "--- begin commentary ---\n"
            "raw note\n"
            "--- end commentary ---\n",
        )

    def test_strips_surrounding_whitespace_from_commentary(self):
        out = dsc.format_commentary_block("\n\n  body  \n\n", "F")
        self.assertIn("\n--- begin commentary ---\nbody\n--- end commentary ---\n", out)

    def test_framing_preserved_verbatim(self):
        out = dsc.format_commentary_block("x", "two\nline framing")
        self.assertTrue(out.startswith("two\nline framing\n--- begin commentary ---\n"))


if __name__ == "__main__":
    unittest.main()
