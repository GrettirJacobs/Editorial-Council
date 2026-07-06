#!/usr/bin/env python3
"""Tests for the BUG-1 thinking-model hygiene (_strip_think).

Run: python3 test_strip_think.py

Contract: reasoning models (MiniMax-M2.7 observed at §9) leak a verbatim
``<think>…</think>`` block into the `content` field; the content-parse seam in
llm_backends must strip it so it never reaches a rendered brief — WITHOUT touching
clean prose or structured JSON (the strip must be a no-op when no tag is present).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_backends as lb


class TestStripThink(unittest.TestCase):
    def test_strips_inline_block(self):
        self.assertEqual(
            lb._strip_think("<think>I should analyze this</think>The novel is excellent."),
            "The novel is excellent.")

    def test_strips_multiline_block_and_trailing_ws(self):
        self.assertEqual(
            lb._strip_think("<think>line1\nline2</think>\n\nReal answer."),
            "Real answer.")

    def test_strips_consecutive_leading_blocks(self):
        self.assertEqual(
            lb._strip_think("<think>a</think><think>b</think>Answer."),
            "Answer.")

    def test_leaves_embedded_mid_body_tag(self):
        # LEADING-anchored: a <think> later in the body is NOT a reasoning-leak; leave it.
        self.assertEqual(
            lb._strip_think("<think>a</think>One.<think>b</think>Two."),
            "One.<think>b</think>Two.")

    def test_embedded_tag_in_json_value_preserved(self):
        # The seam feeds JSON-consuming clerks: a tag inside an evidence string must
        # survive (greedy whole-doc stripping would corrupt this otherwise-valid JSON).
        s = '{"evidence": "the chapter opens <think>note</think> mid-line", "severity": 4}'
        self.assertEqual(lb._strip_think(s), s)

    def test_clean_prose_unchanged(self):
        s = "No thinking here, just an editorial assessment."
        self.assertEqual(lb._strip_think(s), s)

    def test_json_unchanged(self):
        # The default eval-backend (minimax) + JSON stages must not be disturbed.
        s = '{"findings": [{"severity": 5}]}'
        self.assertEqual(lb._strip_think(s), s)

    def test_empty_and_none_passthrough(self):
        self.assertEqual(lb._strip_think(""), "")
        self.assertIsNone(lb._strip_think(None))

    def test_block_only_becomes_empty(self):
        # Content that is ENTIRELY a think block → empty (the brief's render
        # fallback then fires; better than leaking the whole reasoning chain).
        self.assertEqual(lb._strip_think("<think>all of it, no answer</think>"), "")

    def test_unclosed_dangling_left_intact(self):
        # A truncated, never-closed <think> (max_tokens hit mid-thought): leave it
        # rather than risk eating a partial real answer. The observed leak is closed.
        s = "<think>never closed because truncated"
        self.assertEqual(lb._strip_think(s), s)

    def test_no_tag_with_angle_brackets_unchanged(self):
        # A stray '<' that isn't a think tag must not trip the strip.
        s = "if x < 3 then think about it"
        self.assertEqual(lb._strip_think(s), s)


class TestParseJsonFenceReasoning(unittest.TestCase):
    """: parse_json_fence must survive reasoning-model output whose leading
    <think> block contains brace characters (the Pickwick GLM 5.2 plot defect)."""

    def test_reasoning_block_with_braces_then_clean_json(self):
        # The reasoning prose mentions JSON structure (braces) BEFORE the real answer.
        # Without the leading strip, find('{')..rfind('}') straddles the prose brace
        # and json.loads fails → None. With the strip, the clean object parses.
        raw = ('<think>I will return an object like {key: value}. '
               'The plot has {3} acts.</think>\n'
               '{"structure": "three-act", "acts": 3}')
        self.assertEqual(lb.parse_json_fence(raw),
                         {"structure": "three-act", "acts": 3})

    def test_reasoning_block_then_fenced_json(self):
        raw = ('<think>reasoning with a stray } brace</think>\n'
               '```json\n{"ok": true}\n```')
        self.assertEqual(lb.parse_json_fence(raw), {"ok": True})

    def test_plain_json_unchanged(self):
        # Non-reasoning output (the common case) must be untouched.
        self.assertEqual(lb.parse_json_fence('{"a": 1}'), {"a": 1})

    def test_fenced_json_without_reasoning_unchanged(self):
        self.assertEqual(lb.parse_json_fence('prose ```json\n{"a": 1}\n``` more'),
                         {"a": 1})

    def test_unparseable_still_returns_none(self):
        self.assertIsNone(lb.parse_json_fence("<think>no answer follows</think>"))


class TestParseJsonFenceTruncation(unittest.TestCase):
    """: the OTHER half of the Pickwick GLM 5.2 defect — the real cause was
    not a parse-shape bug but TRUNCATION: GLM's reasoning counts against max_tokens, so
    a low cap cut the JSON off mid-object and it never closed. The cap raise (gated
    post-drain, see test_reasoning_caps.py) is the fix; these guard that *if* a
    truncated object still slips through, the parser degrades to None WITHOUT raising
    (the clerk reports 'could not parse' instead of crashing)."""

    def test_truncated_fenced_object_returns_none(self):
        # The exact Pickwick shape: a clean ```json fence opens but the object is cut
        # off mid-value (budget exhausted), so it never closes → no fence match, no
        # closing brace for the substring fallback → None, no raise.
        raw = ('```json\n{"structure": "picaresque", "acts": 3, '
               '"divergence": "the narrat')
        self.assertIsNone(lb.parse_json_fence(raw))

    def test_truncated_bare_object_returns_none(self):
        # Same truncation without a fence (reasoning model, no code block, no '}').
        raw = '{"primary_framework": {"name": "comedy of manners", "confidence": "hi'
        self.assertIsNone(lb.parse_json_fence(raw))

    def test_truncated_outer_open_inner_closed_returns_none(self):
        # A nested object closed but the OUTER object truncated open: rfind('}') lands
        # on the inner brace, so the substring fallback feeds json.loads an unbalanced
        # object → JSONDecodeError, caught → None (must not raise).
        raw = '{"primary_framework": {"name": "x"}, "acts": 3, "div'
        self.assertIsNone(lb.parse_json_fence(raw))


if __name__ == "__main__":
    unittest.main(verbosity=2)
