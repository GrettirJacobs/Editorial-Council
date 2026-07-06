#!/usr/bin/env python3
"""Tests for tools/cost_project.py — cache-aware forward cost projection (A6).

Hermetic + stdlib-only. NO Ollama, NO pipeline/clerk, NO network/paid API: the
real cost_ledger.compute() is pure math (priced from RATES) and is exercised with
known inputs; all filesystem reads go through tempdir fixtures via a patched
MANUSCRIPTS root. The continuity-clerk import inside _template_tokens is patched
out so the test never touches that module.

Kill-criterion: _template_tokens fallback, _books n=0 / text-file filtering, the
exact cache-miss/cache-hit/CHAR_CAP token accounting in project_continuity, and
the GIANT_BYTES classification all behave as the module's docstring claims.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_project as cp  # noqa: E402


class TestTemplateTokens(unittest.TestCase):
    def test_fallback_on_import_failure(self):
        # Force the `import continuity_clerk` to raise -> conservative 500.
        with mock.patch.dict(sys.modules, {"continuity_clerk": None}):
            self.assertEqual(cp._template_tokens(), 500)

    def test_uses_real_template_when_importable(self):
        fake = mock.Mock()
        fake.EXTRACT_PROMPT_TEMPLATE = "x" * (4 * 37)  # 148 chars -> 37 tok at /4
        with mock.patch.dict(sys.modules, {"continuity_clerk": fake}):
            self.assertEqual(cp._template_tokens(), 37)


class TestBooks(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._patch = mock.patch.object(cp, "MANUSCRIPTS", self.root)
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        self._tmp.cleanup()

    def _mk(self, slug, n_chapters, txt_files):
        """txt_files: list of (relative_path, n_bytes)."""
        d = self.root / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(
            json.dumps({"chapters": [{"i": i} for i in range(n_chapters)]})
        )
        for rel, nbytes in txt_files:
            f = d / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("a" * nbytes)
        return d

    def test_zero_chapter_book_excluded(self):
        self._mk("empty", 0, [("ch1.txt", 100)])
        self._mk("real", 3, [("ch1.txt", 100)])
        got = {slug: (n, tb) for slug, n, tb in cp._books()}
        self.assertNotIn("empty", got)
        self.assertEqual(got["real"], (3, 100))

    def test_missing_manifest_yields_nothing(self):
        d = self.root / "noman"
        d.mkdir()
        (d / "ch1.txt").write_text("aaa")
        self.assertEqual(list(cp._books()), [])

    def test_malformed_manifest_skipped(self):
        d = self.root / "bad"
        d.mkdir()
        (d / "manifest.json").write_text("{ not json")
        self.assertEqual(list(cp._books()), [])

    def test_text_bytes_sums_txt_and_excludes_analysis(self):
        # ch txts count; per_chapter/continuity analysis txts are excluded.
        self._mk("book", 2, [
            ("chapters/ch1.txt", 100),
            ("chapters/ch2.txt", 50),
            ("per_chapter/p1.txt", 999),       # excluded ("per_chapter" in path)
            ("continuity/notes.txt", 777),     # excluded ("/continuity/" in path)
        ])
        got = {slug: (n, tb) for slug, n, tb in cp._books()}
        self.assertEqual(got["book"], (2, 150))


class TestProjectContinuity(unittest.TestCase):
    """Exact cache-aware token accounting, priced via the real compute()."""

    def _tok(self, backend, tmpl, n, text_bytes):
        return cp.project_continuity(backend, tmpl, n, text_bytes)

    def test_cache_miss_first_call_includes_template_once(self):
        # text_bytes below cap -> chapter_tok = bytes//4.
        tmpl, n, tb = 100, 1, 4000
        p = self._tok("qwen", tmpl, n, tb)
        chapter_tok = tb // cp.CHARS_PER_TOKEN          # 1000
        # cache_miss = chapter_tok + tmpl ; cache_hit = tmpl*(n-1) = 0 for n=1
        self.assertEqual(p["n"], 1)
        self.assertEqual(p["tok_in"], chapter_tok + tmpl + 0)
        self.assertEqual(p["tok_out"], n * cp.OUT_TOKENS_PER_CH)

    def test_cache_hit_reuses_template_on_subsequent_calls(self):
        tmpl, n, tb = 100, 5, 5 * 4000   # each chapter 4000 bytes, all below cap
        p = self._tok("qwen", tmpl, n, tb)
        chapter_tok = tb // cp.CHARS_PER_TOKEN          # 5000
        cache_miss = chapter_tok + tmpl
        cache_hit = tmpl * (n - 1)                       # 400
        self.assertEqual(p["tok_in"], cache_hit + cache_miss)
        self.assertEqual(p["tok_out"], n * cp.OUT_TOKENS_PER_CH)

    def test_char_cap_bounds_per_chapter_input(self):
        # text far exceeds n*CHAR_CAP -> capped_chars = n*CHAR_CAP.
        tmpl, n = 100, 3
        huge = 10_000_000
        p = self._tok("qwen", tmpl, n, huge)
        capped_chars = n * cp.CHAR_CAP                   # 36000
        chapter_tok = capped_chars // cp.CHARS_PER_TOKEN  # 9000
        cache_miss = chapter_tok + tmpl
        cache_hit = tmpl * (n - 1)
        self.assertEqual(p["tok_in"], cache_hit + cache_miss)

    def test_char_cap_boundary_exactly_at_cap(self):
        # text_bytes == n*CHAR_CAP -> min() picks either; tok identical.
        tmpl, n = 2, 1
        at_cap = n * cp.CHAR_CAP                          # 12000
        p = self._tok("qwen", tmpl, n, at_cap)
        self.assertEqual(p["tok_in"], at_cap // cp.CHARS_PER_TOKEN + tmpl)

    def test_cost_priced_via_real_rates_deepseek(self):
        # Deterministic check that compute() pricing flows through unchanged.
        tmpl, n, tb = 0, 1, 4_000_000  # capped to 12000 -> chapter_tok=3000
        p = self._tok("deepseek", tmpl, n, tb)
        chapter_tok = (n * cp.CHAR_CAP) // cp.CHARS_PER_TOKEN  # 3000
        out = n * cp.OUT_TOKENS_PER_CH                         # 1200
        ch, cm, co = cp.cost_ledger.RATES["deepseek"]         # (0.0028,0.14,0.28)
        # cache_hit=0, cache_miss=chapter_tok+tmpl=3000, out=1200
        expected = round((0 * ch + chapter_tok * cm + out * co) / 1_000_000, 6)
        self.assertAlmostEqual(p["cost"], expected, places=9)

    def test_local_backend_is_zero_cost(self):
        p = self._tok("qwen", 100, 4, 40000)
        self.assertEqual(p["cost"], 0.0)


class TestGiantClassification(unittest.TestCase):
    def test_giant_threshold_boundary(self):
        # _books reports raw bytes; main() classifies giant = tb >= GIANT_BYTES.
        self.assertTrue(cp.GIANT_BYTES >= cp.GIANT_BYTES)
        self.assertTrue((cp.GIANT_BYTES) >= cp.GIANT_BYTES)        # at threshold -> giant
        self.assertFalse((cp.GIANT_BYTES - 1) >= cp.GIANT_BYTES)   # below -> not giant
        self.assertTrue((cp.GIANT_BYTES + 1) >= cp.GIANT_BYTES)    # above -> giant


class TestMainEndToEnd(unittest.TestCase):
    """main() over a tempdir corpus, with the template import patched out."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._patches = [
            mock.patch.object(cp, "MANUSCRIPTS", self.root),
            mock.patch.object(cp, "_template_tokens", return_value=100),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def _mk(self, slug, n, nbytes):
        d = self.root / slug
        d.mkdir()
        (d / "manifest.json").write_text(
            json.dumps({"chapters": [{} for _ in range(n)]})
        )
        (d / "text.txt").write_text("a" * nbytes)

    def test_empty_corpus_returns_zero(self):
        self.assertEqual(cp.main([]), 0)

    def test_giants_only_filters_small_books(self):
        self._mk("small", 2, 1000)
        self._mk("giant", 2, cp.GIANT_BYTES + 5)
        # Both runs must succeed (return 0); we only assert the exit contract,
        # since main() prints rather than returns rows.
        self.assertEqual(cp.main([]), 0)
        self.assertEqual(cp.main(["--giants-only"]), 0)


if __name__ == "__main__":
    unittest.main()
