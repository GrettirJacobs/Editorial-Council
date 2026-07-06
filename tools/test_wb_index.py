#!/usr/bin/env python3
"""Tests for tools/wb_index.py.

Kill-criterion: ``scan`` counts entity pages by type (= dir name) and by
``manuscript_id`` (frontmatter), bucketing pages with no manuscript_id under NO_MID;
``render`` emits a stable markdown index and sorts the no-manuscript_id bucket last.
Hermetic temp wiki tree, no dependency on the live 61k-page wiki.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_index  # noqa: E402

FM = "---\ncategory: worldbuilding\nmanuscript_id: {mid}\ntype: {t}\n---\nbody\n"
FM_NO_MID = "---\ncategory: worldbuilding\ntype: {t}\n---\nbody\n"


class TestScan(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _page(self, t, name, mid=None):
        d = self.root / t
        d.mkdir(exist_ok=True)
        text = FM.format(mid=mid, t=t) if mid else FM_NO_MID.format(t=t)
        (d / name).write_text(text)

    def test_counts_by_type_and_work(self):
        self._page("Concept", "a.md", "OC_w1")
        self._page("Concept", "b.md", "OC_w1")
        self._page("Rule", "c.md", "OC_w2")
        self._page("Rule", "index.md", "OC_w1")  # index.md is skipped
        data = wb_index.scan(self.root)
        self.assertEqual(data["by_type"], {"Concept": 2, "Rule": 1})
        self.assertEqual(data["total"], 3)
        self.assertEqual(data["works"], 2)
        self.assertEqual(data["by_work"]["OC_w1"], {"Concept": 2})
        self.assertEqual(data["by_work"]["OC_w2"], {"Rule": 1})

    def test_missing_manuscript_id_bucketed(self):
        self._page("Item", "x.md")  # no manuscript_id
        self._page("Item", "y.md", "OC_w1")
        data = wb_index.scan(self.root)
        self.assertEqual(data["by_work"][wb_index.NO_MID], {"Item": 1})

    def test_render_puts_no_mid_last_and_flags(self):
        self._page("Concept", "big1.md")  # NO_MID, would be largest
        self._page("Concept", "big2.md")
        self._page("Concept", "real.md", "OC_real")
        data = wb_index.scan(self.root)
        md = wb_index.render(data, generated="2026-06-27")
        self.assertIn("# Worldbuilding Wiki — Index", md)
        # the real work's row precedes the no-manuscript_id row despite being smaller
        self.assertLess(md.index("OC_real"), md.index(wb_index.NO_MID))
        self.assertIn("hygiene item", md)

    def test_empty_tree(self):
        data = wb_index.scan(self.root)
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["works"], 0)


if __name__ == "__main__":
    unittest.main()
