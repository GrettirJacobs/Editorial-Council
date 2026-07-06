#!/usr/bin/env python3
"""Tests for tools/cost_ledger_guard.py.

Kill-criterion: ``analyze`` reports rows/size/growth and the OK/WARN/CRITICAL verdict
from thresholds, degrades cleanly on a missing/malformed ledger, and ``rotate`` archives
the file atomically. No dependency on the live ledger.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_ledger_guard as clg  # noqa: E402


class TestAnalyze(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.p = Path(self._tmp.name) / "cost_ledger.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, rows):
        with self.p.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def test_basic_counts_and_span(self):
        day = 86400
        self._write([{"ts": 1000}, {"ts": 1000 + day}, {"ts": 1000 + 2 * day}])
        a = clg.analyze(self.p)
        self.assertTrue(a["exists"])
        self.assertEqual(a["rows"], 3)
        self.assertEqual(a["span_days"], 2.0)
        self.assertEqual(a["verdict"], "OK")

    def test_warn_and_critical_thresholds(self):
        self._write([{"ts": 1}, {"ts": 2}])
        size = self.p.stat().st_size
        self.assertEqual(clg.analyze(self.p, warn_bytes=size + 1)["verdict"], "OK")
        self.assertEqual(clg.analyze(self.p, warn_bytes=size - 1, crit_bytes=size + 1)["verdict"], "WARN")
        self.assertEqual(clg.analyze(self.p, warn_bytes=1, crit_bytes=size - 1)["verdict"], "CRITICAL")

    def test_malformed_row_does_not_crash(self):
        with self.p.open("w") as fh:
            fh.write('{"ts": 1}\n')
            fh.write("not json\n")
            fh.write('{"ts": 2}\n')
        a = clg.analyze(self.p)
        self.assertEqual(a["rows"], 3)  # all non-blank lines counted

    def test_missing_ledger(self):
        a = clg.analyze(Path("/nonexistent/cost_ledger.jsonl"))
        self.assertFalse(a["exists"])
        self.assertEqual(a["verdict"], "OK")
        self.assertEqual(a["rows"], 0)


class TestRotate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.p = Path(self._tmp.name) / "cost_ledger.jsonl"
        self.p.write_text('{"ts": 1}\n')

    def tearDown(self):
        self._tmp.cleanup()

    def test_rotate_archives_and_clears(self):
        arc = clg.rotate(self.p, suffix="20260627-000000")
        self.assertIsNotNone(arc)
        self.assertTrue(arc.exists())
        self.assertFalse(self.p.exists())  # original moved
        self.assertEqual(arc.name, "cost_ledger.20260627-000000.jsonl")

    def test_rotate_missing_returns_none(self):
        self.assertIsNone(clg.rotate(Path("/nope/x.jsonl")))


if __name__ == "__main__":
    unittest.main()
