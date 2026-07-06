#!/usr/bin/env python3
"""Tests for tools/sweep_watch.py — the detached-sweep liveness detector.

Kill-criterion: ``parse_current_work`` returns the LAST ``== <slug>`` marker;
``newest_mtime`` returns the max file mtime under a tree (None if absent/empty);
``classify`` calls a frozen-log/fresh-files run HEALTHY (the false-stall guard),
both-stale-and-alive STALLED, a dead process not_running, and a signal-less live
process unknown; ``main`` wires log->current_work and a work dir -> work age and
exit-codes by status.

Hermetic: synthetic dirs/files via tempfile + os.utime only — no live sweep, no
network, no real manuscripts.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_watch as sw  # noqa: E402

NOW = 1_000_000.0  # fixed clock so age math is deterministic


class TestParseCurrentWork(unittest.TestCase):
    def test_last_marker_wins(self):
        log = "rebrief: 3 works\n\n== dorian_gray\n  ok\n\n== wuthering_heights\n  ▶ evaluate\n"
        self.assertEqual(sw.parse_current_work(log), "wuthering_heights")

    def test_no_marker(self):
        self.assertIsNone(sw.parse_current_work("starting up, no work yet\n"))

    def test_oc_slug_marker(self):
        log = "== OC_novel_melville_moby_dick_or_the_whale\n  ▶ evaluate: starting...\n"
        self.assertEqual(sw.parse_current_work(log),
                         "OC_novel_melville_moby_dick_or_the_whale")


class TestNewestMtime(unittest.TestCase):
    def test_missing_dir_is_none(self):
        self.assertIsNone(sw.newest_mtime(Path("/no/such/dir/late378")))

    def test_empty_dir_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(sw.newest_mtime(Path(d)))

    def test_picks_max_across_nested(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a").mkdir()
            old = root / "a" / "old.json"
            new = root / "a" / "new.json"
            old.write_text("{}")
            new.write_text("{}")
            os.utime(old, (NOW - 9999, NOW - 9999))
            os.utime(new, (NOW - 5, NOW - 5))
            got = sw.newest_mtime(root)
            self.assertAlmostEqual(got, NOW - 5, delta=1.0)


class TestClassify(unittest.TestCase):
    def _s(self, **kw):
        base = dict(proc_alive=True, log_mtime=None, work_mtime=None)
        base.update(kw)
        return sw.classify(NOW, **base)["status"]

    def test_false_stall_log_frozen_files_fresh_is_healthy(self):
        # THE crux: log frozen 38m, but a work file written 60s ago, process alive.
        v = sw.classify(NOW, proc_alive=True,
                        log_mtime=NOW - 38 * 60, work_mtime=NOW - 60)
        self.assertEqual(v["status"], "healthy")
        self.assertEqual(v["freshest_signal"], "work")

    def test_both_stale_and_alive_is_stalled(self):
        self.assertEqual(
            self._s(log_mtime=NOW - 40 * 60, work_mtime=NOW - 35 * 60), "stalled")

    def test_slow_band(self):
        # quiet 10 min: past fresh (5m) but before stall (30m).
        self.assertEqual(self._s(work_mtime=NOW - 600), "slow")

    def test_dead_process_is_not_running_even_if_fresh(self):
        v = sw.classify(NOW, proc_alive=False, log_mtime=NOW - 1, work_mtime=NOW - 1)
        self.assertEqual(v["status"], "not_running")

    def test_alive_no_signals_is_unknown(self):
        self.assertEqual(self._s(), "unknown")

    def test_work_only_fresh_no_log(self):
        self.assertEqual(self._s(work_mtime=NOW - 10), "healthy")

    def test_log_only_fresh_no_work(self):
        # between works the work dir may be quiet but the log just printed "== next".
        self.assertEqual(self._s(log_mtime=NOW - 10), "healthy")


class TestParseSlugsFromArgv(unittest.TestCase):
    def test_positionals_until_first_flag(self):
        argv = ("python3 /home/x/council/tools/rebrief_orchestrator.py "
                "wuthering_heights jane_eyre --analysis-model minimax --debate")
        self.assertEqual(sw.parse_slugs_from_argv(argv),
                         ["wuthering_heights", "jane_eyre"])

    def test_no_script_no_slugs(self):
        self.assertEqual(sw.parse_slugs_from_argv("python3 something_else.py a b"), [])


class TestMainWiring(unittest.TestCase):
    def _run_json(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sw.main(argv)
        return rc, json.loads(buf.getvalue())

    def test_not_running_when_no_proc_but_work_age_still_computed(self):
        # No process matches the bogus pattern -> not_running, but the work dir is
        # resolved and its (fresh) age is still reported, proving the file wiring works.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wdir = root / "myslug"
            wdir.mkdir()
            f = wdir / "chapter_01.json"
            f.write_text("{}")  # fresh: written just now
            rc, v = self._run_json([
                "--proc", "zzz_no_such_proc_late378_zzz",
                "--work", "myslug",
                "--manuscripts-root", str(root),
                "--json",
            ])
            self.assertEqual(v["status"], "not_running")
            self.assertEqual(rc, sw._EXIT["not_running"])
            self.assertEqual(v["current_work"], "myslug")
            self.assertIn("work", v["ages"])
            self.assertLess(v["ages"]["work"], 120)  # the file is fresh

    def test_current_work_parsed_from_log(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log = root / "sweep.log"
            log.write_text("== alpha\n  ok\n== beta\n  ▶ evaluate: starting...\n")
            rc, v = self._run_json([
                "--proc", "zzz_no_such_proc_late378_zzz",
                "--log", str(log),
                "--manuscripts-root", str(root),
                "--json",
            ])
            self.assertEqual(v["current_work"], "beta")
            self.assertIn("log", v["ages"])  # log mtime was read


if __name__ == "__main__":
    unittest.main()
