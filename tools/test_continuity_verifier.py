#!/usr/bin/env python3
"""GATE A — acceptance test for tools/continuity_verifier.py (B3 Stage-0).

Two halves, per FINDINGS_AND_DESIGN §4 GATE A:

  1. ZERO false positives — load the locked cotw + wf gold banks into throwaway
     SceneGraph projects (the real loader, the real banks) and assert the verifier
     reports 0 blockers. The gold banks are consistent by construction, so any
     blocker here is a false positive.
  2. EXACT catch of planted corruptions — on a COPY of the cotw DB, inject, one at
     a time and reproducibly (stdlib sqlite3 writes, not a manual demo):
       (a) a character_alive=dead fact on a subject (buck) who keeps acting later
           -> the status-contradiction rule must fire;
       (b) a backward requires_fact edge (provider scene later than requirer)
           -> the backward-requires rule must fire;
       (c) a reversed timeline edge forming a cycle
           -> the dag-cycle rule must fire.
     Each assertion checks the SPECIFIC rule fires AND that an un-corrupted copy of
     the same DB stays clean (so the catch is the injection, not a latent defect).

The verifier is stdlib-only and runs under this file's interpreter (system python,
the run_all_tests.py choice for tools/). Populating a gold bank needs neo4j, which
lives only in the plot-clerk venv, so populate is a subprocess to that venv python;
the verify side runs in-process.

Run: python3 tools/test_continuity_verifier.py
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent          # tools/
ROOT = HERE.parent                              # repo root
PLOT_CLERK = ROOT / "clerks" / "plot-clerk"
VENV_PY = PLOT_CLERK / "venv" / "bin" / "python3"   # has neo4j; plain python3 does not

sys.path.insert(0, str(HERE))
import continuity_verifier as cv  # noqa: E402


def _populate_gold_db(novel: str, dest_dir: str) -> str:
    """Populate `novel`'s gold bank into a throwaway DB under dest_dir via the
    plot-clerk venv (neo4j-capable). Returns the evolution.db path. Skips the
    test cleanly if the venv or the gold bank/source is unavailable."""
    project = f"gateA_{novel}"
    driver = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(PLOT_CLERK)!r})
        import scene_graph, load_scenegraph_from_gold as L
        scene_graph.DB_DIR = {dest_dir!r}
        L.load({novel!r}, {project!r}, write=True)
    """)
    r = subprocess.run([str(VENV_PY), "-c", driver],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise unittest.SkipTest(
            f"could not populate {novel} gold bank (venv/bank unavailable): "
            f"{(r.stderr.strip() or r.stdout.strip())[-300:]}")
    db = os.path.join(dest_dir, "projects", project, "evolution.db")
    if not os.path.exists(db):
        raise unittest.SkipTest(f"loader wrote no DB for {novel} at {db}")
    return db


def _rules_fired(db_path: str) -> set[str]:
    return set(cv.verify(db_path)["by_rule"].keys())


def _blockers(db_path: str) -> list:
    return cv.verify(db_path)["blockers"]


class GateAZeroFalsePositives(unittest.TestCase):
    """Half 1: 0 blockers on both gold banks (consistent by construction)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _assert_clean(self, novel: str):
        db = _populate_gold_db(novel, self.tmp)
        report = cv.verify(db)
        self.assertEqual(
            report["blockers"], [],
            f"{novel}: expected 0 blockers (gold bank is consistent by "
            f"construction); got {report['by_rule']}: {report['blockers']}")
        # Sanity: the bank actually populated (so "clean" isn't "empty DB").
        self.assertGreater(report["scenes"], 0, f"{novel}: no scenes loaded")
        self.assertGreater(report["dependencies"], 0, f"{novel}: no edges loaded")

    def test_cotw_zero_false_positives(self):
        self._assert_clean("cotw")

    def test_wf_zero_false_positives(self):
        self._assert_clean("wf")


class GateAPlantedCorruptions(unittest.TestCase):
    """Half 2: exact-catch of one planted corruption per check, on a cotw COPY."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.gold = _populate_gold_db("cotw", self.tmp)
        # A baseline copy stays pristine; each test corrupts its own copy so the
        # "caught" rule is provably the injection, not a latent gold-bank defect.
        self.assertEqual(_blockers(self.gold), [],
                         "precondition: pristine cotw must be clean")

    def _copy(self, name: str) -> str:
        dst = os.path.join(self.tmp, f"{name}.db")
        shutil.copy(self.gold, dst)
        # the copy alone must still be clean
        self.assertEqual(_blockers(dst), [],
                         f"copy {name} should be clean before injection")
        return dst

    def _early_and_late_scenes(self, db: str) -> tuple[str, str]:
        conn = sqlite3.connect(db)
        rows = conn.execute(
            "SELECT id FROM scenes WHERE status='active' "
            "ORDER BY chapter, position_pct").fetchall()
        conn.close()
        return rows[1][0], rows[-1][0]   # 2nd scene (early), last scene (late)

    def test_status_contradiction_caught(self):
        """(a) flip one character_alive: buck declared dead early, then acts later."""
        db = self._copy("status")
        early, _late = self._early_and_late_scenes(db)
        conn = sqlite3.connect(db)
        # buck already has character_arc facts in scenes after `early`; declaring
        # him dead in `early` makes every later buck fact a death-then-act.
        conn.execute(
            "INSERT INTO facts (fact_type, subject, predicate, value, "
            "introduced_in, consumed_in, status) "
            "VALUES ('character_alive', 'buck', 'is_alive', 'false', ?, '[]', 'active')",
            (early,))
        conn.commit()
        conn.close()

        rules = _rules_fired(db)
        self.assertIn("status-contradiction", rules,
                      f"status-contradiction should fire; got {rules}")
        self.assertNotIn("backward-requires", rules,
                         "only the status check should fire for this injection")
        self.assertNotIn("dag-cycle", rules,
                         "only the status check should fire for this injection")

    def test_backward_requires_caught(self):
        """(b) a requires_fact edge whose provider is later than the requirer."""
        db = self._copy("backward")
        early, late = self._early_and_late_scenes(db)
        conn = sqlite3.connect(db)
        # provider=late (introduces the fact), requirer=early (needs it) -> backward.
        conn.execute(
            "INSERT INTO scene_dependencies (from_scene, to_scene, dep_type, description) "
            "VALUES (?, ?, 'requires_fact', 'PLANTED: required fact introduced later')",
            (late, early))
        conn.commit()
        conn.close()

        rules = _rules_fired(db)
        self.assertIn("backward-requires", rules,
                      f"backward-requires should fire; got {rules}")
        self.assertNotIn("status-contradiction", rules,
                         "the orthogonal status check must not fire for this injection")
        # NB: the timeline spine is one long forward chain (early -> ... -> late),
        # so a requires_fact edge late->early ALSO closes a real cycle — both the
        # backward-requires AND dag-cycle checks are legitimately true here. We
        # therefore assert the targeted rule fires (above) and do NOT demand
        # dag-cycle stays silent. To prove backward-requires is catchable WITHOUT a
        # cycle, the dedicated test below uses two scenes off the forward spine.

    def test_backward_requires_isolated_no_cycle(self):
        """(b, isolated) backward requires_fact between two scenes OFF the forward
        spine — proves the rule fires WITHOUT also tripping dag-cycle."""
        db = self._copy("backward_iso")
        conn = sqlite3.connect(db)
        now = "2026-06-29T00:00:00+00:00"
        # Two new scenes with no timeline edges between them; pa is earlier
        # (chapter 0) than pb (chapter 99), so a requires_fact pb->pa is backward
        # but there is no forward path pa->pb to close a cycle.
        conn.execute(
            "INSERT INTO scenes (id, chapter, title, summary, position_pct, "
            "source_layer, status, created_at, updated_at) "
            "VALUES ('planted_early', 0, 'pa', 's', 0.0, 'actual', 'active', ?, ?)",
            (now, now))
        conn.execute(
            "INSERT INTO scenes (id, chapter, title, summary, position_pct, "
            "source_layer, status, created_at, updated_at) "
            "VALUES ('planted_late', 99, 'pb', 's', 1.0, 'actual', 'active', ?, ?)",
            (now, now))
        conn.execute(
            "INSERT INTO scene_dependencies (from_scene, to_scene, dep_type, description) "
            "VALUES ('planted_late', 'planted_early', 'requires_fact', 'PLANTED isolated')")
        conn.commit()
        conn.close()

        rules = _rules_fired(db)
        self.assertIn("backward-requires", rules,
                      f"backward-requires should fire; got {rules}")
        self.assertNotIn("dag-cycle", rules,
                         "no forward path exists between the isolated scenes -> no cycle")
        self.assertNotIn("status-contradiction", rules,
                         "the orthogonal status check must not fire for this injection")

    def test_dag_cycle_caught(self):
        """(c) reverse one timeline edge -> a 2-cycle between consecutive scenes."""
        db = self._copy("cycle")
        conn = sqlite3.connect(db)
        e = conn.execute(
            "SELECT from_scene, to_scene FROM scene_dependencies "
            "WHERE dep_type='timeline' ORDER BY id LIMIT 1").fetchone()
        # add the reverse edge to->from, making a->b and b->a (a cycle).
        conn.execute(
            "INSERT INTO scene_dependencies (from_scene, to_scene, dep_type, description) "
            "VALUES (?, ?, 'timeline', 'PLANTED: reversed timeline edge')",
            (e[1], e[0]))
        conn.commit()
        conn.close()

        rules = _rules_fired(db)
        self.assertIn("dag-cycle", rules, f"dag-cycle should fire; got {rules}")
        self.assertNotIn("status-contradiction", rules,
                         "only the dag-cycle check should fire")

    def _plant_two_scenes(self, conn):
        """Two off-spine scenes (early ch0, late ch99) for isolated status tests."""
        now = "2026-06-30T00:00:00+00:00"
        for sid, ch, pct in (("ra_early", 0, 0.0), ("ra_late", 99, 1.0)):
            conn.execute(
                "INSERT INTO scenes (id, chapter, title, summary, position_pct, "
                "source_layer, status, created_at, updated_at) "
                "VALUES (?, ?, 's', 's', ?, 'actual', 'active', ?, ?)",
                (sid, ch, pct, now, now))

    def test_reasserted_death_is_not_a_contradiction(self):
        """( regression) restating character_alive=dead in a LATER scene
        (e.g. a corpse handled after the murder — dorian_gray ch13->ch14) re-asserts
        the SAME terminal status; it is not a resurrection and must NOT flag."""
        db = self._copy("reassert")
        conn = sqlite3.connect(db)
        self._plant_two_scenes(conn)
        for scene in ("ra_early", "ra_late"):
            conn.execute(
                "INSERT INTO facts (fact_type, subject, predicate, value, "
                "introduced_in, consumed_in, status) "
                "VALUES ('character_alive', 'planted_corpse', 'status', 'dead', ?, '[]', 'active')",
                (scene,))
        conn.commit()
        conn.close()
        self.assertEqual(_blockers(db), [],
                         "a re-asserted death must not create a status-contradiction blocker")
        self.assertNotIn("status-contradiction", _rules_fired(db))

    def test_resurrection_after_death_still_flags(self):
        """(surgical-ness control) a real status CHANGE — character_alive=alive
        after =dead — must STILL fire, so the re-assertion fix doesn't blind the rule."""
        db = self._copy("resurrect")
        conn = sqlite3.connect(db)
        self._plant_two_scenes(conn)
        conn.execute(
            "INSERT INTO facts (fact_type, subject, predicate, value, "
            "introduced_in, consumed_in, status) "
            "VALUES ('character_alive', 'planted_revenant', 'status', 'dead', 'ra_early', '[]', 'active')")
        conn.execute(
            "INSERT INTO facts (fact_type, subject, predicate, value, "
            "introduced_in, consumed_in, status) "
            "VALUES ('character_alive', 'planted_revenant', 'status', 'alive', 'ra_late', '[]', 'active')")
        conn.commit()
        conn.close()
        self.assertIn("status-contradiction", _rules_fired(db),
                      "alive-after-dead is a real contradiction and must still fire")


class NonLinearOptOut(unittest.TestCase):
    """ frame / non-linear works: status-contradiction is demoted
    BLOCKER->WARN (narration order != fabula time there), scoped to that rule only.

    The opt-out keys off the DB's project slug (parent dir of evolution.db), so the
    test plants the SAME injection that GateAPlantedCorruptions uses, under a
    projects/<slug>/evolution.db path, and asserts the slug flips the verdict."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.gold = _populate_gold_db("cotw", self.tmp)
        self.nonlinear = next(iter(cv.load_nonlinear_works()), None)
        if not self.nonlinear:
            raise unittest.SkipTest("no non-linear works registered")

    def _db_under_slug(self, slug: str) -> str:
        """Copy the gold DB to <tmp>/projects/<slug>/evolution.db so slug_for_db
        resolves to `slug` (mirrors the real plot-clerk projects/ layout)."""
        d = os.path.join(self.tmp, "projects", slug)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, "evolution.db")
        shutil.copy(self.gold, dst)
        self.assertEqual(_blockers(dst), [], f"{slug}: pristine copy must be clean")
        return dst

    def _early_scene(self, db: str) -> str:
        conn = sqlite3.connect(db)
        rows = conn.execute("SELECT id FROM scenes WHERE status='active' "
                            "ORDER BY chapter, position_pct").fetchall()
        conn.close()
        return rows[1][0]

    def _plant_dead_then_acts(self, db: str):
        """buck declared dead early; he keeps acting later -> status-contradiction."""
        early = self._early_scene(db)
        conn = sqlite3.connect(db)
        conn.execute(
            "INSERT INTO facts (fact_type, subject, predicate, value, "
            "introduced_in, consumed_in, status) "
            "VALUES ('character_alive', 'buck', 'is_alive', 'false', ?, '[]', 'active')",
            (early,))
        conn.commit()
        conn.close()

    def test_optout_demotes_status_contradiction_to_warn(self):
        db = self._db_under_slug(self.nonlinear)
        self._plant_dead_then_acts(db)
        report = cv.verify(db)
        self.assertTrue(report["opted_out"], "registered slug must be opted out")
        self.assertEqual(report["blockers"], [],
                         "status-contradiction must be demoted to WARN on a frame work")
        warn_rules = {f[1] for f in report["findings"] if f[0] == cv.WARN}
        self.assertIn("status-contradiction", warn_rules,
                      "the demoted finding must still be PRESENT as a WARN (never hidden)")

    def test_optout_does_not_demote_dag_cycle(self):
        """The opt-out is scoped to status-contradiction; a structural cycle
        (narration-independent) must STILL block even on a frame work."""
        db = self._db_under_slug(self.nonlinear)
        conn = sqlite3.connect(db)
        e = conn.execute("SELECT from_scene, to_scene FROM scene_dependencies "
                         "WHERE dep_type='timeline' ORDER BY id LIMIT 1").fetchone()
        conn.execute(
            "INSERT INTO scene_dependencies (from_scene, to_scene, dep_type, description) "
            "VALUES (?, ?, 'timeline', 'PLANTED: reversed timeline edge')", (e[1], e[0]))
        conn.commit()
        conn.close()
        report = cv.verify(db)
        self.assertTrue(report["opted_out"])
        self.assertIn("dag-cycle", {f[1] for f in report["blockers"]},
                      "dag-cycle must remain a BLOCKER even under the opt-out")

    def test_unregistered_work_still_blocks_status_contradiction(self):
        """Control: the same injection under a NON-registered slug still blocks."""
        db = self._db_under_slug("definitely_not_a_registered_nonlinear_work")
        self._plant_dead_then_acts(db)
        report = cv.verify(db)
        self.assertFalse(report["opted_out"])
        self.assertIn("status-contradiction", {f[1] for f in report["blockers"]},
                      "a linear (unregistered) work must still BLOCK on dead-then-acts")


if __name__ == "__main__":
    unittest.main(verbosity=2)
