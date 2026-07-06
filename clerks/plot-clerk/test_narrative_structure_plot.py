#!/usr/bin/env python3
"""L2 #5 — plot-clerk's narrative-structure enrichment.

Two deterministic seams (no LLM, no Neo4j):
  - _compact_outline now carries a `chapter_pov_distribution` Counter so the
    detect LLM can see a frame / multi-narrator layout.
  - _merge_narrative_structure splices outline/narrative_structure.json into the
    detection dict under a `narrative_structure` key (additive).

Imports plot_clerk, which pulls neo4j at module load → run under the plot venv:
    venv/bin/python test_narrative_structure_plot.py
On a deps-light interpreter the import fails and the suite SKIPS rather than
erroring (mirrors test_provenance_voice.py's guard).
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))

try:  # plot_clerk imports neo4j at module load
    import plot_clerk as pl
    _HAVE_PL = True
except Exception as _e:  # pragma: no cover - deps-light interpreter
    _HAVE_PL = False
    _IMPORT_ERR = _e


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestCompactOutlinePovDistribution(unittest.TestCase):
    def _multi_pov_outline(self):
        chapters = {}
        i = 0
        chapters[f"ch_{i:02d}"] = {"pov": "Walton"}; i += 1
        for _ in range(3):
            chapters[f"ch_{i:02d}"] = {"pov": "Victor"}; i += 1
        for _ in range(2):
            chapters[f"ch_{i:02d}"] = {"pov": "Creature"}; i += 1
        return {"metadata": {"manuscript_id": "frankenstein"}, "chapters": chapters}

    def test_pov_distribution_present_with_three_keys(self):
        compact = pl._compact_outline(self._multi_pov_outline())
        dist = compact.get("chapter_pov_distribution")
        self.assertIsInstance(dist, dict)
        self.assertGreaterEqual(len(dist), 3)
        self.assertEqual(dist["Victor"], 3)
        self.assertEqual(dist["Creature"], 2)
        self.assertEqual(dist["Walton"], 1)

    def test_single_pov_outline_one_key(self):
        # COUNTER-ASSERT: a homogeneous single-POV outline yields a one-key
        # distribution (the field is not blanket-suppressed, but it also doesn't
        # invent narrators).
        chapters = {f"ch_{j:02d}": {"pov": "Ishmael"} for j in range(10)}
        compact = pl._compact_outline(
            {"metadata": {"manuscript_id": "x"}, "chapters": chapters})
        self.assertEqual(compact["chapter_pov_distribution"], {"Ishmael": 10})

    def test_no_pov_field_omits_distribution(self):
        chapters = {f"ch_{j:02d}": {} for j in range(5)}
        compact = pl._compact_outline(
            {"metadata": {"manuscript_id": "x"}, "chapters": chapters})
        self.assertNotIn("chapter_pov_distribution", compact)


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestMergeNarrativeStructure(unittest.TestCase):
    def _with_ns(self, ns):
        td = tempfile.mkdtemp()
        pl.MANUSCRIPTS_DIR = td
        d = os.path.join(td, "mid", "outline")
        os.makedirs(d)
        with open(os.path.join(d, "narrative_structure.json"), "w") as f:
            json.dump(ns, f)
        return td

    def test_multi_narrator_merge_carries_narrator_count(self):
        self._with_ns({"narrator_count": 3, "frame_detected": True,
                       "multi_pov": True, "source": "outline"})
        parsed = {"primary_framework": {"name": "Frame Story"}}
        out = pl._merge_narrative_structure(parsed, "mid")
        self.assertGreater(out["narrative_structure"]["narrator_count"], 1)
        # additive — the existing detection key is untouched.
        self.assertEqual(out["primary_framework"]["name"], "Frame Story")

    def test_single_pov_merge_narrator_count_one(self):
        # COUNTER-ASSERT: a single-POV outline still merges, but with
        # narrator_count==1 (no false frame signal injected downstream).
        self._with_ns({"narrator_count": 1, "frame_detected": False,
                       "multi_pov": False, "source": "outline"})
        out = pl._merge_narrative_structure({}, "mid")
        self.assertEqual(out["narrative_structure"]["narrator_count"], 1)

    def test_absent_file_is_graceful_noop(self):
        with tempfile.TemporaryDirectory() as td:
            pl.MANUSCRIPTS_DIR = td
            parsed = {"summary": "x"}
            out = pl._merge_narrative_structure(parsed, "no_such_mid")
            self.assertNotIn("narrative_structure", out)
            self.assertEqual(out["summary"], "x")


@unittest.skipUnless(_HAVE_PL, "plot_clerk import unavailable (needs plot venv / neo4j)")
class TestNeo4jAbsentPath(unittest.TestCase):
    """L2 #5 — the structural fact is OUTLINE-sourced, so it survives a machine
    with no Neo4j: cmd_detect(driver=None) writes the honest not_configured
    marker and never crashes, while the upstream narrative_structure.json still
    carries narrator_count (the producer needs no graph store)."""

    def test_detect_no_neo4j_marker_and_structure_intact(self):
        td = tempfile.mkdtemp()
        pl.MANUSCRIPTS_DIR = td
        # Upstream producer artifact (outline-sourced, no Neo4j).
        odir = os.path.join(td, "mid", "outline")
        os.makedirs(odir)
        ns = {"narrator_count": 3, "frame_detected": True, "source": "outline"}
        with open(os.path.join(odir, "narrative_structure.json"), "w") as f:
            json.dump(ns, f)

        class _Args:
            manuscript_id = "mid"
            model = "deepseek"

        rc = pl.cmd_detect(_Args(), driver=None)
        self.assertEqual(rc, 0)
        with open(os.path.join(td, "mid", "plot", "detection.json")) as f:
            marker = json.load(f)
        self.assertEqual(marker["graph_store"], "not_configured")
        # The outline-sourced structural fact is untouched and still present.
        with open(os.path.join(odir, "narrative_structure.json")) as f:
            kept = json.load(f)
        self.assertEqual(kept["narrator_count"], 3)


if __name__ == "__main__":
    if not _HAVE_PL:
        print(f"SKIP: plot_clerk import unavailable ({_IMPORT_ERR})")
    unittest.main(verbosity=2)
