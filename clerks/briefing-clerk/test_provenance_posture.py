#!/usr/bin/env python3
"""Tests for the #10 editorial-posture gate (the user-approved).

A FINISHED, positively-PD canonical work adopts a comparative-editorial voice
(its brief feeds the council debate → episodic KB, not a living author). Anything
NOT positively-PD — in-copyright / unregistered / unknown — keeps the FULL
prescriptive corrective voice (rights_tier_of fails closed to IC, §13).

Mirrors test_briefing_clerk.py's harness: TemporaryDirectory as
MANUSCRIPTS_ROOT, stub the LLM call, control the tier by monkeypatching
bc.rights_tier_of. Stdlib-only. Run from this directory:
    venv/bin/python test_provenance_posture.py
"""
import json
import tempfile
import unittest
from pathlib import Path

import briefing_clerk as bc
import llm_backends


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mid = "b_ms"
        self.base = self.root / self.mid
        self.base.mkdir(parents=True)
        self._orig_root = llm_backends.MANUSCRIPTS_ROOT
        llm_backends.MANUSCRIPTS_ROOT = self.root
        # Capture Athena kwargs + return a canned assessment (no real LLM).
        self._captured = {}
        self._orig_ds = bc.call_deepseek

        def _fake_ds(prompt, system=None, temperature=0.3):
            self._captured["system"] = system
            return "A canned literary assessment."
        bc.call_deepseek = _fake_ds
        # Default tier: PD. Individual tests override.
        self._orig_tier = bc.rights_tier_of
        bc.rights_tier_of = lambda mid: bc.PD

    def tearDown(self):
        llm_backends.MANUSCRIPTS_ROOT = self._orig_root
        bc.call_deepseek = self._orig_ds
        bc.rights_tier_of = self._orig_tier
        self._tmp.cleanup()

    def _set_tier(self, tier):
        bc.rights_tier_of = lambda mid: tier

    def _write(self, rel, obj):
        p = self.base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))

    def _write_core(self):
        """A full set of core dimensions, with style craft_concerns + a
        significant voice drift so the prescriptive/comparative copy renders."""
        self._write("manifest.json", {"chapter_count": 3, "total_word_count": 100})
        self._write("continuity/inventory.json", {"characters": {}})
        self._write("outline/outline.json",
                    {"metadata": {}, "chapters": {"ch_1": {}},
                     "scenes": {"s1": {}}})
        self._write("style/style_guide.json",
                    {"manuscript_voice": "spare",
                     "settled_decisions": ["serial comma"],
                     "craft_concerns": [
                         {"pattern": "filtering verbs",
                          "reason": "frequent 'she saw / he felt' constructions"}]})
        self._write("voice/voice_profile.json",
                    {"voice_observations": [{"dimension": "x"}],
                     "chapters_analyzed": 3,
                     "assessment_distribution": {"significant_drift": 2}})
        self._write("characters/arcs.json",
                    {"metadata": {}, "arcs": {"char_a": {}}})
        self._write("themes/themes.json",
                    {"metadata": {}, "thematic_threads": {}})
        self._write("integrity/analysis.json",
                    {"seed_audit": {"orphaned_setups": []}})
        self._write("worldbuilding/world_model.json", {"ok": True})
        self._write("pacing/pacing_analysis.json",
                    {"chapters": [{"chapter_num": 1}]})


class TestPlumbing(_Base):
    """The gate threads is_pd_canonical into Athena correctly per tier."""

    def test_pd_threads_framing_into_athena(self):
        self._write_core()
        self._set_tier(bc.PD)
        bc.generate_brief(self.mid)
        # PD → the comparative-editorial framing is prepended to the system prompt.
        self.assertIn(bc.ATHENA_PD_CANONICAL_FRAMING.strip()[:40],
                      self._captured["system"])
        self.assertIn("Council debate", self._captured["system"])

    def test_ic_leaves_athena_system_unchanged(self):
        self._write_core()
        self._set_tier("ic")  # provenance.IC sentinel — anything != PD
        bc.generate_brief(self.mid)
        # IC → system prompt is byte-identical to the unframed default.
        self.assertEqual(self._captured["system"], bc.ATHENA_SYSTEM)


class TestPosturePD(_Base):
    """PD-canonical: comparative voice, NO revise/fix imperatives."""

    def test_pd_craft_sections_are_comparative_not_prescriptive(self):
        self._write_core()
        self._set_tier(bc.PD)
        brief = bc.generate_brief(self.mid)

        # Isolate the deterministic craft copy (Style Profile + Voice drift note)
        # — Athena's canned prose is stubbed and carries none of these tokens.
        lowered = brief.lower()
        for banned in ("revise", "would benefit from revision",
                       "concerns to watch", "dear author"):
            self.assertNotIn(banned, lowered,
                             f"PD brief must not contain prescriptive '{banned}'")
        # NOTE: we intentionally do NOT ban the bare token "fix" — it is not in
        # any deterministic craft string and could appear in stubbed/real prose;
        # the prescriptive phrasings above are the load-bearing scrub.

        # The comparative framing IS present.
        self.assertIn("Craft Observations (a contemporary editor's comparative read)",
                      brief)
        self.assertIn("a modern editor might note", brief)
        self.assertIn("the author's choice was", brief)


class TestPostureIC(_Base):
    """COUNTER-ASSERT (over-suppression guard): the SAME fixture as a family
    draft (IC) keeps the FULL prescriptive corrective voice — proving the gate
    is tier-conditioned, not a blanket scrub."""

    def test_ic_keeps_prescriptive_voice(self):
        self._write_core()
        self._set_tier("ic")
        brief = bc.generate_brief(self.mid)

        self.assertIn("**Craft concerns to watch:**", brief)
        self.assertIn("would benefit from revision", brief)
        # And the comparative framing is ABSENT for a draft.
        self.assertNotIn("a contemporary editor's comparative read", brief)
        self.assertNotIn("the author's choice was", brief)


class TestUnreliableNarration(_Base):
    """The reinterpretation caveat appears on the orphaned-seed and
    arc-reversal/voice tension sections iff an unreliable narrator is detected."""

    def _write_unreliable_fixture(self, with_device=True):
        self._write_core()
        # An orphaned seed surfaced in the Structural Outline section. The
        # Integrity Clerk is the orphan-count authority, so report it there (a
        # zero there would override the outline's own seed and skip the section).
        self._write("outline/outline.json", {
            "metadata": {}, "chapters": {"ch_1": {}}, "scenes": {"s1": {}},
            "seeds": {"sd0": {"type": "foreshadowing", "paid": None}},
        })
        self._write("integrity/analysis.json",
                    {"seed_audit": {"orphaned_setups": ["seed_lost_letter"],
                                    "total_seeds": 4}})
        # An arc reversal: a major character + a sharp tension drop between
        # adjacent chapters → a pacing_cliff_at_arc tension fires.
        self._write("characters/arcs.json", {"metadata": {}, "arcs": {
            "char_victor": {"beat_count": 12,
                            "arc_classification": {"weiland_type": "change"}}}})
        self._write("pacing/pacing_analysis.json", {"chapters": [
            {"chapter_num": 1, "arc_tension": 0.9},
            {"chapter_num": 2, "arc_tension": 0.1}]})
        detection = {"primary_framework": {"name": "X"}}
        if with_device:
            detection["devices_detected"] = [{"device": "Unreliable Narrator"}]
        self._write("plot/detection.json", detection)

    def test_caveat_present_when_unreliable(self):
        self._write_unreliable_fixture(with_device=True)
        self._set_tier(bc.PD)
        brief = bc.generate_brief(self.mid)
        # The caveat appears (at least) on the orphaned-seed section AND on the
        # arc-reversal tension. Count >= 2 distinct placements.
        marker = "an unreliable narrator is detected"
        self.assertGreaterEqual(brief.count(marker), 2,
                                "caveat must land on orphaned-seed + arc-reversal")
        # The arc-reversal (pacing cliff) tension actually rendered.
        self.assertIn("Pacing Cliff At Arc", brief)

    def test_caveat_absent_without_device(self):
        # COUNTER: identical fixture minus the unreliable-narrator device.
        self._write_unreliable_fixture(with_device=False)
        self._set_tier(bc.PD)
        brief = bc.generate_brief(self.mid)
        self.assertNotIn("an unreliable narrator is detected", brief)
        # Sanity: the arc-reversal tension still rendered (so the absence of the
        # caveat is the device gate, not a missing section).
        self.assertIn("Pacing Cliff At Arc", brief)


if __name__ == "__main__":
    unittest.main(verbosity=2)
