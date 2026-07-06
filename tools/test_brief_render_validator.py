#!/usr/bin/env python3
"""Hermetic unit tests for brief_render_validator.py (RQ5).

Covers each render-defect detector against synthetic fixtures: resist-primary
contradiction (+ regression guard + the S2 relabel), drama POV/tense category
error (+ N/A guard + non-drama guard), the --deep POV-pole disagreement (+ agree
/ weak-majority / no-deep guards), the negative-assertion claim (+ a narrative
"No one …" non-false-positive), zero-sections, run() exit-code, and main()'s
report-mode-vs-strict contract. No live briefs / no Ollama / no API; runs under
system python3, auto-gated by run_all_tests.py."""
import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import brief_render_validator as V

RESIST = ("## Plot Structure\n"
          "- **Primary framework:** none — resists template structure (high confidence)\n"
          "- **Secondary frameworks:** Hero's Journey, Save the Cat\n")
REAL = ("## Plot Structure\n"
        "- **Primary framework:** Hero's Journey (high confidence)\n"
        "- **Secondary frameworks:** Save the Cat\n")
S2 = ("## Plot Structure\n"
      "- **Primary framework:** none — resists template structure (high confidence)\n"
      "- **Partial template echoes (no unifying framework):** Hero's Journey, Save the Cat\n")
STYLE_PROSE = "## Style Profile\n- **Tense:** past\n- **Pov:** third-limited\n"
STYLE_DRAMA_OK = ("## Style Profile\n- **Tense:** N/A — dramatic form (no narrator)\n"
                  "- **Pov:** N/A — dramatic form (no narrator)\n")
# journey-descent: a redemptive-monomyth primary rendered high-confidence
JOURNEY_PRIMARY = ("## Plot Structure\n"
                   "- **Primary framework:** Hero's Journey (Campbell/Vogler) (high confidence)\n"
                   "- **Secondary frameworks:** Three-Act Structure\n")
VOYAGE_PRIMARY = ("## Plot Structure\n"
                  "- **Primary framework:** Voyage and Return (high confidence)\n"
                  "- **Secondary frameworks:** Hero's Journey\n")
# the eventual render fix renders this contestation caveat → rule auto-greens
JOURNEY_PRIMARY_NOTED = (
    "## Plot Structure\n"
    "- **Primary framework:** Hero's Journey (Campbell/Vogler) (high confidence)\n"
    "  ⚠ contested — the arc may mis-register an un-redeemed fall; verify the framework\n"
    "- **Secondary frameworks:** Three-Act Structure\n")


def _det(archetypes=None, arc_desc="", shape="", primary="Hero's Journey (Campbell/Vogler)",
         conf="high"):
    return {"primary_framework": {"name": primary, "confidence": conf},
            "archetypes": archetypes or [],
            "emotional_arc": {"shape": shape, "description": arc_desc}}


def _brief(*sections: str) -> str:
    return "# Editorial Brief — fixture\n\n## Manuscript Overview\nbody\n" + "".join(sections)


def _claim(text: str) -> str:
    return ('## Evidence Grounding\n'
            '**⚠ 1 unsupported claim(s)**\n\n'
            f'- `themes` (themes_th_x_0_0): "{text}"\n')


class T(unittest.TestCase):
    def _write(self, slug: str, text: str, narration=None, manifest=None,
               raw_voice=None, detection=None) -> Path:
        d = Path(self.tmp.name) / slug
        d.mkdir(parents=True)
        bp = d / "editorial_brief.md"
        bp.write_text(text, encoding="utf-8")
        if manifest is not None:
            (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if detection is not None:
            p = d / "plot"
            p.mkdir(exist_ok=True)
            (p / "detection.json").write_text(
                json.dumps(detection) if not isinstance(detection, str) else detection,
                encoding="utf-8")
        if narration is not None or raw_voice is not None:
            v = d / "voice"
            v.mkdir()
            payload = raw_voice if raw_voice is not None else {"narration": narration}
            (v / "voice_profile.json").write_text(
                json.dumps(payload) if not isinstance(payload, str) else payload,
                encoding="utf-8")
        return bp

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _rules(self, findings):
        return sorted(f[1] for f in findings)

    # --- resist-primary ---
    def test_resist_primary_blocker(self):
        f = V.check_brief(self._write("OC_novel_x", _brief(RESIST)))
        rp = [x for x in f if x[1] == "resist-primary"]
        self.assertEqual(len(rp), 1)
        self.assertEqual(rp[0][0], V.BLOCKER)

    def test_real_primary_no_flag(self):
        f = V.check_brief(self._write("OC_novel_x", _brief(REAL)))
        self.assertNotIn("resist-primary", self._rules(f))

    def test_s2_relabel_accepted(self):
        f = V.check_brief(self._write("OC_novel_x", _brief(S2)))
        self.assertNotIn("resist-primary", self._rules(f))

    # --- drama-pov-tense ---
    def test_drama_pov_tense_blocker(self):
        f = V.check_brief(self._write("OC_drama_x", _brief(STYLE_PROSE)))
        dr = [x for x in f if x[1] == "drama-pov-tense"]
        self.assertEqual(len(dr), 2)
        self.assertTrue(all(x[0] == V.BLOCKER for x in dr))

    def test_drama_na_accepted(self):
        f = V.check_brief(self._write("OC_drama_x", _brief(STYLE_DRAMA_OK)))
        self.assertNotIn("drama-pov-tense", self._rules(f))

    def test_non_drama_no_drama_check(self):
        f = V.check_brief(self._write("OC_novel_x", _brief(STYLE_PROSE)))
        self.assertNotIn("drama-pov-tense", self._rules(f))

    def test_drama_slug_less_via_manifest(self):
        # a play whose slug lacks 'drama' is caught via manifest.json form under --deep
        bp = self._write("OC_play_someones_play", _brief(STYLE_PROSE),
                         manifest={"form": "drama"})
        self.assertNotIn("drama-pov-tense", self._rules(V.check_brief(bp, deep=False)))
        self.assertIn("drama-pov-tense", self._rules(V.check_brief(bp, deep=True)))

    # --- pov-pole (--deep) ---
    def _narr(self, dominant, dist, shifts=True):
        return {"dominant": dominant, "distribution": dist, "shifts": shifts}

    def test_pov_pole_deep_warn(self):
        bp = self._write("OC_novel_x", _brief(STYLE_PROSE),
                         narration=self._narr("first", {"first": 22, "third": 2, "mixed": 1}))
        f = V.check_brief(bp, deep=True)
        pp = [x for x in f if x[1] == "pov-pole"]
        self.assertEqual(len(pp), 1)
        self.assertEqual(pp[0][0], V.WARN)

    def test_pov_pole_agree_no_flag(self):
        bp = self._write("OC_novel_x", _brief(STYLE_PROSE),
                         narration=self._narr("third", {"third": 200, "first": 6}))
        self.assertNotIn("pov-pole", self._rules(V.check_brief(bp, deep=True)))

    def test_pov_pole_weak_majority_no_flag(self):
        bp = self._write("OC_novel_x", _brief(STYLE_PROSE),
                         narration=self._narr("first", {"first": 5, "third": 4, "mixed": 3}))
        self.assertNotIn("pov-pole", self._rules(V.check_brief(bp, deep=True)))

    def test_pov_pole_requires_deep(self):
        bp = self._write("OC_novel_x", _brief(STYLE_PROSE),
                         narration=self._narr("first", {"first": 22, "third": 2}))
        self.assertNotIn("pov-pole", self._rules(V.check_brief(bp, deep=False)))

    # --- journey-descent (--deep) ---
    def _jd(self, findings):
        return [x for x in findings if x[1] == "journey-descent"]

    def test_journey_descent_arc_branch_blocker(self):
        # dorian_gray: redemptive primary high, RECOVERY-shaped arc ("Man in Hole"),
        # NO Tragedy archetype, final sentence ends in "ultimate destruction" with no
        # recovery → fires via the arc branch (the case the guard misses).
        bp = self._write("dorian_gray", _brief(JOURNEY_PRIMARY), detection=_det(
            shape="Man in Hole",
            archetypes=[{"name": "Rebirth", "confidence": "high"},
                        {"name": "Overcoming the Monster", "confidence": "low"}],
            arc_desc=("Dorian starts at a high point of innocence and beauty but "
                      "falls into moral decay. The arc reaches its lowest point, "
                      "leading to his ultimate destruction.")))
        jd = self._jd(V.check_brief(bp, deep=True))
        self.assertEqual(len(jd), 1)
        self.assertEqual(jd[0][0], V.BLOCKER)
        self.assertIn("ends in destruction", jd[0][4])  # fired via the arc branch

    def test_journey_descent_tragedy_archetype_branch_blocker(self):
        # frankenstein: redemptive primary high, RECOVERY-shaped arc ("Man in Hole"),
        # Tragedy archetype only MODERATE, and the arc OPENS with "a position of hope"
        # → must fire via the archetype branch despite the recovery word and the
        # non-destruction final sentence (the high-conf-only guard misses this).
        bp = self._write("OC_novel_shelley_frankenstein", _brief(JOURNEY_PRIMARY),
                         detection=_det(
            shape="Man in Hole",
            archetypes=[{"name": "Overcoming the Monster", "confidence": "high"},
                        {"name": "Tragedy", "confidence": "moderate"}],
            arc_desc=("Victor starts from a position of hope and ambition but falls "
                      "into despair, culminating in relentless vengeance.")))
        jd = self._jd(V.check_brief(bp, deep=True))
        self.assertEqual(len(jd), 1)
        self.assertEqual(jd[0][0], V.BLOCKER)
        self.assertIn("Tragedy archetype", jd[0][4])  # fired via the archetype branch

    def test_journey_descent_tragic_shape_escapes(self):
        # captain_hatteras-like: a redemptive primary high AND a destruction ending,
        # but the producer ALREADY labels the arc "Tragedy (… no recovery)" → a
        # self-consistent tragic monomyth, escaped per the philosophy.
        bp = self._write("OC_novel_verne_captain_hatteras", _brief(JOURNEY_PRIMARY),
                         detection=_det(
            shape="Tragedy (Inverted Rags to Riches / Man in Hole with no recovery)",
            archetypes=[{"name": "Tragedy (Booker)", "confidence": "high"}],
            arc_desc="The quest peaks at the Pole, then plunges into madness and ruin."))
        self.assertEqual(self._jd(V.check_brief(bp, deep=True)), [])

    def test_journey_descent_recovery_clears(self):
        # sea_wolf: redemptive primary high, recovery-shaped arc, no Tragedy archetype,
        # arc "ultimately finds hope and resilience" → recovery clause escapes (no FP).
        bp = self._write("sea_wolf", _brief(JOURNEY_PRIMARY), detection=_det(
            shape="Man in Hole",
            archetypes=[{"name": "Voyage and Return", "confidence": "high"}],
            arc_desc=("Humphrey faces a near-death fall and many trials but "
                      "ultimately finds hope and resilience on the island.")))
        self.assertEqual(self._jd(V.check_brief(bp, deep=True)), [])

    def test_journey_descent_climbs_out_clears(self):
        # tarzan-like: a "Man in Hole" arc that mid-text mentions grief/death but the
        # FINAL sentence is a recovery ("climbs out") → the over-fire class is escaped.
        bp = self._write("OC_novel_burroughs_tarzan", _brief(JOURNEY_PRIMARY),
                         detection=_det(
            shape="Man in Hole (with a twist)",
            archetypes=[{"name": "Revenge", "confidence": "high"}],
            arc_desc=("Tarzan falls into grief when Jane is presumed dead. "
                      "He climbs out through a series of trials and is reunited.")))
        self.assertEqual(self._jd(V.check_brief(bp, deep=True)), [])

    def test_journey_descent_nonredemptive_primary_clears(self):
        # huck_finn: a terminal arc but the PRIMARY is Voyage and Return (not a
        # redemptive monomyth) → Gate 1 excludes it.
        bp = self._write("huck_finn", _brief(VOYAGE_PRIMARY), detection=_det(
            primary="Voyage and Return",
            archetypes=[{"name": "Tragedy", "confidence": "high"}],
            arc_desc="A descent into ruin and destruction with no recovery."))
        self.assertEqual(self._jd(V.check_brief(bp, deep=True)), [])

    def test_journey_descent_requires_deep(self):
        bp = self._write("dorian_gray", _brief(JOURNEY_PRIMARY), detection=_det(
            arc_desc="leading to his ultimate destruction."))
        self.assertEqual(self._jd(V.check_brief(bp, deep=False)), [])

    def test_journey_descent_contestation_note_escapes(self):
        # forward-compat: once the gated render fix renders the caveat, auto-green.
        bp = self._write("dorian_gray", _brief(JOURNEY_PRIMARY_NOTED), detection=_det(
            arc_desc="leading to his ultimate destruction."))
        self.assertEqual(self._jd(V.check_brief(bp, deep=True)), [])

    def test_journey_descent_emits_no_arc_prose(self):
        # §13: assert the INVARIANT (no emotional_arc.description content word in the
        # detail), not two hand-picked words — a leak of the matched destruction token
        # must fail the test. Only the framework render LABEL may appear.
        arc = "a saga of innocence corrupted, ending in scandalous ruin and shame."
        bp = self._write("dorian_gray", _brief(JOURNEY_PRIMARY), detection=_det(arc_desc=arc))
        jd = self._jd(V.check_brief(bp, deep=True))
        self.assertEqual(len(jd), 1)
        detail = jd[0][4].lower()
        label_words = set(re.findall(r"[a-z]{4,}", JOURNEY_PRIMARY.lower()))
        for w in re.findall(r"[a-z]{4,}", arc.lower()):
            if w not in label_words:
                self.assertNotIn(w, detail, f"§13: arc word {w!r} leaked into detail")

    def test_journey_descent_malformed_detection_no_crash(self):
        # incl. the truthy-non-string scalar shape/description that would crash
        # .lower()/.strip() and let run()'s blanket except SILENTLY DROP the brief.
        briefs = [
            self._write("OC_novel_a", _brief(JOURNEY_PRIMARY), detection=["not", "dict"]),
            self._write("OC_novel_b", _brief(JOURNEY_PRIMARY), detection="{bad json"),
            self._write("OC_novel_c", _brief(JOURNEY_PRIMARY), detection={}),  # empty
            self._write("OC_novel_d", _brief(JOURNEY_PRIMARY),
                        detection={"emotional_arc": {"shape": 5, "description": 99}}),
        ]
        rep = V.run(briefs, deep=True)          # must not raise
        self.assertEqual(rep["scanned"], 4)
        self.assertNotIn("journey-descent", {f[1] for f in rep["findings"]})

    def test_journey_descent_nonstring_scalar_does_not_drop_brief(self):
        # the crash would propagate to run()'s except and drop the WHOLE brief — so a
        # co-resident resist-primary finding must survive a non-string arc shape.
        bp = self._write("OC_novel_x", _brief(RESIST), detection={
            "primary_framework": {"name": "x", "confidence": "high"},
            "emotional_arc": {"shape": 5, "description": 99}})
        rules = self._rules(V.check_brief(bp, deep=True))
        self.assertIn("resist-primary", rules)
        self.assertNotIn("journey-descent", rules)

    # --- neg-assertion ---
    def test_neg_assertion_warn(self):
        f = V.check_brief(self._write("OC_novel_x",
                          _brief(_claim("No reference to religion in this chapter."))))
        na = [x for x in f if x[1] == "neg-assertion"]
        self.assertEqual(len(na), 1)
        self.assertEqual(na[0][0], V.WARN)

    def test_neg_assertion_no_fp_on_narrative(self):
        f = V.check_brief(self._write("OC_novel_x",
                          _brief(_claim("No one believed the captain's tale that night."))))
        self.assertNotIn("neg-assertion", self._rules(f))

    def test_neg_assertion_no_fp_on_embedded_is_mentioned(self):
        # the greedy "no .* is mentioned" alternative was a false-positive source
        f = V.check_brief(self._write("OC_novel_x",
                          _brief(_claim("No man among them is present at the trial scene."))))
        self.assertNotIn("neg-assertion", self._rules(f))

    def test_neg_assertion_plural(self):
        f = V.check_brief(self._write("OC_novel_x",
                          _brief(_claim("No references to drinking appear in this chapter."))))
        self.assertIn("neg-assertion", self._rules(f))

    def test_neg_assertion_emits_no_prose(self):
        # §13: an embedded verbatim quote after the absence phrase must NOT leak
        f = V.check_brief(self._write("OC_novel_x",
                          _brief(_claim('No mention of the line "Call me Ishmael" in this chapter.'))))
        na = [x for x in f if x[1] == "neg-assertion"]
        self.assertEqual(len(na), 1)
        detail = na[0][4]
        self.assertNotIn('"', detail)
        self.assertNotIn("Ishmael", detail)
        self.assertIn("No mention", detail)

    # --- zero-sections ---
    def test_zero_sections_warn(self):
        f = V.check_brief(self._write("OC_novel_x", "plain text, no markdown sections\n"))
        zs = [x for x in f if x[1] == "zero-sections"]
        self.assertEqual(len(zs), 1)
        self.assertEqual(zs[0][0], V.WARN)

    # --- clean brief ---
    def test_clean_brief(self):
        f = V.check_brief(self._write("OC_novel_x", _brief(REAL, STYLE_PROSE,
                          _claim("Levin contemplates the meaning of work."))))
        self.assertEqual(f, [])

    # --- run() / main() contracts ---
    def test_malformed_voice_profile_no_crash(self):
        # LLM-output-shape fragility: bad sidecars must skip, never abort the scan
        bads = [
            {"narration": "third-limited"},                 # narration a string
            ["not", "a", "dict"],                            # top-level list
            {"narration": {"dominant": "first",
                           "distribution": {"first": "lots"}}},  # non-numeric count
        ]
        briefs = []
        for i, rv in enumerate(bads):
            briefs.append(self._write(f"OC_novel_b{i}", _brief(STYLE_PROSE), raw_voice=rv))
        rep = V.run(briefs, deep=True)            # must not raise
        self.assertEqual(rep["scanned"], 3)
        self.assertNotIn("pov-pole", {f[1] for f in rep["findings"]})

    def test_run_exit_code(self):
        resist = self._write("OC_novel_a", _brief(RESIST))
        clean = self._write("OC_novel_b", _brief(REAL))
        self.assertEqual(V.run([resist])["exit_code"], 1)
        self.assertEqual(V.run([clean])["exit_code"], 0)

    def test_main_report_mode_vs_strict(self):
        bp = self._write("OC_novel_x", _brief(RESIST))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(V.main([str(bp)]), 0)            # report-mode default
            self.assertEqual(V.main([str(bp), "--strict"]), 1)  # gating opt-in
            self.assertEqual(V.main([str(bp), "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
