"""Hermetic regression tests for the worldbuilding filename-length fix.

A mis-extracted entity name can be a run-on sentence; before the fix a ~280-char
'Faction' name produced an over-long ``.md`` filename → ``OSError 36: File name
too long`` crashed the *entire* worldbuilding stage at the wiki-write step (the
madame_bovary / wuthering_heights / jane_eyre wb_failed escalations). Two fixes,
both tested here:

  * ``extraction._slugify`` caps the slug at generation (defends fresh extractions);
  * ``world_knowledge._safe_page_stem`` caps the on-disk filename stem (defends
    ANY uid, including ones already baked into a cached ``accumulated_entities.json``
    — this is the one that actually unblocked the cached re-runs).

No network / no LLM / no Neo4j — runs under the worldbuilding-clerk venv.
"""
import os
import tempfile
import unittest
from pathlib import Path

from extraction import _slugify, _SLUG_MAX
from world_knowledge import _safe_page_stem, _MAX_FILENAME_STEM, project_wiki_page

# The exact run-on "Faction" name that crashed the stage (post-slugify form).
RUNON = ("the_procurer_of_the_king_in_his_own_private_room_the_magistrate_"
         "receiving_him_standing_up_ermine_on_shoulder_and_cap_on_head_in_the_"
         "corridors_one_heard_the_heavy_boots_of_the_gendarmes_walking_past_and_"
         "like_a_far_off_noise_great_locks_that_were_shut")


class TestSlugify(unittest.TestCase):
    def test_short_name_unchanged(self):
        # Byte-identical to the old behavior — no churn on existing UIDs.
        self.assertEqual(_slugify("The Golden Bird"), "the_golden_bird")
        self.assertEqual(_slugify("Emma Bovary"), "emma_bovary")

    def test_long_name_capped_and_hashed(self):
        s = _slugify("A " + "very long entity name " * 40)
        self.assertLessEqual(len(s), _SLUG_MAX + 9)  # cap + "_" + 8-char hash
        self.assertTrue(s[:_SLUG_MAX])

    def test_long_name_deterministic(self):
        long = "x " * 200
        self.assertEqual(_slugify(long), _slugify(long))

    def test_distinct_long_names_no_collision(self):
        # Same prefix, different tails -> distinct slugs (hash disambiguates).
        a = _slugify("alpha " * 40 + "ONE")
        b = _slugify("alpha " * 40 + "TWO")
        self.assertNotEqual(a, b)

    def test_non_string_name_coerced_not_crashed(self):
        # Regression: the LLM emits an entity name as a list/number; before the
        # fix `name.lower()` raised AttributeError and crashed the entire
        # worldbuilding stage (extraction.py:587 on hugo_ninety_three et al.).
        self.assertEqual(_slugify(["Paris", "France"]), "paris_france")
        self.assertEqual(_slugify(42), "42")
        # No crash on an empty list (degenerate LLM output).
        self.assertEqual(_slugify([]), "")


class TestSafePageStem(unittest.TestCase):
    def test_short_uid_unchanged(self):
        self.assertEqual(_safe_page_stem("fac_short_name"), "fac_short_name")

    def test_long_uid_capped(self):
        stem = _safe_page_stem("fac_" + RUNON)
        self.assertLessEqual(len(stem), _MAX_FILENAME_STEM + 9)
        # "{stem}.md" must fit the 255-byte filename limit with headroom.
        self.assertLess(len((stem + ".md").encode("utf-8")), 255)

    def test_long_uid_deterministic(self):
        uid = "off_" + RUNON
        self.assertEqual(_safe_page_stem(uid), _safe_page_stem(uid))


class TestProjectWikiPageRegression(unittest.TestCase):
    """The actual crash repro: project a page for the run-on Faction entity."""

    def test_writes_file_and_preserves_full_uid(self):
        uid = "fac_" + RUNON
        entity = {"type": "Faction", "uid": uid, "name": "The procurer of the king",
                  "confidence": "mentioned", "source_chapters": [7]}
        with tempfile.TemporaryDirectory() as tmp:
            page = project_wiki_page(entity, Path(tmp), manuscript_id="madame_bovary")
            self.assertTrue(page.exists())                      # no OSError 36
            self.assertLess(len(page.name.encode("utf-8")), 255)
            text = page.read_text()
            # The FULL uid is preserved in frontmatter (what orphan-purge matches on).
            self.assertIn(f"neo4j_uid: {uid}", text)


if __name__ == "__main__":
    unittest.main()
