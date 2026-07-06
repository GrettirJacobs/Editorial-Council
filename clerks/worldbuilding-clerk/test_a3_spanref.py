"""Hermetic regression tests for the A3 worldbuilding fix-at-source.

The §8 measurement (6 works, ~1,900 fields) showed the worldbuilding entity
fields are NOT homogeneous w.r.t. verbatim source overlap:

  * span.extraction_text  ~90-100% verbatim — the genuine grounding span;
  * Rule.description (=evidence)  55% verbatim — an UNREGISTERED leak field;
  * Event.description (=event)    22% verbatim;
  * Rule.statement / Rule.name     1% verbatim — LLM paraphrase (safe);
  * rule_/evt_ uids embedded the statement/event fragment into the public
    lorebook STRUCTURE (uids survive reduce_to_release_safe).

The per-field fix (parallels theme fields):
  * rule_/evt_ uids -> opaque content-hash (_content_uid), deterministic so
    cross-chapter merge + Pass-2 relationship UID resolution still work;
  * Rule.description -> statement (paraphrase); Event.description -> significance
    (synthesized) — the verbatim line survives ONLY as the span's
    extraction_text, which reduce_to_release_safe strips to a SpanRef;
  * source_spans now carry source_id so the surviving SpanRef is PD-tier-checkable.

Name-derived uids (fac_/off_/loc_/con_/itm_) deliberately keep readable slugs.

No network / no LLM / no Neo4j — runs under the worldbuilding-clerk venv.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from extraction import _content_uid, _source_spans, extraction_to_entities
import contracts


# A world_rule item as _langextract_to_categories would produce it: statement is
# the LLM paraphrase, evidence/extraction_text the verbatim source line, plus the
# fail-closed source-grounding fields stamped onto the item.
RULE_ITEM = {
    "statement": "Magic users may not hold office",          # paraphrase (safe)
    "domain": "political",
    "evidence": "Magic users were forbidden from holding office",   # verbatim
    "extraction_text": "Magic users were forbidden from holding office",
    "char_interval": {"start": 100, "end": 145},
    "alignment_status": "match_exact",
    "source_id": "pd:deadbeefcafe",
    "source_type": "explicit",
}

HISTORY_ITEM = {
    "event": "The Sundering",
    "significance": "Drowned the eastern cities; ongoing mourning rites",  # synthesized
    "extraction_text": "the Sundering had cracked the eastern coast",      # verbatim
    "char_interval": {"start": 5, "end": 48},
    "alignment_status": "match_exact",
    "source_id": "pd:deadbeefcafe",
    "when_relative": "long before the founding",
}


class ContentUidTests(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(_content_uid("rule", "abc"), _content_uid("rule", "abc"))

    def test_opaque_no_source_fragment(self):
        uid = _content_uid("rule", "Magic users may not hold office")
        self.assertTrue(uid.startswith("rule_"))
        # no word of the source statement leaks into the uid
        for word in ("magic", "users", "office", "hold"):
            self.assertNotIn(word, uid)

    def test_case_and_whitespace_normalized(self):
        # same fragment, trivial surface differences -> same uid (merge-safe)
        self.assertEqual(
            _content_uid("evt", "The Sundering"),
            _content_uid("evt", "  the sundering  "),
        )


class SourceSpanTests(unittest.TestCase):
    def test_span_carries_source_id(self):
        spans = _source_spans(RULE_ITEM, ch=3)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["source_id"], "pd:deadbeefcafe")
        self.assertEqual(spans[0]["char_interval"], {"start": 100, "end": 145})


class RuleEntityTests(unittest.TestCase):
    def setUp(self):
        self.ent = extraction_to_entities({"chapter_index": 3, "world_rules": [RULE_ITEM]})[0]

    def test_uid_is_opaque_hash(self):
        self.assertTrue(self.ent["uid"].startswith("rule_"))
        self.assertNotIn("magic", self.ent["uid"])

    def test_description_is_paraphrase_not_evidence(self):
        # the leak fix: description must be the paraphrase, never the verbatim line
        self.assertEqual(self.ent["description"], RULE_ITEM["statement"])
        self.assertNotEqual(self.ent["description"], RULE_ITEM["evidence"])


class EventEntityTests(unittest.TestCase):
    def setUp(self):
        self.ent = extraction_to_entities({"chapter_index": 1, "world_history": [HISTORY_ITEM]})[0]

    def test_uid_is_opaque_hash(self):
        self.assertTrue(self.ent["uid"].startswith("evt_"))

    def test_description_is_significance_not_event_phrase(self):
        self.assertEqual(self.ent["description"], HISTORY_ITEM["significance"])
        self.assertNotEqual(self.ent["description"], HISTORY_ITEM["extraction_text"])


class ReleaseReductionTests(unittest.TestCase):
    """End-to-end: a generated Rule entity reduces to a release-safe projection
    with NO verbatim text and a PD SpanRef intact (the rung-2 contract)."""

    def test_rule_entity_reduces_clean(self):
        ent = extraction_to_entities({"chapter_index": 3, "world_rules": [RULE_ITEM]})[0]
        reduced = contracts.reduce_to_release_safe(ent)  # raises on violation
        # extraction_text (verbatim) stripped from the span...
        span = reduced["source_spans"][0]
        self.assertNotIn("extraction_text", span)
        # ...but the SpanRef survives: offsets + PD source_id
        self.assertEqual(span["char_interval"], {"start": 100, "end": 145})
        self.assertEqual(span["source_id"], "pd:deadbeefcafe")
        # and no inline verbatim source text anywhere in the reduced entity
        self.assertEqual(contracts.verbatim_text_present(reduced), [])


class LanguageSpeakersShapeTests(unittest.TestCase):
    """ crash-class (HIT 9): the language Concept builder joins
    `lc.get('speakers', [])`; a present-but-null `speakers` returned None and
    crashed the join, and a non-str element crashed it too. The
    `str(x) for x in (lc.get('speakers') or [])` idiom tolerates both."""

    def _lang_entity(self, speakers):
        out = extraction_to_entities({
            "chapter_index": 2,
            "languages": [{"name": "High Speech", "features": "formal register",
                           "speakers": speakers}],
        })
        return out[0]

    def test_null_speakers_does_not_crash(self):
        ent = self._lang_entity(None)
        self.assertEqual(ent["name"], "High Speech")
        self.assertEqual(ent["details"], ["Speakers: "])

    def test_non_str_speakers_coerced(self):
        ent = self._lang_entity([1, "nobles"])
        self.assertIn("nobles", ent["details"][0])
        self.assertIn("1", ent["details"][0])

    def test_well_formed_speakers_rendered(self):
        ent = self._lang_entity(["clergy", "nobles"])
        self.assertEqual(ent["details"], ["Speakers: clergy, nobles"])


if __name__ == "__main__":
    unittest.main()
