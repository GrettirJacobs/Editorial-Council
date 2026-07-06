"""Regression tests for the world-bible render-step name coercion.

`_render_world_bible` sorted entities by their raw `name`
(`sorted(entities, key=lambda x: x.get("name", ""))`). The LLM occasionally
emits an entity `name` as a list/number (the same llm-output-shape fragility
`extraction._slugify` already guards at extraction time), so a single list-valued
name raised `TypeError: '<' not supported between instances of 'list' and 'str'`
and killed the render step even when a full lorebook had been extracted
(verne_in_search_of_the_castaways: a 209 KB lorebook, then a render crash with
wb_seconds=40 / wb_rc=1 — distinct from the timeout class). `_entity_name`
coerces at the render seam; this pins it.

No network / no LLM / no Neo4j — runs under the worldbuilding-clerk venv.
"""
import unittest

from worldbuilding_clerk import _entity_name


class TestEntityNameCoercion(unittest.TestCase):
    def test_string_name_unchanged(self):
        self.assertEqual(_entity_name({"name": "Lord Glenarvan"}), "Lord Glenarvan")

    def test_list_name_joined(self):
        # The exact crash shape: name emitted as a list.
        self.assertEqual(_entity_name({"name": ["Paris", "France"]}), "Paris France")

    def test_tuple_name_joined(self):
        self.assertEqual(_entity_name({"name": ("a", "b")}), "a b")

    def test_numeric_name_stringified(self):
        self.assertEqual(_entity_name({"name": 42}), "42")

    def test_missing_name_placeholder(self):
        self.assertEqual(_entity_name({}), "?")

    def test_empty_list_name_degenerate(self):
        self.assertEqual(_entity_name({"name": []}), "")


class TestSortDoesNotCrash(unittest.TestCase):
    def test_mixed_name_types_sortable(self):
        # The regression: a list-valued name among string names must not raise.
        entities = [
            {"name": "Robert"},
            {"name": ["Paris", "France"]},   # the offender
            {"name": "Mary"},
            {"name": 7},
        ]
        ordered = sorted(entities, key=_entity_name)
        # Sorts on the coerced strings: "7" < "Mary" < "Paris France" < "Robert".
        self.assertEqual([_entity_name(e) for e in ordered],
                         ["7", "Mary", "Paris France", "Robert"])


if __name__ == "__main__":
    unittest.main()
