"""Stdlib unit tests for graph_guard (SF-14/15/17). Run:
    python3 clerks/shared/test_graph_guard.py
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph_guard import (  # noqa: E402
    GraphGuardRejection, confirm_destructive, require_manuscript_scope,
    safe_label, safe_rel_type, snapshot_labels,
)

LABELS = {"WBLocation", "WBEvent", "WBCharacter"}
RELS = {"WITHIN", "CAUSES", "PARTICIPATE_IN"}


class TestWhitelist(unittest.TestCase):
    def test_accepts_whitelisted(self):
        self.assertEqual(safe_label("WBEvent", LABELS), "WBEvent")
        self.assertEqual(safe_rel_type("CAUSES", RELS), "CAUSES")

    def test_rejects_injection_payload(self):
        # The classic identifier-position injection: valid-looking prefix
        # followed by Cypher. Must never reach an f-string.
        payload = "WBEvent) DETACH DELETE (n"
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(GraphGuardRejection):
                safe_label(payload, LABELS)
            with self.assertRaises(GraphGuardRejection):
                safe_rel_type("CAUSES]->() MATCH (m) DETACH DELETE m //", RELS)

    def test_rejects_valid_identifier_not_in_whitelist(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(GraphGuardRejection):
                safe_label("WBDragon", LABELS)
            with self.assertRaises(GraphGuardRejection):
                safe_rel_type("EXPLODES_AT", RELS)

    def test_rejects_non_string(self):
        with redirect_stderr(io.StringIO()):
            for bad in (None, 42, ["WBEvent"]):
                with self.assertRaises(GraphGuardRejection):
                    safe_label(bad, LABELS)

    def test_reject_is_logged_to_stderr(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            try:
                safe_label("nope", LABELS)
            except GraphGuardRejection:
                pass
        self.assertIn("graph-guard REJECT", buf.getvalue())


class TestScope(unittest.TestCase):
    def test_accepts_nonempty(self):
        self.assertEqual(require_manuscript_scope("private_manuscript_v2"),
                         "private_manuscript_v2")

    def test_rejects_empty_and_none(self):
        for bad in ("", None, 0):
            with self.assertRaises(ValueError):
                require_manuscript_scope(bad)


class TestConfirmGate(unittest.TestCase):
    def test_assume_yes_proceeds_and_prints_preview(self):
        out = io.StringIO()
        with redirect_stdout(out):
            ok = confirm_destructive("plot-kb", ["Framework: 6"],
                                     assume_yes=True)
        self.assertTrue(ok)
        self.assertIn("Framework: 6", out.getvalue())

    def test_typed_match_proceeds(self):
        with redirect_stdout(io.StringIO()):
            ok = confirm_destructive("plot-kb", [], assume_yes=False,
                                     input_fn=lambda _: "plot-kb")
        self.assertTrue(ok)

    def test_typed_mismatch_aborts(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ok = confirm_destructive("plot-kb", [], assume_yes=False,
                                     input_fn=lambda _: "yes")
        self.assertFalse(ok)

    def test_eof_aborts(self):
        def _raise(_):
            raise EOFError
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ok = confirm_destructive("plot-kb", [], assume_yes=False,
                                     input_fn=_raise)
        self.assertFalse(ok)


# --- Fake driver for snapshot tests -----------------------------------------

class FakeResult:
    def __init__(self, records):
        self._records = records

    def __iter__(self):
        return iter(self._records)


class FakeTx:
    """Returns canned node records for the first run(), rels for the second."""
    def __init__(self, node_records, rel_records):
        self._queues = [node_records, rel_records]
        self.queries = []

    def run(self, query, **params):
        self.queries.append((query, params))
        return FakeResult(self._queues.pop(0))


class FakeSession:
    def __init__(self, tx):
        self._tx = tx

    def execute_read(self, fn):
        return fn(self._tx)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeDriver:
    def __init__(self, tx):
        self._tx = tx

    def session(self):
        return FakeSession(self._tx)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_writes_jsonl_with_counts(self):
        import datetime
        nodes = [
            {"eid": "4:abc:1", "labels": ["WBEvent"],
             "props": {"uid": "evt_1", "name": "Fire",
                       # non-JSON-native type must be stringified, not crash
                       "transaction_at": datetime.datetime(2026, 6, 10)}},
            {"eid": "4:abc:2", "labels": ["WBCharacter"],
             "props": {"uid": "char_1", "name": "Buck"}},
        ]
        rels = [
            {"rel_type": "PARTICIPATE_IN", "props": {"role": "agent"},
             "from_eid": "4:abc:2", "from_labels": ["WBCharacter"],
             "from_uid": "char_1", "from_name": "Buck",
             "to_eid": "4:abc:1", "to_labels": ["WBEvent"],
             "to_uid": "evt_1", "to_name": "Fire"},
        ]
        tx = FakeTx(nodes, rels)
        with tempfile.TemporaryDirectory() as td:
            result = snapshot_labels(FakeDriver(tx),
                                     {"WBEvent", "WBCharacter"},
                                     Path(td), note="unit test")
            self.assertEqual(result["node_count"], 2)
            self.assertEqual(result["rel_count"], 1)
            lines = [json.loads(l) for l in
                     Path(result["path"]).read_text().splitlines()]
        kinds = [l["type"] for l in lines]
        self.assertEqual(kinds, ["node", "node", "rel", "meta"])
        meta = lines[-1]
        self.assertEqual(meta["node_count"], 2)
        self.assertEqual(meta["rel_count"], 1)
        self.assertEqual(meta["note"], "unit test")
        # labels parameterized into both queries, sorted
        for _, params in tx.queries:
            self.assertEqual(params["labels"], ["WBCharacter", "WBEvent"])
        # rel endpoints restorable
        rel_line = lines[2]
        self.assertEqual(rel_line["from"]["uid"], "char_1")
        self.assertEqual(rel_line["to"]["uid"], "evt_1")


if __name__ == "__main__":
    unittest.main()
