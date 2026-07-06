"""A11 Inc-3 — tests for series_merge (the bounded cross-volume rollup).

The two-pronged kill-criterion (REPORT_4 Inc-3 + the adversarial reshape):
  (A) BOUND   — the carried-forward typed state stays under a fixed char cap
                regardless of volume count N (the context-collapse risk).
  (B) FIDELITY — a low-frequency promise planted in vol 2 and paid off in vol 11
                stays recoverable AFTER vol 12, via the span-pointer index, even
                though it is NOT present in the bounded inline digest.

Synthetic fixtures only — no model call, no pipeline run, decoupled from the
real (in-flight) Dumas ingest. Stdlib unittest.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import series_merge


def _synthetic_series(n_volumes: int) -> list[dict]:
    """N volumes; each adds a recurring hero, a volume-local entity, and an
    open promise. Enough material that a tight digest cap must truncate."""
    vols = []
    for i in range(1, n_volumes + 1):
        vols.append({
            "volume_index": i,
            "entities": [
                {"name": "d'Artagnan", "type": "character"},   # recurs every volume
                {"name": f"Minor Noble {i}", "type": "character"},
            ],
            "promises": [
                {"id": f"p_thread_{i}", "text": f"A scheme is set in motion in volume {i}",
                 "span": f"v{i}:ch3:p2"},
            ],
        })
    return vols


class TestBoundProng(unittest.TestCase):
    def test_digest_bounded_regardless_of_N(self):
        cap = 300
        # The invariant must hold at every series length, not just the largest.
        for n in (1, 3, 7, 12):
            merged = series_merge.merge_series(_synthetic_series(n), digest_char_cap=cap)
            self.assertLessEqual(len(merged["bounded_digest"]), cap,
                                 f"digest exceeded cap at N={n}")

    def test_large_series_truncates_with_recovery_marker(self):
        merged = series_merge.merge_series(_synthetic_series(12), digest_char_cap=300)
        self.assertLessEqual(len(merged["bounded_digest"]), 300)
        self.assertIn("recoverable via span_pointer_index", merged["bounded_digest"])


class TestFidelityProng(unittest.TestCase):
    def test_vol2_promise_paid_vol11_recoverable_after_vol12(self):
        vols = _synthetic_series(12)
        # Plant a single low-frequency promise in vol 2, pay it off in vol 11.
        vols[1]["promises"].append(
            {"id": "p_milady_secret", "text": "Milady's true identity is hinted",
             "span": "v2:ch5:p7"})
        vols[10]["payoffs"] = [{"promise_id": "p_milady_secret", "span": "v11:ch9:p1"}]

        merged = series_merge.merge_series(vols, digest_char_cap=300)

        # FIDELITY: recoverable via the span pointer, with full provenance.
        entry = series_merge.recover_promise(merged, "p_milady_secret")
        self.assertIsNotNone(entry)
        self.assertEqual(entry["planted_volume"], 2)
        self.assertEqual(entry["planted_span"], "v2:ch5:p7")
        self.assertEqual(entry["status"], "paid")
        self.assertEqual(entry["paid_volume"], 11)

        # ...AND it is recovered via the POINTER, not because it sat inline: a paid
        # promise is not in open_promises, so it cannot appear in the bounded digest.
        self.assertNotIn("p_milady_secret", merged["bounded_digest"])
        self.assertNotIn("Milady's true identity", merged["bounded_digest"])

    def test_unknown_promise_recovers_none(self):
        merged = series_merge.merge_series(_synthetic_series(3))
        self.assertIsNone(series_merge.recover_promise(merged, "p_nonexistent"))


class TestRollupBasics(unittest.TestCase):
    def test_entity_merged_across_volumes(self):
        merged = series_merge.merge_series(_synthetic_series(4))
        hero = merged["entity_map"]["d'artagnan"]
        self.assertEqual(hero["first_volume"], 1)
        self.assertEqual(sorted(hero["volumes"]), [1, 2, 3, 4])
        self.assertEqual(hero["mentions"], 4)

    def test_out_of_order_volumes_sorted(self):
        merged = series_merge.merge_series([
            {"volume_index": 3, "entities": [{"name": "Hero"}]},
            {"volume_index": 1, "entities": [{"name": "Hero"}]},
        ])
        self.assertEqual(merged["volume_indices"], [1, 3])
        self.assertEqual(merged["entity_map"]["hero"]["first_volume"], 1)

    def test_non_string_entity_name_coerced(self):
        merged = series_merge.merge_series(
            [{"volume_index": 1, "entities": [{"name": ["Paris", "France"]}]}])
        self.assertIn("paris france", merged["entity_map"])

    def test_empty_input(self):
        merged = series_merge.merge_series([])
        self.assertEqual(merged["n_volumes"], 0)
        self.assertEqual(merged["bounded_digest"], "")
        self.assertEqual(merged["entity_map"], {})

    def test_deterministic(self):
        a = series_merge.merge_series(_synthetic_series(5))
        b = series_merge.merge_series(_synthetic_series(5))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
