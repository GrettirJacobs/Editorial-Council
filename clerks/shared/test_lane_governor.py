"""Tests for the cross-process free-tier lane governor.

All time-dependent paths take an injected ``now`` so the rpm refill, daily reset,
and spillover are deterministic (no sleeps). The concurrency property mirrors the
control table's: two connections to one db never over-draw a shared budget.

Run:  python3 -m unittest test_lane_governor -v
"""
import os
import tempfile
import unittest

import lane_governor as lg


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self.db = os.path.join(self._tmp, "lanes.db")
        self.conn = lg.connect(self.db)
        lg.init_schema(self.conn)

    def tearDown(self):
        self.conn.close()


class TestRegister(Base):
    def test_register_starts_full_bucket(self):
        lg.register_lane(self.conn, "groq", rpm=60, rpd=1000, now=1000.0)
        st = lg.status(self.conn, now=1000.0)["groq"]
        self.assertEqual(st["rpm_cap"], 60)
        self.assertEqual(st["tokens_available"], 60.0)  # full at registration
        self.assertEqual(st["daily_remaining"], 1000)

    def test_reregister_preserves_live_counters(self):
        lg.register_lane(self.conn, "groq", rpm=60, rpd=1000, now=1000.0)
        for _ in range(5):
            lg.reserve(self.conn, "groq", now=1000.0)
        # re-register (e.g. on restart) must not reset the spent budget
        lg.register_lane(self.conn, "groq", rpm=60, rpd=1000, now=1000.0)
        st = lg.status(self.conn, now=1000.0)["groq"]
        self.assertEqual(st["calls_today"], 5)
        self.assertEqual(st["tokens_available"], 55.0)


class TestRpmBucket(Base):
    def test_bucket_drains_then_blocks(self):
        lg.register_lane(self.conn, "x", rpm=3, rpd=1000, now=0.0)
        # 3 tokens at t=0, all consumed in the same instant
        self.assertTrue(lg.reserve(self.conn, "x", now=0.0))
        self.assertTrue(lg.reserve(self.conn, "x", now=0.0))
        self.assertTrue(lg.reserve(self.conn, "x", now=0.0))
        self.assertFalse(lg.reserve(self.conn, "x", now=0.0))  # bucket empty

    def test_bucket_refills_over_time(self):
        lg.register_lane(self.conn, "x", rpm=60, rpd=1000, now=0.0)  # 1 token/sec
        for _ in range(60):
            lg.reserve(self.conn, "x", now=0.0)
        self.assertFalse(lg.reserve(self.conn, "x", now=0.0))  # empty at t=0
        self.assertTrue(lg.reserve(self.conn, "x", now=2.0))   # ~2 tokens refilled by t=2

    def test_bucket_caps_at_rpm(self):
        lg.register_lane(self.conn, "x", rpm=10, rpd=1000, now=0.0)
        # long idle must not let the bucket exceed its cap
        st = lg.status(self.conn, now=10_000.0)["x"]
        self.assertEqual(st["tokens_available"], 10.0)


class TestDailyCap(Base):
    def test_daily_cap_blocks_when_reached(self):
        lg.register_lane(self.conn, "x", rpm=10_000, rpd=5, now=100.0)
        for _ in range(5):
            self.assertTrue(lg.reserve(self.conn, "x", now=100.0))
        self.assertFalse(lg.reserve(self.conn, "x", now=100.0))  # daily cap hit (tokens left)

    def test_daily_counter_resets_on_utc_day_change(self):
        lg.register_lane(self.conn, "x", rpm=10_000, rpd=2, now=100.0)
        lg.reserve(self.conn, "x", now=100.0)
        lg.reserve(self.conn, "x", now=100.0)
        self.assertFalse(lg.reserve(self.conn, "x", now=100.0))   # day 1 exhausted
        next_day = 100.0 + 86_400          # +24h → next UTC day
        self.assertTrue(lg.reserve(self.conn, "x", now=next_day))  # counter reset


class TestSpillover(Base):
    def test_pick_spills_to_next_when_first_exhausted(self):
        lg.register_lane(self.conn, "a", rpm=1, rpd=1000, now=0.0)
        lg.register_lane(self.conn, "b", rpm=1, rpd=1000, now=0.0)
        self.assertEqual(lg.pick_and_reserve(self.conn, ["a", "b"], now=0.0), "a")  # a's 1 token
        self.assertEqual(lg.pick_and_reserve(self.conn, ["a", "b"], now=0.0), "b")  # a empty → b
        self.assertIsNone(lg.pick_and_reserve(self.conn, ["a", "b"], now=0.0))      # both empty

    def test_pick_preference_order(self):
        lg.register_lanes(self.conn, {
            "p1": {"rpm": 10, "rpd": 1000},
            "p2": {"rpm": 10, "rpd": 1000},
        }, now=0.0)
        # preferred lane is taken first while it has budget
        self.assertEqual(lg.pick_and_reserve(self.conn, ["p1", "p2"], now=0.0), "p1")

    def test_unknown_provider_reserves_false(self):
        self.assertFalse(lg.reserve(self.conn, "nope", now=0.0))
        self.assertIsNone(lg.pick_and_reserve(self.conn, ["nope"], now=0.0))


class TestCrossProcessShared(Base):
    def test_two_connections_share_one_budget(self):
        # the property that matters: two independent connections (≈ two processes)
        # draw from ONE shared daily budget and never over-draw it.
        lg.register_lane(self.conn, "x", rpm=10_000, rpd=10, now=0.0)
        c2 = lg.connect(self.db)
        try:
            granted = 0
            for i in range(20):
                conn = self.conn if i % 2 == 0 else c2
                if lg.reserve(conn, "x", now=0.0):
                    granted += 1
            self.assertEqual(granted, 10)  # exactly the shared daily cap, not 2x
        finally:
            c2.close()


class TestDefaultLanes(Base):
    def test_default_lanes_register_and_are_no_train(self):
        lg.register_lanes(self.conn, now=0.0)
        st = lg.status(self.conn, now=0.0)
        self.assertEqual(set(st), set(lg.LANES))
        # the shipped defaults must all be no-train providers (PD content still,
        # but never a training-on-input free tier as a default lane)
        self.assertTrue(all(cfg["trains_on_input"] is False for cfg in lg.LANES.values()))


if __name__ == "__main__":
    unittest.main()
