#!/usr/bin/env python3
"""Tests for the shared GPU lease (A7 Phase 0).

The load-bearing tests are `test_cross_process_mutual_exclusion` and
`test_racy_double_acquire` — the whole point is that two consumers of the one Spark
Ollama never hold the GPU at once. The rest pin the kill-switch no-op, bounded-wait
behavior (raise vs degrade-proceed), crash-safe reclaim, aged-priority, and the
/api/ps liveness gate.

Run: python3 test_gpu_lease.py   (stdlib unittest; no external deps, no network
except the dead-port liveness test which expects a refused connection)
"""
import importlib
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_lease


def _mp_hold_worker(db_path, name, hold_s, out_q):
    """Picklable worker for the cross-PROCESS exclusion test: a real separate
    process acquires, records its [enter, leave] interval, holds, releases."""
    os.environ["COUNCIL_GPU_LEASE"] = "on"
    os.environ["COUNCIL_GPU_LEASE_DB"] = db_path
    os.environ["COUNCIL_GPU_LEASE_TTL"] = "60"
    importlib.reload(gpu_lease)
    try:
        with gpu_lease.acquire(name, model="m", wait=120, on_timeout="raise"):
            enter = time.time()
            time.sleep(hold_s)
            leave = time.time()
        out_q.put((enter, leave, "ok"))
    except gpu_lease.GpuBusy:
        out_q.put((0.0, 0.0, "busy"))


class GpuLeaseTest(unittest.TestCase):
    def setUp(self):
        self._fd, self._db = tempfile.mkstemp(suffix=".db")
        os.close(self._fd)
        self._saved = {k: os.environ.get(k) for k in (
            "COUNCIL_GPU_LEASE", "COUNCIL_GPU_LEASE_DB", "COUNCIL_GPU_LEASE_TTL",
            "COUNCIL_GPU_LEASE_STALE", "OLLAMA_URL")}
        os.environ["COUNCIL_GPU_LEASE"] = "on"
        os.environ["COUNCIL_GPU_LEASE_DB"] = self._db
        os.environ["COUNCIL_GPU_LEASE_TTL"] = "30"
        os.environ["COUNCIL_GPU_LEASE_STALE"] = "3600"
        importlib.reload(gpu_lease)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(self._db + suffix)
            except OSError:
                pass

    # --- kill-switch ---------------------------------------------------------
    def test_disabled_is_noop(self):
        os.environ["COUNCIL_GPU_LEASE"] = "off"
        importlib.reload(gpu_lease)
        with gpu_lease.acquire("x", model="m") as tok:
            self.assertIsNone(tok)
        self.assertFalse(gpu_lease.status()["enabled"])
        self.assertIsNone(gpu_lease.status()["held"])  # no rows written when off

    # --- capacity = 1 --------------------------------------------------------
    def test_busy_raises_when_held(self):
        conn = gpu_lease._connect()
        now = time.time()
        conn.execute("INSERT INTO gpu_slot VALUES(?,?,?,?,?)",
                     (gpu_lease.RESOURCE, "other", "m", now, now + 100))
        conn.close()
        with self.assertRaises(gpu_lease.GpuBusy):
            with gpu_lease.acquire("me", wait=1.0, on_timeout="raise"):
                self.fail("must not enter while held")

    def test_busy_degrades_when_proceed(self):
        conn = gpu_lease._connect()
        now = time.time()
        conn.execute("INSERT INTO gpu_slot VALUES(?,?,?,?,?)",
                     (gpu_lease.RESOURCE, "other", "m", now, now + 100))
        conn.close()
        entered = False
        with gpu_lease.acquire("me", wait=1.0, on_timeout="proceed"):
            entered = True
        self.assertTrue(entered)  # degraded-proceed runs anyway
        conn = gpu_lease._connect()
        outcomes = [r[0] for r in conn.execute("SELECT outcome FROM lease_log")]
        conn.close()
        self.assertIn("degraded-proceed", outcomes)

    def test_release_frees_slot(self):
        with gpu_lease.acquire("a", model="m"):
            self.assertEqual(gpu_lease.status()["held"]["holder"], "a")
        self.assertIsNone(gpu_lease.status()["held"])
        with gpu_lease.acquire("b", model="m"):  # now free
            self.assertEqual(gpu_lease.status()["held"]["holder"], "b")

    # --- crash-safe reclaim --------------------------------------------------
    def test_reclaim_expired_holder(self):
        conn = gpu_lease._connect()
        now = time.time()
        conn.execute("INSERT INTO gpu_slot VALUES(?,?,?,?,?)",
                     (gpu_lease.RESOURCE, "dead", "m", now - 100, now - 10))  # expired
        conn.close()
        with gpu_lease.acquire("live", wait=2.0, on_timeout="raise"):
            self.assertEqual(gpu_lease.status()["held"]["holder"], "live")

    # --- aged priority -------------------------------------------------------
    def test_aged_priority_oldest_wins(self):
        conn = gpu_lease._connect()
        now = time.time()
        conn.execute("INSERT INTO lease_wait VALUES(?,?,?)", ("tokA", "A", now - 5))
        conn.execute("INSERT INTO lease_wait VALUES(?,?,?)", ("tokB", "B", now - 1))
        # younger B may not take the free slot ahead of older A
        self.assertFalse(gpu_lease._try_claim(conn, "B", "m", "tokB", now, 30))
        # older A may
        self.assertTrue(gpu_lease._try_claim(conn, "A", "m", "tokA", now, 30))
        conn.close()

    # --- liveness ------------------------------------------------------------
    def test_check_alive_dead_raises(self):
        os.environ["OLLAMA_URL"] = "http://127.0.0.1:1"  # refused
        importlib.reload(gpu_lease)
        with self.assertRaises(gpu_lease.GpuUnavailable):
            with gpu_lease.acquire("voice", wait=1.0, on_timeout="raise",
                                   check_alive=True):
                self.fail("must not enter when resource is dead")

    # --- concurrency (load-bearing) ------------------------------------------
    def test_racy_double_acquire(self):
        """Two threads contend; the invariant is that never more than one holds at
        once (load-immune: asserts the safety property, not wall-clock liveness)."""
        state, lock = {"n": 0, "max": 0}, threading.Lock()

        def worker(name):
            try:
                with gpu_lease.acquire(name, wait=60, on_timeout="raise"):
                    with lock:
                        state["n"] += 1
                        state["max"] = max(state["max"], state["n"])
                    time.sleep(0.2)
                    with lock:
                        state["n"] -= 1
            except gpu_lease.GpuBusy:
                pass

        ts = [threading.Thread(target=worker, args=(f"t{i}",)) for i in range(2)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(state["max"], 1)  # >=1 proves progress; ==1 proves exclusion

    def test_cross_process_mutual_exclusion(self):
        q = multiprocessing.Queue()
        procs = [multiprocessing.Process(target=_mp_hold_worker,
                                         args=(self._db, f"p{i}", 0.3, q))
                 for i in range(5)]
        [p.start() for p in procs]
        [p.join(timeout=90) for p in procs]
        results = [q.get() for _ in procs]
        oks = [(e, l) for (e, l, s) in results if s == "ok"]
        self.assertEqual(len(oks), 5, f"all should acquire, got {results}")
        oks.sort()
        for i in range(1, len(oks)):
            self.assertLessEqual(oks[i - 1][1], oks[i][0] + 0.05,
                                 f"overlapping holds: {oks}")


    # --- bypass rot-guard (design risk #1) -----------------------------------
    def test_no_new_ungated_ollama_generate_callers(self):
        """Catch a NEW raw Ollama /api/generate caller that would bypass the lease.
        Route new local-inference through llm_backends._call_ollama (lease-gated),
        or add the file here with cause. The current allowlist's aux callers
        (wave16 title-map, metrics) are low-frequency, non-contention-driving, and
        slated for Phase-1 routing through the broker."""
        clerks_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        allow = {"llm_backends.py", "wave16_titlemap.py", "metrics_clerk.py",
                 "test_local_only.py", "test_gpu_lease.py"}  # last = this guard itself
        offenders = set()
        for root, _dirs, files in os.walk(clerks_dir):
            if any(p in root for p in ("venv", "site-packages", "node_modules")):
                continue
            for fn in files:
                if not fn.endswith(".py") or fn in allow:
                    continue
                try:
                    txt = open(os.path.join(root, fn), encoding="utf-8",
                               errors="ignore").read()
                except OSError:
                    continue
                if "api/generate" in txt:
                    offenders.add(os.path.relpath(os.path.join(root, fn), clerks_dir))
        self.assertEqual(offenders, set(),
                         f"new ungated Ollama caller(s) bypass the GPU lease: "
                         f"{offenders}. Route through _call_ollama or allowlist with cause.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
