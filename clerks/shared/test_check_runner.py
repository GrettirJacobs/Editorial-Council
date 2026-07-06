#!/usr/bin/env python3
"""Tests for check_runner.py (PC(4)) — stdlib only, queue seam stubbed."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_runner as cr  # noqa: E402

_PASS = 0
_FAIL = 0


def check(cond, msg):
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  ok   {msg}")
    else:
        _FAIL += 1
        print(f"  FAIL {msg}")


class QueueStub:
    def __init__(self):
        self.calls = []

    def __call__(self, args):
        self.calls.append(args)
        return 0

    def fps(self, verb):
        return [a[a.index("--fingerprint") + 1] for a in self.calls if a[0] == verb]


def _run(argv, stub):
    cr._queue, orig = stub, cr._queue
    try:
        return cr.main(argv)
    finally:
        cr._queue = orig


def test_pass_clears_base_fingerprint():
    q = QueueStub()
    with tempfile.TemporaryDirectory() as st:
        rc = _run(["--name", "w", "--state-dir", st, "--", sys.executable, "-c", "raise SystemExit(0)"], q)
    check(rc == 0, "runner exits 0 on executed check")
    check(q.fps("clear") == ["check:w"], "rc==0 clears check:w")
    check(q.fps("assert") == [], "no assert on pass")


def test_failure_asserts_with_priority():
    q = QueueStub()
    with tempfile.TemporaryDirectory() as st:
        rc = _run(["--name", "w", "--high", "--state-dir", st, "--", sys.executable, "-c", "raise SystemExit(2)"], q)
    check(rc == 0, "runner still exits 0 — failure lives in the queue, not unit state")
    check(q.fps("assert") == ["check:w"], "rc!=0 asserts check:w")
    a = q.calls[0]
    check(a[a.index("--priority") + 1] == "high", "--high → priority high")
    ctx = json.loads(a[a.index("--context") + 1])
    check(ctx["rc"] == 2, "context carries the wrapped rc")


def test_spawn_failure_asserts():
    q = QueueStub()
    with tempfile.TemporaryDirectory() as st:
        rc = _run(["--name", "w", "--state-dir", st, "--", "/nonexistent/binary-xyz"], q)
    check(rc == 0 and q.fps("assert") == ["check:w"], "unspawnable check asserts check:w")


def _report(path, findings):
    results = [{"check": {"kind": "phrase_forbidden", "doc": "X.md"},
                "result": {"findings": findings, "errors": []}}]
    with open(path, "w") as f:
        json.dump({"results": results}, f)


def test_findings_mode_asserts_suppresses_and_clears():
    q = QueueStub()
    with tempfile.TemporaryDirectory() as st, tempfile.TemporaryDirectory() as rep:
        report = os.path.join(rep, "2026-06-12.json")
        glob_arg = os.path.join(rep, "*.json")
        base = ["--name", "dc", "--state-dir", st, "--findings-json", glob_arg,
                "--", sys.executable, "-c", "raise SystemExit(0)"]
        _report(report, [{"doc": "A.md", "match": "stale", "line": 4}])
        _run(base, q)
        finding_asserts = [f for f in q.fps("assert") if f.startswith("check:dc:")]
        check(len(finding_asserts) == 1, "new finding asserts one fingerprint row")
        # repeat run, same finding at a DIFFERENT line (volatile key) → suppressed
        q2 = QueueStub()
        _report(report, [{"doc": "A.md", "match": "stale", "line": 9}])
        _run(base, q2)
        check([f for f in q2.fps("assert") if f.startswith("check:dc:")] == [],
              "repeat finding (line moved) is suppressed — SF-24")
        # finding fixed → cleared
        q3 = QueueStub()
        _report(report, [])
        _run(base, q3)
        check(finding_asserts[0] in q3.fps("clear"), "vanished finding auto-clears")


def test_findings_report_unreadable_asserts():
    q = QueueStub()
    with tempfile.TemporaryDirectory() as st, tempfile.TemporaryDirectory() as rep:
        rc = _run(["--name", "dc", "--state-dir", st,
                   "--findings-json", os.path.join(rep, "*.json"),
                   "--", sys.executable, "-c", "raise SystemExit(0)"], q)
    check(rc == 0 and "check:dc:report-unreadable" in q.fps("assert"),
          "missing findings report asserts report-unreadable")


def test_report_only_no_side_effects():
    q = QueueStub()
    with tempfile.TemporaryDirectory() as st:
        rc = _run(["--name", "w", "--state-dir", st, "--report-only",
                   "--", sys.executable, "-c", "raise SystemExit(1)"], q)
        check(rc == 0 and q.calls == [], "report-only makes no queue calls")
        check(not os.path.exists(os.path.join(st, "w.json")), "report-only writes no state")


def _run_all():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print(f"\n{_PASS} passed, {_FAIL} failed")
    return _FAIL == 0


if __name__ == "__main__":
    raise SystemExit(0 if _run_all() else 1)
