#!/usr/bin/env python3
"""tools/sweep_watch.py — read-only liveness detector for a DETACHED sequential sweep.

WHY. The re-brief sweep (``tools/rebrief_orchestrator.py``) runs detached and
writes ZERO state files; its stdout log records only STAGE-level lines ("evaluate:
starting..."), so during a long per-chapter stage the log can look frozen for 30-40 min
while the pipeline is *healthily grinding* — the clerk subprocesses write per-chapter
JSON under the work dir, NOT the orchestrator log. On 2026-06-27 that exact gap led to a
healthy-but-slow sweep being misdiagnosed as STALLED and killed. The A13
``liveness_sentinel`` watches probes/timers/queue; nothing watched a hand-detached run.

THE RULE that would have prevented the error: judge liveness by the FRESHEST of two
signals — the orchestrator log mtime AND the newest output-file mtime under the work
being processed. "Log quiet 38m BUT a per-chapter file written 60s ago" = HEALTHY, not
stalled. So ``effective_age = min(log_age, work_age)``.

Read-only, $0, stdlib-only. It DETECTS, it never recovers (matches the sentinel's
read-only philosophy). Designed to be sentinel-consumable later via ``--json``.

Usage:
  python3 tools/sweep_watch.py --log scratchpad/rebrief_sweep_late378_minimax.log
  python3 tools/sweep_watch.py --work wuthering_heights        # no log; scan the work dir
  python3 tools/sweep_watch.py --json                          # machine-readable verdict
Exit: 0 healthy/slow/unknown-but-alive · 1 stalled · 3 not running.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clerks" / "shared"))
import paths  # noqa: E402  the OC_/IC_-safe multi-strategy work-dir resolver

FRESH_SECS = 300.0     # < this since last sign of life => HEALTHY
STALL_SECS = 1800.0    # >= this with NO sign of life => STALLED (30 min)
DEFAULT_PROC = "rebrief_orchestrator"

_WORK_MARKER = re.compile(r"^==\s+(\S+)\s*$", re.M)
_EXIT = {"healthy": 0, "slow": 0, "unknown": 0, "stalled": 1, "not_running": 3}


# ============================ pure / testable ================================ #
def parse_current_work(log_text: str) -> str | None:
    """The last ``== <slug>`` marker the orchestrator prints when it starts a work
    (rebrief_orchestrator.run_work). None if the log has no marker yet."""
    found = _WORK_MARKER.findall(log_text)
    return found[-1] if found else None


def newest_mtime(root: Path) -> float | None:
    """Max ``st_mtime`` over every file under ``root`` (recursive, read-only stat walk).

    This is the GROUND-TRUTH 'is the work advancing' signal — the per-chapter clerk
    JSON the orchestrator log never shows. None if ``root`` is missing or has no files."""
    if not root.exists():
        return None
    best: float | None = None
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        else:
                            m = e.stat(follow_symlinks=False).st_mtime
                            if best is None or m > best:
                                best = m
                    except OSError:
                        continue
        except OSError:
            continue
    return best


def classify(now: float, *, proc_alive: bool, log_mtime: float | None,
             work_mtime: float | None, fresh_secs: float = FRESH_SECS,
             stall_secs: float = STALL_SECS) -> dict:
    """The load-bearing rule: liveness = the FRESHEST of (log, work-file) signals.

    A frozen log with fresh work files is HEALTHY (the false-stall pattern that caused
    the misdiagnosis). Only when NEITHER signal has advanced past ``stall_secs``
    — and the process is alive — do we call it STALLED. A dead process is ``not_running``
    regardless (covers both 'finished' and 'died')."""
    ages: dict[str, float] = {}
    if log_mtime is not None:
        ages["log"] = max(0.0, now - log_mtime)
    if work_mtime is not None:
        ages["work"] = max(0.0, now - work_mtime)
    eff = min(ages.values()) if ages else None
    freshest = min(ages, key=ages.__getitem__) if ages else None
    if not proc_alive:
        status = "not_running"
    elif eff is None:
        status = "unknown"          # alive but no readable signal (no log, empty work dir)
    elif eff < fresh_secs:
        status = "healthy"
    elif eff < stall_secs:
        status = "slow"
    else:
        status = "stalled"
    return {"status": status, "ages": ages, "effective_age": eff,
            "freshest_signal": freshest}


# ============================ impure / process ================================ #
def find_processes(pattern: str) -> list[dict]:
    """``pgrep -af <pattern>`` -> [{'pid', 'argv'}]. Excludes this watcher itself."""
    try:
        out = subprocess.run(["pgrep", "-af", pattern], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    procs, self_pid = [], os.getpid()
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_s, _, argv = line.partition(" ")
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid == self_pid or "sweep_watch" in argv:
            continue
        procs.append({"pid": pid, "argv": argv})
    return procs


def parse_slugs_from_argv(argv: str) -> list[str]:
    """Best-effort slug list from an orchestrator command line: the positional args
    after the script path, up to the first ``--flag``."""
    slugs, seen_script = [], False
    for t in argv.split():
        if not seen_script:
            seen_script = t.endswith("rebrief_orchestrator.py")
            continue
        if t.startswith("-"):
            break
        slugs.append(t)
    return slugs


def _resolve_work_dir(slug: str, root: Path | None) -> Path:
    try:
        return paths.resolve_manuscript_dir(slug, root=root)
    except Exception:
        return (root or paths.MANUSCRIPTS_ROOT) / slug


# ============================ presentation =================================== #
def _fmt_age(secs: float | None) -> str:
    if secs is None:
        return "—"
    s = int(secs)
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{s // 60}m"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def _print_human(v: dict) -> None:
    icon = {"healthy": "🟢", "slow": "🟡", "stalled": "🔴",
            "not_running": "⚪", "unknown": "❔"}.get(v["status"], "?")
    print(f"{icon} sweep: {v['status'].upper()}")
    pids = v["pids"]
    print(f"   process /{v['proc_pattern']}/: "
          + (f"alive (pid {','.join(map(str, pids))})" if pids else "NOT running"))
    print(f"   current work: {v['current_work'] or '—'}")
    ages = v["ages"]
    print(f"   log age: {_fmt_age(ages.get('log'))}   "
          f"work-file age: {_fmt_age(ages.get('work'))}   "
          f"(freshest: {v['freshest_signal'] or '—'})")
    # The whole point: teach the false-stall pattern instead of repeating the mistake.
    if v["status"] == "healthy" and v["freshest_signal"] == "work" \
            and ages.get("log", 0) >= FRESH_SECS:
        print("   ✓ log looks frozen but work files are fresh — this is the FALSE-STALL "
              "pattern; the sweep is healthy. Do NOT kill it.")
    elif v["status"] == "slow":
        print("   · quiet but within tolerance — watch, don't kill; recheck in a few min.")
    elif v["status"] == "stalled":
        print("   ! NEITHER log nor work files advanced recently. Before assuming hung, "
              "check the pids' CPU (a giant book stage can be slow) — qwen idle-unloads "
              "between calls, so an empty /api/ps alone is NOT proof of a stall.")


# ============================ main =========================================== #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Read-only liveness check for a detached sweep")
    ap.add_argument("--log", help="sweep stdout log path (for log-mtime + current work)")
    ap.add_argument("--work", help="override current work slug (else parsed from --log / newest dir)")
    ap.add_argument("--proc", default=DEFAULT_PROC, help="process-name pattern to confirm liveness")
    ap.add_argument("--fresh-secs", type=float, default=FRESH_SECS)
    ap.add_argument("--stall-secs", type=float, default=STALL_SECS)
    ap.add_argument("--manuscripts-root", help="override MANUSCRIPTS_ROOT (testing)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    now = time.time()
    procs = find_processes(args.proc)

    log_mtime, current_work = None, args.work
    if args.log:
        lp = Path(args.log)
        if lp.exists():
            log_mtime = lp.stat().st_mtime
            if current_work is None:
                try:
                    current_work = parse_current_work(lp.read_text(errors="replace"))
                except OSError:
                    pass

    root = Path(args.manuscripts_root) if args.manuscripts_root else None
    candidate_slugs = [current_work] if current_work else \
        (parse_slugs_from_argv(procs[0]["argv"]) if procs else [])

    work_mtime, work_dir = None, None
    for slug in candidate_slugs:
        d = _resolve_work_dir(slug, root)
        m = newest_mtime(d)
        if m is not None and (work_mtime is None or m > work_mtime):
            work_mtime, work_dir, current_work = m, d, slug

    v = classify(now, proc_alive=bool(procs), log_mtime=log_mtime, work_mtime=work_mtime,
                 fresh_secs=args.fresh_secs, stall_secs=args.stall_secs)
    v.update({
        "proc_pattern": args.proc,
        "pids": [p["pid"] for p in procs],
        "current_work": current_work,
        "work_dir": str(work_dir) if work_dir else None,
        "log": args.log,
        "ages": {k: round(x, 1) for k, x in v["ages"].items()},
        "effective_age": round(v["effective_age"], 1) if v["effective_age"] is not None else None,
    })

    if args.json:
        print(json.dumps(v, indent=2))
    else:
        _print_human(v)
    return _EXIT.get(v["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
