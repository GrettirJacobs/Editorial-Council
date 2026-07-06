#!/usr/bin/env python3
"""Aggregate test runner — runs every council test suite and reports green/red.

There is no single pytest root: the clerks run in isolated venvs with conflicting
heavyweight deps, and the suites are a mix of ``unittest.TestCase`` files and
self-contained custom-runner scripts. The one thing they share is that each
``test_*.py`` is a runnable that exit-codes its own result (39/40 today). So the
honest aggregator runs each file *as a file*, in its own directory, with the
right interpreter:

  * the clerk's own ``venv/bin/python3`` when it has one (heavyweight deps),
  * the orchestrator venv for ``clerks/shared`` (needs pydantic, no venv of its own),
  * system ``python3`` otherwise (stdlib-only suites + ``tools/``).

Scope = the release spine: ``clerks/*`` + ``clerks/shared`` + ``tools`` +
the repo-root ``scripts/`` (the fork-readiness / EC-cleanroom suites). The
research-only ``eval-harness`` suites (B4, non-gating) are intentionally excluded.

Discovery is **recursive** within the spine roots — a ``test_*.py`` nested in a
clerk's ``scripts/`` subdir (e.g. feedback-clerk, persona-drift-clerk) used to be
silently ungated by the old depth-1 glob; so were the root ``scripts/`` fork
suites. Recursion is filtered to skip vendored trees (any ``*venv*`` /
``site-packages`` / ``node_modules`` / ``__pycache__`` path component), which
otherwise drag in thousands of dependency test files.

Exit 0 iff every discovered suite passes. Used standalone or as the test rung of
``council ci`` (tools/ec_internal.py).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLERKS = ROOT / "clerks"
ORCH_VENV = CLERKS / "pipeline-orchestrator" / "venv" / "bin" / "python3"
PER_SUITE_TIMEOUT = 600  # seconds; the heaviest suites import large libs

# The release spine. eval-harness/, managers/, agents/, drafts/ are out of scope
# (research / non-shipped); scripts/ is in because the fork-readiness +
# EC-cleanroom suites live there.
SPINE_ROOTS = [CLERKS, ROOT / "tools", ROOT / "scripts"]

# Path components that mean "vendored / not first-party" — anything under one of
# these is excluded from recursive discovery.
_VENDORED = {"site-packages", "node_modules", "__pycache__"}


def _is_vendored(p: Path) -> bool:
    """True if any component of ``p`` is a venv / vendored dir.

    A bare substring match on ``venv`` catches ``venv``, ``.venv`` and the
    non-standard ``corpus_extract_venv`` the plot-clerk ships, without an
    enumeration that rots as new venvs appear.
    """
    return any("venv" in part or part in _VENDORED for part in p.parts)


def discover() -> list[Path]:
    files: list[Path] = []
    for root in SPINE_ROOTS:
        if not root.is_dir():
            continue
        files.extend(f for f in root.rglob("test_*.py") if not _is_vendored(f))
    return sorted(set(files))


def interpreter_for(test_dir: Path) -> str:
    own = test_dir / "venv" / "bin" / "python3"
    if own.exists():
        return str(own)
    if test_dir.name == "shared" and ORCH_VENV.exists():
        return str(ORCH_VENV)  # shared/contracts needs pydantic
    return sys.executable


def run_one(f: Path) -> tuple[bool, str, str]:
    interp = interpreter_for(f.parent)
    try:
        r = subprocess.run([interp, f.name], cwd=f.parent,
                           capture_output=True, text=True, timeout=PER_SUITE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT", f"TIMEOUT (exceeded {PER_SUITE_TIMEOUT}s)"
    if r.returncode == 0:
        return True, "ok", ""
    lines = (r.stdout + "\n" + r.stderr).strip().splitlines()
    short = next((l for l in reversed(lines) if l.strip()), f"exit {r.returncode}")
    # Keep the last 40 lines so a CI log names the failing test + its traceback,
    # not just the final summary count (which is opaque on a runner).
    return False, short, "\n".join(lines[-40:]) or f"exit {r.returncode}"


def main(argv: list[str] | None = None) -> int:
    files = discover()
    # Manifest: per-root counts make a whole-tree regression (a root that stops
    # matching) visible instead of a silently-shorter run.
    per_root = {
        root.relative_to(ROOT): sum(1 for f in files if root in f.parents)
        for root in SPINE_ROOTS if root.is_dir()
    }
    manifest = ", ".join(f"{r}={n}" for r, n in per_root.items())
    print(f"aggregate test runner — {len(files)} suites ({manifest})\n")
    failed: list[tuple[Path, str, str]] = []
    for f in files:
        ok, note, detail = run_one(f)
        rel = f.relative_to(ROOT)
        print(f"  {'✅' if ok else '❌'} {rel}" + ("" if ok else f"  — {note}"))
        if not ok:
            failed.append((rel, note, detail))
    print()
    if failed:
        print(f"❌ {len(failed)}/{len(files)} suites failed:")
        for rel, note, detail in failed:
            print(f"\n===== {rel} =====\n{detail}\n")
        return 1
    print(f"✅ all {len(files)} suites green")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
