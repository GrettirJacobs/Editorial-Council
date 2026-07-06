#!/usr/bin/env python3
"""``council ci`` — the EC-internal exit-ladder fitness function (Development_Plan §1).

EC-internal asks one falsifiable question: **does the OSR council actually work?**
This is its *executable* form (green/red), so "operational" is measured, not
asserted. Three rungs, all must pass:

  1. preflight  — `council doctor` reports no FAIL (the checkout is wired up).
  2. tests      — every release-spine suite is green (tools/run_all_tests.py).
  3. cleanroom  — the EC-cleanroom (exit-ladder rung 2) gate is real and green
                  (tools/ec_cleanroom.py): the public materializer's release gate
                  (name-denylist + by-content overlap tripwire + prose scrub) runs
                  over a committed completed-work fixture and both certifies a clean
                  work AND blocks an injected verbatim leak. Pure stdlib, offline.
  4. smoke      — the stranger-on-a-clean-box smoke passes (tools/stranger_smoke.py):
                  fresh-clone layout + a bundled PD work + a no-keys dry-run that
                  builds the full pipeline DAG and passes preflight.

By default the smoke runs ``--skip-inference`` so the gate is fast, deterministic,
and safe to run anywhere (it does not touch a local model — no collision with the
production sweep on :11435). ``council ci --full`` adds the real-inference rungs:

  D/E. stranger_smoke real inference   — a live local model round-trip + the
       editorial evaluate-backend schema (a single call each).
  4.   real end-to-end brief (e2e_brief)— the *real* pipeline runs on a tiny
       bundled fixture with a local model and a real ``editorial_brief.md`` is
       asserted out the other end. This is the honest form of EC-internal: the audit found the default gate certified only a dry-run *plan* (no
       clerk run, no brief asserted); this rung measures the deliverable.

``--full`` is the true fresh-machine certification. Goodhart guard: every rung
runs the *real* thing (real dry-run DAG by default; real stages + a real brief
under ``--full``), not a proxy.

Exit 0 iff all rungs pass.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import doctor          # noqa: E402
try:
    import ec_phase4   # noqa: E402  (maintainer-only rung-3 ledger; absent in the public export)
except ImportError:
    ec_phase4 = None
import run_all_tests   # noqa: E402


def _rung(name: str, ok: bool) -> bool:
    print(f"\n{'='*60}\n[{'PASS' if ok else 'FAIL'}] rung: {name}\n{'='*60}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EC-internal fitness function")
    ap.add_argument("--full", action="store_true",
                    help="run the real-inference smoke rungs (phases D/E) too")
    args = ap.parse_args(argv)

    results: dict[str, bool] = {}

    # Rung 1 — preflight (no FAIL).
    print("\n### rung 1/3 — preflight (council doctor)")
    doc = doctor.run_checks()
    for lvl, n, d in doc:
        print(f"  {doctor._GLYPH[lvl]} {n:<16} {d}")
    results["preflight"] = _rung("preflight", not any(r[0] == doctor.FAIL for r in doc))

    # Rung 2 — full test suite.
    print("\n### rung 2/4 — test suite")
    results["tests"] = _rung("tests", run_all_tests.main([]) == 0)

    # Rung 3 — EC-cleanroom (exit-ladder rung 2): the public-materializer release
    # gate, asserted over a committed fixture. Offline + deterministic → default rung.
    # Maintainer-only: the public export excludes the fork release machinery, so the
    # rung self-skips (passes) when ec_cleanroom.py is absent.
    _cleanroom = ROOT / "tools" / "ec_cleanroom.py"
    if _cleanroom.exists():
        print("\n### rung 3/4 — EC-cleanroom (materialize→verify)")
        clean = subprocess.run([sys.executable, str(_cleanroom)], cwd=ROOT)
        results["cleanroom"] = _rung("cleanroom", clean.returncode == 0)
    else:
        print("\n### rung 3/4 — EC-cleanroom — SKIP (release machinery not present)")

    # Leak linter (Phase-3 data-segregation acceptance test) — REPORT-ONLY for now.
    # Pre-segregation the tracked tree still carries family prose (the cascade cache
    # + un-scrubbed derived artifacts), so making this a BLOCKER would red the daily
    # --full bank for a known-pending cleanup. It prints the current leak surface
    # each run; once Move B + the 25-file scrub land and `leak_linter --tracked` goes
    # green, promote it: add to `results` and pass `--require-corpus` (fail-closed).
    # (Gemini-audit leak_linter_gap): the root-asymmetry false-green
    # is CLOSED — private_corpus_roots() now unions the on-disk ^0[234]_
    # never-ship dirs build_fork_export --verify also rglobs, so for the
    # private/never-ship boundary the gates are aligned; the only remaining blocker
    # to promotion is the scrub itself going green.
    print("\n### leak linter (report-only — Phase-3 segregation acceptance test)")
    try:
        leak = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "leak_linter.py"), "--tracked", "--summary"],
            cwd=ROOT)
        print(f"  (exit={leak.returncode}; report-only — not gating until the "
              f"segregation completes)")
    except Exception as e:  # noqa: BLE001 — a report must never break the gate
        print(f"  (leak linter report skipped: {e})")

    # Brief render validator (RQ5) — GATING since. The post-drain
    # producer batch landed: Build C applied Diffs 1-6 (briefing_clerk render fixes
    # drama-pov-tense, resist-primary, pov-pole, journey-descent + the reasoning caps),
    # all 53 affected briefs re-rendered, and `--all --deep --strict` went green
    # corpus-wide (292 briefs). It is now the read-side acceptance test: a render
    # regression reds the gate. Read-only over the rendered briefs — no model, no :11435
    # collision. Completes the leak_linter-style report-only→promote arc.
    print("\n### rung — brief render validator (RQ5, gating since)")
    render = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "brief_render_validator.py"),
         "--all", "--deep", "--strict"], cwd=ROOT)
    results["render"] = _rung("render", render.returncode == 0)

    # Continuity verifier (B3 Stage-0) — GATING from the start. The
    # deterministic structural-continuity gate over the plot-clerk SQLite fact
    # registry (scene_graph.py): validity-interval contradictions, backward
    # requires_fact edges, dependency cycles. SQL + stdlib graphlib, no model, no
    # :11435 collision. Green corpus-wide on first run (16 persisted project DBs, 0
    # blockers) so it is promoted directly (skips the report-only phase). HONEST
    # SCOPE: only cotw + wf carry facts + dependency edges today, so the checks are
    # substantive on those two; the other 14 are scene-only (0 dep / 0 facts) and the
    # verifier is a no-op on them until the 47-work run populates facts+edges (GATE B),
    # at which point this same rung auto-widens. It pins the 2 fact-bearing works clean
    # as a regression guard now. GATE A (0 FP on cotw+wf + exact-catch of planted
    # corruptions) is in tools/test_continuity_verifier.py (covered by the tests rung).
    print("\n### rung — continuity verifier (B3 Stage-0, gating since)")
    continuity = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "continuity_verifier.py"),
         "--all", "--strict"], cwd=ROOT)
    results["continuity"] = _rung("continuity", continuity.returncode == 0)

    # Rung 4 — stranger smoke.
    print("\n### rung 4/4 — stranger smoke" + ("" if args.full else " (--skip-inference)"))
    cmd = [sys.executable, str(ROOT / "tools" / "stranger_smoke.py")]
    if not args.full:
        cmd.append("--skip-inference")
    smoke = subprocess.run(cmd, cwd=ROOT)
    results["smoke"] = _rung("smoke", smoke.returncode == 0)

    # Rung 5 — real end-to-end brief (--full only; needs a local GPU + model).
    if args.full:
        print("\n### rung 5/5 — real end-to-end brief (e2e_brief)")
        e2e = subprocess.run([sys.executable, str(ROOT / "tools" / "e2e_brief.py")],
                             cwd=ROOT)
        results["e2e_brief"] = _rung("e2e_brief", e2e.returncode == 0)

    green = all(results.values())
    # Honest headline (A5): the DEFAULT gate (--skip-inference) proves the structural
    # DAG + tests + cleanroom, but runs NO clerk and asserts NO brief — so a default
    # green must never read as an operational / real-brief certification. Only --full
    # (rung 5, e2e_brief) certifies a real editorial_brief.md.
    mode = "real-brief certified" if args.full else "structural — dry-run DAG, NOT a real-brief cert"
    print(f"\n{'='*60}")
    print(f"EC-internal: {'✅ GREEN' if green else '❌ RED'} ({mode})")
    for n, ok in results.items():
        print(f"  {'✅' if ok else '❌'} {n}")
    if green and not args.full:
        print("  run `council ci --full` for the real-brief fresh-machine certification "
              "(rung 5 asserts a real editorial_brief.md with >=1 critical dimension).")
    print('='*60)

    # Exit-ladder rung-3 (EC-Phase4-ready): record today's {ci_green, board} snapshot
    # and surface the rolling N-day error budget. Best-effort — the rung-3 ledger must
    # never fail the EC-internal gate it observes.
    try:
        if ec_phase4 is None:
            raise RuntimeError("ec_phase4 not present (public export) — rung-3 ledger skipped")
        ec_phase4.CI_STATUS.parent.mkdir(parents=True, exist_ok=True)
        # Sticky ci_full: a real-brief (--full) run banks full=true for the
        # day; a LATER non-full run (a manual `council ci` after the --full timer) must
        # not demote it. Keep `full` monotone-true for today across both surfaces
        # (ci_status.json here + the ledger in record_today). `green` stays live so a
        # later genuinely-red run still fails the day — only run-type is sticky.
        today_iso = _dt.date.today().isoformat()
        prior_full = False
        try:
            prev = json.loads(ec_phase4.CI_STATUS.read_text())
            prior_full = prev.get("date") == today_iso and bool(prev.get("full"))
        except (OSError, json.JSONDecodeError):
            prior_full = False
        effective_full = bool(args.full) or prior_full
        ec_phase4.CI_STATUS.write_text(json.dumps(
            {"date": today_iso, "green": green, "full": effective_full}) + "\n")
        ec_phase4.record_today(green, ci_full=effective_full)
        ec_phase4._print_verdict(ec_phase4.verdict())
    except Exception as e:  # noqa: BLE001 — never let the rung-3 ledger break the gate
        print(f"  (ec_phase4 rung-3 record skipped: {e})")

    return 0 if green else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
