#!/usr/bin/env python3
"""Brief-staleness guard — a deterministic check that a work's editorial_brief.md
is not OLDER than the analysis-clerk code that produced it.

The recurring "staleness tax": a clerk fix ships, but the canonical briefs the
council debates were generated BEFORE the fix and are never regenerated — so the
council re-debates already-fixed defects and every session-start mine re-surfaces
them as "fresh."/338/360/361/362 all hit this; the grounding found
the entire DESIGN.md L2 backlog (framework floor #1, arc-health #2, alias-resolver
#6, controlling-idea gate #9) was SHIPPED, yet the 06-18..06-23 briefs still carried
the pre-fix output (huck/jane/wuthering pacing read 0.0 dialogue everywhere).

This is a missing MONITOR + a debate GUARD, not a clerk bug fix — the engine is
behaving correctly; regenerating the brief is the intended, idempotent remediation
(mirrors sft_staleness.py's deadman idiom). The CHECK is deterministic, $0, no
network, no LLM; the remediation re-runs the analysis stages $0 local AND — since
PD(5)/SF-19 closed (: briefing/Athena now honours --model) — the brief RENDER
too, so a full `pipeline.py run <slug> --force --local-only --model qwen` is $0
end-to-end. (A cloud tier — `--model minimax|deepseek` — stays available for quality.)

Two consumers:
  * a recommend-only REPORT — FRESH/STALE per debate-candidate work, and which
    EXISTING debates rest on a now-stale brief (`--debates`), so the NON-SKIPPABLE
    session-start mine can skip stale findings instead of re-triaging them;
  * a `should_debate(slug)` API the debate driver consults (staged behind
    `debate_driver --skip-stale`, default OFF) so a NEW debate never runs on a
    brief older than the latest analysis-clerk fix.

Staleness signal (authoritative, git-first):
    stale  ⇔  brief_mtime  <  latest_analysis_clerk_code_change − grace
The code-change time is the latest git commit touching the analysis-clerk dirs
(committer-date — clone-stable, unlike fs mtime); fallback is the newest .py mtime
under those dirs; if NEITHER resolves the verdict is UNKNOWN and the guard FAILS
OPEN (never STALE) so it can never wrongly block every debate.

Proxy honesty (the signal is brief_mtime vs code-change-time — NOT a content hash):
  * a missing brief reads NO_BRIEF (the driver filters these upstream); an
    undeterminable code time reads UNKNOWN — neither ever reads as debate-blocking;
  * STUCK-STALE: a fix that lands in a clerk HELPER module (not the stage main
    script) trips this guard, but `pipeline.py run <slug>` will NOT re-run that
    stage (the engine's is_done hashes only the MAIN script) — clear it with
    `--force`;
  * FALSE-FRESH: re-rendering ONLY briefing advances the brief mtime even if the
    upstream analysis JSON is still pre-fix. The standard re-brief re-runs the
    analysis stages, so this is an edge case, not the normal path — but the verdict
    trusts a brief regen reflects a real re-analysis.

⚠️ CAUTION (the --skip-stale enforcement path): when the latest analysis-clerk
commit post-dates EVERY brief — the current state, 9/9 candidates STALE — flipping
`debate_driver --skip-stale` ON skips 100% of candidates and HALTS the debate KB
until the corpus is re-briefed. Re-brief first (since/SF-19-closed the
re-brief is $0 end-to-end on `--local-only --model qwen`). This is a legitimate all-stale
halt, distinct from the UNKNOWN fail-open path. The guard is staged OFF for exactly
this reason.

Usage:
  python3 brief_staleness.py                 # FRESH/STALE for every done-PD debate candidate
  python3 brief_staleness.py --debates       # which existing debates rest on a stale brief
  python3 brief_staleness.py --slug huck_finn # one work's verdict
  python3 brief_staleness.py --json
  python3 brief_staleness.py --grace-hours 24 # tolerate a 24h brief/commit skew before STALE
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANUSCRIPTS_ROOT = Path(os.environ.get("MANUSCRIPTS_ROOT", ROOT / "manuscripts"))
DEFAULT_DISPATCH_DB = ROOT / "clerks" / "distribution-clerk" / "logs" / "dispatch.db"
DEBATES_ROOT = ROOT / "clerks" / "feedback-clerk" / "debates"

# Analysis-clerk source dirs whose code produces brief content. A commit touching
# ANY of these means briefs generated before it may no longer reflect the analysis
# (the/360/361/362 fixes all live here). The user-tunable; only dirs that exist
# are watched, so a rename never silently empties the set into a false FRESH.
ANALYSIS_CLERK_DIRS = [
    "clerks/briefing-clerk", "clerks/outline-clerk", "clerks/continuity-clerk",
    "clerks/character-clerk", "clerks/plot-clerk", "clerks/theme-clerk",
    "clerks/voice-clerk", "clerks/pacing-clerk", "clerks/style-guide-clerk",
    "clerks/worldbuilding-clerk", "clerks/world-inventor-clerk",
    "clerks/manuscript-io-clerk",
    # Shared brief-content modules: grounding.py (the/372 grounding +
    # INTERPRETIVE-tier logic) + llm_backends.py (backend dispatch /
    # think-leak strip) directly shape brief content but live outside any clerk
    # dir, so a change there was silently invisible to staleness. Dir-granular
    # (the list filters on is_dir), so pure-infra siblings (gpu_lease/paths) also
    # trip it — accepted: this monitor errs toward STALE, never false-FRESH.
    "clerks/shared",
]

GRACE_SECONDS_DEFAULT = 0.0

# Exclude non-brief-content files from the code-change signal so a test-only,
# requirements-only, or docstring/README-only commit does NOT mark every brief
# STALE (the review's over-broad-signal finding). This narrows the dir
# signal toward the engine's own notion of "would re-run" (pipeline._hash_clerk_
# script hashes the stage main script). NOTE it stays dir-granular: a helper-module
# (.py) change still trips it — intentionally conservative for an advisory monitor,
# but it means a brief flagged STALE by a helper-only fix may need `--force` to
# clear (the engine's is_done hashes only the MAIN script — see should_debate docs).
_GIT_CONTENT_EXCLUDES = [
    ":(exclude,glob)**/test_*.py", ":(exclude,glob)**/*_test.py",
    ":(exclude,glob)**/requirements*.txt", ":(exclude,glob)**/*.md",
]


def _is_noncontent_py(p: Path) -> bool:
    """fs-fallback analogue of the git excludes: test files are not brief content."""
    n = p.name
    return n.startswith("test_") or n.endswith("_test.py")


# ============================ pure / testable =================================

def staleness_verdict(brief_mtime: float | None, code_mtime: float | None, *,
                      grace_s: float = GRACE_SECONDS_DEFAULT,
                      slug: str | None = None) -> dict:
    """Pure verdict (no I/O). ``level`` ∈ {fresh, stale, no_brief, unknown}.

    no_brief: brief absent (driver filters these upstream; reported for completeness).
    unknown:  code-change time undeterminable → FAIL-OPEN (never stale) so the guard
              can never wrongly block every debate.
    """
    base = {"slug": slug, "brief_mtime": brief_mtime, "code_mtime": code_mtime,
            "grace_s": grace_s}
    if brief_mtime is None:
        return {**base, "level": "no_brief",
                "recommendation": "No editorial_brief.md — not a debate candidate."}
    if code_mtime is None:
        return {**base, "level": "unknown",
                "recommendation": "Could not determine the analysis-clerk code-change "
                                  "time (git + fs both failed); treating as NOT stale "
                                  "(fail-open — the guard never blocks on uncertainty)."}
    gap = code_mtime - brief_mtime  # > 0 ⇒ code newer than brief ⇒ stale
    stale = gap > grace_s
    v = {**base, "level": "stale" if stale else "fresh",
         "age_gap_hours": round(gap / 3600.0, 1)}
    label = slug or "<slug>"
    v["recommendation"] = (
        (f"STALE: brief predates the latest analysis-clerk change by "
         f"{v['age_gap_hours']}h — re-brief (`pipeline.py run {label} --force`; --force "
         f"because a helper-module fix won't re-trigger the engine's main-script is_done) "
         f"so it reflects the shipped fixes before it is debated. NB: SF-19 closed "
         f" — `--local-only --model qwen` re-briefs $0 end-to-end; a cloud "
         f"tier (`--model minimax|deepseek`) stays available for render quality.")
        if stale else
        "FRESH: brief is newer than the latest analysis-clerk change."
    )
    return v


# ============================ I/O ============================================

def latest_code_mtime(root: Path = ROOT,
                      dirs: list[str] = ANALYSIS_CLERK_DIRS) -> float | None:
    """Epoch seconds of the latest analysis-clerk code change. git committer-date
    first (authoritative + clone-stable); newest non-venv .py mtime fallback; None
    if neither resolves (→ verdict 'unknown' → fail-open)."""
    rel_dirs = [d for d in dirs if (Path(root) / d).is_dir()]
    if not rel_dirs:
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "log", "-1", "--format=%ct", "--",
             *rel_dirs, *_GIT_CONTENT_EXCLUDES],
            capture_output=True, text=True, timeout=15)
        s = out.stdout.strip()
        if out.returncode == 0 and s.isdigit():
            return float(s)
    except (OSError, subprocess.SubprocessError):
        pass
    # fs fallback: newest brief-content .py under the dirs (skip vendored + tests)
    newest: float | None = None
    for d in rel_dirs:
        for p in (Path(root) / d).rglob("*.py"):
            sp = str(p)
            if "/venv/" in sp or "/site-packages/" in sp or _is_noncontent_py(p):
                continue
            try:
                m = p.stat().st_mtime
            except OSError:
                continue
            if newest is None or m > newest:
                newest = m
    return newest


def brief_path(slug: str, manuscripts_root: Path = MANUSCRIPTS_ROOT) -> Path | None:
    """manuscripts/<slug>/editorial_brief.md (bare-slug only — matches
    debate_brief.resolve_brief / debate_driver, which skip OC_ subdir works)."""
    cand = Path(manuscripts_root) / slug / "editorial_brief.md"
    return cand if cand.is_file() else None


def brief_mtime(slug: str, manuscripts_root: Path = MANUSCRIPTS_ROOT) -> float | None:
    p = brief_path(slug, manuscripts_root)
    if p is None:
        return None
    try:
        return p.stat().st_mtime
    except OSError:
        return None


def verdict_for_slug(slug: str, *, root: Path = ROOT,
                     manuscripts_root: Path = MANUSCRIPTS_ROOT,
                     code_mtime: float | None = None,
                     grace_s: float = GRACE_SECONDS_DEFAULT) -> dict:
    if code_mtime is None:
        code_mtime = latest_code_mtime(root)
    return staleness_verdict(brief_mtime(slug, manuscripts_root), code_mtime,
                             grace_s=grace_s, slug=slug)


def should_debate(slug: str, *, root: Path = ROOT,
                  manuscripts_root: Path = MANUSCRIPTS_ROOT,
                  code_mtime: float | None = None,
                  grace_s: float = GRACE_SECONDS_DEFAULT) -> bool:
    """The debate-driver guard: True unless the brief is STALE. fresh / unknown /
    no_brief all return True (fail-open — never block a debate on uncertainty)."""
    return verdict_for_slug(slug, root=root, manuscripts_root=manuscripts_root,
                            code_mtime=code_mtime, grace_s=grace_s)["level"] != "stale"


def _done_pd_slugs(dispatch_db: Path = DEFAULT_DISPATCH_DB) -> list[str]:
    """Read-only done-PD slugs (mirrors debate_driver.done_pd_works; decoupled to
    avoid an import cycle, since debate_driver imports THIS module)."""
    if not Path(dispatch_db).is_file():
        return []
    uri = f"file:{Path(dispatch_db)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    try:
        rows = conn.execute(
            "SELECT slug FROM works WHERE status='done' AND tier='pd' "
            "ORDER BY started_ts").fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def report_candidates(*, dispatch_db: Path = DEFAULT_DISPATCH_DB, root: Path = ROOT,
                      manuscripts_root: Path = MANUSCRIPTS_ROOT,
                      grace_s: float = GRACE_SECONDS_DEFAULT) -> list[dict]:
    """FRESH/STALE for every done-PD work whose bare-slug brief resolves (the
    debate-driver's candidate universe). One git call, reused across works."""
    code_mtime = latest_code_mtime(root)
    out = []
    for slug in _done_pd_slugs(dispatch_db):
        if brief_path(slug, manuscripts_root) is None:
            continue
        out.append(verdict_for_slug(slug, root=root, manuscripts_root=manuscripts_root,
                                    code_mtime=code_mtime, grace_s=grace_s))
    return out


def _brief_mtime_recursive(slug: str,
                           manuscripts_root: Path = MANUSCRIPTS_ROOT) -> float | None:
    """Reporter-only brief resolver: bare-slug first, then ONE category-subdir level
    (OC_/IC_ works live at manuscripts/<category>/<slug>/editorial_brief.md). This lets
    the --debates reporter flag OC debates as STALE rather than mislabeling them
    no_brief — the should_debate GUARD deliberately stays bare-slug only (it mirrors
    debate_driver, which never feeds OC slugs)."""
    bm = brief_mtime(slug, manuscripts_root)
    if bm is not None:
        return bm
    for cand in Path(manuscripts_root).glob(f"*/{slug}/editorial_brief.md"):
        try:
            return cand.stat().st_mtime
        except OSError:
            continue
    return None


def report_debates(*, debates_root: Path = DEBATES_ROOT, root: Path = ROOT,
                   manuscripts_root: Path = MANUSCRIPTS_ROOT,
                   grace_s: float = GRACE_SECONDS_DEFAULT) -> list[dict]:
    """For each existing debates/<slug>_* dir, is the underlying brief now stale?
    The session-start mine consumes this to skip stale critique_findings.json
    instead of re-triaging already-fixed defects (the recurring de-dup tax).
    Reports the NEWEST debate dir per slug (the one the mine is re-triaging) and
    resolves OC subdir briefs so they aren't mislabeled no_brief."""
    code_mtime = latest_code_mtime(root)
    out: list[dict] = []
    if not Path(debates_root).is_dir():
        return out
    newest: dict[str, tuple[float, str]] = {}  # slug -> (dir_mtime, dir_name)
    for d in Path(debates_root).glob("*_*"):
        if not d.is_dir():
            continue
        slug = d.name.rsplit("_", 1)[0]  # debate dir is <slug>_<timestamp>
        try:
            mt = d.stat().st_mtime
        except OSError:
            continue
        if slug not in newest or mt > newest[slug][0]:
            newest[slug] = (mt, d.name)
    for slug in sorted(newest):
        v = staleness_verdict(_brief_mtime_recursive(slug, manuscripts_root),
                              code_mtime, grace_s=grace_s, slug=slug)
        v["debate_dir"] = newest[slug][1]
        out.append(v)
    return out


# ============================ CLI ============================================

_TAG = {"stale": "STALE", "fresh": "fresh", "no_brief": "no-brief", "unknown": "UNKNOWN"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print verdicts as JSON")
    ap.add_argument("--debates", action="store_true",
                    help="report which EXISTING debates rest on a now-stale brief")
    ap.add_argument("--slug", help="report a single work's verdict")
    ap.add_argument("--grace-hours", type=float, default=0.0,
                    help="tolerate this much brief/commit skew before STALE (default 0)")
    args = ap.parse_args(argv)
    grace_s = args.grace_hours * 3600.0

    if args.slug:
        rows = [verdict_for_slug(args.slug, grace_s=grace_s)]
        kind = "slug"
    elif args.debates:
        rows = report_debates(grace_s=grace_s)
        kind = "debates"
    else:
        rows = report_candidates(grace_s=grace_s)
        kind = "candidates"

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    stale = [r for r in rows if r["level"] == "stale"]
    for r in rows:
        name = r.get("slug") or r.get("debate_dir") or "?"
        line = f"  [{_TAG[r['level']]:8}] {name}"
        if r["level"] == "stale":
            line += f"  (brief {r['age_gap_hours']}h older than the latest clerk fix)"
        print(line)
    print(f"\n[brief_staleness] {len(stale)}/{len(rows)} {kind} STALE vs the latest "
          f"analysis-clerk change.")
    if stale:
        print("  Re-brief stale works (`pipeline.py run <slug> --force --local-only "
              "--model qwen`) so the council debates current output, not pre-fix "
              "artifacts. NB: SF-19 closed — that command is $0 end-to-end "
              "(analysis + brief render both local); a cloud tier (`--model minimax|"
              "deepseek`) stays available for render quality.")
    # Always 0: a pull-only advisory reporter (kb_coverage / sft_staleness house
    # style), not a CI gate. A council-queue rung / nonzero-on-stale is a deferred
    # §14.1 step; the debate-driver guard is the active consumer (--skip-stale).
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
