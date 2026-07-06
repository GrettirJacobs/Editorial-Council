#!/usr/bin/env python3
"""Orphan-rate corpus tripwire — catches plot-integrity extraction noise.

A *healthy* corpus shows no systematic relationship between a manuscript's
length and its rate of orphaned narrative promises (chekhov_gun / setup_payoff
planted-but-never-paid, per ``integrity_engine.audit_seeds``). When the
orphan-RATE (promise-orphans per 100k words) trends *down* as books get
*longer*, that inverse correlation is the signature of an extraction-noise
artifact, not real craft: the seed detector is over-firing on shorter books (or
under-pairing on longer ones) rather than measuring a true defect.

This monitor is pure arithmetic over on-disk artifacts — no LLM:
  * ``manuscripts/<id>/integrity/analysis.json`` → seed_audit.orphaned_setups
    (the HEADLINE promise-orphan count after the promise/texture split)
  * ``manuscripts/<id>/outline/outline.json``    → total word_count (sum of
    per-chapter word_count, with a metadata fallback)

It computes per-work ``orphan_rate = promise_orphans / words * 100_000`` and the
Pearson correlation between ``orphan_rate`` and total ``word_count`` across the
corpus, then ALERTS (exit 2) when that correlation is significantly NEGATIVE.

Usage:
    python3 tools/orphan_rate_monitor.py                 # scan all manuscripts
    python3 tools/orphan_rate_monitor.py id1 id2 ...      # scan a subset
    python3 tools/orphan_rate_monitor.py --json           # machine-readable
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

MANUSCRIPTS_DIR = os.environ.get("MANUSCRIPTS_ROOT") or os.path.expanduser(
    "manuscripts"
)

# The inverse-correlation tripwire. We require both a meaningfully negative
# correlation AND statistical significance so a tiny/flat corpus never alerts.
CORR_ALERT_THRESHOLD = -0.5   # Pearson r at-or-below this is "meaningfully negative"
SIGNIFICANCE_ALPHA = 0.05     # two-sided
MIN_SAMPLE_SIZE = 4           # need enough works for the correlation to mean anything

# Two-sided t critical values at alpha=0.05 by degrees of freedom (df = n - 2).
# Built-in so we stay stdlib-only (no scipy). df beyond the table clamps to the
# largest tabulated value (already near the z asymptote of 1.96).
_T_CRIT_05 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def _t_critical(df: int) -> float:
    """Two-sided t critical value at alpha=0.05 for the given degrees of freedom."""
    if df <= 0:
        return float("inf")
    if df in _T_CRIT_05:
        return _T_CRIT_05[df]
    # Use the nearest tabulated df at-or-below; clamp to the densest available.
    keys = sorted(_T_CRIT_05)
    if df > keys[-1]:
        return _T_CRIT_05[keys[-1]]
    lower = max(k for k in keys if k <= df)
    return _T_CRIT_05[lower]


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation coefficient, computed by hand (no scipy).

    Returns None when it is undefined (fewer than 2 points, or zero variance in
    either variable).
    """
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def is_significantly_negative(r: float, n: int) -> bool:
    """True when r is at-or-below the alert threshold AND significant at alpha."""
    if r is None or n < MIN_SAMPLE_SIZE:
        return False
    if r > CORR_ALERT_THRESHOLD:
        return False
    if abs(r) >= 1.0:
        # Perfect correlation: significance test divides by zero — treat as significant.
        return True
    df = n - 2
    t = r * math.sqrt(df / (1.0 - r * r))
    return abs(t) >= _t_critical(df)


# ─── On-disk artifact readers ─────────────────────────────────────────

def _outline_word_count(outline: dict) -> int:
    """Total manuscript word count: sum of per-chapter counts, metadata fallback."""
    chapters = outline.get("chapters", {})
    if isinstance(chapters, dict):
        chs = chapters.values()
    else:
        chs = chapters
    total = sum(int(c.get("word_count", 0) or 0) for c in chs)
    if total:
        return total
    meta = outline.get("metadata", {})
    return int(meta.get("word_count", 0) or meta.get("total_word_count", 0) or 0)


def load_work_point(manuscript_id: str, base_dir: str = MANUSCRIPTS_DIR) -> dict | None:
    """Read one work's (word_count, promise_orphans, orphan_rate). None if incomplete."""
    base = os.path.join(base_dir, manuscript_id)
    integ_path = os.path.join(base, "integrity", "analysis.json")
    outline_path = os.path.join(base, "outline", "outline.json")
    if not (os.path.exists(integ_path) and os.path.exists(outline_path)):
        return None
    with open(integ_path) as f:
        analysis = json.load(f)
    with open(outline_path) as f:
        outline = json.load(f)

    # orphaned_setups is the post-split HEADLINE figure: promise-type orphans only.
    promise_orphans = len(analysis.get("seed_audit", {}).get("orphaned_setups", []))
    words = _outline_word_count(outline)
    if words <= 0:
        return None
    return {
        "manuscript_id": manuscript_id,
        "word_count": words,
        "promise_orphans": promise_orphans,
        "orphan_rate": promise_orphans / words * 100_000,
    }


def collect_points(manuscript_ids: list[str] | None = None,
                   base_dir: str = MANUSCRIPTS_DIR) -> list[dict]:
    """Load work points for the given ids (or every manuscript dir on disk)."""
    if manuscript_ids is None:
        manuscript_ids = sorted(
            os.path.basename(p)
            for p in glob.glob(os.path.join(base_dir, "*"))
            if os.path.isdir(p)
        )
    points = []
    for mid in manuscript_ids:
        pt = load_work_point(mid, base_dir=base_dir)
        if pt is not None:
            points.append(pt)
    return points


def evaluate(points: list[dict]) -> dict:
    """Compute the corpus correlation and the alert verdict."""
    words = [p["word_count"] for p in points]
    rates = [p["orphan_rate"] for p in points]
    r = pearson(words, rates)
    alert = is_significantly_negative(r, len(points))
    return {
        "n": len(points),
        "correlation": r,
        "alert": alert,
        "threshold": CORR_ALERT_THRESHOLD,
        "points": points,
    }


# ─── CLI ──────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orphan-rate corpus tripwire (inverse-correlation = extraction noise)."
    )
    parser.add_argument("manuscript_ids", nargs="*",
                        help="Specific manuscript ids (default: all on disk).")
    parser.add_argument("--json", action="store_true",
                        help="Emit the evaluation as JSON.")
    args = parser.parse_args(argv)

    points = collect_points(args.manuscript_ids or None)
    result = evaluate(points)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        r = result["correlation"]
        r_str = f"{r:+.3f}" if r is not None else "undefined"
        print(f"Works evaluated: {result['n']}")
        print(f"Corr(word_count, orphan_rate): {r_str} "
              f"(alert threshold {result['threshold']:+.2f})")
        for p in sorted(result["points"], key=lambda x: x["word_count"]):
            print(f"  {p['manuscript_id']:<24} {p['word_count']:>8} words  "
                  f"{p['promise_orphans']:>4} promise-orphans  "
                  f"rate={p['orphan_rate']:6.2f}/100k")
        if result["alert"]:
            print("\nALERT: orphan-rate falls significantly as books get longer — "
                  "inverse correlation indicates plot-seed extraction noise, "
                  "not real orphaned promises.")
        else:
            print("\nOK: no significant inverse correlation detected.")

    return 2 if result["alert"] else 0


if __name__ == "__main__":
    sys.exit(main())
