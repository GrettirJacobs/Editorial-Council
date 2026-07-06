#!/usr/bin/env python3
"""``cost_ledger_guard`` — surface the cost ledger's unbounded growth; rotate on demand.

``clerks/shared/cost_ledger.py`` appends one JSONL row per cloud LLM call and never
rotates (``record()`` is a pure ``open("a")`` append), and ``cost_report.py`` reads the
WHOLE file on every query. At ~5 MB/day / ~300 B/row that is fine for months but grows
without bound — a slow scaling rot worth making visible before it bites.

This guard is deliberately a SEPARATE tool that does NOT touch ``cost_ledger.py``: the
live append path the running fleet (and any active sweep) writes through stays
byte-identical, so it can never disturb in-flight cost capture. It only READS the ledger
to report size/rows/growth + a threshold verdict, and offers a GATED rotation.

  python3 tools/cost_ledger_guard.py            # size/rows/growth + OK|WARN|CRITICAL
  python3 tools/cost_ledger_guard.py --json
  python3 tools/cost_ledger_guard.py --rotate --yes   # atomically archive + start fresh

Discipline (the project guidelines/§14.1): default is **read-only, $0, no LLM, sweep-safe.**
``--rotate`` is a LOCAL file rename gated behind ``--yes``; run it only when the fleet is
quiet (a process mid-append keeps writing to the archived inode), and note rotation moves
history into an archive so ``cost_report.py`` then sees only post-rotation rows unless
pointed at the archive.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clerks" / "shared"))
import cost_ledger  # noqa: E402  DEFAULT_LEDGER (the canonical path)

LEDGER = Path(os.environ.get("COUNCIL_COST_LEDGER") or cost_ledger.DEFAULT_LEDGER)
WARN_BYTES = 50 * 1024 * 1024    # ~10 days at the current rate
CRIT_BYTES = 100 * 1024 * 1024   # ~20 days; cost_report full-file reads get slow


def analyze(path: Path = LEDGER, warn_bytes: int = WARN_BYTES,
            crit_bytes: int = CRIT_BYTES) -> dict:
    """Size / rows / growth-rate / threshold verdict for the ledger (pure read)."""
    p = Path(path)
    if not p.is_file():
        return {"exists": False, "path": str(p), "size_bytes": 0, "rows": 0,
                "span_days": 0.0, "bytes_per_day": 0.0, "verdict": "OK",
                "days_to_warn": 0.0}
    size = p.stat().st_size
    rows = 0
    first = last = None
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows += 1
            try:
                ts = json.loads(line).get("ts")
            except Exception:  # noqa: BLE001 — a malformed row must not crash the guard
                ts = None
            if ts is not None:
                if first is None:
                    first = ts
                last = ts
    span_days = (last - first) / 86400 if (first is not None and last is not None
                                           and last > first) else 0.0
    bpd = size / span_days if span_days else 0.0
    if size >= crit_bytes:
        verdict = "CRITICAL"
    elif size >= warn_bytes:
        verdict = "WARN"
    else:
        verdict = "OK"
    days_to_warn = ((warn_bytes - size) / bpd) if (verdict == "OK" and bpd > 0) else 0.0
    return {"exists": True, "path": str(p), "size_bytes": size, "rows": rows,
            "span_days": round(span_days, 2), "bytes_per_day": round(bpd, 0),
            "verdict": verdict, "days_to_warn": round(days_to_warn, 1)}


def rotate(path: Path = LEDGER, suffix: str | None = None) -> Path | None:
    """Atomically rename the ledger to a dated archive, leaving a fresh empty file.

    POSIX rename is atomic on the same filesystem. A process mid-``open("a")`` keeps
    writing to the archived inode, so only rotate when the fleet is quiet.
    """
    p = Path(path)
    if not p.is_file():
        return None
    suffix = suffix or time.strftime("%Y%m%d-%H%M%S")
    archive = p.with_name(f"{p.stem}.{suffix}{p.suffix}")
    os.rename(p, archive)
    return archive


def render(a: dict) -> str:
    L = []
    L.append("=" * 66)
    L.append("COST LEDGER GUARD   (read-only · growth watch)")
    L.append("=" * 66)
    if not a["exists"]:
        L.append(f"  ledger not found: {a['path']}")
        L.append("=" * 66)
        return "\n".join(L)
    mb = a["size_bytes"] / 1e6
    mark = {"OK": "✅", "WARN": "⚠", "CRITICAL": "🔴"}[a["verdict"]]
    L.append(f"  {a['path']}")
    L.append(f"  {mark} {a['verdict']}   {mb:.1f} MB · {a['rows']:,} rows · "
             f"{a['bytes_per_day']/1e6:.2f} MB/day over {a['span_days']}d")
    if a["verdict"] == "OK" and a["days_to_warn"]:
        L.append(f"  ~{a['days_to_warn']:.0f} days to the {WARN_BYTES/1e6:.0f} MB warn threshold")
    elif a["verdict"] != "OK":
        L.append("  → rotate when the fleet is quiet:  cost_ledger_guard.py --rotate --yes")
    L.append("=" * 66)
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Watch / rotate the cost ledger.")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rotate", action="store_true", help="archive the ledger (local rename)")
    ap.add_argument("--yes", action="store_true", help="required confirmation for --rotate")
    ap.add_argument("--warn-mb", type=int, default=WARN_BYTES // (1024 * 1024))
    args = ap.parse_args(argv)

    if args.rotate:
        if not args.yes:
            print("--rotate requires --yes (it renames the live ledger). Aborting.",
                  file=sys.stderr)
            return 2
        arc = rotate()
        print(f"rotated → {arc}" if arc else "no ledger to rotate")
        return 0

    a = analyze(warn_bytes=args.warn_mb * 1024 * 1024)
    if args.json:
        print(json.dumps(a, indent=2))
        return 0
    print(render(a))
    # exit 1 on WARN/CRITICAL so a future timer/sentinel can route it
    return 0 if a["verdict"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
