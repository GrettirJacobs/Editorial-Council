#!/usr/bin/env python3
"""Deterministic editorial-brief quality comparator (A6).

A6's kill-criterion is "a giant completes end-to-end AND produces a brief
*comparable to a medium novel's* — MEASURED." Until now "MEASURED" was eyeballed:
``e2e_brief.py`` only asserts existence + a few anchors + a 400-byte floor. This
tool makes the comparison a $0, deterministic, recommend-only measurement so a
giant's brief can be judged against medium-novel baselines on the same yardstick,
and it is reusable for every future giant.

It is STRUCTURE-ONLY by construction (§13-safe): it reads an ``editorial_brief.md``
and emits only NUMERIC structural metrics + clerk-status labels + the slug. No
manuscript prose, no claim/evidence text ever leaves the source file — mirroring
``role_scores.py``'s numeric-only posture.

Metrics per brief:
  * words / bytes          — overall body size
  * n_sections             — count of ``## `` top-level sections
  * clerks_ok              — count of ✅ rows in the "Clerk Coverage" table
                             (the brief's own self-report of which clerks produced
                             output — the cleanest deterministic coverage signal)
  * n_cross_clerk_tensions — count of ``### `` entries under "Cross-Clerk Tensions"
                             (the cross-perspective synthesis; a richness signal)
  * dimensions_present     — which canonical analytical dimensions rendered a
                             substantive (>= MIN_DIM_WORDS) section

"comparable" (recommend-only — this tool gates NOTHING):
  clerks_ok            >= min(baseline clerks_ok)             AND
  words                >= WORDS_FLOOR_RATIO * mean(baselines) AND
  n_cross_clerk_tensions >= 1

Usage:
  python3 brief_quality.py <slug-or-path> [--baseline SLUG ...]   # default baselines: sea_wolf, martin_eden
  python3 brief_quality.py --all                                  # rank every brief on disk
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANUSCRIPTS = ROOT / "manuscripts"

DEFAULT_BASELINES = ["sea_wolf", "martin_eden"]
WORDS_FLOOR_RATIO = 0.7      # "comparable" if >= 70% of the baseline mean word count
MIN_DIM_WORDS = 15          # a section below this is treated as degraded/stub

# The canonical narrative dimensions a brief reports as ``## `` sections.
# Worldbuilding is OPTIONAL — it is cloud-enrichment and intentionally skipped on
# some works, so it never counts against coverage.
CANONICAL_DIMS = [
    "Continuity", "Structural Outline", "Style Profile", "Voice Consistency",
    "Character Arcs", "Theme Threads", "Plot Structure", "Plot Integrity", "Pacing",
]


def _resolve_brief(slug_or_path: str) -> Path | None:
    """Accept a direct path to an editorial_brief.md, a manuscript dir, or a slug
    (searched under manuscripts/, including the OC_Out_Copyright subtree)."""
    p = Path(slug_or_path)
    if p.is_file():
        return p
    if p.is_dir() and (p / "editorial_brief.md").is_file():
        return p / "editorial_brief.md"
    direct = MANUSCRIPTS / slug_or_path / "editorial_brief.md"
    if direct.is_file():
        return direct
    matches = sorted(MANUSCRIPTS.glob(f"**/*{slug_or_path}*/editorial_brief.md"))
    return matches[0] if matches else None


def split_sections(text: str) -> dict[str, str]:
    """Map each ``## `` section title -> its body text (until the next ``## ``)."""
    sections: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*)$", line)
        if m and not line.startswith("###"):
            if cur is not None:
                sections[cur] = "\n".join(buf).strip()
            cur = m.group(1).strip()
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        sections[cur] = "\n".join(buf).strip()
    return sections


_split_sections = split_sections  # backwards-compat alias (was private pre-)


def parse_brief(path: Path, text: str | None = None) -> dict:
    """STRUCTURE-ONLY metrics for one editorial_brief.md (no prose in the output).

    ``text`` lets a caller that already read the file (e.g. sft_export) pass it in
    to avoid a redundant disk read."""
    text = text if text is not None else path.read_text(encoding="utf-8", errors="replace")
    sections = split_sections(text)

    # clerk-coverage table: count ✅ rows
    clerks_ok = 0
    cov = sections.get("Clerk Coverage", "")
    for row in cov.splitlines():
        if "|" in row and "✅" in row:
            clerks_ok += 1

    # cross-clerk tensions: ### entries inside that section
    tensions = sections.get("Cross-Clerk Tensions", "")
    n_tensions = sum(1 for ln in tensions.splitlines() if ln.startswith("### "))

    dims_present = sorted(
        d for d in CANONICAL_DIMS
        if d in sections and len(sections[d].split()) >= MIN_DIM_WORDS
    )

    try:
        label = str(path.relative_to(ROOT))
    except ValueError:
        label = str(path)  # a brief outside the repo (e.g. a test fixture)
    return {
        "brief": label,
        "words": len(text.split()),
        "bytes": len(text.encode("utf-8")),
        "n_sections": len(sections),
        "clerks_ok": clerks_ok,
        "n_cross_clerk_tensions": n_tensions,
        "dimensions_present": dims_present,
        "n_dimensions_present": len(dims_present),
    }


def compare(target: dict, baselines: list[dict]) -> dict:
    """Recommend-only verdict: is ``target`` comparable to the baseline set?"""
    if not baselines:
        return {"comparable": None, "reason": "no baselines available"}
    base_words = [b["words"] for b in baselines]
    base_clerks = [b["clerks_ok"] for b in baselines]
    mean_words = sum(base_words) / len(base_words)
    min_clerks = min(base_clerks)

    checks = {
        "coverage_ok": target["clerks_ok"] >= min_clerks,
        "size_ok": target["words"] >= WORDS_FLOOR_RATIO * mean_words,
        "synthesis_ok": target["n_cross_clerk_tensions"] >= 1,
    }
    return {
        "comparable": all(checks.values()),
        "checks": checks,
        "target_words": target["words"],
        "baseline_mean_words": round(mean_words, 1),
        "words_ratio": round(target["words"] / mean_words, 3) if mean_words else None,
        "target_clerks_ok": target["clerks_ok"],
        "baseline_min_clerks_ok": min_clerks,
        "target_cross_clerk_tensions": target["n_cross_clerk_tensions"],
        "note": "recommend-only — this tool gates nothing; a human decides acceptance",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic editorial-brief quality comparator (A6).")
    ap.add_argument("target", nargs="?", help="slug or path of the brief to judge")
    ap.add_argument("--baseline", action="append", default=None,
                    help=f"baseline slug (repeatable; default {DEFAULT_BASELINES})")
    ap.add_argument("--all", action="store_true", help="rank every editorial_brief.md on disk")
    args = ap.parse_args(argv)

    if args.all:
        rows = []
        for p in sorted(MANUSCRIPTS.glob("**/editorial_brief.md")):
            rows.append(parse_brief(p))
        rows.sort(key=lambda r: -r["words"])
        print(json.dumps({"n_briefs": len(rows), "briefs": rows}, indent=2, ensure_ascii=False))
        return 0

    if not args.target:
        ap.error("a target slug/path is required (or use --all)")

    tpath = _resolve_brief(args.target)
    if tpath is None:
        print(json.dumps({"error": f"no editorial_brief.md for '{args.target}'"}))
        return 1
    target = parse_brief(tpath)

    baselines = []
    notes = []
    for slug in (args.baseline or DEFAULT_BASELINES):
        bp = _resolve_brief(slug)
        if bp is None:
            notes.append(f"baseline '{slug}' not found — skipped")
            continue
        baselines.append(parse_brief(bp))

    print(json.dumps({
        "target": target,
        "baselines": baselines,
        "verdict": compare(target, baselines),
        "notes": notes,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
