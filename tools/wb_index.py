#!/usr/bin/env python3
"""``wb_index`` — generate a Tier-1 browse index over the worldbuilding entity wiki (A20).

The worldbuilding wiki (``wiki/worldbuilding/``) holds ~61.6k machine-generated entity
pages across 8 type dirs (Concept/Culture/Event/Faction/Item/Location/Office/Rule) but
has NO top-level index — there is no way to see, at a glance, which works have
worldbuilding and how much of each type. This generates ``wiki/worldbuilding/index.md``:
totals by type and a per-manuscript breakdown, so the wiki is browsable.

  python3 tools/wb_index.py            # (re)write wiki/worldbuilding/index.md
  python3 tools/wb_index.py --stdout    # preview to stdout, write nothing
  python3 tools/wb_index.py --json

Discipline (the project guidelines): **read-only over the wiki + one local output write, $0, no
LLM, sweep-safe** (no Ollama :11435, no producer/brief code, no sweep-active tool). The
worldbuilding track is PD-by-construction (the $0 nemotron path runs on the PD corpus
only), so every ``manuscript_id`` here is an ``OC_`` public-domain slug; the index lists
slugs + counts, never manuscript prose. The wiki tree itself is gitignored, so the
generated index.md is local output (the tracked artifact is this generator).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WB_ROOT = ROOT / "wiki" / "worldbuilding"
TYPES = ["Concept", "Culture", "Event", "Faction", "Item", "Location", "Office", "Rule"]
NO_MID = "(no manuscript_id)"  # older pages predating the manuscript_id frontmatter field


def _manuscript_id(md_path: Path) -> str | None:
    """The ``manuscript_id`` from a page's frontmatter (cheap line scan, no yaml dep)."""
    try:
        with md_path.open(encoding="utf-8") as fh:
            for _ in range(20):  # frontmatter is at the top
                line = fh.readline()
                if not line:
                    break
                if line.startswith("manuscript_id:"):
                    return line.split(":", 1)[1].strip() or None
                if line.rstrip() == "---" and _ > 0:
                    break  # end of frontmatter
    except OSError:
        return None
    return None


def scan(wb_root: Path = WB_ROOT) -> dict:
    """Aggregate entity counts by type and by manuscript (pure read over the wiki)."""
    by_type: Counter = Counter()
    by_work: dict[str, Counter] = defaultdict(Counter)
    for t in TYPES:
        d = wb_root / t
        if not d.is_dir():
            continue
        for page in d.glob("*.md"):
            if page.name == "index.md":
                continue
            by_type[t] += 1
            mid = _manuscript_id(page) or NO_MID
            by_work[mid][t] += 1
    total = sum(by_type.values())
    return {
        "by_type": dict(by_type),
        "by_work": {w: dict(c) for w, c in by_work.items()},
        "total": total,
        "works": len(by_work),
        "types": TYPES,
    }


def render(data: dict, *, generated: str) -> str:
    by_type, by_work = data["by_type"], data["by_work"]
    L = []
    L.append("# Worldbuilding Wiki — Index")
    L.append("")
    L.append("> Auto-generated Tier-1 browse index over the worldbuilding entity wiki "
             "(`tools/wb_index.py`).")
    L.append(f"> **{data['total']:,} entities · {len([t for t in data['types'] if by_type.get(t)])} types · "
             f"{data['works']} works** · generated {generated}")
    L.append("")
    L.append("## By type")
    L.append("")
    L.append("| Type | Entities | |")
    L.append("|------|---------:|--|")
    for t in sorted(data["types"], key=lambda x: -by_type.get(x, 0)):
        L.append(f"| {t} | {by_type.get(t, 0):,} | [browse]({t}/) |")
    L.append("")
    L.append("## By work")
    L.append("")
    head = "| Manuscript | Total | " + " | ".join(data["types"]) + " |"
    sep = "|---" * (len(data["types"]) + 2) + "|"
    L.append(head)
    L.append(sep)
    # real works first (by count), the no-manuscript_id bucket last regardless of size
    ranked = sorted(by_work.items(),
                    key=lambda kv: (kv[0] == NO_MID, -sum(kv[1].values())))
    for mid, counts in ranked:
        tot = sum(counts.values())
        cells = " | ".join(str(counts.get(t, 0)) for t in data["types"])
        L.append(f"| {mid} | {tot:,} | {cells} |")
    L.append("")
    if NO_MID in by_work:
        L.append(f"> ⚠ `{NO_MID}` = pages predating the `manuscript_id` frontmatter field; "
                 "some carry non-corpus content — a wb-wiki hygiene item, not introduced by this index.")
        L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the worldbuilding wiki Tier-1 index.")
    ap.add_argument("--wb-root", default=str(WB_ROOT))
    ap.add_argument("--stdout", action="store_true", help="preview to stdout; write nothing")
    ap.add_argument("--json", action="store_true", help="machine-readable aggregate")
    args = ap.parse_args(argv)

    wb_root = Path(args.wb_root)
    if not wb_root.is_dir():
        print(f"worldbuilding wiki not found at {wb_root}", file=sys.stderr)
        return 1
    data = scan(wb_root)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    md = render(data, generated=time.strftime("%Y-%m-%d"))
    if args.stdout:
        print(md)
        return 0
    out = wb_root / "index.md"
    out.write_text(md, encoding="utf-8")
    print(f"wrote {out}  ({data['total']:,} entities · {data['works']} works)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
