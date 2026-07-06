#!/usr/bin/env python3
"""Cost Clerk — forward cost projection for a pipeline stage on a cloud backend.

The cost LEDGER measures spend that already happened; this projects spend that
HASN'T — answering the allocation question the Cost Clerk exists for: "what would
routing stage X to cloud backend Y cost, corpus-wide vs giants-only?" — from the
REAL stage prompt shape + REAL on-disk manuscript volumes, priced at the same
cache-aware RATES as the ledger. A projection (labelled as such); the gold-
standard "real" number is one measured cloud run (a spend → the user's call).

v1 covers `continuity` (the open A6 decision). Continuity is one independent LLM
call per chapter — prompt = EXTRACT_PROMPT_TEMPLATE %% (index, title, text[:CAP])
— so per-chapter input is bounded by the 12,000-char cap, and total cost is
n_chapters * (template + capped-chapter) priced with the template as a cache hit.

Usage:
    python3 cost_project.py                 # continuity, deepseek, whole corpus
    python3 cost_project.py --backend minimax
    python3 cost_project.py --giants-only
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "council" / "clerks" / "shared"))
import cost_ledger  # noqa: E402

MANUSCRIPTS = Path(os.environ.get("MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))
CHAR_CAP = 12000          # continuity_clerk.extract_chapter: text[:12000]
CHARS_PER_TOKEN = 4
OUT_TOKENS_PER_CH = 1200  # measured avg from completed local continuity runs (~5KB JSON)
GIANT_BYTES = 1_000_000   # control_table giant threshold


def _template_tokens() -> int:
    """Real EXTRACT_PROMPT_TEMPLATE size (the per-chapter fixed prefix)."""
    try:
        sys.path.insert(0, str(Path.home() / "council" / "clerks" / "continuity-clerk"))
        import continuity_clerk as cc
        return len(cc.EXTRACT_PROMPT_TEMPLATE) // CHARS_PER_TOKEN
    except Exception:
        return 500  # conservative fallback


def _books():
    """Yield (slug, n_chapters, text_bytes) for every manuscript with a manifest."""
    for man in glob.glob(str(MANUSCRIPTS / "*" / "manifest.json")):
        d = Path(man).parent
        try:
            chapters = json.loads(Path(man).read_text()).get("chapters", [])
        except (OSError, json.JSONDecodeError):
            continue
        n = len(chapters)
        if n == 0:
            continue
        # manuscript text volume = the chapter .txt files (exclude analysis JSON)
        tb = 0
        for t in glob.glob(str(d / "**" / "*.txt"), recursive=True):
            if "per_chapter" in t or "/continuity/" in t:
                continue
            try:
                tb += os.path.getsize(t)
            except OSError:
                pass
        yield d.name, n, tb


def project_continuity(backend: str, tmpl_tok: int, n: int, text_bytes: int) -> dict:
    """Cache-aware cost for one book: template repeats (cache hit after call 1),
    chapter text is unique (cache miss), bounded by the 12,000-char cap."""
    # input chars actually sent = min(per-chapter cap summed, total text)
    capped_chars = min(text_bytes, n * CHAR_CAP)
    chapter_tok = capped_chars // CHARS_PER_TOKEN
    cache_miss = chapter_tok + tmpl_tok           # unique text + first template
    cache_hit = tmpl_tok * max(n - 1, 0)          # template reused on calls 2..n
    out = n * OUT_TOKENS_PER_CH
    usage = {"prompt_cache_hit_tokens": cache_hit,
             "prompt_cache_miss_tokens": cache_miss, "completion_tokens": out}
    c = cost_ledger.compute(backend, usage)
    return {"n": n, "tok_in": cache_hit + cache_miss, "tok_out": out,
            "cost": c["cost_usd"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cost Clerk — project a stage's cloud cost")
    ap.add_argument("--stage", default="continuity", choices=["continuity"])
    ap.add_argument("--backend", default="deepseek",
                    help="cloud backend to price against (deepseek|minimax|…)")
    ap.add_argument("--giants-only", action="store_true",
                    help=f"only books ≥ {GIANT_BYTES:,} bytes")
    args = ap.parse_args(argv)

    tmpl = _template_tokens()
    rows = []
    for slug, n, tb in _books():
        if args.giants_only and tb < GIANT_BYTES:
            continue
        p = project_continuity(args.backend, tmpl, n, tb)
        p["slug"] = slug; p["bytes"] = tb; p["giant"] = tb >= GIANT_BYTES
        rows.append(p)
    if not rows:
        print("(no manuscripts with a manifest found under", MANUSCRIPTS, ")")
        return 0

    rows.sort(key=lambda r: -r["cost"])
    giants = [r for r in rows if r["giant"]]
    print(f"\n  Projection: {args.stage} on '{args.backend}' (cache-aware, from real on-disk volumes)")
    print(f"  template={tmpl} tok/chapter · cap={CHAR_CAP} chars · out≈{OUT_TOKENS_PER_CH} tok/ch · rate={cost_ledger.RATES.get(args.backend)}")
    print(f"  {'─'*78}")
    print(f"  {'manuscript':<40} {'chap':>5} {'tok_in':>11} {'cost $':>9}")
    for r in rows[:12]:
        mark = "◆" if r["giant"] else " "
        print(f" {mark}{r['slug'][:39]:<40} {r['n']:>5} {r['tok_in']:>11,} {r['cost']:>9.4f}")
    if len(rows) > 12:
        print(f"  … and {len(rows)-12} more")
    print(f"  {'─'*78}")
    tot = sum(r["cost"] for r in rows)
    gtot = sum(r["cost"] for r in giants)
    print(f"  GIANTS-ONLY ({len(giants):>3} books, ◆): ${gtot:>9.4f}")
    print(f"  CORPUS-WIDE ({len(rows):>3} books)    : ${tot:>9.4f}")
    print(f"  small-books delta (corpus − giants)  : ${tot-gtot:>9.4f}  over {len(rows)-len(giants)} books")
    print(f"\n  vs LOCAL: $0 marginal cash, but ~43h/giant single-GPU serial (A6 strand).")
    print("  PROJECTION — real cloud measurement (1 book) = the gold standard; that's a spend.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
