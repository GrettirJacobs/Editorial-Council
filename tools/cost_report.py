#!/usr/bin/env python3
"""Cost agent CLI (v1) — report REAL LLM spend from the cost ledger,
and reconcile against provider balances.

The ledger (clerks/shared/cost_ledger.py) appends one row per cloud LLM call,
keyed by (work, stage, backend) with real cost from the usage already on the
wire (DeepSeek cache split, OpenRouter usage.cost). This reads it and answers
allocation questions deterministically (pure GROUP BY) — e.g. the per-work cost
of continuity-on-cloud that gates that deploy decision.

Usage:
    python3 cost_report.py                      # summary by stage x backend
    python3 cost_report.py --by work            # by manuscript
    python3 cost_report.py --by stage --stage continuity   # the continuity question
    python3 cost_report.py --work OC_novel_hugo_les_miserables
    python3 cost_report.py --since 2026-06-21
    python3 cost_report.py --balance            # poll provider balances (ground truth)

Design: design-docs/Cost_Agent_2026_06_21/DESIGN_PROPOSAL.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

DEFAULT_LEDGER = Path.home() / "council" / "logs" / "cost_ledger.jsonl"
CREDS = Path.home() / ".config" / "openclaw" / "credentials.env"


def _load_keys() -> dict:
    keys = {}
    if CREDS.exists():
        for line in CREDS.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                keys[k.strip()] = v.strip()
    # env overrides file
    for k in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY"):
        if os.environ.get(k):
            keys[k] = os.environ[k]
    return keys


def _rows(path: Path, since: str | None):
    if not path.exists():
        print(f"(no ledger at {path} yet — it fills as cloud calls run)",
              file=sys.stderr)
        return
    since_ts = None
    if since:
        # accept YYYY-MM-DD or a unix ts
        try:
            since_ts = float(since)
        except ValueError:
            import datetime as _dt
            since_ts = _dt.datetime.fromisoformat(since).timestamp()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if since_ts and r.get("ts", 0) < since_ts:
            continue
        yield r


def cmd_report(args) -> int:
    key = args.by
    agg = defaultdict(lambda: {"cost": 0.0, "equiv": 0.0, "calls": 0, "tok_in": 0,
                               "tok_out": 0, "bases": defaultdict(float)})
    total = {"cost": 0.0, "equiv": 0.0, "calls": 0}
    sub = {"equiv": 0.0, "calls": 0, "tok_in": 0, "tok_out": 0}  # subscription channels
    for r in _rows(Path(args.ledger), args.since):
        if args.stage and r.get("stage") != args.stage:
            continue
        if args.work and r.get("work") != args.work:
            continue
        if args.backend and r.get("backend") != args.backend:
            continue
        gk = r.get(key) or "(none)"
        a = agg[gk]
        c = float(r.get("cost_usd") or 0.0)
        e = float(r.get("equiv_usd") or 0.0)
        a["cost"] += c
        a["equiv"] += e
        a["calls"] += 1
        a["tok_in"] += int(r.get("tokens_in") or 0)
        a["tok_out"] += int(r.get("tokens_out") or 0)
        a["bases"][r.get("cost_basis", "?")] += (e if r.get("cost_basis") == "subscription_credit" else c)
        total["cost"] += c
        total["equiv"] += e
        total["calls"] += 1
        if r.get("cost_basis") == "subscription_credit":
            sub["equiv"] += e
            sub["calls"] += 1
            sub["tok_in"] += int(r.get("tokens_in") or 0)
            sub["tok_out"] += int(r.get("tokens_out") or 0)

    if not agg:
        if args.json:
            print(json.dumps({"groups": {}, "total": total, "subscription": sub}))
            return 0
        print("(no matching ledger rows)")
        return 0
    if args.json:
        # Machine-readable feed for the Inference Clerk's recommendation digest
        # (real fleet spend alongside its market-price scrape)..
        out = {
            "by": key,
            "groups": {gk: {"cash_usd": round(a["cost"], 6),
                            "equiv_usd": round(a["equiv"], 6),
                            "calls": a["calls"], "tokens_in": a["tok_in"],
                            "tokens_out": a["tok_out"]}
                       for gk, a in agg.items()},
            "total_cash_usd": round(total["cost"], 6),
            "total_equiv_usd": round(total["equiv"], 6),
            "subscription_equiv_usd": round(sub["equiv"], 6),
            "since": args.since,
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0
    print(f"\n  Cost by {key}"
          + (f"  [stage={args.stage}]" if args.stage else "")
          + (f"  [work={args.work}]" if args.work else "")
          + (f"  [since={args.since}]" if args.since else ""))
    print(f"  {'─'*84}")
    print(f"  {key:<30} {'cash $':>10} {'equiv $':>10} {'calls':>7} {'tok_in':>11} {'tok_out':>10}")
    # sort by cash, then equiv — keeps the real-money rows on top
    for gk, a in sorted(agg.items(), key=lambda kv: (-kv[1]["cost"], -kv[1]["equiv"])):
        print(f"  {gk[:30]:<30} {a['cost']:>10.4f} {a['equiv']:>10.4f} {a['calls']:>7} "
              f"{a['tok_in']:>11,} {a['tok_out']:>10,}")
    print(f"  {'─'*84}")
    print(f"  {'TOTAL (real cash out)':<30} {total['cost']:>10.4f} {total['equiv']:>10.4f} {total['calls']:>7}")
    if sub["calls"]:
        print(f"  {'  of which subscription':<30} {'0.0000':>10} {sub['equiv']:>10.4f} {sub['calls']:>7} "
              f"{sub['tok_in']:>11,} {sub['tok_out']:>10,}")
        print(f"  {'  → real cash (APIs only)':<30} {total['cost']:>10.4f}")
    # cost-basis transparency (computed vs billed vs estimate vs subscription)
    basis_tot = defaultdict(float)
    for a in agg.values():
        for b, c in a["bases"].items():
            basis_tot[b] += c
    print("\n  by cost basis: " + ", ".join(
        f"{b}=${c:.4f}" for b, c in sorted(basis_tot.items(), key=lambda kv: -kv[1])))
    print("  (billed=provider-exact · computed=real token split · estimate=list price ·")
    print("   subscription_credit=$0 cash, equiv$ = list-price reference for flat-rate CLIs)\n")
    return 0


def _get_json(url: str, headers: dict, timeout: int = 15):
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def cmd_balance(args) -> int:
    """Poll provider balances — the ABSOLUTE ground truth that anchors the
    per-call computed numbers. Read-only GETs (no spend, no state)."""
    keys = _load_keys()
    print("\n  Provider balances (ground-truth reconcile):")
    print(f"  {'─'*56}")
    # DeepSeek — GET /user/balance (standard key)
    ds = keys.get("DEEPSEEK_API_KEY")
    if ds:
        try:
            d = _get_json("https://api.deepseek.com/user/balance",
                          {"Authorization": f"Bearer {ds}",
                           "Accept": "application/json"})
            infos = d.get("balance_infos", [])
            avail = d.get("is_available")
            for bi in infos:
                print(f"  DeepSeek   {bi.get('currency'):<4} "
                      f"total={bi.get('total_balance')} "
                      f"(granted={bi.get('granted_balance')}, "
                      f"topped_up={bi.get('topped_up_balance')})  available={avail}")
            if not infos:
                print(f"  DeepSeek   available={avail} (no balance_infos)")
        except (urllib.error.URLError, OSError, json.JSONDecodeError, KeyError) as e:
            print(f"  DeepSeek   poll failed: {e}")
    else:
        print("  DeepSeek   (no DEEPSEEK_API_KEY)")
    # OpenRouter — GET /api/v1/key (usage rollup; standard key)
    ork = keys.get("OPENROUTER_API_KEY")
    if ork:
        try:
            d = _get_json("https://openrouter.ai/api/v1/key",
                          {"Authorization": f"Bearer {ork}"}).get("data", {})
            print(f"  OpenRouter usage=${d.get('usage')} "
                  f"limit={d.get('limit')} remaining={d.get('limit_remaining')} "
                  f"free_tier={d.get('is_free_tier')}")
        except (urllib.error.URLError, OSError, json.JSONDecodeError, KeyError) as e:
            print(f"  OpenRouter poll failed: {e}")
    else:
        print("  OpenRouter (no OPENROUTER_API_KEY)")
    print(f"  {'─'*56}")
    print("  Polled: DeepSeek + OpenRouter (verified read-only balance endpoints).")
    print("  Other API keys in credentials.env (MiniMax, Anthropic, xAI, OpenAI,")
    print("  Gemini, Mistral, Together) are priced IN-LEDGER from the usage on the")
    print("  wire — their absolute ground truth is each provider's own dashboard.")
    print("  Subscription CLIs (Claude Code/Codex/Grok) are flat-rate: no balance to")
    print("  poll; `cost_ingest_cli.py` records their token volume + equiv$ reference.")
    print("  Reconcile: compare a balance delta across a drain window to the\n"
          "  summed per-call cost for the same window to catch token-math drift.\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cost Clerk — real LLM spend report (cash + subscription)")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--by", choices=["stage", "work", "backend", "cost_basis"],
                    default="stage", help="group-by dimension (default: stage)")
    ap.add_argument("--stage", help="filter to one stage (e.g. continuity)")
    ap.add_argument("--work", help="filter to one manuscript slug")
    ap.add_argument("--backend", help="filter to one backend (e.g. deepseek)")
    ap.add_argument("--since", help="ISO date (YYYY-MM-DD) or unix ts")
    ap.add_argument("--balance", action="store_true",
                    help="poll provider balances instead of reporting the ledger")
    ap.add_argument("--json", action="store_true",
                    help="emit a machine-readable spend summary (for the Inference Clerk)")
    args = ap.parse_args(argv)
    return cmd_balance(args) if args.balance else cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
