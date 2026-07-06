"""Council cost ledger (cost agent v1) — one append-only JSONL row per
cloud LLM call, capturing the REAL billable signal that is already on the wire.

Design: design-docs/Cost_Agent_2026_06_21/DESIGN_PROPOSAL.md (Option 1, chosen).
Rationale for capture-at-the-seam (not a LiteLLM gateway): the two providers the
fleet actually pays — DeepSeek + OpenRouter — already return the billable data in
the response body `_call_openai_compat` parses, and routing through the local
LiteLLM gateway would defeat the COUNCIL_LOCAL_ONLY loopback egress guard.

Cost bases (mirrors the silver_corpus ledger doctrine):
    per_token_billed   : provider returned an exact cost (OpenRouter usage.cost)
    per_token_computed : computed from real token split (DeepSeek cache hit/miss)
    per_token_estimate : computed from list-price (no cost field, no cache split)
    gpu_amortized      : local Ollama on owned hardware (treated as $0 marginal)

DURABLE TRUTH = the raw token counts stored on every row. Rates can be corrected
later and cost recomputed; the per-call number is for ATTRIBUTION (what fraction
of spend is which stage), while the absolute ground truth is the provider
balance delta over a window (see cost_report.py --balance). Never raises — cost
telemetry must never crash an LLM call (same contract as _record_call).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Default ledger (matches the silver_corpus convention). Override with
# COUNCIL_COST_LEDGER; set it empty to disable.
DEFAULT_LEDGER = Path.home() / "council" / "logs" / "cost_ledger.jsonl"

# Per-million-token USD rates. DeepSeek input is cache-split (the cache discount
# is real and large — the old cache-blind TIER_PRICING overstated by up to ~50x).
# VERIFY against each provider's live rate sheet; the balance reconcile is the
# absolute ground truth, these drive per-stage attribution. Raw tokens are stored
# so any row's cost can be recomputed if a rate is corrected.
RATES = {
    # backend: (input_cache_hit, input_cache_miss, output)  $/M tokens
    # --- providers the fleet actually pays today (measured / cache-aware) ---
    # Verified against api-docs.deepseek.com/quick_start/pricing 2026-06-21:
    # V4 Flash = $0.0028 cache-hit / $0.14 cache-miss / $0.28 output per M. The prior
    # (0.014, 0.14, 1.10) overstated output ~3.9x and cache-hit ~5x -> DeepSeek spend
    # was over-reported ~2.3x. Raw tokens are stored, so historical rows recompute.
    "deepseek": (0.0028, 0.14, 0.28),
    # deepseek-or = same V4 Flash via OpenRouter (paid; no free tier offered as of
    # 2026-06-21). OpenRouter returns an explicit usage.cost -> the billed branch
    # wins and is authoritative; this is only the no-cost-field safety net.
    "deepseek-or": (0.09, 0.09, 0.18),
    "minimax":  (0.30, 0.30, 1.20),
    "qwen":     (0.0, 0.0, 0.0),     # local Ollama
    "gemma":    (0.0, 0.0, 0.0),     # local
    "nemotron": (0.0, 0.0, 0.0),     # OpenRouter :free (usage.cost confirms $0)
    # --- every other per-token API key present in credentials.env -----------
    # Forward-looking: none of these are wired as a chat backend yet, but the
    # moment one is, compute() must PRICE it rather than fall through to a silent
    # $0 (`per_token_estimate`, cost=0). The user directive ( cost-agent
    # extension): "track MiniMax and all potential API models in credentials.env".
    # Cache-hit column ≈ 0.1x miss where the provider has prompt caching, else
    # equal. ⚠️ REPRESENTATIVE list prices — a single per-provider rate is coarse
    # (a real per-model rate needs a model-aware backend); refine when wired. The
    # provider balance/usage dashboard remains the absolute ground truth.
    "anthropic": (0.50, 5.00, 25.00),   # Opus-4.8 tier (skill rate sheet 2026-06-04)
    "grok":      (0.50, 5.00, 15.00),   # xAI — est., VERIFY vs xAI rate sheet
    "openai":    (0.25, 2.50, 10.00),   # chat (the existing "openai" backend is embeddings-only) — est., VERIFY
    "gemini":    (0.10, 1.25, 5.00),    # Google — est., VERIFY
    "mistral":   (0.20, 2.00, 6.00),    # est., VERIFY
    "together":  (1.40, 1.40, 4.40),    # zai-org/GLM-5.2 on Together serverless (, /v1/models; no cache split). MODEL-SPECIFIC — update if the together backend's model_id changes.
}
_LOCAL_BACKENDS = {"qwen", "gemma"}


def _usage_tokens(usage: dict) -> tuple[int, int, int]:
    """(cache_hit_in, cache_miss_in, output) from a provider usage block.

    DeepSeek splits input into prompt_cache_hit_tokens / prompt_cache_miss_tokens.
    OpenAI-style splits cached out via prompt_tokens_details.cached_tokens. Falls
    back to treating all input as cache-miss when no split is present.
    """
    out = int(usage.get("completion_tokens") or 0)
    hit = usage.get("prompt_cache_hit_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    if hit is not None or miss is not None:
        return int(hit or 0), int(miss or 0), out
    prompt = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    return cached, max(prompt - cached, 0), out


def compute(backend: str, usage: dict) -> dict:
    """Return {cost_usd, cost_basis, tokens_in, tokens_out, cache_hit, cache_miss}.

    OpenRouter (nemotron) hands back an exact usage.cost → billed. DeepSeek has no
    cost field → computed from the real cache split. Local → $0. Anything else with
    a usage block → list-price estimate.
    """
    usage = usage or {}
    hit, miss, out = _usage_tokens(usage)
    tokens_in = hit + miss
    # OpenRouter / any provider that returns an explicit cost = authoritative billed.
    billed = usage.get("cost")
    if billed is not None:
        basis = "per_token_billed"
        cost = float(billed)
    elif backend in _LOCAL_BACKENDS:
        basis = "gpu_amortized"
        cost = 0.0
    else:
        r = RATES.get(backend)
        if r is None:
            basis = "per_token_estimate"
            cost = 0.0
        else:
            ch, cm, co = r
            cost = (hit * ch + miss * cm + out * co) / 1_000_000
            # "computed" when we trust a real cache split; "estimate" otherwise.
            basis = ("per_token_computed"
                     if (usage.get("prompt_cache_hit_tokens") is not None
                         or usage.get("prompt_cache_miss_tokens") is not None)
                     else "per_token_estimate")
    return {
        "cost_usd": round(cost, 6), "cost_basis": basis,
        "tokens_in": tokens_in, "tokens_out": out,
        "cache_hit": hit, "cache_miss": miss,
    }


def record(backend: str, status: str, latency_s: float,
           usage: dict | None = None,
           work: str | None = None, stage: str | None = None) -> None:
    """Append one cost-ledger row. Never raises (telemetry must not crash a call).

    work/stage default to the COUNCIL_WORK / COUNCIL_STAGE env the orchestrator
    exports per stage subprocess, so a row is attributable to (work, stage,
    backend) for `GROUP BY` allocation reports.
    """
    try:
        path = os.environ.get("COUNCIL_COST_LEDGER", str(DEFAULT_LEDGER))
        if not path:
            return
        c = compute(backend, usage or {})
        row = {
            "ts": round(time.time(), 3),
            "work": work or os.environ.get("COUNCIL_WORK") or "",
            "stage": stage or os.environ.get("COUNCIL_STAGE") or "",
            "backend": backend,
            "status": status,
            "latency_s": round(latency_s, 3),
            **c,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass  # cost telemetry is best-effort; never break the LLM call
