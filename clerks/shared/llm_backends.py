#!/usr/bin/env python3
"""Shared LLM backend infrastructure for all Novel Craft Clerks.

Provides: model backend configuration, API key loading, LLM call
dispatch (Ollama, DeepSeek, MiniMax), and JSON parsing utilities.

Used by: Outline Clerk, Style Guide Clerk, Voice Clerk, Briefing Clerk.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import ipaddress
import http.client
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import gpu_lease  # A7 Phase 0: shared Spark-GPU lease (no-op unless COUNCIL_GPU_LEASE=on)
except ImportError:  # pragma: no cover — shared/ not on path in some embeddings
    gpu_lease = None

# A19 INC-3b rights gate — sibling module, a HARD §13 dependency (NOT optional like
# gpu_lease: if the policy registry can't load, the rights gate can't function, so
# an ImportError must crash loudly — fail-closed — never degrade to no-gate). The
# path-insert guarantees the sibling is importable however llm_backends was loaded.
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_registry

# Load shared credentials
_creds_path = Path.home() / ".config" / "openclaw" / "credentials.env"
if _creds_path.exists():
    for _line in _creds_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

MANUSCRIPTS_ROOT = Path(os.environ.get(
    "MANUSCRIPTS_ROOT", Path.home() / "council" / "manuscripts"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435")
OLLAMA_MODEL = os.environ.get("CLERK_MODEL", "qwen2.5:14b")
MIO_ENV_PATH = Path.home() / "council" / "clerks" / "manuscript-io-clerk" / ".env"


def resolve_model(clerk_env=None, default: str = "qwen2.5:14b",
                  cli: str | None = None) -> str:
    """Resolve which model a clerk should use, with the community-consensus
    precedence  CLI > clerk-specific env > CLERK_MODEL > default.

    clerk_env: a clerk-specific env-var NAME, or an ordered sequence of names
        (highest precedence first), e.g. ("LOCAL_MODEL", "MIO_LOCAL_MODEL").
    cli: an explicit caller override (e.g. an argparse --model value); wins
        outright when truthy.

    Centralizing model selection kills the per-clerk bespoke-`*_MODEL`-var
    anti-pattern that caused the EG-3 continuity miss: the stranger-harness set
    CLERK_MODEL, but continuity_clerk read only CONTINUITY_MODEL and silently
    fell back to its 14b default — which the harness's :11434 endpoint did not
    have. The shared `CLERK_MODEL` tier in this cascade is the consistency fix:
    a clerk whose bespoke var is unset now honours the run-wide CLERK_MODEL
    before its own default."""
    if cli:
        return cli
    names = [clerk_env] if isinstance(clerk_env, str) else list(clerk_env or [])
    for name in names:
        val = os.environ.get(name)
        if val:
            return val
    return os.environ.get("CLERK_MODEL") or default


# ---------------------------------------------------------------------------
# Model backends
# ---------------------------------------------------------------------------

MODEL_BACKENDS: dict[str, dict] = {
    "qwen": {"type": "ollama", "local": True},
    "gemma": {
        "type": "openai",
        "base_url": "http://127.0.0.1:11435/v1",
        "model_id": "gemma-4-26B-A4B-it-Q4_K_M",
        "max_tokens": 16000,
        "local": True,
    },
    # Pinned to explicit V4 Flash 2026-05-04 (T-4.4.19): legacy
    # `deepseek-chat`/`deepseek-reasoner` aliased V4 Flash since the
    # 2026-04-24 V4 launch (chat→non-thinking, reasoner→thinking).
    # Explicit model_id + thinking-mode param removes alias dependency.
    "deepseek": {
        "type": "openai",
        "base_url": "https://api.deepseek.com",
        "model_id": "deepseek-v4-flash",
        "thinking_mode": "disabled",
        "max_tokens": 16000,
        "local": False,
    },
    "deepseek-r1": {
        "type": "openai",
        "base_url": "https://api.deepseek.com",
        "model_id": "deepseek-v4-flash",
        "thinking_mode": "enabled",
        "max_tokens": 16000,
        "local": False,
    },
    # Same DeepSeek V4 Flash model, reached via OpenRouter. the user's 2026-06-21
    # directive was to prefer a FREE OpenRouter V4 Flash, but the live models API
    # (verified) shows NO free DeepSeek — the `:free` slug 404s. The PAID
    # OpenRouter V4 Flash is, however, ~28% cheaper than the direct API on the
    # fleet's output-heavy workload ($0.09/M in, $0.18/M out vs direct $0.14/$0.28)
    # and uncapped, so this is wired PAID as the preferred lane, with direct
    # `deepseek` as the outage fallback (see CLOUD_FALLBACK / _call_cloud). If a
    # free slug returns, repoint model_id to it (the fallback already protects
    # against a dead/throttled free slug — proven by the 404->fallback smoke test).
    # ⚠️ PD-corpus posture: paid OpenRouter inherits DeepSeek's permissive no-train
    # terms, but cloud workers only ever see PD content anyway (restricted works
    # force --local-only in dispatch.build_cmd). local=False -> _assert_egress_allowed
    # still refuses it under COUNCIL_LOCAL_ONLY=1, so manuscript/the restricted tier never routes here.
    "deepseek-or": {
        "type": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model_id": "deepseek/deepseek-v4-flash",
        # REQUIRED: OpenRouter's V4 Flash defaults to reasoning ON (verified
        # — billed reasoning tokens ~10x the output). The DeepSeek-native
        # `thinking:{type:disabled}` that _call_openai_compat emits from this field
        # passes through OpenRouter and turns it off, matching the direct lane.
        "thinking_mode": "disabled",
        "max_tokens": 16000,
        "local": False,
    },
    "minimax": {
        "type": "openai",
        "base_url": "https://api.minimax.io/v1",
        "model_id": "MiniMax-M2.7",
        "max_tokens": 16000,
        "local": False,
    },
    # OpenRouter — NVIDIA Nemotron 3 Ultra (550B / 55B-active MoE, 1M ctx), :free
    # tier. OpenAI-compatible, routed DIRECT (the novel-craft clerks bypass the
    # :4000 LiteLLM gateway). Benchmark backend: selected via
    # `--model nemotron`. local=False → COUNCIL_LOCAL_ONLY refuses it, so no
    # manuscript / the restricted tier work can route here (§13 ZDR rule enforced by the
    # _assert_egress_allowed guard). ⚠️ The :free endpoint MAY train on / publish
    # inputs — PUBLIC-DOMAIN corpus ONLY. $0/token.
    "nemotron": {
        "type": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model_id": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "max_tokens": 16000,  # rich 550B extractions truncate at 8192 (Phase-0: 20% JSON-fail)
        "local": False,
    },
    # OpenRouter brief-render comparison backends (, the user-requested bake-off
    # vs MiniMax). PAID per-token (not :free) → routed direct like deepseek-or; no
    # CLOUD_FALLBACK (a miss just errors). local=False → COUNCIL_LOCAL_ONLY refuses
    # them, so only PD content can route here (§13). Kept selectable for Model-Scout
    # / tier-choice diversity; drop if the bake-off finds them not worth the spend.
    "glm": {
        "type": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model_id": "z-ai/glm-5.2",
        "max_tokens": 16000,
        "local": False,
    },
    "fugu": {
        "type": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model_id": "sakana/fugu-ultra",
        "max_tokens": 16000,
        "local": False,
    },
    # Together AI — paid per-token, drawing down the user's prepaid $100 credit
    #. Points at GLM 5.2 on Together's serverless (zai-org/GLM-5.2 =
    # $1.40/$4.40 per M — pricier per-token than the OpenRouter `glm` lane, but it
    # spends the sunk prepaid credit). OpenAI-compatible API. local=False →
    # COUNCIL_LOCAL_ONLY refuses it, so only PD content can route here (§13).
    "together": {
        "type": "openai",
        "base_url": "https://api.together.ai/v1",
        "model_id": "zai-org/GLM-5.2",
        "max_tokens": 16000,
        "local": False,
    },
    # Embeddings-only entry for world-inventor-clerk's reference graph
    # (text-embedding-3-small). No model_id — chat-completion paths must
    # not dispatch here; _call_openai_compat would KeyError if invoked.
    "openai": {
        "type": "openai",
        "base_url": "https://api.openai.com/v1",
        "embedding_model": "text-embedding-3-small",
        "local": False,
    },
}

# Active backend — set by each clerk's CLI.
_active_backend: str = "deepseek"


def set_backend(name: str) -> None:
    """Set the active LLM backend."""
    global _active_backend
    _active_backend = name


def get_backend() -> str:
    return _active_backend


def backend_label() -> str:
    cfg = MODEL_BACKENDS.get(_active_backend, {})
    model_id = cfg.get("model_id", OLLAMA_MODEL)
    return f"{_active_backend} ({model_id})"


def backend_choices() -> list[str]:
    return list(MODEL_BACKENDS.keys())


# ---------------------------------------------------------------------------
# API key loading
# ---------------------------------------------------------------------------

def load_api_keys() -> None:
    """Load API keys from credentials.env, openclaw.json, and mio_clerk .env."""
    # Credentials.env is already loaded at module level via os.environ.setdefault.
    # Check env vars first (canonical source), then fall back to openclaw.json.
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "")
    mm_key = os.environ.get("MINIMAX_API_KEY", "")
    oa_key = os.environ.get("OPENAI_API_KEY", "")
    or_key = os.environ.get("OPENROUTER_API_KEY", "")

    if ds_key:
        MODEL_BACKENDS["deepseek"]["api_key"] = ds_key
        MODEL_BACKENDS["deepseek-r1"]["api_key"] = ds_key

    if mm_key:
        MODEL_BACKENDS["minimax"]["api_key"] = mm_key

    if oa_key:
        MODEL_BACKENDS["openai"]["api_key"] = oa_key

    if or_key:
        MODEL_BACKENDS["nemotron"]["api_key"] = or_key
        MODEL_BACKENDS["deepseek-or"]["api_key"] = or_key
        MODEL_BACKENDS["glm"]["api_key"] = or_key
        MODEL_BACKENDS["fugu"]["api_key"] = or_key

    # Together AI — credentials.env stores it as `Together_API_KEY` (mixed case);
    # the Argos scripts case-normalize to TOGETHER_API_KEY. Accept either.
    tg_key = os.environ.get("TOGETHER_API_KEY", "") or os.environ.get("Together_API_KEY", "")
    if tg_key:
        MODEL_BACKENDS["together"]["api_key"] = tg_key

    # Fallback: openclaw.json (for keys not in credentials.env)
    if not ds_key:
        ocj = Path.home() / ".openclaw" / "openclaw.json"
        if ocj.exists():
            try:
                cfg = json.loads(ocj.read_text())
                providers = cfg.get("models", {}).get("providers", {})
                ds = providers.get("deepseek", {})
                if ds.get("apiKey"):
                    MODEL_BACKENDS["deepseek"]["api_key"] = ds["apiKey"]
                    MODEL_BACKENDS["deepseek-r1"]["api_key"] = ds["apiKey"]
            except (json.JSONDecodeError, KeyError):
                pass

    # Gemma is local — no API key needed, but set a placeholder so
    # _call_openai_compat doesn't bail.
    MODEL_BACKENDS["gemma"]["api_key"] = "local"

    # Fallback: mio_clerk .env (for MiniMax if not in credentials.env)
    if not mm_key and MIO_ENV_PATH.exists():
        for line in MIO_ENV_PATH.read_text().splitlines():
            line = line.strip()
            if line.startswith("MINIMAX_API_KEY="):
                MODEL_BACKENDS["minimax"]["api_key"] = line.split("=", 1)[1]


def get_api_key(backend: str) -> str:
    """Get API key for a specific backend."""
    return MODEL_BACKENDS.get(backend, {}).get("api_key", "")


# Auto-load on import.
load_api_keys()


# ---------------------------------------------------------------------------
# Retry and fallback infrastructure
# ---------------------------------------------------------------------------

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_NON_RETRYABLE_STATUSES = {400, 401, 403, 404, 422}


try:
    import cost_ledger as _cost_ledger  # sibling in clerks/shared
except ImportError:
    _cost_ledger = None


def _record_call(backend: str, status: str, latency_s: float,
                 usage: dict | None = None) -> None:
    """Append one JSONL telemetry row per LLM call when COUNCIL_LLM_TELEMETRY
    names a writable file, AND a cost-ledger row (cost agent v1).
    No-op (and never raises) otherwise.

    Benchmark instrumentation gives call count/latency/error mix; the
    cost ledger (cost agent) captures REAL per-call spend from the `usage` block
    already on the wire (DeepSeek cache split, OpenRouter usage.cost) — see
    cost_ledger.py. Both are best-effort and never touch the call result.
    """
    # Cost ledger first (always-on to its default path; gated by COUNCIL_COST_LEDGER).
    if _cost_ledger is not None:
        _cost_ledger.record(backend, status, latency_s, usage)
    path = os.environ.get("COUNCIL_LLM_TELEMETRY")
    if not path:
        return
    try:
        with open(path, "a") as fh:
            fh.write(json.dumps({
                "ts": time.time(), "backend": backend,
                "status": status, "latency_s": round(latency_s, 3),
            }) + "\n")
    except OSError:
        pass


def _call_with_retry(fn, max_retries=3, base_delay=1.0, max_delay=30.0,
                     fail_fast_statuses=frozenset()):
    """Call fn(); retry on transient errors with exponential backoff + jitter.

    fail_fast_statuses: HTTP codes to raise IMMEDIATELY without retrying. Used by
    fallback-capable backends — the free OpenRouter lane raises 429 at once so the
    caller can drop to the paid lane instead of sleeping out a (possibly hours-long,
    daily-cap) Retry-After.
    """
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code in _NON_RETRYABLE_STATUSES or e.code in fail_fast_statuses:
                raise
            if attempt == max_retries:
                raise
            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 1), max_delay)
            if e.code == 429:
                retry_after = e.headers.get("Retry-After")
                if retry_after:
                    delay = max(delay, float(retry_after))
            import sys
            print(f"    Retry {attempt + 1}/{max_retries} after {delay:.1f}s (HTTP {e.code})",
                  file=sys.stderr)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if attempt == max_retries:
                raise
            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 1), max_delay)
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Local-only egress guard (PD(3) / CV-2)
# ---------------------------------------------------------------------------
# When COUNCIL_LOCAL_ONLY=1 (exported by `pipeline.py run --local-only` into
# every clerk subprocess), each HTTP call site below asserts its target host
# is loopback BEFORE any request is built. Violations raise — callers and
# fallback chains must propagate them, never degrade to another cloud tier.
# Checked per-call (not at import) so the orchestrator's env export reaches
# child processes regardless of import order.

LOCAL_ONLY_ENV = "COUNCIL_LOCAL_ONLY"

# ── A19 INC-3b: the in-process rights gate (the project guidelines) ───────────────────────
# The egress guard above (_assert_egress_allowed) is fail-OPEN — a no-op unless
# COUNCIL_LOCAL_ONLY=1 — so a standalone clerk cloud call over manuscript-derived
# text leaks restricted content (design blocker B1). This gate is the independent,
# fail-CLOSED second layer: every cloud convergence point consults model_registry's
# per-backend data_policy against the call's content sensitivity and RAISES (never
# falls back) if the backend may not receive it. Placed at the same choke points as
# _assert_egress_allowed so no llm_backends entry point (or future one) can bypass
# it. NOTE: clerks that build their OWN cloud client outside llm_backends (e.g.
# mio_clerk's editorial path, world-inventor's neo4j-graphrag OpenAILLM/Embeddings)
# must call _assert_rights / _assert_pd_only_* themselves — they are gated at those
# sites, not here (see the A19 INC-3b wiring in those files).
#
# Option B (the user): the sensitivity is resolved process-level via an env
# default, mirroring COUNCIL_LOCAL_ONLY, fail-closed — unset/unknown => RESTRICTED.
# The PD corpus pipeline exports =pd (pipeline.py, symmetric to the LOCAL_ONLY
# export) so its cloud calls stay byte-identical; an unconfigured standalone cloud
# call now RAISES instead of leaking, which is the intended B1 fix.
CONTENT_SENSITIVITY_ENV = "COUNCIL_CONTENT_SENSITIVITY"

# Re-export so callers/tests can `except llm_backends.RightsViolation` without a
# second import (mirrors how LocalOnlyViolation lives here).
RightsViolation = model_registry.RightsViolation

_RIGHTS_REGISTRY: dict | None = None


def _rights_registry() -> dict:
    """The loaded+validated policy registry, cached once per process. ``load()``
    is fail-closed (raises on any malformed row), so a bad table crashes the first
    gated call rather than degrading to no-gate."""
    global _RIGHTS_REGISTRY
    if _RIGHTS_REGISTRY is None:
        _RIGHTS_REGISTRY = model_registry.load()
    return _RIGHTS_REGISTRY


def _resolve_sensitivity(explicit: str | None) -> str:
    """Option B precedence (fail-closed): explicit arg > COUNCIL_CONTENT_SENSITIVITY
    env > RESTRICTED. Read per-call (not at import) so the orchestrator's env export
    reaches child processes regardless of import order. Any value other than the
    literal ``"pd"`` is treated as restricted by the gate, so an unset or garbled
    value can only NARROW the eligible backends, never widen them."""
    return (explicit or os.environ.get(CONTENT_SENSITIVITY_ENV)
            or model_registry.SENSITIVITY_RESTRICTED)


def _assert_rights(backend_key: str, content_sensitivity: str | None) -> None:
    """Raise ``RightsViolation`` unless ``backend_key`` may receive content of the
    resolved sensitivity (§13). MUST be called OUTSIDE any ``try`` (the # PD(3)
    discipline that guards _assert_egress_allowed) so a §13 block is never swallowed
    into a silent degrade. RightsViolation is a RuntimeError — deliberately NOT an
    OSError/URLError — so the call functions' network-error handlers can't catch it."""
    model_registry.decide_route(
        backend_key, _resolve_sensitivity(content_sensitivity),
        backends=_rights_registry())


class LocalOnlyViolation(RuntimeError):
    """A non-loopback LLM call was attempted under COUNCIL_LOCAL_ONLY=1.

    Deliberately NOT an OSError/URLError subclass: the call functions catch
    those to return None, and a swallowed violation would silently degrade
    instead of failing closed.
    """


def local_only_active() -> bool:
    return os.environ.get(LOCAL_ONLY_ENV) == "1"


def local_backend_choices() -> list[str]:
    """Backend keys flagged local (loopback) in MODEL_BACKENDS."""
    return [k for k, v in MODEL_BACKENDS.items() if v.get("local")]


def _assert_egress_allowed(url: str) -> None:
    """Raise LocalOnlyViolation unless url's host is loopback (local-only mode).

    Discriminates on URL host, never backend type: `gemma` is local but
    type "openai", and call_deepseek() hardcodes its URL past MODEL_BACKENDS.
    Hostnames other than `localhost` are denied without DNS resolution — a
    resolver answer can't be trusted for a privacy guarantee.
    """
    if not local_only_active():
        return
    host = urllib.parse.urlsplit(url).hostname or ""
    if host == "localhost":
        return
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:  # not an IP literal — fail closed, no DNS
        is_loopback = False
    if not is_loopback:
        raise LocalOnlyViolation(
            f"{LOCAL_ONLY_ENV}=1: refusing non-loopback LLM egress "
            f"to host '{host or '?'}' ({url})")


# ---------------------------------------------------------------------------
# LLM call functions
# ---------------------------------------------------------------------------

def _call_ollama(prompt: str, system: str = "",
                 max_tokens: int = 16000, timeout: int = 180,
                 schema: dict | None = None) -> str | None:
    """Call local model via Ollama tunnel.

    schema, when given, is passed as Ollama's `format` field for
    schema-constrained decoding (structured output). Small local models
    otherwise emit clean JSON of the WRONG shape — EG-3 found
    style_guide's 7b extraction skipping every chapter for exactly this reason
    (mirrors the/#1b evaluate fix). Local-backend-only by design: the
    cloud backends already comply, so call_llm never forwards a schema to them.
    """
    url = f"{OLLAMA_URL}/api/generate"
    _assert_egress_allowed(url)  # PD(3): outside the try — must not be swallowed
    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_tokens},
    }
    if schema is not None:
        body["format"] = schema  # Ollama structured-output schema constraint
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    _t0 = time.time()
    # A7 Phase 0: serialize shared Spark-GPU (:11435) use so concurrent consumers
    # don't thrash the one Ollama. No-op passthrough unless COUNCIL_GPU_LEASE=on;
    # throughput caller -> block-then-degrade (never raises here).
    _lease = (gpu_lease.acquire("ollama", model=OLLAMA_MODEL)
              if gpu_lease is not None else contextlib.nullcontext())
    try:
        def _do():
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        # Ollama cold-starts can take 30+s — use longer retry delays
        with _lease:
            data = _call_with_retry(_do, max_retries=3, base_delay=5.0, max_delay=90.0)
        _record_call(get_backend(), "ok", time.time() - _t0)
        return data.get("response", "")
    except urllib.error.HTTPError as e:
        import sys
        print(f"    Ollama HTTP error: {e.code} {e.reason}", file=sys.stderr)
        _record_call(get_backend(), f"http_{e.code}", time.time() - _t0)
        return None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        import sys
        print(f"    Ollama connection error: {e}", file=sys.stderr)
        _record_call(get_backend(), "error", time.time() - _t0)
        return None


# Thinking-model hygiene (, BUG 1). Reasoning models (MiniMax-M2.7 observed;
# also some DeepSeek/fugu modes) emit a verbatim ``<think>…</think>`` reasoning block at
# the START of the `content` field, which then leaks into a rendered brief ( §9
# bake-off — the minimax dorian render). Downstream parsers are supposed to strip these
# (Manual P-067 §4). Centralising it here at the content-parse seam fixes EVERY clerk +
# the default eval backend at once, instead of one render path.
#
# LEADING-ANCHORED (review-hardened): we strip only one-or-more reasoning blocks at the
# HEAD of the content (the observed leak shape — reasoning precedes the answer), NOT any
# ``<think>`` appearing later in the body. A greedy whole-document strip would silently
# delete a ``<think>…</think>`` substring embedded inside a JSON string value (e.g. an
# `evidence` field quoting source text), corrupting otherwise-valid output — the strip
# sits at a seam feeding JSON-consuming clerks corpus-wide, so that matters. A truncated,
# never-closed ``<think>`` is left intact (no close → no match), and a no-``<think``
# input early-returns untouched.
_THINK_RE = re.compile(r"^\s*(?:<think>.*?</think>\s*)+", re.DOTALL)


def _strip_think(text: str | None) -> str | None:
    """Remove leading ``<think>…</think>`` reasoning block(s) from a model's content.

    No-op when there is no ``<think`` tag (clean JSON/prose pass through verbatim) or
    when the only ``<think>`` is mid-body / unclosed — the strip fires only on the
    observed head-of-content leak. The regex's own trailing ``\\s*`` consumes the gap
    before the real answer, so no separate strip is needed (preserving the body's own
    trailing whitespace)."""
    if not text or "<think" not in text:
        return text
    return _THINK_RE.sub("", text)


def _call_openai_compat(prompt: str, system: str = "",
                        backend_key: str = "deepseek",
                        timeout: int = 300,
                        max_tokens: int | None = None,
                        schema: dict | None = None,
                        content_sensitivity: str | None = None) -> str | None:
    """Call an OpenAI-compatible API (DeepSeek, MiniMax, OpenRouter/nemotron).

    schema, when given, requests schema-constrained JSON via OpenAI-style
    `response_format: json_schema` — the cloud analog of Ollama's `format`.
    OpenRouter/nemotron honor it; Phase-0 found ~20% malformed JSON
    without it. Providers that ignore response_format are unaffected.
    """
    cfg = MODEL_BACKENDS[backend_key]
    _assert_egress_allowed(cfg["base_url"])  # PD(3): before key check — violations stay visible
    # A19 INC-3b: the §13 rights gate, the independent 2nd layer AFTER the egress
    # guard (so COUNCIL_LOCAL_ONLY keeps raising LocalOnlyViolation in local-only
    # mode; the rights gate fires in the B1 case — local-only OFF but restricted
    # content). This is the cloud chat choke point: every cloud path (call_backend/
    # call_llm/batch/cascade + the CLOUD_FALLBACK fallback) converges here, so gating
    # once covers them all. Outside any try (# PD(3)) so it can't be swallowed.
    _assert_rights(backend_key, content_sensitivity)
    api_key = cfg.get("api_key", "")
    if not api_key:
        import sys
        print(f"    No API key for {backend_key}", file=sys.stderr)
        return None

    body = {
        "model": cfg["model_id"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens if max_tokens is not None else cfg.get("max_tokens", 16000),
        "temperature": 0,
    }
    if "thinking_mode" in cfg:
        body["thinking"] = {"type": cfg["thinking_mode"]}
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "extraction", "strict": True, "schema": schema},
        }
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{cfg['base_url']}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            # Together AI sits behind Cloudflare, which 403s (error 1010) a
            # User-Agent-less request; the other cloud lanes accept any UA, so a
            # constant UA here is additive + harmless and unblocks Together.
            "User-Agent": "council-pipeline/0.1 (council-ops)",
        },
        method="POST",
    )
    _t0 = time.time()
    try:
        def _do():
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        # Fallback-capable backends (the free OpenRouter lane) drop to the paid
        # lane on 429 rather than retrying — see _call_cloud / CLOUD_FALLBACK.
        ff = frozenset({429}) if backend_key in CLOUD_FALLBACK else frozenset()
        data = _call_with_retry(_do, max_retries=3, base_delay=1.0, max_delay=30.0,
                                fail_fast_statuses=ff)
        msg = data["choices"][0]["message"]
        _record_call(backend_key, "ok", time.time() - _t0,
                     usage=data.get("usage"))
        # Reasoning-mode budget exhaustion fallback: when thinking consumes
        # the max_tokens budget before content is produced, providers
        # (DeepSeek, MiniMax) return content="" with the reasoning chain
        # in `reasoning_content`. Phase 1B finding (Director path).
        return _strip_think(msg.get("content") or msg.get("reasoning_content") or "")
    except urllib.error.HTTPError as e:
        import sys
        print(f"    {backend_key} HTTP error: {e.code} {e.reason}", file=sys.stderr)
        _record_call(backend_key, f"http_{e.code}", time.time() - _t0)
        return None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        import sys
        print(f"    {backend_key} connection error: {e}", file=sys.stderr)
        _record_call(backend_key, "error", time.time() - _t0)
        return None
    except (json.JSONDecodeError, KeyError, IndexError, TypeError,
            http.client.IncompleteRead) as e:
        # wb fix: a malformed/truncated body or an error payload
        # without choices[0].message used to escape as a hard exception and
        # crash the stage (the anna_karenina/huck_finn wb_failed logs). Normalize
        # to None so the clerk's own retry/None path handles it.
        import sys
        print(f"    {backend_key} malformed response: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        _record_call(backend_key, "malformed", time.time() - _t0)
        return None


# ---------------------------------------------------------------------------
# Cheaper-cloud primary -> fallback
# ---------------------------------------------------------------------------
# `deepseek-or` (DeepSeek V4 Flash via OpenRouter, paid — ~28% cheaper than the
# direct API on the fleet's output-heavy mix, and uncapped) is the preferred
# PD-corpus lane, with the direct `deepseek` API as the outage fallback. On any
# miss (outage / throttle / a dead-or-throttled free slug, if one is ever wired
# -> None) we transparently fall back; a short shared cooldown stops every
# concurrent call re-probing a lane that just missed (the proactive 20/min pacing
# a free tier would need is the A7-Phase-1 lane_governor, designed-not-built).
# Fallback fires ONLY on a None return, never on an exception — a
# LocalOnlyViolation must propagate, not silently degrade to cloud.
CLOUD_FALLBACK = {"deepseek-or": "deepseek"}
_FREE_TIER_COOLDOWN_S = float(os.environ.get("COUNCIL_FREE_TIER_COOLDOWN_S", "60"))
_COOLDOWN_LOCK = threading.Lock()


def _cooldown_path() -> Path:
    return Path(os.environ.get(
        "COUNCIL_FREE_TIER_COOLDOWN",
        str(Path.home() / ".cache" / "council_free_tier_cooldown.json")))


def _free_tier_cooling(backend: str) -> bool:
    """True if `backend` saw a free-tier miss within the last cooldown window."""
    p = _cooldown_path()
    if not p.exists():
        return False
    try:
        ts = float(json.loads(p.read_text()).get(backend, 0))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False
    return (time.time() - ts) < _FREE_TIER_COOLDOWN_S


def _free_tier_mark(backend: str) -> None:
    """Record a free-tier miss so concurrent calls skip the primary for a window."""
    p = _cooldown_path()
    with _COOLDOWN_LOCK:
        d = {}
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                d = {}
        d[backend] = time.time()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(d))
        except OSError:
            pass


def _call_cloud(prompt: str, system: str, backend_key: str,
                timeout: int = 300, max_tokens: int | None = None,
                schema: dict | None = None,
                content_sensitivity: str | None = None) -> str | None:
    """OpenAI-compat dispatch with free-tier -> paid fallback for CLOUD_FALLBACK
    backends. Byte-identical to a bare _call_openai_compat for any other backend.

    content_sensitivity threads to the rights gate so the CLOUD_FALLBACK target
    (e.g. deepseek-or -> deepseek) is checked too, not just the requested key."""
    fb = CLOUD_FALLBACK.get(backend_key)
    if not (fb and get_api_key(fb)):
        return _call_openai_compat(prompt, system, backend_key, timeout=timeout,
                                   max_tokens=max_tokens, schema=schema,
                                   content_sensitivity=content_sensitivity)
    if not _free_tier_cooling(backend_key):
        out = _call_openai_compat(prompt, system, backend_key, timeout=timeout,
                                  max_tokens=max_tokens, schema=schema,
                                  content_sensitivity=content_sensitivity)
        if out is not None:  # "" is a successful empty response, not a miss
            return out
        _free_tier_mark(backend_key)  # cap/rate/outage -> cool off, pay for a bit
    # Cooling, or the free primary just missed -> paid fallback (same V4 Flash).
    return _call_openai_compat(prompt, system, fb, timeout=timeout,
                               max_tokens=max_tokens, schema=schema,
                               content_sensitivity=content_sensitivity)


def call_llm(prompt: str, system: str = "",
             max_tokens: int | None = None,
             schema: dict | None = None,
             content_sensitivity: str | None = None) -> str | None:
    """Dispatch to the active backend.

    max_tokens, when given, is forwarded to the backend so callers that route
    structured-output prompts through here (PD(5): plot detect/integrity/
    integration) keep their original output caps instead of the 8192 default.

    schema, when given, forces schema-constrained decoding on the LOCAL (Ollama)
    backend only — small local models emit clean JSON of the wrong shape without
    it (EG-3). Cloud backends already comply and are left byte-identical:
    the schema is a deliberate no-op for them, so a clerk can pass it
    unconditionally and get the right shape on whichever backend is active.
    """
    backend = MODEL_BACKENDS.get(_active_backend, {})
    if backend.get("type") == "ollama":
        kwargs: dict = {}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if schema is not None:
            kwargs["schema"] = schema
        return _call_ollama(prompt, system, **kwargs)
    else:
        return _call_cloud(prompt, system, _active_backend, max_tokens=max_tokens,
                           content_sensitivity=content_sensitivity)


def call_deepseek(prompt: str, system: str = "",
                  max_tokens: int = 2000,
                  temperature: float = 0,
                  timeout: int = 120,
                  content_sensitivity: str | None = None) -> str | None:
    """Direct DeepSeek call (for Athena's assessment, etc.)."""
    url = "https://api.deepseek.com/chat/completions"
    _assert_egress_allowed(url)  # PD(3): hardcoded URL bypasses MODEL_BACKENDS — guard here
    # A19 INC-3b: this hardcoded path bypasses MODEL_BACKENDS dispatch, so it needs
    # its own rights gate (always the cloud `deepseek` backend), AFTER the egress
    # guard. Outside any try.
    _assert_rights("deepseek", content_sensitivity)
    api_key = get_api_key("deepseek")
    if not api_key:
        return None
    payload = json.dumps({
        "model": "deepseek-v4-flash",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking": {"type": "disabled"},
    }).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    _t0 = time.time()
    try:
        def _do():
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        data = _call_with_retry(_do, max_retries=3, base_delay=1.0, max_delay=30.0)
        msg = data["choices"][0]["message"]
        # Cost-ledger capture: the direct DeepSeek path (Athena's
        # assessment, etc.) bypasses _call_openai_compat, so record here too.
        _record_call("deepseek", "ok", time.time() - _t0, usage=data.get("usage"))
        return _strip_think(msg.get("content") or msg.get("reasoning_content") or "")
    except urllib.error.HTTPError as e:
        import sys
        print(f"    DeepSeek HTTP error: {e.code} {e.reason}", file=sys.stderr)
        _record_call("deepseek", f"http_{e.code}", time.time() - _t0)
        return None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        import sys
        print(f"    DeepSeek connection error: {e}", file=sys.stderr)
        _record_call("deepseek", "error", time.time() - _t0)
        return None


# ---------------------------------------------------------------------------
# Cascade routing (Phase 0 prototype — design doc §6.2)
# ---------------------------------------------------------------------------
# Additive primitive. Existing call_llm() callers unaffected.
# Per-tier price ($/1M tokens) for cost accounting. Local backends = 0.
# Update with provider list-price changes; rough order-of-magnitude only.

TIER_PRICING: dict[str, dict[str, float]] = {
    "qwen":     {"input": 0.0,  "output": 0.0},
    "gemma":    {"input": 0.0,  "output": 0.0},
    "deepseek": {"input": 0.27, "output": 1.10},
    "minimax":  {"input": 0.30, "output": 1.20},
    "nemotron": {"input": 0.0,  "output": 0.0},  # OpenRouter :free tier
    "glm":      {"input": 0.95, "output": 3.00},  # z-ai/glm-5.2 via OpenRouter
    "fugu":     {"input": 5.00, "output": 30.00}, # sakana/fugu-ultra via OpenRouter
}


def call_ollama_v1_with_logprobs(prompt: str, system: str, model: str = None,
                                 timeout: int = 300) -> dict | None:
    """Call local Ollama via the OpenAI-compat /v1 endpoint with logprobs=true.
    Returns {output, avg_logprob, min_logprob, num_tokens} or None on error.
    Cascade routing Tier-1 confidence proxy per design doc §6.2 + P-057.
    """
    base = OLLAMA_URL.rstrip("/")
    _assert_egress_allowed(base)  # PD(3)
    body = {
        "model": model or OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 8192,
        "temperature": 0,
        "logprobs": True,
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        def _do():
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        data = _call_with_retry(_do, max_retries=3, base_delay=5.0, max_delay=90.0)
        choice = data["choices"][0]
        # output is think-stripped; the logprob aggregates below are over the ORIGINAL
        # token stream, so they can diverge for a thinking model. Acceptable: this is a
        # heuristic confidence proxy on a parked, qwen-default (non-thinking) path.
        text = _strip_think(choice["message"]["content"])
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        if not lp_content:
            return {"output": text, "avg_logprob": 0.0, "min_logprob": 0.0,
                    "num_tokens": 0}
        lps = [tok["logprob"] for tok in lp_content if "logprob" in tok]
        avg = sum(lps) / len(lps) if lps else 0.0
        return {"output": text, "avg_logprob": avg,
                "min_logprob": min(lps) if lps else 0.0, "num_tokens": len(lps)}
    except (urllib.error.HTTPError, urllib.error.URLError,
            TimeoutError, OSError) as e:
        import sys
        print(f"    ollama-v1 error: {e}", file=sys.stderr)
        return None


def call_backend(prompt: str, system: str, backend_key: str,
                 timeout: int = 300, schema: dict | None = None,
                 content_sensitivity: str | None = None) -> str | None:
    """Call a specific backend by name without touching the active-backend global.

    schema, when given, forces schema-constrained JSON on BOTH paths: Ollama's
    `format` (local) and OpenAI `response_format: json_schema` (cloud).

    content_sensitivity (A19): "pd" | "restricted" | None. None resolves from
    COUNCIL_CONTENT_SENSITIVITY, else RESTRICTED (Option B fail-closed). The gate
    fires inside _call_cloud's choke point for cloud backends; loopback (qwen/
    gemma local) is always family-eligible so it passes regardless.
    """
    cfg = MODEL_BACKENDS.get(backend_key, {})
    if cfg.get("type") == "ollama":
        return _call_ollama(prompt, system, timeout=timeout, schema=schema)
    return _call_cloud(prompt, system, backend_key, timeout=timeout, schema=schema,
                       content_sensitivity=content_sensitivity)


def estimate_tokens(text: str) -> int:
    """Rough token count: 4 chars/token. Sufficient for cost-delta accounting."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Concurrent batch dispatch — the OpenRouter free-tier "second worker"
# ---------------------------------------------------------------------------
# Fires `primary` (e.g. nemotron) CONCURRENTLY, paced by a token bucket to the
# free-tier rate, capped at a daily budget; any item that is throttle-exhausted,
# cap-exceeded, or errors falls back per-item to `fallback` (local Spark). The
# batch always completes: free 550B where the cap/throttle allow, local otherwise.
# Value is PARALLELISM (cloud serves many at once; the local GPU serializes), not
# per-call speed (Phase-0: nemotron ~108s ≈ qwen3.6:35b ~98s). §13: `primary` must
# be a PUBLIC-DOMAIN-eligible backend — the _assert_egress_allowed guard still
# refuses it under COUNCIL_LOCAL_ONLY=1, so manuscript/the restricted tier work can't route here.

_BUDGET_LOCK = threading.Lock()


def _budget_path() -> Path:
    return Path(os.environ.get(
        "COUNCIL_OPENROUTER_BUDGET",
        str(Path.home() / ".cache" / "council_openrouter_budget.json")))


def budget_used_today() -> int:
    """Calls charged against today's (UTC) free-tier budget. Read-only."""
    p = _budget_path()
    if not p.exists():
        return 0
    try:
        return int(json.loads(p.read_text()).get(time.strftime("%Y-%m-%d", time.gmtime()), 0))
    except (OSError, json.JSONDecodeError, ValueError):
        return 0


def _budget_reserve(cap: int) -> bool:
    """Atomically reserve one primary call against today's cap. True => proceed
    with primary; False => cap reached, caller falls back. Self-pruning: keeps
    only today's count, so the file never grows."""
    p = _budget_path()
    today = time.strftime("%Y-%m-%d", time.gmtime())
    with _BUDGET_LOCK:
        d = {}
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                d = {}
        cur = int(d.get(today, 0))
        if cur >= cap:
            return False
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({today: cur + 1}))
        except OSError:
            pass
        return True


class _TokenBucket:
    """Thread-safe token bucket: `rate` tokens/sec, capacity `cap`. 20/min => 0.333/s."""
    def __init__(self, rate: float, cap: float):
        self.rate, self.cap = rate, float(cap)
        self.tokens = float(cap)
        self.t = time.time()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.time()
                self.tokens = min(self.cap, self.tokens + (now - self.t) * self.rate)
                self.t = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            time.sleep(wait + random.uniform(0, 0.4))  # jitter breaks herd sync


def call_llm_batch(items: list, system: str = "", primary: str = "nemotron",
                   fallback: str = "qwen", schema: dict | None = None,
                   rpm: int = 20, max_inflight: int = 28, daily_cap: int = 900,
                   timeout: int = 300,
                   content_sensitivity: str | None = None) -> list[dict]:
    """Concurrent batch dispatch with rate-limit, daily budget, and Spark fallback.

    items: list of prompt strings, or (prompt, system) tuples (per-item system
        overrides the batch `system`).
    Returns results IN ORDER:
      [{"output": str, "served": "nemotron"|"qwen", "fell_back": bool,
        "latency_s": float}, ...]
    schema (a JSON Schema), when given, forces structured JSON on both the cloud
    (response_format) and local (Ollama format) paths.
    """
    norm = [(it if isinstance(it, tuple) else (it, system)) for it in items]
    bucket = _TokenBucket(rate=rpm / 60.0, cap=min(rpm, max_inflight))
    results: list = [None] * len(norm)

    def worker(i: int, prompt: str, sys_: str) -> None:
        t0 = time.time()
        out, served, fell_back = None, primary, False
        # SCALE-OUT GATE (A2): _budget_reserve coordinates THREADS within
        # one process (a _BUDGET_LOCK + a per-process JSON counter). It is correct
        # under today's topology — the dispatcher serialises the cloud free-tier
        # pass (WB_MAX_CONCURRENT=1, one host), so exactly one process reserves at a
        # time. It is NOT cross-process safe: once a second wb lane / worker #2
        # exists, N processes each read cur<cap and over-draw the shared OpenRouter
        # free daily quota (a *failed* call still burns it). Before that activation,
        # replace this with the single cross-process authority lane_governor.reserve
        # (SQLite BEGIN IMMEDIATE; register an "openrouter" lane with nemotron's live
        # 20/min·1000/day, set ~20% under per the module's self-throttle convention).
        # Do NOT run two budget authorities in parallel — that reintroduces the race.
        if _budget_reserve(daily_cap):
            bucket.acquire()
            out = call_backend(prompt, sys_, primary, timeout=timeout, schema=schema,
                               content_sensitivity=content_sensitivity)
        if out is None:  # cap reached, throttle-exhausted, or error -> local fallback
            # NOTE: schema is NOT forwarded to the local fallback. Ollama's
            # grammar-constrained `format` returns EMPTY for some model+schema
            # combos (: qwen3.6:35b + this relations schema = 0 output),
            # while the same model emits clean JSON from the prompt alone. The
            # cloud primary NEEDS response_format; the local safety net must not
            # be silently broken by it.
            out = call_backend(prompt, sys_, fallback, timeout=timeout,
                               content_sensitivity=content_sensitivity)
            served, fell_back = fallback, True
        results[i] = {"output": out or "", "served": served,
                      "fell_back": fell_back, "latency_s": round(time.time() - t0, 1)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_inflight) as ex:
        futs = [ex.submit(worker, i, p, s) for i, (p, s) in enumerate(norm)]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    return results


def cascade_call_llm(prompt: str, system: str, profile: list[tuple],
                     confidence_fn, timeout: int = 300,
                     content_sensitivity: str | None = None) -> dict:
    """Cascade routing dispatcher.

    profile: [(backend_key, threshold), ...] — non-final tiers have a float
        threshold; final tier's threshold is None (always returned).
    confidence_fn: (output_str) -> float in [0.0, 1.0]. Returning <threshold
        triggers escalation to the next tier.

    Returns dict with output, tier_used, attempts log, total cost estimate.
    """
    attempts = []
    for idx, (backend_key, threshold) in enumerate(profile):
        is_final = (idx == len(profile) - 1) or threshold is None
        t0 = time.time()
        out = call_backend(prompt, system, backend_key, timeout=timeout,
                           content_sensitivity=content_sensitivity)
        elapsed = time.time() - t0

        if out is None:
            attempts.append({
                "tier": backend_key, "confidence": None,
                "duration_s": elapsed, "tokens_in": 0, "tokens_out": 0,
                "cost_usd": 0.0, "outcome": "backend_error",
            })
            if is_final:
                return {"output": None, "tier_used": None, "attempts": attempts,
                        "total_cost_usd": sum(a["cost_usd"] for a in attempts)}
            continue

        tok_in = estimate_tokens(prompt) + estimate_tokens(system)
        tok_out = estimate_tokens(out)
        price = TIER_PRICING.get(backend_key, {"input": 0.0, "output": 0.0})
        cost = (tok_in * price["input"] + tok_out * price["output"]) / 1_000_000
        confidence = confidence_fn(out) if not is_final else 1.0
        attempt = {
            "tier": backend_key, "confidence": confidence,
            "duration_s": elapsed, "tokens_in": tok_in, "tokens_out": tok_out,
            "cost_usd": cost,
            "outcome": "returned" if (is_final or confidence >= threshold) else "escalated",
        }
        attempts.append(attempt)

        if is_final or confidence >= threshold:
            return {"output": out, "tier_used": backend_key, "attempts": attempts,
                    "total_cost_usd": sum(a["cost_usd"] for a in attempts)}

    return {"output": None, "tier_used": None, "attempts": attempts,
            "total_cost_usd": sum(a["cost_usd"] for a in attempts)}


# ---------------------------------------------------------------------------
# JSON parsing utilities
# ---------------------------------------------------------------------------

def parse_json_fence(raw: str) -> dict | None:
    """Extract a JSON object from a ```json code fence, or try raw parse.

    Leading ``<think>…</think>`` reasoning block(s) are stripped first:
    reasoning models (GLM 5.2 / MiniMax / DeepSeek-r1) emit their chain-of-thought
    ahead of the answer, and that prose routinely contains ``{`` / ``}`` characters.
    The first-``{`` / last-``}`` substring fallback below would then straddle a brace
    inside the reasoning and fail to parse — the Pickwick "could not parse structured
    response" defect that left Plot Structure unrendered. ``_strip_think`` is leading-
    anchored + idempotent, so this is a no-op for non-reasoning output."""
    raw = _strip_think(raw) or ""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            pass
    return None


# ---------------------------------------------------------------------------
# Common filesystem helpers
# ---------------------------------------------------------------------------

def manuscript_dir(mid: str) -> Path:
    return MANUSCRIPTS_ROOT / mid


# ---------------------------------------------------------------------------
# Tool-calling LLM dispatch (T-4.2.9.A Proposal B β-MiniMax routing)
# ---------------------------------------------------------------------------
# Per `project_world_inventor_routing_beta_minimax.md`. Additive primitives —
# existing call_llm() callers unaffected. World-inventor-clerk is the first
# consumer; pattern reusable for other interactive clerks needing tool-calling.


def _call_openai_compat_with_tools(
    messages: list[dict],
    backend_key: str,
    tools: list[dict] | None = None,
    tool_choice: str = "auto",
    timeout: int = 300,
    content_sensitivity: str | None = None,
) -> dict | None:
    """OpenAI-compat call returning structured dict (with tool_calls support).

    Differs from _call_openai_compat() in three ways:
    1. Takes messages list directly (multi-turn flows including tool messages).
    2. Optional tools parameter for function-calling.
    3. Returns dict {content, tool_calls} instead of bare string.

    Does NOT silently swallow HTTP/network errors (unlike _call_openai_compat
    which returns None) — caller decides fallback strategy.

    Returns None if no API key. Raises HTTPError / URLError / TimeoutError on
    exhausted retries so caller can implement fallback chain.
    """
    cfg = MODEL_BACKENDS[backend_key]
    _assert_egress_allowed(cfg["base_url"])  # PD(3): raises past the fallback chain
    # A19 INC-3b: the §13 rights gate at the tool-calling choke point — covers both
    # the primary and the plain-text fallback (both pass through here), AFTER the
    # egress guard. RightsViolation is a RuntimeError, NOT in call_llm_with_tools'
    # caught (HTTP/URL/OS)Error tuple, so it propagates past the fallback chain rather
    # than degrading. Outside any try.
    _assert_rights(backend_key, content_sensitivity)
    api_key = cfg.get("api_key", "")
    if not api_key:
        import sys
        print(f"    No API key for {backend_key}", file=sys.stderr)
        return None

    body: dict = {
        "model": cfg["model_id"],
        "messages": messages,
        "max_tokens": cfg.get("max_tokens", 16000),
        "temperature": 0,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice
    if "thinking_mode" in cfg:
        body["thinking"] = {"type": cfg["thinking_mode"]}

    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{cfg['base_url']}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            # Together AI sits behind Cloudflare, which 403s (error 1010) a
            # User-Agent-less request; the other cloud lanes accept any UA, so a
            # constant UA here is additive + harmless and unblocks Together.
            "User-Agent": "council-pipeline/0.1 (council-ops)",
        },
        method="POST",
    )

    def _do():
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    # Cost-ledger capture ( cost-agent extension): this is MiniMax's PRIMARY
    # path (world-inventor tool-calling), so without recording here its real spend
    # is invisible. Record on success with the usage block already on the wire; on
    # error record a status then RE-RAISE — this function must not swallow (the
    # caller's fallback chain depends on the exception). Recording is best-effort.
    _t0 = time.time()
    try:
        data = _call_with_retry(_do, max_retries=3, base_delay=1.0, max_delay=30.0)
    except (urllib.error.HTTPError, urllib.error.URLError,
            TimeoutError, ConnectionError, OSError) as e:
        status = f"http_{e.code}" if isinstance(e, urllib.error.HTTPError) else "error"
        _record_call(backend_key, status, time.time() - _t0)
        raise
    msg = data["choices"][0]["message"]
    _record_call(backend_key, "ok", time.time() - _t0, usage=data.get("usage"))
    return {
        "content": _strip_think(msg.get("content") or msg.get("reasoning_content") or ""),
        "tool_calls": msg.get("tool_calls") or [],
    }


def call_llm_with_tools(
    messages: list[dict],
    tools: list[dict],
    backend: str = "minimax",
    fallback_backend: str = "deepseek",
    tool_choice: str = "auto",
    timeout: int = 300,
    content_sensitivity: str | None = None,
) -> dict | None:
    """Tool-calling LLM dispatch with primary + fallback chain.

    Returns dict {content, tool_calls, backend_used, fallback_invoked} on
    success, None on hard failure (both backends exhausted, or non-retryable
    error like 401/403).

    **Fallback semantics:** when primary fails (transient retries exhausted —
    e.g., daily MiniMax token-allowance exhaustion or persistent 5xx), retries
    with fallback backend WITHOUT tools (plain-text-only graceful degradation).
    Per `feedback_deepseek_v4_flash_toolcall_unreliable.md`, V4 Flash
    tool-calling is borderline-broken (Issues #826/#1244), so fallback
    intentionally skips tool-use that turn. Caller can detect
    `fallback_invoked=True` to log telemetry or signal degraded retrieval.

    **Non-retryable errors (400/401/403):** logged and returned as None —
    fallback would not help (auth/request-shape issue affects both backends).

    Args:
        messages: OpenAI Chat Completions message list. Caller manages history
            including assistant tool_calls and tool result messages.
        tools: OpenAI tool-call schema list. Required (use plain call_llm() for
            non-tool calls).
        backend: Primary backend key (default "minimax" — MiniMax M2.7).
        fallback_backend: Fallback key (default "deepseek" — V4 Flash). Plain-
            text only on fallback.
        tool_choice: "auto" / "required" / {"type":"function",...}. Passed only
            to primary; fallback never sees tools.
        timeout: Per-call timeout in seconds.

    Returns:
        {
            "content": str,            # may be empty if model only emitted tool_calls
            "tool_calls": list,        # empty list when fallback_invoked or no tools fired
            "backend_used": str,       # "minimax" or "deepseek"
            "fallback_invoked": bool,  # True iff primary failed and fallback served
        }
        or None on hard failure.
    """
    import sys

    # Primary attempt with tools
    try:
        result = _call_openai_compat_with_tools(
            messages=messages,
            backend_key=backend,
            tools=tools,
            tool_choice=tool_choice,
            timeout=timeout,
            content_sensitivity=content_sensitivity,
        )
        if result is not None:
            return {
                **result,
                "backend_used": backend,
                "fallback_invoked": False,
            }
    except urllib.error.HTTPError as e:
        if e.code in _NON_RETRYABLE_STATUSES:
            print(f"    {backend} non-retryable HTTP {e.code}: {e.reason}",
                  file=sys.stderr)
            return None
        print(f"    {backend} exhausted retries (HTTP {e.code}); "
              f"falling back to {fallback_backend} (plain-text, no tools)",
              file=sys.stderr)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        print(f"    {backend} connection failed ({type(e).__name__}: {e}); "
              f"falling back to {fallback_backend} (plain-text, no tools)",
              file=sys.stderr)

    # Fallback attempt — plain-text only (no tools per V4 Flash defect)
    try:
        result = _call_openai_compat_with_tools(
            messages=messages,
            backend_key=fallback_backend,
            tools=None,
            timeout=timeout,
            content_sensitivity=content_sensitivity,
        )
        if result is None:
            return None
        return {
            **result,
            "backend_used": fallback_backend,
            "fallback_invoked": True,
        }
    except (urllib.error.HTTPError, urllib.error.URLError,
            TimeoutError, ConnectionError, OSError) as e:
        print(f"    Fallback {fallback_backend} also failed "
              f"({type(e).__name__}: {e}); giving up", file=sys.stderr)
        return None
