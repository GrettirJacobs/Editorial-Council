#!/usr/bin/env python3
""": guard the no-explicit-cap (DEFAULT) half of the reasoning-truncation fix.

``test_reasoning_caps.py`` polices EXPLICIT ``call_llm(max_tokens=K)`` sites in the
brief/plot pipeline. This is its complement: a ``call_llm`` site that passes NO explicit
cap inherits a per-backend DEFAULT — the cloud backend's
``MODEL_BACKENDS[...]['max_tokens']`` (via ``_call_openai_compat``) or ``_call_ollama``'s
own signature default (via the local path). A reasoning backend (GLM 5.2 = ``glm`` /
``together``; ``deepseek-r1`` with ``thinking_mode='enabled'``; a reasoning local qwen)
emits a ``<think>`` block that counts against ``max_tokens``, so a default below
REASONING_FLOOR truncates structured JSON exactly as the explicit-cap case did (the
Pickwick defect). This guard asserts every chat-completion default clears the
floor.

UNIFORM floor (not reasoning-only) by design — matches ``test_reasoning_caps``'s stated
philosophy: ``max_tokens`` is a CAP not a charge, so the floor is free headroom for a
non-reasoning backend and the guard is self-maintaining (a NEW backend added at 8192 reds
this guard, forcing a conscious floor decision rather than a silent truncation trap).

GATED: the default raises ship in the gated post-drain producer batch
(``design-docs/Render_Fix_Apply_Sheet_2026_06_27.md``, "Diff 6") — they edit
``clerks/shared/llm_backends.py``, which the live sweep's pipeline imports, so they cannot
apply until ``sweep_watch`` reports ``not_running``. Until then the defaults are still 8192
and this guard SKIPS (rather than redding the suite). In the same post-drain pass that
applies Diff 6, flip GATED_UNTIL_DRAIN to False; the guard then enforces the floor for good
and catches any future backend/default that re-introduces a sub-floor cap.

Why ``call_ollama_v1_with_logprobs`` (an 8192 literal at llm_backends ~:782) is NOT scanned:
it is the cascade Tier-1 confidence-proxy path, not structured-JSON extraction — a truncated
logprob probe degrades a confidence number, it does not break a JSON parse. Out of scope for
this guard (noted in the Diff-6 audit memo).
"""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_backends as lb
from test_reasoning_caps import REASONING_FLOOR  # single-source the floor (drift-tested below)

# Flipped False in the post-drain pass that applied the Diff-6 default raises.
GATED_UNTIL_DRAIN = False


def _scan(backends: dict, ollama_default: int) -> list[str]:
    """Pure detector: every chat-completion default below REASONING_FLOOR.

    Scans the per-backend cfg defaults (skipping embeddings-only / ollama-routed
    entries that carry no ``model_id`` — those have no cfg cap of their own) plus
    ``_call_ollama``'s signature default (the local no-explicit-cap path)."""
    violations: list[str] = []
    for key, cfg in backends.items():
        if not isinstance(cfg, dict) or "model_id" not in cfg:
            continue
        cap = cfg.get("max_tokens")
        if cap is None or cap < REASONING_FLOOR:
            violations.append(f"MODEL_BACKENDS[{key!r}].max_tokens={cap}")
    if ollama_default < REASONING_FLOOR:
        violations.append(f"_call_ollama default max_tokens={ollama_default}")
    return violations


def _live_violations() -> list[str]:
    return _scan(
        lb.MODEL_BACKENDS,
        inspect.signature(lb._call_ollama).parameters["max_tokens"].default,
    )


class TestReasoningDefaultCap(unittest.TestCase):
    def test_floor_single_sourced(self):
        """The floor must match the explicit-cap guard's — one definition, no drift.
        Always active (a constant read, no backend call)."""
        import test_reasoning_caps as trc
        self.assertEqual(REASONING_FLOOR, trc.REASONING_FLOOR)

    def test_no_subfloor_defaults(self):
        violations = _live_violations()
        if GATED_UNTIL_DRAIN and violations:
            self.skipTest(
                f"GATED post-drain (apply Diff 6, then flip GATED_UNTIL_DRAIN): "
                f"{len(violations)} default(s) below {REASONING_FLOOR}: {violations}")
        self.assertEqual(
            violations, [],
            f"chat-completion default(s) below the {REASONING_FLOOR}-token reasoning "
            f"floor (a no-explicit-cap call_llm truncates a reasoner here): {violations}")

    def test_detector_flags_a_low_default(self):
        """The detector must actually flag a sub-floor value — a self-test (synthetic
        inputs, gate-independent) so a refactor that stops reading the configs can't make
        this guard vacuously pass. Always active, regardless of GATED_UNTIL_DRAIN."""
        v = _scan(
            {
                "low": {"model_id": "x", "max_tokens": 2000},
                "ok": {"model_id": "y", "max_tokens": REASONING_FLOOR},
                "emb": {"base_url": "z"},  # no model_id → correctly skipped
            },
            ollama_default=REASONING_FLOOR,
        )
        self.assertEqual(v, ["MODEL_BACKENDS['low'].max_tokens=2000"])
        # a sub-floor ollama signature default is caught too:
        self.assertIn(
            "_call_ollama default max_tokens=8192", _scan({}, ollama_default=8192))
        # an already-compliant floor is never a violation:
        self.assertEqual([], _scan({"m": {"model_id": "z", "max_tokens": REASONING_FLOOR}},
                                   ollama_default=REASONING_FLOOR))


if __name__ == "__main__":
    unittest.main(verbosity=2)
