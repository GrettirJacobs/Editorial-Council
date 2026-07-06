#!/usr/bin/env python3
"""DSPy optimizer wrappers for the Voice Clerk.

DEPRECATION-SAFE: All DSPy imports are wrapped in try/except.
If DSPy is unavailable or GEPA/InferRules are removed in a future
release, these functions return graceful error messages.
The Voice Clerk MUST function without this module.

See Voice_Clerk_Design.md §3.4 for the deprecation safety contract.
"""
from __future__ import annotations

import json
from pathlib import Path

# --- Deprecation-safe imports ---
_DSPY_AVAILABLE = False
_GEPA_AVAILABLE = False
_INFER_RULES_AVAILABLE = False

try:
    import dspy
    _DSPY_AVAILABLE = True
except ImportError:
    pass

if _DSPY_AVAILABLE:
    try:
        from dspy import GEPA
        _GEPA_AVAILABLE = True
    except ImportError:
        pass
    try:
        from dspy import InferRules
        _INFER_RULES_AVAILABLE = True
    except ImportError:
        pass


def is_available() -> dict[str, bool]:
    """Report availability of DSPy components."""
    return {
        "dspy": _DSPY_AVAILABLE,
        "gepa": _GEPA_AVAILABLE,
        "infer_rules": _INFER_RULES_AVAILABLE,
    }


def distill_principles(episodes: list[dict],
                       model_name: str = "deepseek/deepseek-chat",
                       api_base: str | None = None,
                       api_key: str | None = None) -> dict:
    """Layer B: Distill episodes into natural-language principles
    using dspy.InferRules.

    Args:
        episodes: List of reviewed episode dicts with human_verdict.
        model_name: LiteLLM model identifier.

    Returns:
        {"principles": [...], "status": "ok"} or {"error": "...", "status": "unavailable"}
    """
    if not _INFER_RULES_AVAILABLE:
        return {
            "status": "unavailable",
            "error": "dspy.InferRules not available. "
                     "Install dspy or write principles manually. "
                     "See Voice_Clerk_Design.md §3.4.",
        }

    if not episodes:
        return {"status": "ok", "principles": [],
                "note": "No reviewed episodes to distill."}

    try:
        # Configure DSPy LM.
        lm_kwargs = {}
        if api_base:
            lm_kwargs["api_base"] = api_base
        if api_key:
            lm_kwargs["api_key"] = api_key
        lm = dspy.LM(model_name, **lm_kwargs)
        dspy.configure(lm=lm)

        # Define signature for voice assessment.
        class VoiceAssessment(dspy.Signature):
            """Assess whether a passage matches the author's voice."""
            passage: str = dspy.InputField(desc="A passage from the manuscript")
            flag_reason: str = dspy.InputField(desc="Why this passage was flagged")
            assessment: str = dspy.OutputField(desc="sounds_right, sounds_wrong, or intentional_shift")

        # Build training examples from episodes.
        trainset = []
        for ep in episodes:
            if not ep.get("human_verdict"):
                continue
            example = dspy.Example(
                passage=ep["passage"][:500],
                flag_reason=ep.get("flag_reason", ""),
                assessment=ep["human_verdict"],
            ).with_inputs("passage", "flag_reason")
            trainset.append(example)

        if len(trainset) < 5:
            return {"status": "ok", "principles": [],
                    "note": f"Only {len(trainset)} examples — need ≥5 for distillation."}

        # Run InferRules.
        optimizer = InferRules(max_rules=10)
        predictor = dspy.Predict(VoiceAssessment)

        def metric(example, pred, trace=None):
            return 1.0 if pred.assessment == example.assessment else 0.0

        optimized = optimizer.compile(predictor, trainset=trainset, metric=metric)

        # Extract the inferred rules from the optimized program.
        rules = []
        if hasattr(optimized, "demos"):
            for demo in optimized.demos:
                if hasattr(demo, "rationale"):
                    rules.append(demo.rationale)
        # Also check for instruction modifications.
        if hasattr(optimized, "signature") and hasattr(optimized.signature, "instructions"):
            rules.append(optimized.signature.instructions)

        return {"status": "ok", "principles": rules}

    except Exception as e:
        return {"status": "error", "error": str(e)}


def evolve_voice_prompt(episodes: list[dict],
                        current_prompt: str,
                        model_name: str = "deepseek/deepseek-chat",
                        api_base: str | None = None,
                        api_key: str | None = None,
                        generations: int = 5,
                        population_size: int = 10) -> dict:
    """Layer C: Evolve the voice description prompt using dspy.GEPA.

    Args:
        episodes: List of reviewed episode dicts.
        current_prompt: The current voice_prompt.txt content.
        model_name: LiteLLM model identifier.
        generations: Number of evolutionary generations.
        population_size: Population size per generation.

    Returns:
        {"evolved_prompt": str, "score": float, "status": "ok"}
        or {"error": "...", "status": "unavailable"}
    """
    if not _GEPA_AVAILABLE:
        return {
            "status": "unavailable",
            "error": "dspy.GEPA not available. "
                     "Edit voice_prompt.txt manually. "
                     "See Voice_Clerk_Design.md §3.4.",
        }

    if not episodes or len(episodes) < 10:
        return {
            "status": "ok",
            "evolved_prompt": current_prompt,
            "note": f"Only {len(episodes)} episodes — need ≥10 for evolution.",
        }

    try:
        lm_kwargs = {}
        if api_base:
            lm_kwargs["api_base"] = api_base
        if api_key:
            lm_kwargs["api_key"] = api_key
        lm = dspy.LM(model_name, **lm_kwargs)
        dspy.configure(lm=lm)

        class VoiceConsistency(dspy.Signature):
            """Given a passage and a voice description, assess consistency."""
            voice_description: str = dspy.InputField(
                desc="Description of the author's voice")
            passage: str = dspy.InputField(
                desc="A passage from the manuscript")
            flag_reason: str = dspy.InputField(
                desc="Why this passage was flagged as potentially inconsistent")
            assessment: str = dspy.OutputField(
                desc="sounds_right, sounds_wrong, or intentional_shift")

        trainset = []
        for ep in episodes:
            if not ep.get("human_verdict"):
                continue
            example = dspy.Example(
                voice_description=current_prompt,
                passage=ep["passage"][:500],
                flag_reason=ep.get("flag_reason", ""),
                assessment=ep["human_verdict"],
            ).with_inputs("voice_description", "passage", "flag_reason")
            trainset.append(example)

        if len(trainset) < 10:
            return {
                "status": "ok",
                "evolved_prompt": current_prompt,
                "note": f"Only {len(trainset)} usable examples.",
            }

        predictor = dspy.Predict(VoiceConsistency)

        def metric(example, pred, trace=None):
            return 1.0 if pred.assessment == example.assessment else 0.0

        optimizer = GEPA(
            metric=metric,
            num_generations=generations,
            population_size=population_size,
        )
        optimized = optimizer.compile(predictor, trainset=trainset)

        # Extract evolved instruction/prompt.
        evolved = current_prompt
        if hasattr(optimized, "signature") and hasattr(optimized.signature, "instructions"):
            evolved = optimized.signature.instructions

        # Compute score against training set.
        correct = 0
        for ex in trainset:
            try:
                pred = optimized(
                    voice_description=evolved,
                    passage=ex.passage,
                    flag_reason=ex.flag_reason,
                )
                if pred.assessment == ex.assessment:
                    correct += 1
            except Exception:
                pass
        score = correct / max(len(trainset), 1)

        return {
            "status": "ok",
            "evolved_prompt": evolved,
            "score": round(score, 3),
            "generations": generations,
            "population_size": population_size,
            "training_examples": len(trainset),
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}
