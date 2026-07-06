#!/usr/bin/env python3
""": guard the brief/plot pipeline against reasoning-model truncation.

Reasoning backends (GLM 5.2 confirmed via the Pickwick plot defect — its <think>
output counts against max_tokens; MiniMax latent) truncate a structured response
when the explicit max_tokens cap is too low: the JSON is cut off mid-object and
never closes, so parse_json_fence returns None ('could not parse structured
response'). The fix raises every brief/plot-pipeline ``call_llm`` cap to at least
REASONING_FLOOR (max_tokens is a CAP, not a charge — free headroom for
non-reasoning backends, room to think for reasoning ones; matches the
plot_detect 4000->16000 precedent).

This test scans the pipeline source and fails if any ``call_llm`` carries an
explicit ``max_tokens`` constant below the floor. It is a source-AST guard (runs
nothing, touches no backend) so it is safe to run while a sweep is live.

Why ``call_deepseek`` sites are NOT scanned: that path hardcodes
``thinking: {type: disabled}`` (llm_backends.call_deepseek) so it never reasons
and cannot truncate this way — constellation/scaffold/evolution are correctly
out of scope. Sites that pass NO explicit cap inherit call_llm's 8192 default;
raising that default is a separate, broader change (a noted follow-up), so this
guard only polices EXPLICIT caps.

GATED: the cap raises ship in the gated post-drain producer batch
(design-docs/Render_Fix_Apply_Sheet_2026_06_27.md, "Diff 5") — they edit the
clerks the live sweep owns, so they cannot be applied until sweep_watch reports
not_running. Until then the scan finds the pre-fix caps and the test SKIPS rather
than redding the suite. In the same post-drain pass that applies the caps, flip
GATED_UNTIL_DRAIN to False; the guard then enforces the floor for good and catches
any future regression that re-lowers a cap.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

# Flipped False in the post-drain pass that applied the Diff-5 cap raises.
GATED_UNTIL_DRAIN = False

# The reasoning-headroom floor. Matches the plot_detect fix (16000) and
# nemotron's rich-extraction precedent. Above call_llm's 8192 non-reasoning default.
REASONING_FLOOR = 16000

ROOT = Path(__file__).resolve().parent.parent.parent

# The brief/plot pipeline: every clerk whose structured-output prompts route
# through call_llm and can therefore receive a reasoning backend (--model
# together / minimax / a reasoning local). plot_clerk.py is already compliant
# ( raised its detect cap to 16000) — included so the guard proves it.
PIPELINE_FILES = [
    "clerks/briefing-clerk/briefing_clerk.py",
    "clerks/plot-clerk/integrity_engine.py",
    "clerks/plot-clerk/integration_engine.py",
    "clerks/plot-clerk/plot_clerk.py",
]


def _call_llm_low_caps(path: Path) -> list[tuple[int, int]]:
    """Return (lineno, max_tokens) for every ``call_llm(..., max_tokens=K)`` in
    ``path`` whose K is an int constant below REASONING_FLOOR."""
    tree = ast.parse(path.read_text(), filename=str(path))
    hits: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else None)
        if name != "call_llm":
            continue
        for kw in node.keywords:
            if kw.arg != "max_tokens":
                continue
            v = kw.value
            if isinstance(v, ast.Constant) and isinstance(v.value, int) \
                    and v.value < REASONING_FLOOR:
                hits.append((node.lineno, v.value))
    return hits


def _scan() -> list[str]:
    violations: list[str] = []
    for rel in PIPELINE_FILES:
        p = ROOT / rel
        if not p.exists():            # file moved/renamed — surface, don't silently pass
            violations.append(f"{rel}: MISSING (pipeline file moved?)")
            continue
        for lineno, cap in _call_llm_low_caps(p):
            violations.append(f"{rel}:{lineno} call_llm(max_tokens={cap})")
    return violations


class TestReasoningCaps(unittest.TestCase):
    def test_no_low_caps_in_brief_pipeline(self):
        violations = _scan()
        if GATED_UNTIL_DRAIN and violations:
            self.skipTest(
                f"GATED post-drain (apply Diff 5, then flip GATED_UNTIL_DRAIN): "
                f"{len(violations)} cap(s) below {REASONING_FLOOR}: {violations}")
        self.assertEqual(
            violations, [],
            f"call_llm sites below the {REASONING_FLOOR}-token reasoning floor "
            f"(reasoning models truncate here): {violations}")

    def test_scanner_detects_a_low_cap(self):
        """The scanner itself must work — a self-test so a no-op scan (e.g. an AST
        change that stops matching call_llm) can't make the guard silently vacuous.
        Always active, regardless of GATED_UNTIL_DRAIN."""
        import tempfile
        src = "x = call_llm(prompt, max_tokens=2000)\ny = call_llm(p, max_tokens=16000)\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(src)
            tmp = Path(f.name)
        try:
            hits = _call_llm_low_caps(tmp)
        finally:
            tmp.unlink()
        self.assertEqual(hits, [(1, 2000)])  # the 16000 site is compliant, not flagged


if __name__ == "__main__":
    unittest.main(verbosity=2)
