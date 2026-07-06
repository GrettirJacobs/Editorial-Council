#!/usr/bin/env python3
"""Real end-to-end brief smoke (EC-internal rung-1, the *real* one).

The audit found rung-1 hollow: ``council ci`` certified a **dry-run plan**
— it built the DAG and passed preflight, but ran no clerk and asserted no brief,
so "the council works" was never actually measured. ``stranger_smoke`` phases D/E
round-trip a *single* model call + the evaluate backend, but still never produce
the deliverable. This rung closes that gap end to end: it runs the **real
pipeline** on a tiny bundled fixture with a **local model** and asserts a real
``editorial_brief.md`` comes out with its core sections.

It is the honest form of "does a fresh checkout actually produce a brief?":

  * REAL stages — ``pipeline.py run`` (ingest → evaluate → … → briefing), not a
    dry run; real clerk subprocesses, real local inference.
  * NO our-keys, NO Spark — a scrubbed stranger env pointed at the stranger's own
    local Ollama (default :11434), **never** the production sweep on :11435. With
    keys scrubbed the run costs $0 (cloud-only dims like worldbuilding degrade
    gracefully — they are non-critical; the brief still renders).
  * A throwaway ``MANUSCRIPTS_ROOT`` — never touches the live corpus tree.
  * The assertion is the deliverable: ``editorial_brief.md`` exists, is
    non-trivial, carries the always-rendered core anchors (title, Manuscript
    Overview, Clerk Coverage), AND — the honesty tightening (A5) — has
    **>=1 local-critical dimension (continuity/outline) actually rendered**, so a
    *fully-degraded* brief (only the unconditional anchors, every analysis
    dimension missing) no longer passes. ``worldbuilding`` is a cloud-only
    *enrichment* dimension that legitimately degrades with no keys; it is excluded
    from the breadth gate upstream, so it never trips this assertion.

This needs a local GPU + a small pulled model, so like phases D/E it is **opt-in**
(``council ci --full`` / run this script directly), never part of the default
fast/safe ``council ci``.

Usage:
    python3 tools/e2e_brief.py                       # :11434, qwen2.5:7b
    python3 tools/e2e_brief.py --ollama-url http://127.0.0.1:11434 --model qwen2.5:7b
    python3 tools/e2e_brief.py --timeout 1200
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNCIL_ROOT = HERE.parent
ORCHESTRATOR = COUNCIL_ROOT / "clerks" / "pipeline-orchestrator" / "pipeline.py"
ORCH_VENV_PY = ORCHESTRATOR.parent / "venv" / "bin" / "python3"
FIXTURE = HERE / "fixtures" / "tiny_brief_fixture.txt"

sys.path.insert(0, str(HERE))
import stranger_smoke as ss  # noqa: E402 — reuse the scrubbed stranger env

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"

# Anchors the briefing clerk renders unconditionally (even when every analysis
# dimension is missing/degraded) — so asserting them proves the brief assembled,
# not that the inputs were rich. Keep this minimal and degrade-proof.
CORE_ANCHORS = ["# Editorial Brief", "## Manuscript Overview", "## Clerk Coverage"]
MIN_BRIEF_BYTES = 400

# The breadth dimensions that MUST render on local inference (no cloud key needed).
# Asserting >=1 of these is non-degraded is the honesty tightening: it proves
# the brief carries real analytical content, not just the unconditional CORE_ANCHORS.
# continuity + outline are the load-bearing structural dimensions (the A6 work proved
# they run reliably even on book-length local runs).
LOCAL_CRITICAL_DIMS = ("continuity", "outline")


def orch_python() -> str:
    return str(ORCH_VENV_PY) if ORCH_VENV_PY.exists() else sys.executable


def missing_anchors(text: str) -> list[str]:
    """Core brief sections absent from ``text`` (empty list == a complete brief).

    Pure so the assertion logic is unit-testable without firing inference."""
    return [a for a in CORE_ANCHORS if a not in text]


def breadth_verdict(out: str) -> tuple[str | None, list[str]]:
    """Parse the pipeline's printed breadth verdict line (pipeline.py prints
    ``<icon> Verdict: BREADTH-COMPLETE`` / ``DEGRADED — missing: a, b`` / ``FAILED``).

    Returns ``(verdict, missing)`` — verdict lowercased ('breadth-complete' |
    'degraded' | 'failed' | …) or None if no verdict line was printed; missing is
    the lowercased core-dimension labels named after ``missing:``. Takes the LAST
    verdict line (the final breadth verdict). Pure → unit-testable without inference."""
    verdict: str | None = None
    missing: list[str] = []
    for line in out.splitlines():
        m = re.search(r"Verdict:\s*([A-Za-z][A-Za-z-]*)", line)
        if not m:
            continue
        verdict = m.group(1).lower()
        mm = re.search(r"missing:\s*(.+?)\s*$", line)
        missing = ([d.strip().lower() for d in mm.group(1).split(",") if d.strip()]
                   if mm else [])
    return verdict, missing


def _ok(m: str) -> None:
    print(f"  {GREEN}PASS{RESET}  {m}")


def _fail(m: str) -> None:
    print(f"  {RED}FAIL{RESET}  {m}")


def run(ollama_url: str, model: str, timeout: int) -> bool:
    print(f"Real end-to-end brief — pipeline.py run on a tiny fixture\n"
          f"  endpoint={ollama_url}  model={model}  (no keys, throwaway corpus root)\n")

    if not FIXTURE.exists() or FIXTURE.stat().st_size == 0:
        _fail(f"missing bundled fixture: {FIXTURE}")
        return False
    _ok(f"fixture present: {FIXTURE.relative_to(COUNCIL_ROOT)}")

    with tempfile.TemporaryDirectory() as fake_home, \
         tempfile.TemporaryDirectory() as corpus_root:
        env = ss.stranger_env(ollama_url, model, fake_home)
        # Never write into the live corpus tree (the running fleet uses it).
        env["MANUSCRIPTS_ROOT"] = corpus_root

        cmd = [orch_python(), str(ORCHESTRATOR), "run", "e2e_brief_smoke",
               "--source", str(FIXTURE), "--model", "qwen", "--eval-backend", "local"]
        print(f"  running: {' '.join(cmd[1:])}\n  (full DAG on a 2-chapter fixture; "
              f"this takes a few minutes)\n")
        try:
            r = subprocess.run(cmd, cwd=ORCHESTRATOR.parent, env=env,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            _fail(f"pipeline did not finish within {timeout}s")
            return False

        brief = Path(corpus_root) / "e2e_brief_smoke" / "editorial_brief.md"
        out = (r.stdout + r.stderr)
        if not brief.exists():
            _fail(f"no editorial_brief.md produced (pipeline exit {r.returncode})")
            print("  last pipeline output:")
            for ln in out.strip().splitlines()[-15:]:
                print(f"        {ln}")
            return False

        text = brief.read_text(errors="replace")
        size = len(text.encode())
        if size < MIN_BRIEF_BYTES:
            _fail(f"editorial_brief.md is implausibly small ({size} bytes)")
            return False
        _ok(f"editorial_brief.md produced ({size // 1024 or 1} KB)")

        missing = missing_anchors(text)
        if missing:
            _fail(f"brief missing core sections: {missing}")
            return False
        _ok(f"brief carries all core sections: {', '.join(CORE_ANCHORS)}")

        # The critical chain (ingest→evaluate→continuity→outline→briefing) must
        # have succeeded for a real brief to exist; a 'failed' verdict means a
        # critical stage broke.
        verdict, missing = breadth_verdict(out)
        if verdict == "failed":
            _fail("pipeline reported a FAILED verdict (a critical stage broke)")
            return False

        # A5 honesty tightening: the CORE_ANCHORS render even when every analysis
        # dimension degraded, so anchors alone do not prove a *real* brief. Require
        # >=1 local-critical dimension actually rendered — a fully-degraded brief
        # (anchors only) now fails. (worldbuilding is cloud-only enrichment, excluded
        # from the breadth gate upstream, so it never appears in `missing` here.)
        if verdict is None:
            print(f"  {YELLOW}WARN{RESET}  no breadth verdict line parsed — relying on anchors only")
        else:
            present = [d for d in LOCAL_CRITICAL_DIMS if d not in missing]
            if not present:
                _fail(f"fully-degraded brief — no local-critical dimension rendered "
                      f"(verdict={verdict}, missing={missing or 'all'}); "
                      f"the unconditional anchors are not enough to certify a real brief")
                return False
            _ok(f"breadth verdict: {verdict}"
                + (f" — missing: {', '.join(missing)}" if missing else "")
                + f"; local-critical rendered: {', '.join(present)}")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434",
                    help="The stranger's local Ollama (NOT our Spark :11435)")
    ap.add_argument("--model", default="qwen2.5:7b",
                    help="A small pulled local model (default: qwen2.5:7b)")
    ap.add_argument("--timeout", type=int, default=1200,
                    help="Hard cap on the whole run (seconds, default 1200)")
    args = ap.parse_args(argv)

    ok = run(args.ollama_url, args.model, args.timeout)
    print(f"\n{'=' * 60}")
    print(f"{GREEN}✅ REAL BRIEF PRODUCED{RESET}" if ok
          else f"{RED}❌ NO REAL BRIEF{RESET}")
    if ok:
        print("A fresh checkout runs real stages and produces an editorial_brief.md.")
    print('=' * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
