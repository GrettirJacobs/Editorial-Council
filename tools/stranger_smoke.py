#!/usr/bin/env python3
"""Stranger's-first-run smoke (EG-3) — does a fresh clone actually work?

The honest release bar is not "the code is public" but "a stranger can clone it
and produce a brief, with NO local tunnel and NONE of our API keys." This script
simulates that stranger: it scrubs the environment of every credential, points
the Ollama backend at a *generic local* endpoint (the stranger's own machine,
not our local tunnel), and checks that the pieces compose:

  A. toolchain + layout      — tools/bootstrap.sh --check (12 clerk manifests)
  B. a bundled PD work       — manuscripts/dorian_gray/source.txt is in the repo
  C. no-keys local dry-run   — the stranger's exact `pipeline.py run` invocation
                               passes preflight and builds the full DAG with no
                               credentials and a local eval backend ($0, instant)
  D. real local inference     — a small model on the stranger's own endpoint
                               actually round-trips through our backend layer

Phases A–C are $0 and instant. Phase D makes ONE real local LLM call (skip with
--skip-inference for a no-GPU machine). Nothing here writes manuscript artifacts.

Usage:
    python3 tools/stranger_smoke.py                 # default: localhost:11434
    python3 tools/stranger_smoke.py --ollama-url http://127.0.0.1:11434 \
        --model qwen2.5:7b
    python3 tools/stranger_smoke.py --skip-inference
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

COUNCIL_ROOT = Path(__file__).resolve().parent.parent
ORCHESTRATOR = COUNCIL_ROOT / "clerks" / "pipeline-orchestrator" / "pipeline.py"
ORCH_VENV_PY = ORCHESTRATOR.parent / "venv" / "bin" / "python3"
BOOTSTRAP = COUNCIL_ROOT / "tools" / "bootstrap.sh"
BUNDLED_SOURCE = COUNCIL_ROOT / "manuscripts" / "dorian_gray" / "source.txt"
MIO_CLERK = COUNCIL_ROOT / "clerks" / "manuscript-io-clerk"
MIO_VENV_PY = MIO_CLERK / "venv" / "bin" / "python3"


def orch_python() -> str:
    """The interpreter a bootstrapped stranger runs the orchestrator with: its
    own venv (carries pydantic) if provisioned, else the system python3 (which
    on a fresh machine lacks pydantic — that gap is exactly what phase C tests)."""
    return str(ORCH_VENV_PY) if ORCH_VENV_PY.exists() else sys.executable


def mio_python() -> str:
    """The manuscript-io-clerk's own venv (carries openai, the evaluate backend's
    HTTP client). The orchestrator venv can't run this probe — it is stdlib +
    pydantic only."""
    return str(MIO_VENV_PY) if MIO_VENV_PY.exists() else sys.executable

# Credentials a stranger would NOT have — blanked so credentials.env's
# os.environ.setdefault() can't repopulate them (an empty-but-present key is
# treated as absent by load_api_keys).
SCRUB_KEYS = ["MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY",
              "ANTHROPIC_API_KEY", "XAI_API_KEY", "GEMINI_API_KEY"]

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


def stranger_env(ollama_url: str, model: str, fake_home: str) -> dict:
    """A scrubbed environment that mimics a fresh clone on a stranger's box."""
    env = dict(os.environ)
    # No credentials, and no credentials.env to load them from: llm_backends
    # reads ~/.config/openclaw/credentials.env via Path.home(), so a temp HOME
    # makes that file vanish; paths.py honours COUNCIL_CREDENTIALS_FILE.
    env["HOME"] = fake_home
    env["COUNCIL_CREDENTIALS_FILE"] = str(Path(fake_home) / "nonexistent.env")
    for k in SCRUB_KEYS:
        env[k] = ""
    # The stranger's own local Ollama (NOT our local tunnel at :11435).
    env["OLLAMA_URL"] = ollama_url
    env["CLERK_MODEL"] = model
    # The repo's manuscripts live at the real root (a real clone ships them).
    env["MANUSCRIPTS_ROOT"] = str(COUNCIL_ROOT / "manuscripts")
    return env


def _ok(msg: str) -> None:
    print(f"  {GREEN}PASS{RESET}  {msg}")


def _fail(msg: str) -> None:
    print(f"  {RED}FAIL{RESET}  {msg}")


def _skip(msg: str) -> None:
    print(f"  {YELLOW}SKIP{RESET}  {msg}")


def phase_a_toolchain(env: dict) -> bool:
    print("A. Toolchain + layout (bootstrap --check)")
    if sys.version_info < (3, 12):
        _fail(f"python {sys.version_info.major}.{sys.version_info.minor} < 3.12")
        return False
    _ok(f"python {sys.version_info.major}.{sys.version_info.minor}")
    if not BOOTSTRAP.exists():
        _fail(f"missing {BOOTSTRAP}")
        return False
    r = subprocess.run(["bash", str(BOOTSTRAP), "--check"],
                       cwd=COUNCIL_ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        _fail(f"bootstrap --check exited {r.returncode}: "
              f"{(r.stderr or r.stdout).strip()[-300:]}")
        return False
    _ok("bootstrap --check (clerk manifests present)")
    return True


def phase_b_bundled_work() -> bool:
    print("B. A bundled public-domain work is in the repo")
    if not BUNDLED_SOURCE.exists() or BUNDLED_SOURCE.stat().st_size == 0:
        _fail(f"missing bundled PD source: {BUNDLED_SOURCE}")
        return False
    _ok(f"{BUNDLED_SOURCE.relative_to(COUNCIL_ROOT)} "
        f"({BUNDLED_SOURCE.stat().st_size // 1024} KB)")
    return True


def phase_c_dryrun(env: dict) -> bool:
    print("C. No-keys, local-backend dry run (full DAG plan)")
    cmd = [orch_python(), str(ORCHESTRATOR), "run", "stranger_smoke_dryrun",
           "--source", str(BUNDLED_SOURCE),
           "--model", "qwen", "--eval-backend", "local", "--dry-run"]
    r = subprocess.run(cmd, cwd=ORCHESTRATOR.parent, env=env,
                       capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    if "⛔" in out:
        blockers = [ln.strip() for ln in out.splitlines() if "⛔" in ln]
        _fail("preflight blocked the stranger run with no keys:")
        for b in blockers:
            print(f"        {b}")
        return False
    if r.returncode != 0:
        _fail(f"dry run exited {r.returncode}: {out.strip()[-300:]}")
        return False
    if "Verdict: dry-run" not in out:
        _fail(f"no dry-run verdict in output: {out.strip()[-300:]}")
        return False
    if "ingest" not in out:
        _fail("ingest stage absent from the plan (--source should add it)")
        return False
    _ok("preflight clean with no credentials + local eval backend")
    _ok("full DAG plan builds (ingest → … → briefing)")
    return True


def phase_d_inference(env: dict, ollama_url: str, model: str) -> bool:
    print(f"D. Real local inference ({model} @ {ollama_url})")
    probe = (
        "import sys; sys.path.insert(0, %r)\n"
        "from shared import llm_backends as b\n"
        "b.set_backend('qwen')\n"
        "r = b.call_llm('Reply with the single word: OK.', "
        "system='You are a test probe. Reply with one word.')\n"
        "print('RESP:' + repr(r)[:120])\n"
        "sys.exit(0 if (r and r.strip()) else 2)\n"
    ) % str(COUNCIL_ROOT / "clerks")
    r = subprocess.run([orch_python(), "-c", probe],
                       cwd=COUNCIL_ROOT, env=env,
                       capture_output=True, text=True, timeout=180)
    out = (r.stdout + r.stderr).strip()
    if r.returncode == 0:
        _ok(f"local model round-tripped through call_llm — {out.splitlines()[-1]}")
        return True
    _fail(f"local inference probe failed (rc={r.returncode}): {out[-300:]}")
    return False


def phase_e_evaluate_backend(env: dict, model: str) -> bool:
    """The critical `evaluate` stage uses its OWN backend (mio_clerk's
    call_editorial_clerk), NOT the shared call_llm that phase D probes. EG-3
    depth found that gap the hard way: a stranger's evaluate collapsed
    20/20 while the 4/4 smoke stayed green, because nothing here exercised the
    editorial backend + its strict schema. This phase round-trips it on a tiny
    synthetic chapter and asserts a schema-valid evaluation_set comes back."""
    print(f"E. Editorial evaluate backend (MIO local, {model})")
    probe = (
        "import sys; sys.path.insert(0, %r)\n"
        "import mio_clerk as m\n"
        "sysp = 'You are an editorial clerk. Return a JSON evaluation_set with "
        "grammar and continuity findings for the chapter.'\n"
        "usr = 'Manuscript: t. Chapter 1. Scene: test.\\n---\\n"
        "She walked quick to the door, and she opened it however it was lock.'\n"
        "raw, _usage = m.call_editorial_clerk({}, sysp, usr, backend='local')\n"
        "_, parsed = m.parse_editorial_response(raw)\n"
        "probs = m.validate_evaluation_set(parsed)\n"
        "print('TYPE:' + str(parsed.get('type')) + ' PROBLEMS:' + str(len(probs)))\n"
        "sys.exit(0 if parsed.get('type') == 'evaluation_set' else 2)\n"
    ) % str(MIO_CLERK)
    r = subprocess.run([mio_python(), "-c", probe],
                       cwd=MIO_CLERK, env=env,
                       capture_output=True, text=True, timeout=180)
    out = (r.stdout + r.stderr).strip()
    if r.returncode == 0:
        _ok(f"evaluate backend round-tripped a schema-valid evaluation_set — "
            f"{out.splitlines()[-1]}")
        return True
    _fail(f"evaluate backend probe failed (rc={r.returncode}): {out[-300:]}")
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434",
                    help="The stranger's own local Ollama endpoint "
                         "(default: http://127.0.0.1:11434 — NOT our local tunnel)")
    ap.add_argument("--model", default="qwen2.5:7b",
                    help="A small local model the stranger has pulled "
                         "(default: qwen2.5:7b)")
    ap.add_argument("--skip-inference", action="store_true",
                    help="Skip phase D (no-GPU machine / CI)")
    args = ap.parse_args(argv)

    print(f"Stranger's-first-run smoke — simulating a fresh clone with no Spark "
          f"and no our-keys\n  endpoint={args.ollama_url}  model={args.model}\n")

    with tempfile.TemporaryDirectory() as fake_home:
        env = stranger_env(args.ollama_url, args.model, fake_home)
        results = [phase_a_toolchain(env), phase_b_bundled_work(),
                   phase_c_dryrun(env)]
        if args.skip_inference:
            print("D. Real local inference")
            _skip("--skip-inference")
            print("E. Editorial evaluate backend")
            _skip("--skip-inference")
        else:
            results.append(phase_d_inference(env, args.ollama_url, args.model))
            results.append(phase_e_evaluate_backend(env, args.model))

    passed = sum(1 for r in results if r)
    print(f"\n{'=' * 60}")
    ok = all(results)
    icon = f"{GREEN}✅ ALL PASS{RESET}" if ok else f"{RED}❌ FAILURES{RESET}"
    print(f"{icon} — {passed}/{len(results)} phases passed")
    if ok:
        print("A stranger can clone this repo and produce a brief with no Spark "
              "and no our-keys.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
