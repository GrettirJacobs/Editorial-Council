#!/usr/bin/env python3
"""``rebrief_orchestrator`` (OPP-1) — the re-brief sweep, as a committed,
repeatable tool with the OC_-path bug fixed at the source. cleared the 14-work STALE backlog with three throwaway scratchpad scripts
(``rebrief_sweep.sh`` + ``oc_glm_render.sh`` + ``redebate.sh``). This tool is the
durable form of that process. Per work it runs, in order:

  1. ANALYSIS   ``pipeline.py run <slug> --force --model <analysis-model> [--local-only]``
                (re-runs the clerk stages so the brief reflects the current code)
  2. SYNTHESIS  ``briefing_clerk.py <slug> --model <synth-model>``
                (re-renders just the editorial brief on the chosen tier)
  3. DEBATE     (optional, --debate) ``debate_brief.py <brief-path> --rounds N`` then
                ``extract_critique.py <new-debate-dir>`` — re-debates an already-debated
                work (which debate_driver's idempotency refuses) so a post-fix
                ``critique_findings.json`` lands beside the pre-fix one for findings_diff.

THE OC_-PATH FIX ( §11 bug, baked in here):
  When briefing_clerk.py runs STANDALONE (step 2) it imports the BARE resolver
  ``llm_backends.manuscript_dir`` = ``MANUSCRIPTS_ROOT / <id>`` (no subdir search), so
  an ``OC_``/``IC_`` work (which lives at ``manuscripts/<category>/<slug>/``) resolves
  to a non-existent flat path → FileNotFoundError (it crashed the glm render for
  frankenstein/congreve/crime/moby in the sweep). In-pipeline this never bites because
  ``pipeline.py`` pre-sets ``MANUSCRIPTS_ROOT`` to the resolved parent before spawning
  clerks. So this tool does the SAME thing for the standalone steps: it resolves each
  slug with the correct multi-strategy ``paths.resolve_manuscript_dir`` and passes
  ``MANUSCRIPTS_ROOT=<resolved>.parent`` to every subprocess. We do NOT refactor the
  shared bare resolver (it's correct in-pipeline and feeds ~30 clerks).

Cost / externality (the project guidelines4.1) — committing this tool is $0 and effect-free;
RUNNING it is the gated action:
  * the default analysis+synthesis tier is qwen → $0 (no per-token spend; --local-only
    auto-applied because qwen is a local backend);
  * ⚠️ a real run is NOT egress-free even at the $0 tier: the pipeline (#editorial) and
    briefing clerk (#briefing) post status to Discord on every run — this is the clerks'
    own long-standing behavior, inherited here, and --local-only does NOT suppress it.
    So ANY real run is a §14.1 Discord externality regardless of --debate. (Suppressing
    the clerk status posts would need a clerk change — out of scope for this tool.)
  * the proven-quality sweep is ``--analysis-model deepseek --synth-model glm``
    (~$9-15 for ~13 works; per-token API → ASK the user first);
  * ``--debate`` adds the full 9-voice #council debate transcript + spends on the debate
    + extraction → ASK.
  * ``--dry-run`` prints every command (and the OC_-corrected env) without running,
    posting, or spending — use it to inspect before committing to a real run.

Discipline: recommend/execute-on-explicit-invocation only; no timer, no auto-run. The
PD-guard is inherited at the staleness/findings layer, but a re-brief can target any
slug the operator names, so keep --local-only the default for manuscript processing.
NB: ``--from-staleness`` covers FLAT-layout PD works only (it reuses brief_staleness's
bare-slug candidate universe, which mirrors debate_driver and skips OC_/IC_ subdir
works) — name OC_ slugs explicitly to re-brief them.

Usage:
  python3 tools/rebrief_orchestrator.py jane_eyre dorian_gray            # $0 local re-brief
  python3 tools/rebrief_orchestrator.py --from-staleness                 # all STALE candidates
  python3 tools/rebrief_orchestrator.py jane_eyre --dry-run              # show commands only
  python3 tools/rebrief_orchestrator.py jane_eyre --analysis-model deepseek --synth-model glm --debate
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "clerks" / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths            # noqa: E402  the CORRECT multi-strategy resolver (the OC_ fix)
import llm_backends     # noqa: E402  backend locality (local-only auto-decide)
import provenance       # noqa: E402  A19: authoritative rights-tier (cloud-synth gate)
import brief_staleness as bs  # noqa: E402  --from-staleness candidate list

ORCH_PY = ROOT / "clerks" / "pipeline-orchestrator" / "pipeline.py"
ORCH_VENV_PY = ORCH_PY.parent / "venv" / "bin" / "python3"
BRIEF_PY = ROOT / "clerks" / "briefing-clerk" / "briefing_clerk.py"
BRIEF_VENV_PY = BRIEF_PY.parent / "venv" / "bin" / "python3"
DEBATE_PY = ROOT / "clerks" / "feedback-clerk" / "debate_brief.py"
EXTRACT_PY = ROOT / "tools" / "extract_critique.py"
DEBATES_ROOT = ROOT / "clerks" / "feedback-clerk" / "debates"


def _venv_or(py: Path) -> str:
    return str(py) if py.exists() else sys.executable


def _is_local(model: str) -> bool:
    b = llm_backends.MODEL_BACKENDS.get(model)
    return bool(b.get("local")) if b else False


# ============================ pure / testable ================================ #
def manuscript_env(slug: str, manuscripts_root: Path | None = None) -> dict:
    """The OC_-path fix: an env overlay whose MANUSCRIPTS_ROOT points at the resolved
    work's PARENT, so a standalone briefing_clerk.py (bare resolver) finds an OC_/IC_
    work. Pure (resolve_manuscript_dir never raises; falls back to the convention path)."""
    resolved = paths.resolve_manuscript_dir(slug, root=manuscripts_root)
    overlay = {"MANUSCRIPTS_ROOT": str(resolved.parent)}
    # A19 INC-3b: the synth step runs briefing_clerk.py STANDALONE (not through
    # execute_pipeline), so it does not inherit pipeline.py's COUNCIL_CONTENT_SENSITIVITY
    # export — under a cloud --synth-model (glm/deepseek, the proven-quality lane) it
    # would RightsViolation on a PD work. Set it authoritatively from the work's rights
    # tier (PD corpus -> pd; any non-PD slug -> restricted, fail-closed -> cloud synth
    # refused), so every step (analysis/synth/debate/extract) inherits the right value.
    overlay["COUNCIL_CONTENT_SENSITIVITY"] = (
        "pd" if provenance.rights_tier_of(slug) == provenance.PD else "restricted")
    return overlay


def plan_commands(slug: str, *, analysis_model: str = "qwen", synth_model: str = "qwen",
                  eval_backend: str = "minimax", debate: bool = False, rounds: int = 2,
                  extract_backend: str = "deepseek",
                  manuscripts_root: Path | None = None) -> list[dict]:
    """Build the ordered step list for one work WITHOUT executing — the dry-run/test
    surface. Each step: {label, cmd, cwd, env_overlay}. The env_overlay carries the
    OC_-corrected MANUSCRIPTS_ROOT (the load-bearing fix)."""
    env_overlay = manuscript_env(slug, manuscripts_root)
    resolved = paths.resolve_manuscript_dir(slug, root=manuscripts_root)
    steps: list[dict] = []

    analysis = [_venv_or(ORCH_VENV_PY), str(ORCH_PY), "run", slug, "--force",
                "--model", analysis_model, "--eval-backend", eval_backend]
    if _is_local(analysis_model):
        analysis.append("--local-only")   # guarantee $0/no-egress for a local model
    steps.append({"label": f"analysis[{analysis_model}]", "cmd": analysis,
                  "cwd": str(ORCH_PY.parent), "env_overlay": env_overlay})

    synth = [_venv_or(BRIEF_VENV_PY), str(BRIEF_PY), slug, "--model", synth_model]
    steps.append({"label": f"synthesis[{synth_model}]", "cmd": synth,
                  "cwd": str(BRIEF_PY.parent), "env_overlay": env_overlay})

    if debate:
        # Always pass the RESOLVED brief path (OC_-safe; sidesteps debate_brief's own
        # slug resolution). Extraction runs on the dir debate_brief creates (resolved
        # at run time via the before/after dir diff).
        brief_path = resolved / "editorial_brief.md"
        steps.append({"label": "debate", "cmd": [sys.executable, str(DEBATE_PY),
                      str(brief_path), "--rounds", str(rounds)],
                      "cwd": str(ROOT), "env_overlay": env_overlay,
                      "discord_effect": True})
        steps.append({"label": "extract", "cmd": [sys.executable, str(EXTRACT_PY),
                      "<new-debate-dir>", "--backend", extract_backend],
                      "cwd": str(ROOT), "env_overlay": env_overlay,
                      "resolve_debate_dir": True})
    return steps


def resolve_slugs(args) -> list[str]:
    """Explicit slugs ∪ (--from-staleness STALE candidates). De-duped, order-stable."""
    slugs = list(args.slugs)
    if args.from_staleness:
        for r in bs.report_candidates():
            if r.get("level") == "stale" and r["slug"] not in slugs:
                slugs.append(r["slug"])
    return slugs


# ============================ execution ====================================== #
def _run_step(step: dict, *, env: dict, timeout: int) -> int:
    print(f"    $ (MANUSCRIPTS_ROOT={step['env_overlay']['MANUSCRIPTS_ROOT']}) "
          + " ".join(step["cmd"]), flush=True)
    r = subprocess.run(step["cmd"], cwd=step["cwd"], env=env, timeout=timeout)
    return r.returncode


def _newest_debate_dir(work_prefix: str, pre_existing: set[str]) -> Path | None:
    """Newest debates/<work_prefix>_<ts> dir not present before THIS work's debate ran.

    Scoped to ``<work_prefix>_`` (the resolved manuscript-dir name debate_brief uses for
    the dir, mirroring debate_driver.newest_debate_dir) so a CONCURRENT writer — the
    02:00 council-debate-driver or a second orchestrator run — can never divert the
    extraction onto another work's fresh debate dir."""
    cands = [d for d in DEBATES_ROOT.glob(f"{work_prefix}_*")
             if d.is_dir() and d.name not in pre_existing]
    return max(cands, key=lambda d: d.stat().st_mtime) if cands else None


def run_work(slug: str, *, args) -> dict:
    print(f"\n== {slug}")
    steps = plan_commands(slug, analysis_model=args.analysis_model,
                          synth_model=args.synth_model, eval_backend=args.eval_backend,
                          debate=args.debate, rounds=args.rounds,
                          extract_backend=args.extract_backend)
    result = {"slug": slug, "steps": []}
    work_prefix = paths.resolve_manuscript_dir(slug).name   # debate-dir name prefix (H)
    pre_dirs: set[str] = set()
    analysis_ok = True
    for step in steps:
        env = {**os.environ, **step["env_overlay"]}
        if args.dry_run:
            print(f"    [{step['label']}] $ (MANUSCRIPTS_ROOT="
                  f"{step['env_overlay']['MANUSCRIPTS_ROOT']}) " + " ".join(step["cmd"]))
            result["steps"].append({"label": step["label"], "rc": "dry"})
            continue
        # (G) never overwrite a good brief / debate on top of a FAILED analysis: if the
        # analysis step didn't succeed, skip the downstream steps for this work.
        if not analysis_ok and not step["label"].startswith("analysis"):
            print(f"    [{step['label']}] skipped — analysis failed")
            result["steps"].append({"label": step["label"], "rc": "skip:analysis-failed"})
            continue
        if step.get("resolve_debate_dir"):
            newdir = _newest_debate_dir(work_prefix, pre_dirs)
            if newdir is None:
                print("    [extract] no new debate dir for this work — skipping extraction")
                result["steps"].append({"label": "extract", "rc": "skipped"})
                continue
            step = {**step, "cmd": [c if c != "<new-debate-dir>" else str(newdir)
                                    for c in step["cmd"]]}
        if step["label"] == "debate":
            pre_dirs = {d.name for d in DEBATES_ROOT.glob(f"{work_prefix}_*") if d.is_dir()}
        try:
            rc = _run_step(step, env=env, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
        result["steps"].append({"label": step["label"], "rc": rc})
        if step["label"].startswith("analysis") and rc != 0:
            analysis_ok = False
        if rc not in (0, "dry"):
            print(f"    [{step['label']}] rc={rc} — continuing (per-work resilient)")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Re-brief (+optional re-debate) a set of works (OPP-1)")
    ap.add_argument("slugs", nargs="*", help="work slugs to re-brief")
    ap.add_argument("--from-staleness", action="store_true",
                    help="also include every STALE debate candidate (brief_staleness; "
                         "FLAT-layout PD works only — name OC_/IC_ slugs explicitly)")
    ap.add_argument("--analysis-model", default="qwen",
                    help="pipeline analysis backend (default qwen = $0 local; deepseek = cloud)")
    ap.add_argument("--synth-model", default="qwen",
                    help="briefing synthesis backend (default qwen = $0 local; glm = proven tier)")
    ap.add_argument("--eval-backend", default="minimax", help="pipeline --eval-backend")
    ap.add_argument("--debate", action="store_true",
                    help="re-debate each re-briefed work (POSTS TO DISCORD + spends — §14.1)")
    ap.add_argument("--rounds", type=int, default=2, choices=(1, 2))
    ap.add_argument("--extract-backend", default="deepseek", help="extract_critique backend")
    ap.add_argument("--timeout", type=int, default=54000, help="per-step timeout (s)")
    ap.add_argument("--dry-run", action="store_true", help="print commands; run/spend nothing")
    args = ap.parse_args(argv)

    slugs = resolve_slugs(args)
    if not slugs:
        ap.error("no works to process — name slugs or pass --from-staleness")
    cloud = not (_is_local(args.analysis_model) and _is_local(args.synth_model))
    if args.dry_run:
        tag = "[DRY-RUN — no run/post/spend]"
    elif cloud:
        tag = "[CLOUD $$ + posts to Discord — §14.1]"
    else:
        tag = "[$0 local, but still posts status to Discord #editorial/#briefing — §14.1]"
    print(f"rebrief_orchestrator: {len(slugs)} work(s); analysis={args.analysis_model} "
          f"synth={args.synth_model} debate={args.debate} {tag}")
    t0 = time.time()
    results = [run_work(s, args=args) for s in slugs]
    print(f"\ndone in {time.time() - t0:.0f}s — "
          + " | ".join(f"{r['slug']}:{','.join(str(s['rc']) for s in r['steps'])}" for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
