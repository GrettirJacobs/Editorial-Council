#!/usr/bin/env python3
"""Pipeline Orchestrator — runs the full manuscript pipeline as a single command.

Stdlib-only. Uses graphlib.TopologicalSorter for dependency-aware parallel
execution, marker files for resumability, and urllib.request for Discord
webhook progress reporting.

Usage:
    python3 pipeline.py run <manuscript_id> [--model qwen] [--source path]
    python3 pipeline.py run <manuscript_id> --force
    python3 pipeline.py run <manuscript_id> --from outline
    python3 pipeline.py run <manuscript_id> --only theme
    python3 pipeline.py status <manuscript_id>
    python3 pipeline.py run <manuscript_id> --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import tempfile
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, Future, wait, FIRST_COMPLETED
from dataclasses import dataclass, field
from datetime import datetime, timezone
from graphlib import TopologicalSorter
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Repo-relative path layer (E / CV-6): COUNCIL_ROOT computed from this file's
# location, env-overridable, so a fresh clone runs from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared import paths
MANUSCRIPTS_ROOT = paths.MANUSCRIPTS_ROOT
CLERKS_ROOT = paths.CLERKS_ROOT
# Publish the resolved roots so every spawned clerk subprocess inherits them.
paths.export_env()


def _mdir(manuscript_id: str) -> Path:
    """The directory for ``manuscript_id`` wherever it lives (flat, or nested in
    an ``NN_OC_*``/``NN_IC_*`` category folder, or via a legacy slug). Reads the
    module-level ``MANUSCRIPTS_ROOT`` so tests that monkeypatch it still work."""
    return paths.resolve_manuscript_dir(manuscript_id, root=MANUSCRIPTS_ROOT)
# Shared Discord posting module
_discord_post = (lambda *a, **k: None)  # messaging stripped in the public build
# Content contracts (PC(3)/CV-10): predicate gates with cardinality floors
# (still the source of the evaluate-stage floor helpers).
from shared import content_contracts
# Schema contracts (PD(1)/CV-9): Pydantic models — shape plus floors-on-models;
# owns per-artifact validation on the pipeline path.
from shared import contracts
from shared import provenance  # A19: authoritative rights-tier classifier (SSOT tier.py)
# Local-only egress guard (PD(3)/CV-2): the per-call host guard lives in
# llm_backends; the orchestrator only needs the local-backend roster and the
# env-var name it exports to clerk subprocesses.
from shared.llm_backends import (LOCAL_ONLY_ENV, CONTENT_SENSITIVITY_ENV,
                                 local_backend_choices)
# A11 Inc-1: (form & scale)-adaptive stage selection. Same-dir sibling module
# (the script dir is on sys.path[0]); profiles.py is pure-stdlib and imports
# nothing from pipeline, so there is no cycle.
from profiles import select_profile, PROFILES
MAX_PARALLEL = int(os.environ.get("PIPELINE_MAX_PARALLEL", "3"))

# PC(3) fixpoint redispatch: per-dimension redispatch attempts cap (spec: 2).
REDISPATCH_CAP = 2
# Per-stage subprocess timeout. The heavy clerks (continuity/character/theme/
# plot/pacing/outline) resume per-chapter (e.g. continuity skips chapters already
# in chapters_seen), so a flat 2h cap stranded the LARGEST books: they timed out
# mid-book every window, failed, redispatched, and exhausted the attempt budget
# before finishing — war_peace (365 ch) stalled while les_miserables (366 ch) only
# finished by luck of fitting the budget (2026-06-20 straggler triage). Scale the
# cap by chapter count so big books finish within budget, and give the slower
# local-qwen backend extra room. Because a timed-out stage still RESUMES on the
# next pass, this ceiling only bounds churn/spend — never correctness.
STAGE_TIMEOUT_BASE = 7200            # 2h — unchanged for normal-size books
STAGE_TIMEOUT_MAX = 28800           # 8h ceiling (bounds a genuinely-hung stage)
STAGE_TIMEOUT_CHAPTERS_PER_UNIT = 120  # +1 base unit (2h) per ~120 chapters

# A6 long-narrative robustness — no-progress watchdog (replaces the fixed
# wall-clock SIGKILL for stages that checkpoint per-chapter). Two independent
# deadlines (the systemd WatchdogSec + RuntimeMaxSec model, validated by the
# research swarm): an INACTIVITY window reset every time the stage lands
# a new checkpoint, plus a generous ABSOLUTE CEILING backstop for a
# pathological-but-busy loop. The strand was the OPPOSITE failure: continuity on
# a 365-ch giant makes real monotonic checkpoint progress (~7 min/ch) but the
# fixed 8h ceiling SIGKILLed it mid-book and REDISPATCH_CAP escalated it. With
# the inactivity watchdog a checkpointing stage runs to completion as long as
# chapters keep landing; a genuinely-hung stage still dies within the window.
STAGE_INACTIVITY_SECS = int(os.environ.get("STAGE_INACTIVITY_SECS", 45 * 60))  # 45m since last new checkpoint
STAGE_ABSOLUTE_CEILING_SECS = int(os.environ.get("STAGE_ABSOLUTE_CEILING_SECS", 72 * 3600))  # 72h backstop
WATCHDOG_POLL_SECS = 20
WATCHDOG_GRACE_SECS = 30             # SIGTERM → wait → SIGKILL
# Council-queue escalation (same substrate as sweep_loop.py / PC(1)).
QUEUE_CLI = paths.QUEUE_CLI
QUEUE_AGENT = "pipeline"


# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------

@dataclass
class Stage:
    """A single pipeline stage."""
    name: str
    deps: list[str]
    clerk_dir: str                   # relative to CLERKS_ROOT
    command: list[str]               # {id} and {model} are substituted at runtime
    outputs: list[str]               # paths relative to MANUSCRIPTS_ROOT/{id}/
    critical: bool = True
    accepts_model: bool = False      # whether --model flag should be forwarded
    model_choices: list[str] = field(default_factory=list)  # if set, only forward model when it's in this list
    allowed_exit_codes: list[int] = field(default_factory=list)  # non-zero codes that still count as success
    accepts_force: bool = False      # whether --force should be forwarded from pipeline
    # A6: glob (relative to MANUSCRIPTS_ROOT/{id}/) of this stage's per-chapter
    # checkpoints. When set, run_stage uses the no-progress watchdog (inactivity +
    # absolute ceiling) keyed on the count of these files; run_with_redispatch
    # treats a kill that LANDED new checkpoints as progress (no attempt charged).
    # Unset → the legacy fixed _stage_timeout (correct for fast/non-resumable stages).
    progress_glob: str = ""


# The standard backend allowlist shared by every model-gated analysis stage. A
# stage with model_choices forwards --model only when the chosen backend is in
# this list (else build_command skips --model and the clerk uses its own default;
# under --local-only the preflight turns that skip into a refuse-to-leak). One
# constant replaces the 9 byte-identical copies it had ( INC-1;
# behavior-identical — same list, same membership). The eventual policy-tagged
# model registry (design-docs/Rights_Aware_LLM_Router_Design_2026_06_26.md) will
# derive this from `not is_loopback`-style metadata at INC-3/4.
STANDARD_MODEL_CHOICES = ["deepseek", "deepseek-or", "minimax", "gemma", "qwen", "nemotron", "glm", "fugu", "together"]


STAGES: dict[str, Stage] = {
    "ingest": Stage(
        name="ingest",
        deps=[],
        clerk_dir="manuscript-io-clerk",
        # --force always: ingest only executes when fresh (no manifest → force is a
        # no-op) or when the pipeline INVALIDATED it (code-hash change / content-gate
        # failure → a re-ingest is exactly what's wanted). Without it, an invalidated
        # or resumed-mid-run work hard-fails at mio's "already ingested; pass --force"
        # guard (the sea_wolf cutover casualty). Re-ingest is idempotent and
        # preserves prepped source.txt/paratext, so forcing is safe.
        command=["python3", "mio_clerk.py", "ingest", "{source}", "--id", "{id}", "--force"],
        outputs=["manifest.json"],
        critical=True,
    ),
    "evaluate": Stage(
        name="evaluate",
        deps=["ingest"],
        clerk_dir="manuscript-io-clerk",
        command=["python3", "mio_clerk.py", "evaluate", "{id}", "--parallel", "4"],
        outputs=["chapters/"],
        critical=True,
        accepts_force=True,
        progress_glob="chapters/*/evaluation.json",
    ),
    "continuity": Stage(
        name="continuity",
        deps=["evaluate"],
        clerk_dir="continuity-clerk",
        # P1 (giant-pipeline): --parallel fans out the stateless per-chapter
        # extraction (the ~43h serial wall on a 365-chapter giant); mirrors the
        # evaluate stage. Output-identical to serial. Picked up by NEW orchestrator
        # launches only — an in-flight run keeps its old serial invocation.
        command=["python3", "continuity_clerk.py", "build", "{id}", "--parallel", "4"],
        outputs=["continuity/inventory.json"],
        critical=True,
        accepts_force=True,
        accepts_model=True,   # A6: continuity now honours --model (cloud-lane works
        model_choices=STANDARD_MODEL_CHOICES,  # cloud lane (e.g. DeepSeek) or local (qwen)
        progress_glob="continuity/per_chapter/*.json",
    ),
    "outline": Stage(
        name="outline",
        deps=["evaluate"],
        clerk_dir="outline-clerk",
        command=["python3", "outline_clerk.py", "build", "{id}"],
        outputs=["outline/outline.json", "outline/outline.md"],
        critical=True,
        accepts_model=True,
        accepts_force=True,   # A6: lets the pipeline forward --force to clear stale checkpoints
        progress_glob="outline/per_chapter/*.json",
    ),
    "style_guide": Stage(
        name="style_guide",
        deps=["ingest"],
        clerk_dir="style-guide-clerk",
        command=["python3", "style_guide_clerk.py", "build", "{id}"],
        outputs=["style/style_guide.json"],
        critical=False,
        accepts_model=True,
    ),
    "voice": Stage(
        name="voice",
        deps=["ingest"],
        clerk_dir="voice-clerk",
        command=["python3", "voice_clerk.py", "listen", "{id}"],
        outputs=["voice/voice_profile.json"],
        critical=False,
        accepts_model=True,
    ),
    "plot_detect": Stage(
        name="plot_detect",
        deps=["outline", "continuity"],
        clerk_dir="plot-clerk",
        command=["python3", "plot_clerk.py", "detect", "{id}"],
        outputs=["plot/detection.json"],
        critical=False,
        accepts_model=True,
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "plot_integrity": Stage(
        name="plot_integrity",
        deps=["outline", "continuity"],
        clerk_dir="plot-clerk",
        command=["python3", "integrity_clerk.py", "analyze", "{id}"],
        outputs=["integrity/"],
        critical=False,
        accepts_model=True,  # PD(5)/SF-19: engine no longer hardwires DeepSeek
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "plot_integration": Stage(
        name="plot_integration",
        deps=["outline", "continuity", "plot_detect"],
        clerk_dir="plot-clerk",
        command=["python3", "integration_clerk.py", "analyze", "{id}"],
        outputs=["integration/"],
        critical=False,
        accepts_model=True,  # PD(5)/SF-19: engine no longer hardwires DeepSeek
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "character": Stage(
        name="character",
        deps=["continuity", "outline"],
        clerk_dir="character-clerk",
        command=["python3", "character_clerk.py", "build", "{id}"],
        outputs=["characters/arcs.json", "characters/health.json"],
        critical=False,
        accepts_model=True,
        model_choices=STANDARD_MODEL_CHOICES,
        progress_glob="characters/per_chapter/*.json",
    ),
    "theme": Stage(
        name="theme",
        deps=["continuity", "outline", "character"],
        clerk_dir="theme-clerk",
        command=["python3", "theme_clerk.py", "build", "{id}"],
        outputs=["themes/themes.json", "themes/subtext.json"],
        critical=False,
        accepts_model=True,
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "worldbuilding": Stage(
        name="worldbuilding",
        deps=["continuity"],
        clerk_dir="worldbuilding-clerk",
        command=["python3", "worldbuilding_clerk.py", "build", "{id}"],
        outputs=["worldbuilding/world_model.json", "worldbuilding/lorebook.json"],
        critical=False,
        accepts_model=True,
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "pacing": Stage(
        name="pacing",
        deps=["evaluate"],
        clerk_dir="pacing-clerk",
        command=["python3", "pacing_clerk.py", "{id}"],
        outputs=["pacing/pacing_analysis.json"],
        critical=False,
        accepts_model=True,  # CV-11: was hardwired to paid DeepSeek (ignored --model); now follows the model plumbing + --local-only
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "briefing": Stage(
        name="briefing",
        # T-3.12.1: briefing must wait for ALL core analysis dimensions, not
        # just the original 4 — otherwise the brief compiles before character/
        # theme/worldbuilding/plot/pacing have run and renders them "Not yet
        # analyzed" while the run reports success (the half-empty-brief bug).
        # Core dims are kept non-critical, so briefing still runs and produces a
        # *degraded* brief if one of them fails — graceful, but the breadth
        # verdict (below) names what is missing.
        deps=["continuity", "outline", "style_guide", "voice",
              "character", "theme", "worldbuilding", "plot_integrity", "pacing"],
        clerk_dir="briefing-clerk",
        command=["python3", "briefing_clerk.py", "{id}"],
        outputs=["editorial_brief.md"],
        critical=True,
        accepts_model=True,  # PD(5)/SF-19: Athena's assessment now honours --model — the LAST hardwired-DeepSeek site, so --local-only now renders a complete $0 brief
        model_choices=STANDARD_MODEL_CHOICES,
    ),
    "annotation": Stage(
        name="annotation",
        deps=["evaluate", "briefing"],
        clerk_dir="annotation-clerk",
        command=["python3", "annotate.py", "apply", "{id}", "--force"],
        outputs=["annotated.docx"],
        # T-3.12.7: NON-critical per scope decision (3) — the annotated
        # .docx is OUT of the Phase-1 bar (brief + JSON suffice; annotation is a
        # fast-follow). It also requires a .docx source, so on the canonical
        # single-file .txt/.md input it cannot produce annotated.docx — it must
        # not fail the whole anchor run. Breadth is judged on the 9 core
        # dimensions; annotation failing degrades gracefully, never "failed".
        critical=False,
        allowed_exit_codes=[1],  # exit 1 = some findings missed anchoring (output still valid)
    ),
}


# ---------------------------------------------------------------------------
# Core dimensions — the breadth contract for a "complete" editorial brief
# ---------------------------------------------------------------------------

# The dimensions the consolidated brief must cover to count as breadth-complete.
# Maps a human-facing dimension label -> the stage whose outputs back it.
# A run is "breadth-complete" only when every one of these produced valid
# outputs; otherwise it is "degraded" and the missing dimensions are named.
# (plot_detect / plot_integration are NOT core here — they feed analysis but are
# not rendered as standalone brief sections; their inclusion is T-3.12.5.)
CORE_DIMENSIONS: dict[str, str] = {
    "continuity": "continuity",
    "outline": "outline",
    "style": "style_guide",
    "voice": "voice",
    "characters": "character",
    "themes": "theme",
    "plot": "plot_integrity",
    "worldbuilding": "worldbuilding",
    "pacing": "pacing",
}

# Worldbuilding has NO local path: its LangExtract Pass-1 entity extraction needs
# a cloud OpenAI-compatible model (Nemotron), so the corpus-growth engine fills
# it in a SEPARATE `--only worldbuilding --model nemotron` pass (dispatch.py's
# two-phase flow). It is therefore an *enrichment* dimension, not a breadth gate:
# a brief is complete without it (the EG-4 showcase shipped briefs with empty
# worldbuilding), and a local main pass must NOT degrade / redispatch / escalate
# on its absence. Treating it as breadth-gating manufactured the false
# `pipeline:<slug>:worldbuilding` escalations (madame_bovary #39) and
# burned 2 pointless qwen redispatch passes per PD work. The dispatcher owns
# worldbuilding's own pass/retry/escalation tracking (its `wb` state +
# `distribution:<slug>:wb_failed` fingerprint).
ENRICHMENT_DIMENSIONS: set[str] = {"worldbuilding"}

# The dimensions whose on-disk presence GATES the breadth verdict — and so drive
# redispatch + escalation. Enrichment dimensions are excluded. CORE_DIMENSIONS
# stays the full conceptual set (brief coverage + briefing deps).
BREADTH_DIMENSIONS: dict[str, str] = {
    label: stage for label, stage in CORE_DIMENSIONS.items()
    if stage not in ENRICHMENT_DIMENSIONS}


# ---------------------------------------------------------------------------
# Marker files (resumability)
# ---------------------------------------------------------------------------

def pipeline_dir(manuscript_id: str) -> Path:
    return _mdir(manuscript_id) / ".pipeline"


def marker_path(manuscript_id: str, stage_name: str) -> Path:
    return pipeline_dir(manuscript_id) / f"{stage_name}.done"


def _hash_clerk_script(stage: Stage) -> str:
    """Hash the clerk's main script for change detection.

    If the clerk's code has changed since the last run, the marker is stale.
    Uses SHA-256 of the first file in the stage's command list (the main script).
    """
    import hashlib
    script_name = None
    for tok in stage.command:
        if tok.endswith(".py"):
            script_name = tok
            break
    if not script_name:
        return ""
    script_path = CLERKS_ROOT / stage.clerk_dir / script_name
    if not script_path.exists():
        return ""
    return hashlib.sha256(script_path.read_bytes()).hexdigest()[:16]


def is_done(manuscript_id: str, stage_name: str) -> bool:
    """Check if a stage is complete: marker ∧ code hash ∧ content gate.

    PC(3): the marker alone attests that the stage *ran*; only the content
    gate (verify_outputs — existence + parse + cardinality floors) attests
    that it *completed*. A marker whose artifacts are now missing, torn, or
    below floor is stale (the torn-artifact lesson, pipeline-side) —
    invalidate it and downstream so the stage re-runs.
    """
    mp = marker_path(manuscript_id, stage_name)
    if not mp.exists():
        return False
    # Check code hash if stage exists
    stage = STAGES.get(stage_name)
    if stage:
        try:
            marker_data = json.loads(mp.read_text())
            saved_hash = marker_data.get("code_hash", "")
            current_hash = _hash_clerk_script(stage)
            if saved_hash and current_hash and saved_hash != current_hash:
                print(f"  🔄 {stage_name}: clerk code changed since last run, invalidating")
                # Invalidate this stage and downstream
                mp.unlink()
                for ds in _downstream(stage_name):
                    dsp = marker_path(manuscript_id, ds)
                    if dsp.exists():
                        dsp.unlink()
                return False
        except (json.JSONDecodeError, OSError):
            pass
        # Content gate: marker present but artifacts fail the contract.
        issues = verify_outputs(manuscript_id, stage)
        if issues:
            print(f"  🔄 {stage_name}: done-marker present but artifacts fail "
                  f"content gate ({issues[0]}), invalidating")
            mp.unlink()
            for ds in _downstream(stage_name):
                dsp = marker_path(manuscript_id, ds)
                if dsp.exists():
                    dsp.unlink()
            return False
    return True


def mark_done(manuscript_id: str, stage_name: str, elapsed: float) -> None:
    pipeline_dir(manuscript_id).mkdir(parents=True, exist_ok=True)
    stage = STAGES.get(stage_name)
    code_hash = _hash_clerk_script(stage) if stage else ""
    data = {
        "stage": stage_name,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "code_hash": code_hash,
    }
    marker_path(manuscript_id, stage_name).write_text(
        json.dumps(data, indent=2) + "\n")


def clear_markers(manuscript_id: str, from_stage: str | None = None) -> None:
    """Clear marker files. If from_stage given, clear it and all downstream."""
    pdir = pipeline_dir(manuscript_id)
    if not pdir.exists():
        return
    if from_stage is None:
        for f in pdir.glob("*.done"):
            f.unlink()
    else:
        to_clear = _downstream(from_stage)
        to_clear.add(from_stage)
        for name in to_clear:
            mp = marker_path(manuscript_id, name)
            if mp.exists():
                mp.unlink()


def _downstream(stage_name: str) -> set[str]:
    """Find all stages transitively downstream of stage_name."""
    result: set[str] = set()
    queue = [stage_name]
    while queue:
        current = queue.pop()
        for name, stage in STAGES.items():
            if current in stage.deps and name not in result:
                result.add(name)
                queue.append(name)
    return result


# ---------------------------------------------------------------------------
# Discord webhook
# ---------------------------------------------------------------------------

# When False, notify() is a no-op. Set False for dry runs so --dry-run never
# fires real Discord webhooks (the found-bug: notify() ran outside the
# dry-run guard, so a dry run POSTed to Discord).
_NOTIFY_ENABLED: bool = True


def notify(message: str) -> None:
    """Post a message to Discord as Production Manager. Fails silently.

    Suppressed entirely when _NOTIFY_ENABLED is False (dry runs)."""
    if not _NOTIFY_ENABLED:
        return
    _discord_post("Production Manager", "editorial", message)


# ---------------------------------------------------------------------------
# Output contract verification
# ---------------------------------------------------------------------------

def verify_outputs(manuscript_id: str, stage: Stage) -> list[str]:
    """Check expected outputs exist and validate JSON structure. Returns list of issues."""
    issues = []
    base = _mdir(manuscript_id)
    ctx = {"chapter_count": _manifest_chapter_count(manuscript_id)}
    for rel in stage.outputs:
        p = base / rel
        if rel.endswith("/"):
            if not p.is_dir() or not any(p.iterdir()):
                issues.append(f"missing: {rel}")
        else:
            if not p.exists() or p.stat().st_size == 0:
                issues.append(f"missing: {rel}")
            elif p.suffix == ".json":
                # Validate JSON is parseable and passes its content contract
                issue = _validate_json_output(p, stage.name, ctx)
                if issue:
                    issues.append(issue)

    # T-3.12.2: the evaluate stage declares `chapters/` as its output, but that
    # directory is created at INGEST time (it holds each chapter's text.txt), so
    # a non-empty `chapters/` does NOT prove the evaluation step actually
    # produced anything. PC(3)/CV-10 tightens the old >=1 check to the spec
    # floor: parsing, content-valid evaluations >= ceil(0.8 x manifest chapters)
    # — "observed" means a chapter whose evaluation.json parses AND carries a
    # response, the desired-vs-observed set the redispatch loop heals against.
    if stage.name == "evaluate" and not issues:
        n_valid = 0
        for ep in (base / "chapters").glob("*/evaluation.json"):
            try:
                if content_contracts.evaluation_valid(json.loads(ep.read_text())):
                    n_valid += 1
            except (OSError, json.JSONDecodeError):
                continue
        if n_valid == 0:
            issues.append("no usable chapter evaluations "
                          "(chapters/*/evaluation.json)")
        else:
            issues.extend(content_contracts.evaluation_floor(
                n_valid, ctx["chapter_count"]))
    return issues


def assess_breadth(manuscript_id: str,
                   active_stages: dict[str, Stage],
                   critical_failed: bool) -> tuple[str, list[str]]:
    """Compute the honest breadth verdict for a run.

    Checks every CORE_DIMENSIONS stage's outputs on disk (via verify_outputs)
    rather than trusting that a stage "succeeded" — a dimension counts as
    present only if its expected artifacts actually exist and parse.

    Returns (verdict, missing) where verdict is one of:
      "failed"           — a critical stage failed (no usable brief produced)
      "degraded"         — brief produced but >=1 core dimension is missing
      "breadth-complete" — every core dimension is present
    `missing` is the list of absent core dimension labels (named for the user).
    """
    missing: list[str] = []
    for label, stage_name in BREADTH_DIMENSIONS.items():
        # A11: judge breadth against the ACTIVE profile's stages only. A
        # dimension the profile deliberately omits (e.g. pacing for a fable) is
        # NOT part of this work's breadth contract → it is breadth-complete, not
        # "degraded". (Pre-A11 the `or STAGES.get(...)` fallback re-checked every
        # GLOBAL stage, so a profile-omitted stage always read as missing →
        # degraded, defeating per-form analysis. assess_breadth is only reached on
        # full-pipeline runs, never on --only, so this never affects single passes.)
        stage = active_stages.get(stage_name)
        if stage is None:
            continue
        if verify_outputs(manuscript_id, stage):
            missing.append(label)
    if critical_failed:
        return "failed", missing
    return ("degraded" if missing else "breadth-complete"), missing


def _manifest_chapter_count(manuscript_id: str) -> int:
    """Chapter count from the manifest, 0 if unavailable (floors then no-op)."""
    try:
        manifest = json.loads(
            (_mdir(manuscript_id) / "manifest.json").read_text())
        return len(manifest.get("chapters", []))
    except (OSError, json.JSONDecodeError):
        return 0


def _stage_timeout(manuscript_id: str, model: str) -> int:
    """Per-stage subprocess timeout (seconds), scaled by chapter count. The heavy
    clerks resume per-chapter, so the largest books need proportionally more
    wall-clock to finish within the attempt budget rather than timing out every
    window. Local qwen is ~2x slower per token than the cloud backends, so a local
    run gets at least a 2x base. Bounded by STAGE_TIMEOUT_MAX so a genuinely-hung
    stage still fails in finite time."""
    n = _manifest_chapter_count(manuscript_id)
    units = max(1, -(-n // STAGE_TIMEOUT_CHAPTERS_PER_UNIT))  # ceil(n / per_unit)
    if model == "qwen":  # local backend — slower than cloud deepseek/minimax
        units = max(units, 2)
    return min(STAGE_TIMEOUT_MAX, STAGE_TIMEOUT_BASE * units)


def _validate_json_output(path: Path, stage_name: str,
                          ctx: dict | None = None) -> str | None:
    """Validate that a JSON output parses and passes its content contract.

    PD(1)/CV-9: validation runs through the Pydantic schema contracts
    (shared/contracts.py) — shape (missing keys, strict-mode extras) plus the
    PC(3) cardinality floors, which now live on the models (message parity
    tested in shared/test_contracts.py). A parseable-but-empty artifact
    still fails. Returns an issue string if validation fails, None if OK.
    """
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return f"malformed JSON: {path.name} ({e})"

    if not isinstance(data, dict):
        return f"unexpected type: {path.name} (expected dict, got {type(data).__name__})"

    rel = str(path.relative_to(path.parent.parent))  # e.g., "continuity/inventory.json"
    issues = contracts.validate_artifact(rel, data, ctx)
    if issues:
        return f"contract: {path.name}: {'; '.join(issues)}"

    return None


# ---------------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------------

def _resolve_python(clerk_dir: str) -> str:
    """Use the clerk's venv Python if it exists, else system python3."""
    venv_python = CLERKS_ROOT / clerk_dir / "venv" / "bin" / "python3"
    if venv_python.exists():
        return str(venv_python)
    return "python3"


def build_command(stage: Stage, manuscript_id: str, model: str,
                  source: str | None, force: bool = False) -> list[str]:
    """Substitute placeholders and append --model/--force if accepted."""
    cmd = []
    for tok in stage.command:
        if tok == "python3":
            tok = _resolve_python(stage.clerk_dir)
        tok = tok.replace("{id}", manuscript_id)
        if "{source}" in tok:
            tok = tok.replace("{source}", source or "")
        cmd.append(tok)
    if stage.accepts_model:
        if not stage.model_choices or model in stage.model_choices:
            cmd.extend(["--model", model])
        # else: skip --model, let the clerk use its default
    if force and stage.accepts_force:
        cmd.append("--force")
    return cmd


def _progress_count(manuscript_id: str, glob_pat: str) -> int:
    """Count this stage's per-chapter checkpoints — the watchdog's liveness signal.
    Monotonic and buffering-immune (unlike subprocess output, which is captured to
    a file and never observed mid-run)."""
    if not glob_pat:
        return 0
    try:
        return sum(1 for _ in _mdir(manuscript_id).glob(glob_pat))
    except OSError:
        return 0


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGTERM the child's whole process group, grace, then SIGKILL. Heavy clerks
    fan out into ProcessPool workers + ollama/HTTP children; a bare
    proc.kill() orphans them and leaks GPU/API work, so signal the session group
    created via start_new_session. Guard ProcessLookupError (the pgid vanishes the
    instant the child exits)."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)   # let the clerk flush its in-flight checkpoint
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=WATCHDOG_GRACE_SECS)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _spawn_and_watch(cmd: list[str], cwd: Path, stage: Stage,
                     manuscript_id: str, model: str) -> tuple[int | None, str, str, str | None]:
    """Run a stage subprocess under the A6 no-progress watchdog.

    A stage with a `progress_glob` gets an INACTIVITY deadline (reset on every new
    checkpoint) + a generous ABSOLUTE CEILING; a stage without keeps the legacy
    fixed `_stage_timeout` as a hard ceiling (correct for fast/non-resumable
    stages). Returns (returncode, stdout_tail, stderr_tail, kill_reason|None).

    Output goes to temp FILES, not PIPEs: a poll-loop that doesn't drain a full
    pipe would deadlock a chatty clerk (the per-chapter progress prints).
    """
    has_progress = bool(stage.progress_glob)
    ceiling = (STAGE_ABSOLUTE_CEILING_SECS if has_progress
               else _stage_timeout(manuscript_id, model))
    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), stdout=out_f, stderr=err_f,
            start_new_session=True)
        start = time.monotonic()
        last_progress = start
        last_count = _progress_count(manuscript_id, stage.progress_glob)
        kill_reason: str | None = None
        while True:
            try:
                proc.wait(timeout=WATCHDOG_POLL_SECS)
                break  # exited on its own
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            count = _progress_count(manuscript_id, stage.progress_glob)
            if count > last_count:           # real PROGRESS, not mere liveness
                last_count = count
                last_progress = now
            if has_progress and (now - last_progress) > STAGE_INACTIVITY_SECS:
                kill_reason = (f"no checkpoint progress for "
                               f"{STAGE_INACTIVITY_SECS // 60}m (stalled at "
                               f"{count} chapters)")
                break
            if (now - start) > ceiling:
                kill_reason = (f"absolute ceiling {ceiling // 3600}h exceeded"
                               if has_progress
                               else f"timed out after {ceiling // 3600}h")
                break
        if kill_reason:
            _kill_group(proc)
            proc.wait()
        out_f.seek(0); err_f.seek(0)
        out = out_f.read().decode("utf-8", "replace")
        err = err_f.read().decode("utf-8", "replace")
        return proc.returncode, out, err, kill_reason
    finally:
        out_f.close(); err_f.close()


def run_stage(stage: Stage, manuscript_id: str, model: str,
              source: str | None, dry_run: bool = False,
              force: bool = False) -> tuple[str, bool, float, str]:
    """Run a single stage. Returns (name, success, elapsed_seconds, detail)."""
    # Point spawned clerks at this work's actual parent dir, so their unchanged
    # ``MANUSCRIPTS_ROOT/<id>`` resolution finds it whether the work is flat or
    # nested in an ``NN_OC_*``/``NN_IC_*`` category folder.
    os.environ["MANUSCRIPTS_ROOT"] = str(_mdir(manuscript_id).parent)
    # Cost agent: tag each clerk subprocess so cost_ledger rows are
    # attributable to (work, stage) for GROUP-BY allocation reports — e.g. the
    # real per-work cost of continuity-on-cloud. Inherited by the spawned clerk.
    os.environ["COUNCIL_WORK"] = manuscript_id
    os.environ["COUNCIL_STAGE"] = stage.name
    cmd = build_command(stage, manuscript_id, model, source, force)
    cwd = CLERKS_ROOT / stage.clerk_dir

    if dry_run:
        return (stage.name, True, 0.0, f"DRY RUN: {' '.join(cmd)} (cwd: {cwd})")

    t0 = time.monotonic()
    try:
        rc, out, err, kill_reason = _spawn_and_watch(
            cmd, cwd, stage, manuscript_id, model)
        elapsed = time.monotonic() - t0

        if kill_reason is not None:
            # Distinguish a no-progress/ceiling kill from an ordinary failure so
            # run_with_redispatch can see whether the killed stage still advanced.
            return (stage.name, False, elapsed, f"Watchdog: {kill_reason}")

        if rc != 0 and rc not in stage.allowed_exit_codes:
            detail = (err[-500:] if err.strip() else out[-500:])
            return (stage.name, False, elapsed,
                    f"Exit code {rc}: {detail.strip()}")

        missing = verify_outputs(manuscript_id, stage)
        if missing:
            return (stage.name, False, elapsed,
                    f"Missing outputs: {', '.join(missing)}")

        return (stage.name, True, elapsed, "OK")
    except Exception as e:
        elapsed = time.monotonic() - t0
        return (stage.name, False, elapsed, str(e))


# ---------------------------------------------------------------------------
# Preflight — fail fast + clearly on missing prerequisites (T-3.12.3)
# ---------------------------------------------------------------------------

def _minimax_key_available() -> bool:
    """True if a MINIMAX_API_KEY is resolvable (env, credentials.env, mio .env)."""
    if os.environ.get("MINIMAX_API_KEY"):
        return True
    creds = paths.CREDENTIALS_FILE
    mio_env = CLERKS_ROOT / "manuscript-io-clerk" / ".env"
    for f in (creds, mio_env):
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if line.strip().startswith("MINIMAX_API_KEY=") and line.split("=", 1)[1].strip():
                return True
    return False


def _ollama_reachable(timeout: float = 2.0) -> bool:
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435").rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def preflight(manuscript_id: str, source: str | None,
              active_stages: dict[str, Stage],
              eval_backend: str,
              model: str = "",
              local_only: bool = False) -> tuple[list[str], list[str]]:
    """Fail-fast environment check run before the DAG executes.

    Returns (fatal, warnings). Fatal issues abort the run with a clear message
    rather than letting it die confusingly mid-stage. Catches: a missing
    source/manifest, missing credentials for the backend the critical
    `evaluate` stage will actually call, and (as warnings) clerk stages with no
    provisioned venv.
    """
    fatal: list[str] = []
    warnings: list[str] = []

    # 1. Source / manifest — the run can't start without ingestable input.
    if source is not None:
        if not Path(source).exists():
            fatal.append(f"source manuscript not found: {source}")
    elif not (_mdir(manuscript_id) / "manifest.json").exists():
        fatal.append(f"manuscript '{manuscript_id}' not ingested "
                     f"(no manifest.json) and no --source given")

    # 2. Evaluate backend credentials — evaluate is critical and its clerk
    #    sys.exit()s on a missing key, so check up front rather than mid-run.
    if "evaluate" in active_stages:
        ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435")
        if eval_backend == "local":
            if not _ollama_reachable():
                fatal.append(f"--eval-backend local: Ollama unreachable at "
                             f"{ollama_url} (is the local GPU host tunnel up?)")
        elif not _minimax_key_available():
            fatal.append("evaluate needs MINIMAX_API_KEY (not found in "
                         "credentials.env or manuscript-io-clerk/.env); set it, "
                         "or use --eval-backend local for a $0 run")

    # 3. Clerk venvs — a stage importing third-party packages with no venv will
    #    ImportError mid-run. We can't know statically which need one, so this is
    #    a warning (system python3 is the fallback); the cold-run (T-3.12.7) is
    #    the authoritative gate. Provision per T-3.12.6.
    for name, stage in active_stages.items():
        venv_python = CLERKS_ROOT / stage.clerk_dir / "venv" / "bin" / "python3"
        if not venv_python.exists():
            warnings.append(f"{name}: no venv ({stage.clerk_dir}/venv) — "
                            f"falls back to system python3")

    # 4. PD(3) --local-only: the local endpoint must be up regardless of which
    #    stages are active (check 2 covers only evaluate), and a model outside
    #    a stage's choices would make build_command skip --model and let the
    #    clerk fall back to its own (possibly cloud) default — refuse instead
    #    of leaking. SF-19 is now CLOSED: briefing (Athena) was the last site
    #    hardwiring DeepSeek, and PD(5) routed it through call_llm, so every
    #    enrichment call follows the active backend — a clean --local-only
    #    --model qwen|gemma run now renders a complete $0 brief.
    if local_only:
        if (not ("evaluate" in active_stages and eval_backend == "local")
                and not _ollama_reachable()):
            ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435")
            fatal.append(f"--local-only: Ollama unreachable at {ollama_url} "
                         f"(is the local GPU host tunnel up?)")
        for name, stage in sorted(active_stages.items()):
            if (stage.accepts_model and stage.model_choices
                    and model not in stage.model_choices):
                fatal.append(f"--local-only: stage '{name}' does not accept "
                             f"model '{model}' and would fall back to its "
                             f"clerk default backend — refusing")
        # SF-19 closed (PD(5)): briefing was the last hardwired-DeepSeek site;
        # all enrichment now follows the active backend, so the old "fails
        # closed until PD(5)" warning is retired — the per-stage refuse above
        # is the live leak guard.
    return fatal, warnings


# ---------------------------------------------------------------------------
# Pipeline executor
# ---------------------------------------------------------------------------

def _status_path(manuscript_id: str) -> Path:
    return _mdir(manuscript_id) / "pipeline_status.json"


def _write_failure_status(manuscript_id: str, reason: str,
                          preflight: bool = False) -> None:
    """SF-2: error paths leave an honest pipeline_status.json (when the
    manuscript dir exists — never create a dir for a typo'd id)."""
    mdir = _mdir(manuscript_id)
    if not mdir.is_dir():
        return
    status = {
        "manuscript_id": manuscript_id,
        "verdict": "failed",
        "error": reason,
        "preflight_failed": preflight,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        _status_path(manuscript_id).write_text(json.dumps(status, indent=2) + "\n")
    except OSError:
        pass


def execute_pipeline(manuscript_id: str, model: str = "qwen",
                     source: str | None = None, force: bool = False,
                     from_stage: str | None = None,
                     dry_run: bool = False,
                     eval_backend: str = "minimax",
                     local_only: bool = False,
                     only_stage: str | None = None,
                     profile_override: str | None = None) -> bool:
    """Run the full pipeline with dependency-aware parallel execution.

    Returns the breadth verdict string: "breadth-complete", "degraded", or
    "failed" (see assess_breadth). A dry run returns "dry-run".

    EG-1: when `only_stage` is set, the DAG is restricted to that single stage
    (so a user can run one annotation pass on its own — `--from` runs a stage
    *and everything after*, this runs *only* it). Its real dependencies must
    already have valid outputs on disk; if not, the run fails fast with a clear
    message naming what to run first. A single-stage run returns the verdict
    "stage-complete" or "failed" — breadth is not assessed (it's irrelevant to
    one pass).
    """
    # Suppress Discord webhooks on dry runs (the found-bug fix lives in notify()).
    global _NOTIFY_ENABLED
    _NOTIFY_ENABLED = not dry_run

    # PD(3) --local-only: fail-closed privacy mode. The env export reaches
    # every clerk subprocess via inherited os.environ; the per-call host
    # guard lives in shared/llm_backends.py (_assert_egress_allowed — raise,
    # never fall back). Model + eval backend are forced local up front so a
    # conflicting flag combination can't half-run on cloud defaults.
    if local_only:
        os.environ[LOCAL_ONLY_ENV] = "1"
        if model not in local_backend_choices():
            print(f"  --local-only: forcing model '{model}' → 'qwen' (local)")
            model = "qwen"
        if eval_backend != "local":
            print("  --local-only: forcing --eval-backend local")
            eval_backend = "local"

    # A19 INC-3b rights gate (Option B): tell shared/llm_backends what content
    # sensitivity this run carries so the in-process gate (decide_route) can refuse
    # a cloud backend for restricted content even when COUNCIL_LOCAL_ONLY is not set
    # — closes blocker B1 (a standalone clerk cloud call that bypasses the egress
    # guard). Mirrors the COUNCIL_LOCAL_ONLY export above and reaches every clerk
    # subprocess via inherited os.environ.
    #
    # Derive sensitivity from the work's AUTHORITATIVE rights tier (provenance.
    # rights_tier_of → the dispatcher's tier.py SSOT, fail-closed to IC), NOT from
    # the --local-only FLAG. A direct `pipeline.py run <family_ms>` that FORGOT
    # --local-only must still fail closed: cloud is =pd ONLY when the work is
    # provably PD and we are not in local-only mode; anything restricted/unknown
    # (or local-only) ⇒ "restricted" ⇒ the gate blocks cloud egress. Set
    # UNCONDITIONALLY (not setdefault): the work's authoritative provenance tier is
    # the SSOT and must override any value inherited from a stale parent env — the
    # dispatcher daemon's pre-gate os.environ snapshot, or a prior restricted work in
    # the same long-lived process tree — so a genuinely-PD work can't be pinned to
    # "restricted" by inheritance, nor a stale "pd" mask a restricted work. Re-derived
    # per work before every stage spawn; still fail-closed. (No caller writes this var
    # outside here today; if an explicit override is ever needed, pass it to the clerk
    # as an argument rather than relying on env precedence.)
    _is_pd = (not local_only
              and provenance.rights_tier_of(manuscript_id) == provenance.PD)
    os.environ[CONTENT_SENSITIVITY_ENV] = "pd" if _is_pd else "restricted"

    # EG-3: signal the active eval backend to downstream clerks via the
    # inherited environment (mirrors the COUNCIL_LOCAL_ONLY export above). Briefing
    # reads it to demote a content-floor failure to degraded-but-exit-0 on the
    # best-effort no-keys/local path, so a stranger still gets a (degraded) brief
    # instead of a hard exit 1. Production (cloud) leaves this != "local" → no-op.
    os.environ["COUNCIL_EVAL_BACKEND"] = eval_backend

    # Handle ingest skip: if source not provided, skip ingest stage
    # Deep-copy deps lists so we don't mutate the global STAGES
    active_stages: dict[str, Stage] = {}
    for name, s in STAGES.items():
        active_stages[name] = Stage(
            name=s.name, deps=list(s.deps), clerk_dir=s.clerk_dir,
            command=list(s.command), outputs=list(s.outputs),
            critical=s.critical, accepts_model=s.accepts_model,
            model_choices=list(s.model_choices),
            allowed_exit_codes=list(s.allowed_exit_codes),
            accepts_force=s.accepts_force)
    if source is None:
        # Verify manuscript already ingested
        if not (_mdir(manuscript_id) / "manifest.json").exists():
            print(f"Error: manuscript '{manuscript_id}' not found and no --source given.")
            # SF-2: an error path must exit nonzero and (where the manuscript
            # dir exists) leave a status file, not silently exit 0.
            _write_failure_status(manuscript_id,
                                  "manuscript not found and no --source given")
            return "failed"
        del active_stages["ingest"]
        # Remove ingest from deps
        for stage in active_stages.values():
            stage.deps = [d for d in stage.deps if d != "ingest"]

    # A11 Inc-1: (form & scale)-adaptive profile. Prune active_stages to the
    # selected profile's stage set so a short/fable/drama work isn't forced
    # through novel-only stages (which would manufacture "degraded" brief
    # sections — see assess_breadth). The `novel` profile == the full stage set,
    # so a novel-scale work short-circuits here with NO change (zero-regression).
    # Skipped under --only: that explicit single-stage override owns selection,
    # and the corpus dispatcher's `--only worldbuilding` enrichment pass must not
    # be reshaped. Deps onto a pruned stage are rewritten (mirrors the ingest-skip
    # block above); briefing is in every profile, so it never drops.
    if only_stage is None:
        try:
            _manifest = json.loads(
                (_mdir(manuscript_id) / "manifest.json").read_text())
        except (OSError, ValueError):
            _manifest = {}
        profile = select_profile(_manifest, profile_override)
        if profile.name != "novel":
            active_stages = {n: s for n, s in active_stages.items()
                             if n in profile.stages}
            for stage in active_stages.values():
                stage.deps = [d for d in stage.deps if d in active_stages]
            print(f"  ⌖ A11 profile: {profile.name} "
                  f"({len(active_stages)} stages: "
                  f"{', '.join(sorted(active_stages))})")

    # EG-1: --only — restrict the DAG to a single stage. Done before preflight
    # so the env checks (evaluate backend, venvs, --local-only) scope to the one
    # stage actually about to run. Its real dependencies must already have valid
    # outputs on disk; we don't re-run them (that's what --from is for).
    if only_stage is not None:
        if only_stage not in active_stages:
            print(f"Error: unknown stage for --only: '{only_stage}'")
            _write_failure_status(manuscript_id,
                                  f"unknown stage for --only: '{only_stage}'")
            return "failed"
        unmet = []
        for d in active_stages[only_stage].deps:
            dep_stage = active_stages.get(d) or STAGES.get(d)
            if dep_stage and verify_outputs(manuscript_id, dep_stage):
                unmet.append(d)
        if unmet:
            msg = (f"--only {only_stage}: unmet dependencies (no valid outputs "
                   f"on disk): {', '.join(sorted(unmet))} — run those first "
                   f"(e.g. --from {sorted(unmet)[0]}) before running this pass "
                   f"in isolation")
            print(f"  ⛔ {msg}")
            _write_failure_status(manuscript_id, msg, preflight=True)
            return "failed"
        active_stages = {only_stage: active_stages[only_stage]}
        active_stages[only_stage].deps = []

    # T-3.12.3c: route the critical evaluate stage to a $0 local backend when
    # requested. Default "minimax" leaves the command untouched (production
    # behaviour); "local" appends --backend local for the MIO clerk.
    if eval_backend != "minimax" and "evaluate" in active_stages:
        active_stages["evaluate"].command = (
            active_stages["evaluate"].command + ["--backend", eval_backend])

    # Preflight: fail fast + clearly on missing prerequisites (T-3.12.3).
    fatal, warnings = preflight(manuscript_id, source, active_stages, eval_backend,
                                model=model, local_only=local_only)
    for w in warnings:
        print(f"  ⚠️  preflight: {w}")
    if fatal:
        for fmsg in fatal:
            print(f"  ⛔ preflight: {fmsg}")
        if not dry_run:
            print("Aborting before run — preflight failed. Fix the above and re-run.")
            # SF-2 + redispatch guard: record WHY in the status file so the
            # fixpoint loop knows a re-run cannot change anything.
            _write_failure_status(manuscript_id, "; ".join(fatal),
                                  preflight=True)
            return "failed"
        print("  (dry-run: continuing despite preflight failures)")

    # Handle --force / --from / --only
    if force:
        clear_markers(manuscript_id)
    elif from_stage:
        if from_stage not in active_stages:
            print(f"Error: unknown stage '{from_stage}'")
            # SF-2: bad --from exited 0 with no status file.
            _write_failure_status(manuscript_id,
                                  f"unknown stage for --from: '{from_stage}'")
            return "failed"
        clear_markers(manuscript_id, from_stage)
    elif only_stage:
        # Clear ONLY this stage's marker so the single pass re-runs; leave
        # downstream markers intact (we are deliberately not running downstream).
        # Skip the unlink on a dry run — dry runs must not mutate state.
        mp = marker_path(manuscript_id, only_stage)
        if mp.exists() and not dry_run:
            mp.unlink()

    # Build the DAG
    dag = {name: set(stage.deps) for name, stage in active_stages.items()}
    ts = TopologicalSorter(dag)
    ts.prepare()

    failed: set[str] = set()       # stages that failed
    skipped: set[str] = set()      # stages skipped due to upstream failure
    completed: set[str] = set()    # stages completed this run
    results: dict[str, str] = {}   # stage -> detail message

    pipeline_start = time.monotonic()
    notify(f"📋 **Pipeline started:** `{manuscript_id}` (model: `{model}`"
           f"{', dry-run' if dry_run else ''})")

    with ProcessPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures: dict[Future, str] = {}

        while ts.is_active():
            ready = ts.get_ready()
            for stage_name in ready:
                stage = active_stages[stage_name]

                # Skip if already done (resumability).
                # T-3.12.3: short-circuit on dry_run FIRST. is_done() has a
                # side effect — its code-hash check unlink()s stale markers —
                # so calling it on a dry run silently deletes a manuscript's
                # resumability markers. `not dry_run` must gate the call, not
                # just discard its result.
                if not dry_run and is_done(manuscript_id, stage_name):
                    print(f"  ⏭  {stage_name}: already complete, skipping")
                    results[stage_name] = "skipped (already done)"
                    ts.done(stage_name)
                    continue

                # Skip if upstream failed
                upstream_failed = failed & set(stage.deps)
                if upstream_failed:
                    # Non-critical upstream failure: skip if the dep itself
                    # was non-critical, otherwise propagate
                    critical_failures = {
                        f for f in upstream_failed
                        if active_stages[f].critical}
                    if critical_failures:
                        skipped.add(stage_name)
                        results[stage_name] = (
                            f"skipped (upstream failed: "
                            f"{', '.join(critical_failures)})")
                        print(f"  ⛔ {stage_name}: {results[stage_name]}")
                        ts.done(stage_name)
                        continue

                # Submit for execution
                print(f"  ▶  {stage_name}: starting...")
                notify(f"▶ `{stage_name}` starting")
                fut = pool.submit(run_stage, stage, manuscript_id, model,
                                  source, dry_run, force)
                futures[fut] = stage_name

            if not futures:
                # All ready stages were skipped — loop back to pick up
                # newly-unblocked stages. Only break if nothing is active.
                continue

            # Wait for at least one to complete
            done_futs, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                stage_name = futures.pop(fut)
                name, success, elapsed, detail = fut.result()

                if success:
                    if not dry_run:
                        mark_done(manuscript_id, stage_name, elapsed)
                    completed.add(stage_name)
                    results[stage_name] = detail
                    elapsed_str = _fmt_elapsed(elapsed)
                    if dry_run:
                        print(f"  ✅ {stage_name}: {detail}")
                    else:
                        print(f"  ✅ {stage_name}: done ({elapsed_str})")
                    notify(f"✅ `{stage_name}` done ({elapsed_str})")
                else:
                    stage = active_stages[stage_name]
                    failed.add(stage_name)
                    results[stage_name] = detail
                    elapsed_str = _fmt_elapsed(elapsed)
                    label = "CRITICAL" if stage.critical else "non-critical"
                    print(f"  ❌ {stage_name} ({label}): {detail} "
                          f"({elapsed_str})")
                    notify(f"❌ `{stage_name}` **{label} failure** "
                           f"({elapsed_str}): {detail[:200]}")

                ts.done(stage_name)

    # Summary
    total_elapsed = time.monotonic() - pipeline_start
    total_str = _fmt_elapsed(total_elapsed)
    critical_failures = {s for s in failed if active_stages[s].critical}

    print(f"\n{'=' * 60}")
    print(f"Pipeline {'DRY RUN ' if dry_run else ''}complete: {total_str}")
    print(f"  Completed: {len(completed)}")
    print(f"  Skipped (already done): "
          f"{sum(1 for v in results.values() if 'already done' in v)}")
    print(f"  Skipped (upstream): {len(skipped)}")
    print(f"  Failed: {len(failed)}"
          f"{' (CRITICAL)' if critical_failures else ''}")

    if failed:
        print(f"\nFailed stages:")
        for s in failed:
            print(f"  - {s}: {results[s]}")

    summary = (f"📋 **Pipeline {'DRY RUN ' if dry_run else ''}complete** "
               f"for `{manuscript_id}`: {len(completed)} completed, "
               f"{len(failed)} failed, {len(skipped)} skipped ({total_str})")
    if critical_failures:
        summary += f"\n⚠️ **Critical failures:** {', '.join(critical_failures)}"
    notify(summary)

    # Dry runs touch no artifacts, so a breadth verdict would be meaningless
    # (every output check would report missing). Report the plan outcome only.
    if dry_run:
        print("Verdict: dry-run (no artifacts written; breadth not assessed)")
        return "dry-run"

    # EG-1: a single-stage (--only) run is judged on that one stage, not breadth
    # — breadth would always read "degraded" because the other dimensions were
    # deliberately not run. Verdict is "stage-complete" (valid outputs, no
    # failure) or "failed". The redispatch loop still retries a failed core/
    # critical stage via status["failed"]; missing_dimensions stays empty so it
    # never tries to run the stages --only excluded.
    if only_stage is not None:
        out_issues = verify_outputs(manuscript_id, active_stages[only_stage])
        stage_failed = only_stage in failed or bool(out_issues)
        verdict = "failed" if stage_failed else "stage-complete"
        status = {
            "manuscript_id": manuscript_id,
            "verdict": verdict,
            "only_stage": only_stage,
            "missing_dimensions": [],
            "critical_failures": sorted(critical_failures),
            "completed": sorted(completed),
            "failed": sorted(failed),
            "skipped": sorted(skipped),
            "failure_details": {s: results.get(s, "") for s in sorted(failed)},
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            _status_path(manuscript_id).write_text(
                json.dumps(status, indent=2) + "\n")
        except OSError:
            pass
        icon = "✅" if verdict == "stage-complete" else "❌"
        detail = f" — {out_issues[0]}" if (out_issues and stage_failed) else ""
        print(f"\n{icon} Verdict: {verdict.upper()} (stage: {only_stage}){detail}")
        notify(f"{icon} **Verdict:** {verdict} (`{only_stage}`)")
        return verdict

    # T-3.12.1 / T-3.12.2: the honest breadth verdict. A run that produced a
    # brief but is missing core dimensions is "degraded" (named), NOT a silent
    # success — this is the fix for "success on a half-empty brief".
    verdict, missing = assess_breadth(
        manuscript_id, active_stages, bool(critical_failures))
    status = {
        "manuscript_id": manuscript_id,
        "verdict": verdict,
        "missing_dimensions": missing,
        "critical_failures": sorted(critical_failures),
        "completed": sorted(completed),
        "failed": sorted(failed),
        "skipped": sorted(skipped),
        # PC(3): per-stage failure detail, so the redispatch loop's queue
        # escalation can name the actual error, not just the stage.
        "failure_details": {s: results.get(s, "") for s in sorted(failed)},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        _status_path(manuscript_id).write_text(json.dumps(status, indent=2) + "\n")
    except OSError:
        pass

    verdict_icon = {"breadth-complete": "✅", "degraded": "⚠️",
                    "failed": "❌"}.get(verdict, "•")
    print(f"\n{verdict_icon} Verdict: {verdict.upper()}"
          + (f" — missing: {', '.join(missing)}" if missing else ""))
    vmsg = f"{verdict_icon} **Verdict:** {verdict}"
    if missing:
        vmsg += f" — missing core dimensions: {', '.join(missing)}"
    notify(vmsg)

    return verdict


# ---------------------------------------------------------------------------
# PC(3) — orchestrator-level fixpoint redispatch
# ---------------------------------------------------------------------------
# The invariant (audit research spec, Package C): exit code attests execution;
# only the goal predicate attests completion. Redispatch happens HERE, between
# full DAG passes — never nested inside run_stage or the clerks themselves
# (stages run in a ProcessPool; nested retries would multiply into a storm).
# Per-item healing inside a stage is the clerk's job (mio's _should_skip
# re-fires only chapters without an evaluation.json); per-stage healing is
# resumability's job (failed stages have no marker; content-gate failures get
# invalidated by is_done); this loop just decides WHETHER another pass can
# make progress, bounded by REDISPATCH_CAP per stage.

def _read_status(manuscript_id: str) -> dict | None:
    try:
        return json.loads(_status_path(manuscript_id).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _queue_call(args: list[str]) -> None:
    """Best-effort council-queue CLI call (same substrate as sweep_loop.py).

    Never fatal: escalation is a side channel, the run's own status file and
    exit code remain the primary record. A fresh clone may lack the sibling
    council-queue checkout — skip cleanly rather than warn on every call."""
    if not QUEUE_CLI.exists():
        return
    try:
        subprocess.run([sys.executable, str(QUEUE_CLI)] + args,
                       capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"  ⚠️  council-queue call failed (non-fatal): {e}")


def _redispatch_candidates(status: dict) -> dict[str, str]:
    """Stages worth another pass: failed critical/core stages + missing core
    dimensions. Non-core, non-critical stages (e.g. annotation) are excluded —
    they cannot change the breadth verdict."""
    candidates: dict[str, str] = {}
    details = status.get("failure_details", {})
    core_stages = set(BREADTH_DIMENSIONS.values())
    skipped = set(status.get("skipped", []))
    for s in status.get("failed", []):
        stage = STAGES.get(s)
        if stage and (stage.critical or s in core_stages):
            candidates[s] = details.get(s, "stage failed")
    for label in status.get("missing_dimensions", []):
        s = BREADTH_DIMENSIONS.get(label)
        if not s or s in candidates:
            continue
        # A6: a missing dimension whose stage was SKIPPED because an upstream
        # (e.g. the critical `continuity` stage) failed is NOT itself failing.
        # Escalating it "manufactures" a false diagnosis — the real blocker is the
        # upstream, already a candidate via status["failed"] — and produced the
        # bogus les_mis character/theme/plot_integrity "still failing" escalations.
        # The skipped stage runs naturally once its upstream completes on a later
        # pass, so do not redispatch/escalate it here.
        if s in skipped:
            continue
        candidates[s] = f"core dimension '{label}' missing or below content floor"
    return candidates


def run_with_redispatch(manuscript_id: str, model: str = "qwen",
                        source: str | None = None, force: bool = False,
                        from_stage: str | None = None,
                        dry_run: bool = False,
                        eval_backend: str = "minimax",
                        local_only: bool = False,
                        only_stage: str | None = None,
                        profile_override: str | None = None) -> str:
    """Run the pipeline to a fixpoint: re-pass while a redispatch can still
    make progress, escalate to the council queue on exhaustion, auto-clear on
    recovery. Returns the final verdict string."""
    attempts: dict[str, int] = {}
    progress_seen: dict[str, int] = {}   # A6: per-stage checkpoint count at last look
    escalated: list[str] = []
    while True:
        verdict = execute_pipeline(
            manuscript_id, model=model, source=source, force=force,
            from_stage=from_stage, dry_run=dry_run, eval_backend=eval_backend,
            local_only=local_only, only_stage=only_stage,
            profile_override=profile_override)
        if dry_run or verdict in ("dry-run", "breadth-complete",
                                  "stage-complete"):
            break
        # --force/--from clear markers; only the first pass may do that, or
        # every redispatch would re-run the whole DAG from scratch.
        force, from_stage = False, None
        status = _read_status(manuscript_id)
        if not status or status.get("preflight_failed"):
            break  # nothing a re-pass can change (bad id / env problem)
        candidates = _redispatch_candidates(status)
        if not candidates:
            break  # degraded/failed for a non-redispatchable reason
        # A6 progress-aware cap: a candidate that LANDED new per-chapter
        # checkpoints since the last look is making real, monotonic progress (a
        # giant `continuity`/`outline` stage advancing across watchdog windows).
        # Refund its attempt budget so the flat REDISPATCH_CAP never escalates a
        # stage that is still converging — only genuine NO-progress runs accrue
        # attempts. (GNU-parallel --resume / reset-on-progress; research.)
        for s in candidates:
            stage = STAGES.get(s)
            cnt = _progress_count(manuscript_id, stage.progress_glob) if stage else 0
            if s in progress_seen and cnt > progress_seen[s]:
                attempts[s] = 0
                print(f"  ↻ {s}: +{cnt - progress_seen[s]} checkpoints since last "
                      f"pass → progress, attempt budget refunded")
            progress_seen[s] = cnt
        runnable = {s: d for s, d in candidates.items()
                    if attempts.get(s, 0) < REDISPATCH_CAP}
        if not runnable:
            # Exhausted: escalate each still-failing stage once, then stop.
            for s, detail in sorted(candidates.items()):
                if s in escalated:
                    continue
                stage = STAGES.get(s)
                priority = "high" if (stage and stage.critical) else "normal"
                _queue_call([
                    "assert",
                    "--fingerprint", f"pipeline:{manuscript_id}:{s}",
                    "--agent", QUEUE_AGENT,
                    "--title", f"pipeline: {manuscript_id}/{s} still failing "
                               f"after {attempts.get(s, 0)} redispatch(es)",
                    "--reason", (detail or "stage failed")[:400],
                    "--context", json.dumps({
                        "manuscript_id": manuscript_id, "stage": s,
                        "attempts": attempts.get(s, 0),
                        "verdict": status.get("verdict")}),
                    "--priority", priority,
                ])
                escalated.append(s)
                print(f"  📣 escalated pipeline:{manuscript_id}:{s} "
                      f"[{priority}] to council queue")
            break
        for s in runnable:
            attempts[s] = attempts.get(s, 0) + 1
        names = ", ".join(sorted(runnable))
        print(f"\n🔁 Redispatch pass: re-running {names} "
              f"(attempts: { {s: attempts[s] for s in sorted(runnable)} }, "
              f"cap {REDISPATCH_CAP})")
        notify(f"🔁 **Redispatch:** `{manuscript_id}` re-running `{names}`")

    # Level-triggered recovery: clear the escalation for every breadth/critical
    # stage that is now HEALTHY (outputs present + valid), regardless of the
    # overall verdict. A stage that recovered must not stay escalated just
    # because a DIFFERENT stage is still degraded — that stranded the recovered
    # madame_bovary/character row (#38), since the old clear only fired
    # on a clean breadth-complete finish. Idempotent: a clear is a no-op when no
    # row is open. A single-stage (--only) run clears only its own stage.
    if not dry_run and verdict != "dry-run":
        if only_stage is not None:
            if verdict == "stage-complete":
                _queue_call(["clear", "--fingerprint",
                             f"pipeline:{manuscript_id}:{only_stage}",
                             "--notes", "auto-cleared: stage-complete"])
        else:
            gating = set(BREADTH_DIMENSIONS.values()) | {
                n for n, st in STAGES.items() if st.critical}
            # breadth-complete attests every gating stage is healthy, so clear
            # them all; on a degraded/failed verdict, clear only the stages that
            # verify healthy on disk (the ones that recovered).
            for s in sorted(gating):
                st = STAGES.get(s)
                healthy = verdict == "breadth-complete" or (
                    st is not None and not verify_outputs(manuscript_id, st))
                if healthy:
                    _queue_call(["clear", "--fingerprint",
                                 f"pipeline:{manuscript_id}:{s}",
                                 "--notes", "auto-cleared: stage healthy"])

    # Record the redispatch ledger in the status file.
    if (attempts or escalated) and not dry_run:
        status = _read_status(manuscript_id)
        if status is not None:
            status["redispatch_attempts"] = attempts
            status["escalated"] = escalated
            try:
                _status_path(manuscript_id).write_text(
                    json.dumps(status, indent=2) + "\n")
            except OSError:
                pass
    return verdict


def _fmt_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


# ---------------------------------------------------------------------------
# Status command
# ---------------------------------------------------------------------------

def show_status(manuscript_id: str) -> None:
    """Show pipeline status for a manuscript."""
    pdir = pipeline_dir(manuscript_id)
    mdir = _mdir(manuscript_id)

    if not mdir.exists():
        print(f"Manuscript '{manuscript_id}' not found.")
        return

    print(f"Pipeline status: {manuscript_id}")
    print(f"{'=' * 50}")

    for name, stage in STAGES.items():
        mp = marker_path(manuscript_id, name)
        if mp.exists():
            data = json.loads(mp.read_text())
            elapsed = data.get("elapsed_seconds", "?")
            completed = data.get("completed_at", "?")
            status = f"✅ done ({elapsed}s, {completed})"
        else:
            # Check if outputs exist anyway (from pre-orchestrator runs)
            missing = verify_outputs(manuscript_id, stage)
            if not missing and name != "ingest":
                status = "🟡 outputs exist (no marker — pre-orchestrator run?)"
            else:
                status = "⬜ pending"
        crit = "" if stage.critical else " (non-critical)"
        print(f"  {name:20s} {status}{crit}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pipeline",
        description="Manuscript pipeline orchestrator — stdlib-only, "
                    "dependency-aware parallel execution.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # run
    run_p = sub.add_parser("run", help="Run the pipeline")
    run_p.add_argument("manuscript_id", help="Manuscript identifier")
    run_p.add_argument("--model", default="minimax",
                       choices=["qwen", "deepseek", "deepseek-or", "deepseek-r1", "minimax", "gemma", "nemotron", "glm", "fugu", "together"],
                       help="LLM backend for clerks that accept it "
                            "(default: minimax; glm/fugu = OpenRouter; together = Together AI/GLM-5.2)")
    run_p.add_argument("--source", help="Path to source manuscript for "
                                        "initial ingest")
    run_p.add_argument("--force", action="store_true",
                       help="Clear all markers and re-run everything")
    run_p.add_argument("--from", dest="from_stage", metavar="STAGE",
                       help="Re-run from this stage (clears it and all "
                            "downstream)")
    run_p.add_argument("--only", dest="only_stage", metavar="STAGE",
                       help="Run ONLY this stage in isolation (e.g. one "
                            "annotation pass), so it doesn't take all night. "
                            "Its dependencies must already have valid outputs "
                            "on disk; downstream stages are not run. Mutually "
                            "exclusive with --from/--force.")
    run_p.add_argument("--dry-run", action="store_true",
                       help="Print commands without executing")
    run_p.add_argument("--eval-backend", default="minimax",
                       choices=["minimax", "local"],
                       help="Backend for the per-chapter evaluate step "
                            "(default: minimax, paid). 'local' routes to the "
                            "local Ollama endpoint for a $0 run.")
    run_p.add_argument("--local-only", action="store_true",
                       help="Privacy mode (PD(3)): force a local model + "
                            "local eval backend, export COUNCIL_LOCAL_ONLY=1 "
                            "to every clerk (non-loopback LLM calls raise "
                            "instead of falling back), and fail preflight if "
                            "the local endpoint is unreachable. OS-level "
                            "backstop: tools/run_local_only.sh (see "
                            "RUN_README).")
    run_p.add_argument("--profile", dest="profile_override", metavar="NAME",
                       choices=sorted(PROFILES),
                       help="A11: force a (form/scale) analysis profile "
                            f"({', '.join(sorted(PROFILES))}) instead of "
                            "auto-selecting from the manifest. The default "
                            "(auto) routes novel-scale works to the full stage "
                            "set (zero-regression) and short works to a reduced "
                            "set. Ignored with --only.")

    # status
    stat_p = sub.add_parser("status", help="Show pipeline status")
    stat_p.add_argument("manuscript_id", help="Manuscript identifier")

    args = ap.parse_args(argv)

    if args.cmd == "status":
        show_status(args.manuscript_id)
        return 0

    if args.cmd == "run":
        # EG-1: --only runs a single pass in isolation; combining it with
        # --from/--force is contradictory (those re-run a stage and everything
        # after / the whole DAG).
        if args.only_stage and (args.from_stage or args.force):
            ap.error("--only cannot be combined with --from or --force")
        verdict = run_with_redispatch(
            manuscript_id=args.manuscript_id,
            model=args.model,
            source=args.source,
            force=args.force,
            from_stage=args.from_stage,
            dry_run=args.dry_run,
            eval_backend=args.eval_backend,
            local_only=args.local_only,
            only_stage=args.only_stage,
            profile_override=args.profile_override,
        )
        # Exit non-zero only when no usable brief was produced (a critical
        # failure). "degraded" is a graceful, honestly-labeled outcome — it
        # exits 0 but says so loudly in stdout + pipeline_status.json, so
        # automation can gate on the verdict rather than the exit code alone.
        return 1 if verdict == "failed" else 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
