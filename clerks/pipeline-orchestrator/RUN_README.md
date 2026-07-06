# Pipeline Orchestrator — Run README

`pipeline.py` is the single-command editorial pipeline: drop one manuscript file
→ one consolidated `editorial_brief.md` + per-dimension structured JSON, or an
honest **degraded**/**failed** verdict naming what is missing.

This README is the Phase-1 anchor's "one documented command + what must be up."
Verified end-to-end on a genuinely unseen manuscript (Dorian Gray, 20 chapters)
on 2026-06-05 (T-3.12.7) → **breadth-complete**.

---

## First-time setup (fresh clone) — E / CV-5/6/7

The repo runs from **any** directory, not just `~/council` — the path layer
(`clerks/shared/paths.py`) computes `COUNCIL_ROOT` from its own location, and
every root is overridable by environment variable (`COUNCIL_ROOT`,
`MANUSCRIPTS_ROOT`, `CLERKS_ROOT`, `COUNCIL_QUEUE_CLI`, `COUNCIL_CREDENTIALS_FILE`).

After cloning, recreate the per-clerk virtualenvs from their pinned manifests:

```bash
tools/bootstrap.sh            # create + populate a venv per spine clerk
tools/bootstrap.sh --check    # validate the layout only (no install)
tools/bootstrap.sh --force    # rebuild existing venvs from scratch
```

Each editorial clerk runs as a subprocess in its **own** venv (deliberate — the
clerks have conflicting heavyweight deps), so there is no single shared
environment; `bootstrap.sh` loops over `clerks/<name>/requirements.txt`. The
orchestrator gets its own venv too (`clerks/pipeline-orchestrator/venv`, carrying
`pydantic` for `shared/contracts.py`) — run `pipeline.py` with that interpreter,
or any `python3` that has `pydantic` installed. (EG-3: a fresh clone that skipped
this hit `ModuleNotFoundError: pydantic`; `bootstrap.sh` now provisions it.)

Credentials are **not** in the repo: provide `~/.config/openclaw/credentials.env`
(or point `COUNCIL_CREDENTIALS_FILE` elsewhere) with the API keys for whichever
backends you use. A fully-local `--model qwen --eval-backend local` run needs no
cloud keys (it does need a reachable Ollama; see below).

---

## The one command

```bash
cd clerks/pipeline-orchestrator
python3 pipeline.py run <manuscript_id> \
    --source /abs/path/to/manuscript.{txt,md,docx} \
    --model deepseek \
    --eval-backend minimax
```

For a **free smoke/CI run** (lower quality), swap to `--model qwen --eval-backend
local` for a fully-$0 pass (T-3.12.5). The line above is the **production** form:
paid DeepSeek analysis + paid MiniMax eval gate.

- `<manuscript_id>` — a fresh identifier; the run materialises under
  `manuscripts/<manuscript_id>/`. Use a new id for an unseen run.
- `--source` — single input file (`.txt` / `.md` / `.docx`). Folder input is out
  of Phase-1 scope. Chapters split on `^\s*chapter\s+[IVXLCDM\d]+` headings; a
  manuscript without "Chapter N" headings collapses to one chapter (known
  limitation, deferred per the project guidelines8).
- `--model` — backend for the **analysis** clerks. `deepseek` (paid DeepSeek V4
  Flash) is the real-quality **default**. Every analysis clerk also accepts
  `qwen` (local Ollama, $0), `gemma` (local, $0), and `minimax` in its
  `model_choices`. As of **PD(5)** the plot path is fully wired too: `plot_detect`
  accepts qwen/gemma, and `plot_integrity`/`plot_integration` route their LLM
  calls through the backend dispatcher instead of the old hardwired DeepSeek
  call — so `--model qwen` is a genuinely **$0 analysis run end-to-end** (no
  stage silently bills DeepSeek), opt-in and lower quality than the paid default.
  This also means `pipeline.py run <id> --local-only --model qwen` no longer
  honest-fails the plot stages. Keep `deepseek` for production briefs; use `qwen`
  for free CI/smoke runs. A fifth choice, `nemotron` (OpenRouter's free
  Nemotron-3 550B), exists specifically for the worldbuilding caveat below — it
  is a **$0 cloud** call, so it is refused under `--local-only`.
- `--eval-backend` — backend for the per-chapter MIO `evaluate` stage only.
  **Production default = `minimax`** (paid MiniMax, real quality — this is the QA
  gate, so quality matters most here; T-3.12.5 decision). `local` = Ollama
  `qwen2.5:14b`, $0 but schema-valid-yet-shallow — use only for plumbing/CI.
  Override the local model with `MIO_LOCAL_MODEL=<ollama-model>`.

### Worldbuilding: the one dimension a local model can't fill

The **worldbuilding** stage extracts entities via LangExtract, which requires an
**OpenAI-compatible API** — a local Ollama model (`--model qwen`/`gemma`) cannot
drive it, so it silently yields **0 entities** and the brief's worldbuilding
section comes back empty (an honest, documented limitation, not a crash). Every
other dimension runs $0 on a local model; worldbuilding is the exception.

There is still a **$0 path**: OpenRouter's free Nemotron-3 550B. Get a free key
at [openrouter.ai](https://openrouter.ai), put `OPENROUTER_API_KEY=...` in your
credentials file, and run worldbuilding on its own:

```bash
python3 pipeline.py run <id> --only worldbuilding --model nemotron
python3 pipeline.py run <id> --only briefing                  # fold the graph into the brief
```

This populates a real entity/relationship graph at no cost (~3–4 min/chapter for
entity extraction; the relationship pass is slower). It is a **cloud** call —
your manuscript text goes to OpenRouter — so it is intentionally refused under
`--local-only`. For private manuscripts, leave worldbuilding empty or use a paid
in-house backend (`--model deepseek`/`minimax`).

### Verdict

Written to `manuscripts/<id>/pipeline_status.json` and the exit code:

| verdict | meaning | exit |
|---|---|---|
| `breadth-complete` | all 9 core dimensions produced valid outputs | 0 |
| `degraded` | brief produced, ≥1 core dimension missing (named) | 0 |
| `failed` | a **critical** stage failed (no usable brief) | 1 |

The 9 core dimensions: continuity, outline, style, voice, characters, themes,
plot, worldbuilding, pacing. `annotation` is **non-critical** (out of Phase-1
scope, and needs a `.docx` source) — it never fails the run.

---

## What must be up

| Dependency | Needed for | Check |
|---|---|---|
| **Neo4j** (bolt `7687` / http `7474`) | theme, plot, worldbuilding graph writes | `echo > /dev/tcp/127.0.0.1/7687` |
| **Ollama tunnel** `127.0.0.1:11435` | `--eval-backend local` (qwen2.5:14b) | `curl -s 127.0.0.1:11435/api/tags` |
| **`DEEPSEEK_API_KEY`** in `~/.config/openclaw/credentials.env` | `--model deepseek` analysis clerks | preflight is fatal if absent only for the eval backend; analysis clerks fail mid-run if missing |
| **`MINIMAX_API_KEY`** | `--eval-backend minimax` only | preflight-checked |
| **Clerk venvs** | manuscript-io, continuity, voice, plot, theme, worldbuilding, pacing, annotation | present in each `clerks/<name>/venv` |
| **system `python3`** | outline, style-guide, character, briefing (no venv; stdlib + shared `llm_backends`) | — |

`preflight()` runs before the DAG: fatal on a missing source/manifest or missing
**eval-backend** credentials; warns (does not block) on clerks with no venv
(they fall back to system `python3`).

---

## Useful flags

- `--dry-run` — print the exact per-stage command (incl. resolved python + model)
  without running. No outputs written, no webhooks fired.
- `--from <stage>` — resume from a stage. Completed stages with unchanged clerk
  code are skipped (marker + SHA-256 of the clerk script).
- `--force` — re-run even if markers exist.
- `--local-only` — privacy mode (PD(3)): forces a local model + local eval
  backend and exports `COUNCIL_LOCAL_ONLY=1` to every clerk; any non-loopback
  LLM call raises `LocalOnlyViolation` (raise, never fall back — see the
  local-only section below).
- `python3 pipeline.py status <id>` — show stage completion + verdict.

Resumability is per-stage: editing `pipeline.py` (the orchestrator) does **not**
invalidate clerk markers — only editing a clerk's own script does.

---

## Cost note

A full analysis run on `--model deepseek` fires paid DeepSeek V4 Flash across the
~9 analysis clerks (per the project guidelines4.1, needs explicit approval). `--eval-backend
local` keeps the 20-chapter evaluate stage at $0. The Dorian Gray cold-run took
~57 min wall (long pole: local evaluate 27.7 min + continuity 18.5 min +
worldbuilding 9.9 min).

---

## Local-only privacy mode (PD(3) / CV-2)

**Use for any manuscript that must not leave this machine** (family-legacy work
in the Fable no-ZDR era). Two independent fail-closed layers:

1. **App guard** — `python3 pipeline.py run <id> --local-only` exports
   `COUNCIL_LOCAL_ONLY=1` into every clerk subprocess. Each HTTP call site in
   `clerks/shared/llm_backends.py` then refuses any non-loopback host **before
   building the request** (`LocalOnlyViolation`); fallback chains propagate the
   violation instead of degrading to another cloud tier. Hostnames are denied
   without DNS resolution. Preflight fails fast if the local GPU host tunnel is down,
   and refuses any stage whose `model_choices` would silently fall back to a
   clerk's own default backend.
2. **OS backstop** — `sudo tools/run_local_only.sh <id>` wraps the
   run in a root-launched transient systemd service with a cgroup-eBPF
   firewall: `IPAddressDeny=any` + `IPAddressAllow=127.0.0.1/32 ::1/128`
   (NOT `localhost` — that whitelists 127.0.0.53, systemd-resolved's stub, a
   DNS exfil channel). The wrapper **self-tests before the real run**: aborts
   unless external egress is provably blocked AND loopback Ollama provably
   reachable. sudo is required — `systemd-run --user` IP firewalls are a
   silent no-op for non-root managers (, live-verified + 2-family
   recon); do NOT weaken `kernel.unprivileged_bpf_disabled`, it wouldn't help.

Known limits (honest-fail, by design): briefing's Athena assessment and the
plot integrity/integration engines hardwire DeepSeek (SF-19) — under
local-only those stages fail closed until PD(5) routes them through local
backends. Discord `notify()` is blocked under the OS layer (non-fatal; the
run continues). Future rootless hardening option: unix-socket SSH tunnels +
`RestrictAddressFamilies=AF_UNIX` (recon delta D7, not built).
