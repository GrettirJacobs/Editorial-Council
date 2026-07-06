# Council

**An open-source multi-agent editorial system for novelists.** Drop in a
manuscript and get back a single consolidated editorial brief — continuity,
outline, style, voice, characters, themes, plot, worldbuilding, and pacing —
each produced by a specialized agent ("clerk") and merged into one
`editorial_brief.md` plus per-dimension structured JSON.

It runs on your own machine. With a local model server you can analyze a whole
manuscript for **$0 and with nothing leaving your computer**; or bring your own
API key for a higher-quality pass.

---

## Quickstart

Council ships with several public-domain novels under `manuscripts/` so you can
try it before pointing it at your own work.

**1. Clone and install** (creates one virtualenv per clerk from pinned manifests):

```bash
git clone https://github.com/GrettirJacobs/Editorial-Council.git
cd council
tools/bootstrap.sh
```

**2a. Run it fully locally** — no API keys, nothing leaves your machine. Needs an
[Ollama](https://ollama.com) server with a model you've pulled (e.g.
`ollama pull qwen2.5:7b`):

```bash
OLLAMA_URL=http://127.0.0.1:11434 CLERK_MODEL=qwen2.5:7b \
  clerks/pipeline-orchestrator/venv/bin/python3 \
  clerks/pipeline-orchestrator/pipeline.py run dorian_gray \
    --source manuscripts/dorian_gray/source.txt \
    --model qwen --eval-backend local
```

**2b. …or bring your own API key** for a stronger pass (here, MiniMax):

```bash
MINIMAX_API_KEY=sk-... \
  clerks/pipeline-orchestrator/venv/bin/python3 \
  clerks/pipeline-orchestrator/pipeline.py run dorian_gray \
    --source manuscripts/dorian_gray/source.txt \
    --model minimax --eval-backend minimax
```

**3. Read your brief:**

```
manuscripts/dorian_gray/editorial_brief.md
```

To analyze your own manuscript, swap `--source` for a path to your `.txt`,
`.md`, or `.docx` file and give it a fresh id.

---

## Verify your setup

Confirm a fresh install actually works — no Spark, no cloud keys — before
trusting it on your own manuscript:

```bash
python3 tools/stranger_smoke.py            # add --skip-inference on a no-GPU box
```

It checks the toolchain, that a bundled work is present, that the full pipeline
plan composes with no credentials, and that a real local model round-trips.

---

## Handy options

- `--only <stage>` — run a single pass on its own (e.g. `--only theme`) instead
  of the whole pipeline, so re-running one dimension doesn't take all night. Its
  dependencies must already have been run.
- `--from <stage>` — resume from a stage (re-runs it and everything after).
- `--local-only` — privacy mode: forces a local model + local eval backend and
  refuses any non-loopback network call (with an optional root-launched firewall
  backstop). Use this for anything that must never leave your machine.
- `--dry-run` — print the plan without running anything.
- `pipeline.py status <id>` — show stage completion and the verdict.

**Worldbuilding needs a cloud model — but there's a free one.** Every dimension
runs $0 on a local model *except* worldbuilding, whose entity extraction requires
an OpenAI-compatible API (a local model yields an empty graph — honest, not a
crash). For a **$0 graph**, get a free [OpenRouter](https://openrouter.ai) key,
set `OPENROUTER_API_KEY`, and run `--only worldbuilding --model nemotron` (then
`--only briefing` to fold it in). It's a cloud call, so it's refused under
`--local-only`; see [RUN_README](clerks/pipeline-orchestrator/RUN_README.md) for
details.

A run finishes with an honest verdict — `breadth-complete`, `degraded` (brief
produced, names what's missing), or `failed` — in `pipeline_status.json` and the
exit code.

---

## Documentation

- **[showcase/](showcase/)** — four finished editorial briefs on public-domain
  novels (*The Call of the Wild*, *The Picture of Dorian Gray*, *Silas Marner*,
  *The Adventures of Tom Sawyer*): what a completed run actually produces, with
  nothing installed.
- **[clerks/pipeline-orchestrator/RUN_README.md](clerks/pipeline-orchestrator/RUN_README.md)**
  — the full run reference: every flag, model/backend choices, what must be up,
  cost notes, and the local-only privacy mode in detail.
- `pyproject.toml` / `tools/bootstrap.sh` — install layout and dependency model
  (each clerk is isolated in its own venv; the orchestrator carries `pydantic`).

---

## License

[MIT](LICENSE) © 2026 Grettir Jacobs. Council began as part of *An AI Memoir*
(see [grettir.ai](https://grettir.ai)); this repository is the tool.

The bundled sample manuscripts are public-domain works. Council is designed to
run entirely on your own machine — see `--local-only` above.
