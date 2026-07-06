# Manuscript I/O Clerk (MVP)

Ingests `.docx` and `.md` manuscripts, splits them by chapter headings, submits each chapter to the Editorial Clerk via the MiniMax M2.7 API, and stores structured evaluations on disk under `manuscripts/<manuscript_id>/`.

**Status:** MVP (Track A #2 of Handoff_April_16_2026_Evening). Runs as a CLI on the Workstation; not a daemon.

**Schema contract:** Consumes Editorial Clerk responses per [../../design-docs/Editorial_Clerk_Output_Schema.md](../../design-docs/Editorial_Clerk_Output_Schema.md).

## Usage

```bash
cd clerks/manuscript-io-clerk
venv/bin/python mio_clerk.py ingest /path/to/manuscript.docx [--id private_novel_v3]
venv/bin/python mio_clerk.py list
venv/bin/python mio_clerk.py status private_novel_v3
venv/bin/python mio_clerk.py evaluate private_novel_v3 --context "Sarah is left-handed; black-coffee drinker."
venv/bin/python mio_clerk.py evaluate private_novel_v3 --chapter 7          # single chapter
venv/bin/python mio_clerk.py evaluate private_novel_v3 --force              # re-evaluate all
venv/bin/python mio_clerk.py show private_novel_v3 [--chapter 7]
```

`ingest` splits the manuscript by heading styles (`Heading 1`/`Heading 2` in `.docx`; `#`/`##` in `.md`) or by textual `Chapter N` markers. If no headings are found, the whole document is treated as one chapter.

`evaluate` skips chapters that already have an `evaluation.json`; pass `--force` to re-run. The optional `--context` note is prepended verbatim to each chapter's user prompt; use it to pass established character traits or prior-chapter facts that aren't present in the current chapter's text. A future Continuity Clerk (Matrix #3) is expected to generate this context automatically from prior evaluations.

## Storage layout

```
manuscripts/<manuscript_id>/
├── source.{docx,md}
├── manifest.json                       # metadata + chapter list + evaluation status
└── chapters/
    ├── chapter_01_<slug>/
    │   ├── text.txt                    # extracted chapter body
    │   ├── evaluation.json             # structured Editorial Clerk response + metadata
    │   └── raw_response.txt            # full raw response including <think> block
    ├── chapter_02_<slug>/
    │   └── …
    └── …
```

`evaluation.json` wraps the Editorial Clerk response with workflow metadata:

```json
{
  "manuscript_id": "…",
  "chapter_index": 2,
  "chapter_title": "…",
  "evaluated_at": "2026-04-16T…",
  "api_elapsed_seconds": 26.42,
  "schema_problems": [],          // non-empty if the response violated the schema
  "think_chars": 2096,            // length of <think> block in raw_response.txt
  "response": { /* Editorial Clerk response — evaluation_set, synopsis, etc. */ }
}
```

## Chapter size guidance

Each chapter is sent as one MiniMax API call. The soft limit is 4000 words per chapter; larger chapters are accepted but flagged in the manifest as `exceeds_soft_limit: true` and may produce coarser findings. A follow-up could add scene-level subchunking for long chapters — not required for MVP.

## System prompt sync discipline

This clerk keeps its Editorial Clerk system prompt in a local copy at `editorial_clerk_system_prompt.txt` and uses it when calling the model directly. If you also run this prompt in another deployment, keep the two copies in sync — edit the local copy, then propagate it to the other location and restart that service. Divergent copies produce divergent outputs against the same text.

## Dependencies

- `python-docx` (`.docx` parsing)
- `openai` (MiniMax OpenAI-compatible client)
- Python 3.12+

Installed in `venv/`. `pip` entry-points may have stale shebangs if the clerk is moved; use `venv/bin/python -m pip` rather than invoking `venv/bin/pip` directly.

## Credentials

`.env` (chmod 600, never committed):

```
MINIMAX_API_KEY=…
MINIMAX_MODEL=MiniMax-M2.7
MINIMAX_BASE_URL=https://api.minimax.io/v1
```

`.env.template` is checked in as a placeholder.

The same API key is used by the VPS Editorial Clerk bot. See the Backup Model Policy (`the project docs: Development_Plan.md` §1.4) for the Athena / Editorial Clerk shared-MiniMax-budget note.

## MVP scope boundaries

**In scope (this MVP):**

- `.docx` and `.md` ingest with heading-based chapter splitting
- Sequential per-chapter evaluation via MiniMax M2.7
- On-disk JSON storage + manifest + raw-response archive
- Schema-level validation of Editorial Clerk responses (mismatched enums, missing fields, etc. reported in `schema_problems`)
- `--context` parameter for passing cross-chapter continuity info manually

**Out of scope (next sessions / other clerks):**

- `.docx` annotation round-trip — that's Track A #3 (Annotation Clerk MVP, Matrix #13) which consumes this clerk's `evaluation.json` files
- Automatic cross-chapter context accumulation — that's Continuity Clerk (Matrix #3)
- Scene-level subchunking for long chapters
- Re-analysis on re-revisions — that's Versioning Clerk (Matrix #14)
- Nextcloud watch-folder ingest — manual invocation only for MVP
- Concurrent chapter evaluation — sequential is sufficient
- PostgreSQL storage — JSON files on disk are MVP-sufficient
- Discord bot interface — CLI only

## Known limitations / things to watch

- MiniMax API calls on long chapters can take 20–30 seconds each; a 30-chapter manuscript will take 10+ minutes to fully evaluate. Sequential by design; run overnight if the manuscript is long.
- The `<think>` block preceding the JSON code fence is captured in `raw_response.txt` but not parsed into a structured field. A future enhancement could extract it as the third tier of Phase 17's three-tier disclosure (correction / explanation / context).
- Schema violations in the Editorial Clerk's response are surfaced via `schema_problems` but not auto-repaired. If a chapter consistently produces invalid output, investigate the system prompt or the chapter text for prompt-injection edge cases.
