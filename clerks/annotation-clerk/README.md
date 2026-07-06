# Annotation Clerk (MVP)

Consumes the per-chapter `evaluation.json` files produced by the [Manuscript I/O Clerk](../manuscript-io-clerk/README.md) and injects inline Word comments at each finding's `quoted_text` anchor in the source `.docx`. Produces a single `annotated.docx` that the user can open in Word or LibreOffice Writer.

**Status:** MVP (Track A #3 of Handoff_April_16_2026_Evening). Runs as a CLI on the Workstation; not a daemon.

> ⚠️ **MVP-only, not the production target.** The canonical author-facing wordprocessor is a split-pane Collabora editor delivered via a custom Nextcloud app with `.odt` tracked changes + nested comment replies — see the author-wordprocessor vision design note (Phase 17). The `.docx` + native Word comments output here is adequate during Hurry-Up but is NOT the target rendering format. **Do not invest in polish work** on this clerk (three-tier disclosure, styled comment bodies, `w:highlight` fill, comment-response round-trip, etc.) — those investments would be thrown away when Phase D (ODT formatting pipeline) is built. Correctness improvements (better `quoted_text` fallback, splitter fixes) are still appropriate; form-factor enhancements are not.

**Schema contract:** Consumes Editorial Clerk `evaluation_set` responses per [../../design-docs/Editorial_Clerk_Output_Schema.md](../../design-docs/Editorial_Clerk_Output_Schema.md). Uses the `location.quoted_text` field as the anchor point; the schema guarantees verbatim-text semantics, with a small punctuation-boundary fallback for known model drift.

## Usage

```bash
cd clerks/annotation-clerk

# One-time conversion helper — only needed if the manuscript was ingested from
# .md. For .docx sources (the author's real manuscripts), skip this step.
venv/bin/python annotate.py md-to-docx <manuscript_id>

# Main command: read evaluation.json files + source.docx, produce annotated.docx.
venv/bin/python annotate.py apply <manuscript_id> [--force] [--output annotated.docx]
```

`apply` writes `manuscripts/<manuscript_id>/annotated.docx` by default. Pass `--output` to rename.

## Output

One `annotated.docx` per manuscript, containing all findings across all chapters. Comments are native Word OOXML comments (attributes: `w:author="Editorial Clerk"`, `w:initials="EC"`) that render as margin annotations in Word, LibreOffice Writer, and Google Docs.

Each comment has a multi-paragraph body:

```
[category / severity / confidence confidence] finding_id

<finding text>

Suggested: <suggested_correction>

Rationale: <rationale>

Narrative context: <narrative_context>    ← omitted if null
```

## How anchoring works

For each finding:

1. Search the document paragraph-by-paragraph for the verbatim `quoted_text`.
2. When found, split the underlying runs at the match boundaries so the matched text is a contiguous run sequence. Original run formatting (italics, bold, etc.) is preserved on both the match and the surrounding text.
3. Call `document.add_comment(runs=[first, last], text=..., author=..., initials=...)` — python-docx's native comment API (requires python-docx 1.2.0+).

If the exact `quoted_text` isn't present in the document, fall back to stripping wrapping punctuation (quotes, whitespace, parentheses) and retry once. Any anchor via the fallback path is logged with the note "anchored via punctuation-stripped fallback (quoted_text drifted from verbatim)" — useful signal that the Editorial Clerk's system prompt may need a reminder about verbatim quotation in a future iteration.

If both attempts fail, the finding is skipped and logged as a miss. The MVP does not attempt fuzzy match or similarity search — that's a second-wave enhancement if model drift turns out to be a recurring problem.

## Dependencies

- `python-docx` ≥ 1.2.0 (for native `Document.add_comment` API)
- Python 3.12+

Installed in this clerk's own `venv/`. Kept separate from the Manuscript I/O Clerk's venv so the two clerks can evolve independently even though both currently depend on `python-docx`.

## MVP scope boundaries

**In scope (this MVP):**

- `.docx` source annotation with native Word comments
- Multi-paragraph comment bodies (header / finding / suggested / rationale / narrative context)
- Run-level splitting that preserves formatting
- Punctuation-boundary fallback when `quoted_text` drifts from verbatim
- `.md` → `.docx` helper for test manuscripts

**Out of scope (next sessions / other clerks):**

- Round-trip ingest of the author's responses to comments (tracking which findings they accepted, rejected, or commented on) — needs a separate clerk that parses the returned `.docx`
- Three-tier disclosure (Phase 17 — correction / explanation / context styled separately); the current MVP surfaces all three tiers in one comment body, which is legible but not polished
- Fuzzy / similarity-based `quoted_text` matching
- Side-by-side diff view between source and annotated
- Auto-highlighting of anchor text (only the comment range marker is set; no `w:highlight` fill is applied)
- Incremental annotation (re-running always writes a fresh `annotated.docx` from the source)

## Known limitations

- Comments are anchored only when `quoted_text` is contained in a single paragraph. The schema does not currently emit cross-paragraph quoted text, but if it ever does, the current code will fail to locate it (the search is strictly substring-within-paragraph).
- The `<think>` block captured in `raw_response.txt` by the Manuscript I/O Clerk is ignored by this clerk; any extra context in the reasoning trace is not propagated to the annotation.
- The clerk does not validate the source `.docx` matches the `text.txt` extracted at ingest time. If the source was edited between ingest and annotate, findings may point to stale locations. Consistent workflow: ingest → evaluate → annotate without intervening manual edits to source.docx.

## Sync discipline

None required — this clerk doesn't talk to the VPS. It only reads local files (`manifest.json`, `evaluation.json`, `source.docx`) and writes a local output (`annotated.docx`). Unlike the Manuscript I/O Clerk, it has no credentials or system prompt to keep in sync across machines.
