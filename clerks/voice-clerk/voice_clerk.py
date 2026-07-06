#!/usr/bin/env python3
"""Voice Clerk — Matrix #64.

A learning system that develops subjective aesthetic judgment calibrated
against human feedback. Unlike other clerks, the Voice Clerk gets better
with use — each feedback item refines its ear.

Three composing layers:
  A — Episode store (immediate learning, stdlib SQLite)
  B — Principle distillation (periodic, dspy.InferRules)
  C — Voice evolution (periodic, dspy.GEPA)

DSPy is optional — see dspy_optimizers.py for deprecation safety.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# Shared infrastructure.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    call_llm, parse_json_fence, manuscript_dir, set_backend, get_backend,
    backend_label, backend_choices, MODEL_BACKENDS, OLLAMA_MODEL,
    MANUSCRIPTS_ROOT,
)
from dsc_client import (  # noqa: E402
    add_dsc_cli_args, parse_dsc_directive, call_dsc_commentary,
    format_commentary_block, DSC_PASSAGE_CHARS,
)
from provenance import chapter_source_id  # noqa: E402 — A3 (S1) clean-room source identity
from grounding import anchor_for_quote    # noqa: E402 — A3 (S1) bare-quote -> release-safe SpanRef

from episode_store import EpisodeStore
from feature_extractor import (extract_features, compute_baseline, detect_outliers,
                               aggregate_narration)
from rolling_delta import rolling_delta
import dspy_optimizers

VERSION = "1.1.0"

CLERK_ROOT = Path(__file__).resolve().parent
EXTRACTION_PROMPT_PATH = CLERK_ROOT / "extraction_prompt.txt"
DEFAULT_VOICE_PROMPT_PATH = CLERK_ROOT / "default_voice_prompt.txt"


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def voice_dir(mid: str) -> Path:
    d = manuscript_dir(mid) / "voice"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_episode_store(mid: str) -> EpisodeStore:
    return EpisodeStore(voice_dir(mid) / "episodes.db")


def load_manifest(mid: str) -> dict:
    p = manuscript_dir(mid) / "manifest.json"
    if not p.exists():
        sys.exit(f"Manifest not found: {p}")
    return json.loads(p.read_text())


def load_voice_prompt(mid: str) -> str:
    p = voice_dir(mid) / "voice_prompt.txt"
    if p.exists():
        return p.read_text().strip()
    return DEFAULT_VOICE_PROMPT_PATH.read_text().strip()


def load_principles(mid: str) -> list[str]:
    p = voice_dir(mid) / "principles.json"
    if p.exists():
        data = json.loads(p.read_text())
        return data.get("principles", [])
    return []


def load_narrative_structure(mid: str) -> dict:
    """Load the outline-sourced narrative structure (L2 #5).

    Mirrors character_clerk.load_outline: {} when absent → graceful degrade.
    """
    p = manuscript_dir(mid) / "outline" / "narrative_structure.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def narrative_structure_summary(ns: dict) -> str:
    """One-line structure summary for soft prompt conditioning ('' if flat)."""
    if not isinstance(ns, dict):
        return ""
    n = ns.get("narrator_count", 0) or 0
    if n < 2 and not ns.get("frame_detected"):
        return ""
    frame = " a frame narrative was detected;" if ns.get("frame_detected") else ""
    return (f"This text has {n} distinct narrators;{frame} expect voice to shift "
            f"between narrators — assess each narrator's voice on its own terms, "
            f"not as drift within one voice.")


def form_voice_cue(form: str | None) -> str:
    """A11 form-aware soft cue for the voice prompt ('' for prose / absent form).

    The form detector stamps ``manifest['form']``; for a stage play
    (``"drama"``) the script format (speaker labels, no narrative prose) and the
    register variation between characters and acts are CRAFT, not voice drift —
    Restoration comedy deliberately differentiates each speaker. Without this cue
    the LLM flagged Congreve's dramatic-script format itself as a voice concern
    ( regressor). Empty string for any non-drama / absent form so prose
    behaviour is bit-for-bit unchanged."""
    if form == "drama":
        return ("This is a STAGE PLAY (dramatic form). It is written as a script —"
                " speaker labels and stage directions, no single narrative voice."
                " Register variation BETWEEN characters and BETWEEN acts/scenes is"
                " genre-appropriate craft (Restoration comedy differentiates each"
                " speaker deliberately); do NOT treat character-to-character"
                " register shifts, or the script format itself, as voice drift."
                " Assess each character's voice on its own terms.")
    return ""


# ---------------------------------------------------------------------------
# CLI: listen
# ---------------------------------------------------------------------------

def cmd_listen(args: argparse.Namespace) -> int:
    # backend set via shared module
    set_backend(getattr(args, "model", "deepseek"))
    mid = args.manuscript_id
    backend_label = f"{get_backend()} ({MODEL_BACKENDS[get_backend()].get('model_id', OLLAMA_MODEL)})"
    print(f"=== Voice Clerk — listen {mid} [{backend_label}] ===\n")

    # Optional DSC steering — opt-in per P-048 operator note. Absent flags
    # → directive is None → bit-for-bit pre-DSC behavior. Voice-calibrated
    # default scale is 0.5 (validated 0ppp on chapter_09 axis=language;
    # higher than Outline/Plot's 0.3 because Voice's closed-vocab schema
    # needs a sharper lens for directional alignment).
    dsc_directive = parse_dsc_directive(args)
    if dsc_directive:
        print(f"  DSC steering: {dsc_directive}\n")

    manifest = load_manifest(mid)
    chapters = manifest["chapters"]
    system_prompt = EXTRACTION_PROMPT_PATH.read_text().strip()
    voice_prompt = load_voice_prompt(mid)
    principles = load_principles(mid)
    structure_summary = narrative_structure_summary(
        load_narrative_structure(mid))
    # A11: form-aware cue — for a stage play, register variation between
    # characters/acts (and the script format itself) is craft, not voice drift.
    form_cue = form_voice_cue(manifest.get("form"))
    store = get_episode_store(mid)

    if args.chapters:
        chapter_set = set()
        for part in args.chapters.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-", 1)
                chapter_set.update(range(int(lo), int(hi) + 1))
            else:
                chapter_set.add(int(part))
        chapters = [c for c in chapters if c["index"] in chapter_set]
        print(f"  Filtered to {len(chapters)} chapters")

    # Phase 1: Extract features.
    print("Phase 1: Extracting statistical features...")
    feature_vectors: list[dict] = []
    chapter_texts: list[str] = []
    chapter_ids: list[str] = []
    valid_chapters: list[dict] = []

    for ch in chapters:
        cdir = manuscript_dir(mid) / "chapters" / ch["slug"]
        text_path = cdir / "text.txt"
        if not text_path.exists():
            continue
        text = text_path.read_text(encoding="utf-8")
        if len(text.strip()) < 100:
            continue

        print(f"  ch {ch['index']:02d}...", end="", flush=True)
        features = extract_features(text)
        if features:
            feature_vectors.append(features)
            chapter_texts.append(text)
            chapter_ids.append(f"ch_{ch['index']:02d}")
            valid_chapters.append(ch)

            # Save feature vector.
            fv_dir = voice_dir(mid) / "feature_vectors"
            fv_dir.mkdir(exist_ok=True)
            (fv_dir / f"chapter_{ch['index']:02d}.json").write_text(
                json.dumps(features, indent=2))
            print(f" {len(features)} features", flush=True)
        else:
            print(" skip (too short)", flush=True)

    if not feature_vectors:
        print("No chapters to analyze.")
        return 1

    # Compute baseline.
    print(f"\n  {len(feature_vectors)} chapters profiled")
    baseline = compute_baseline(feature_vectors)
    (voice_dir(mid) / "baseline.json").write_text(
        json.dumps(baseline, indent=2))

    # Rolling Delta.
    print("  Computing rolling Delta...")
    delta_results = rolling_delta(chapter_texts, chapter_ids)
    if delta_results:
        (voice_dir(mid) / "rolling_delta.json").write_text(
            json.dumps(delta_results, indent=2))
        deltas = [r["delta"] for r in delta_results]
        mean_delta = sum(deltas) / len(deltas)
        max_delta = max(deltas)
        max_ch = delta_results[deltas.index(max_delta)]["chapter_id"]
        print(f"  Mean Delta: {mean_delta:.4f}, Max: {max_delta:.4f} ({max_ch})")

    # Phase 2: LLM assessment.
    print(f"\nPhase 2: Voice assessment ({backend_label})...")

    # Build few-shot context from existing episodes.
    fewshot = store.fewshot_context(mid, limit=8)

    # Build principles context.
    principles_ctx = ""
    if principles:
        principles_ctx = "DISTILLED VOICE PRINCIPLES:\n" + "\n".join(
            f"  - {p}" for p in principles)

    total_flags = 0
    per_chapter_results: list[dict] = []

    for i, (ch, features, text) in enumerate(
            zip(valid_chapters, feature_vectors, chapter_texts)):
        ch_id = f"ch_{ch['index']:02d}"

        # Detect outliers for this chapter.
        outliers = detect_outliers(features, baseline, threshold=2.0)
        outlier_ctx = ""
        if outliers:
            outlier_lines = [
                f"  {o['feature']}: {o['value']} (baseline {o['mean']}±{o['std']}, z={o['z_score']})"
                for o in outliers[:10]]
            outlier_ctx = "STATISTICAL OUTLIERS:\n" + "\n".join(outlier_lines)

        # Build user prompt.
        chapter_text = text[:10000]
        user_parts = [
            f"VOICE DESCRIPTION:\n{voice_prompt}",
        ]
        # L2 #5: soft-inject narrative structure so multi-narrator voice shifts
        # are not misread as drift within one voice.
        if structure_summary:
            user_parts.append(f"NARRATIVE STRUCTURE: {structure_summary}")
        # A11: soft-inject the form cue so a play's character/act register
        # variation (and script format) is read as craft, not drift.
        if form_cue:
            user_parts.append(f"NARRATIVE FORM: {form_cue}")
        if principles_ctx:
            user_parts.append(principles_ctx)
        if fewshot:
            user_parts.append(fewshot)
        if outlier_ctx:
            user_parts.append(outlier_ctx)
        else:
            user_parts.append("STATISTICAL OUTLIERS: none — chapter is within baseline norms")

        if dsc_directive:
            commentary = call_dsc_commentary(
                text[:DSC_PASSAGE_CHARS],
                dsc_directive["axis"], dsc_directive["pole"],
                dsc_directive["scale"])
            if commentary:
                framing = (
                    "EDITORIAL COMMENTARY (style/angle perspective from "
                    "upstream stylistic analyst — use this to inform what to "
                    "surface in the voice analysis)"
                )
                user_parts.append(format_commentary_block(commentary, framing).rstrip())
                # Per-chapter forensics: which commentary the LLM saw.
                per_ch_dir = voice_dir(mid) / "per_chapter"
                per_ch_dir.mkdir(exist_ok=True)
                (per_ch_dir / f"chapter_{ch['index']:02d}_dsc_commentary.txt").write_text(
                    commentary, encoding="utf-8")
            # If commentary is None (DSC failure), fall through unsteered;
            # the inner call already logged the error.

        user_parts.append(f"\nCHAPTER {ch['index']}: \"{ch['title']}\"\n---\n{chapter_text}")

        user_prompt = "\n\n".join(user_parts)

        print(f"  [{i+1}/{len(valid_chapters)}] ch {ch['index']:02d} "
              f"\"{ch['title']}\" ({len(outliers)} outliers)...", flush=True)

        t0 = time.time()
        raw = call_llm(user_prompt, system=system_prompt)
        elapsed = time.time() - t0

        if raw is None:
            print(f"    SKIP ({elapsed:.1f}s)")
            continue

        parsed = parse_json_fence(raw)
        if parsed is None:
            # One retry.
            raw = call_llm(user_prompt, system=system_prompt)
            if raw:
                parsed = parse_json_fence(raw)
            if parsed is None:
                print(f"    JSON parse failed ({elapsed:.1f}s)")
                continue

        assessment = parsed.get("voice_assessment", "?")
        n_flags = len(parsed.get("flagged_passages", []))
        confidence = parsed.get("confidence", "?")
        print(f"    {assessment} (confidence: {confidence}), "
              f"{n_flags} flagged ({elapsed:.1f}s)")

        # A3 (S1): anchor each flagged passage to its source span (in place) so
        # the per-chapter artifact reduces to a release-safe SpanRef.
        _anchor_flagged_passages(parsed, text, mid, ch_id)

        # Store flagged passages in episode store.
        for flag in parsed.get("flagged_passages", []):
            passage = flag.get("passage", "")
            store.add_flag(
                mid, ch_id, passage,
                flag_reason=flag.get("concern", ""),
                features={"outliers": outliers[:5],
                           "severity": flag.get("severity", "minor")},
                pov_character=ch.get("title", "").split("~")[-1].strip() if "~" in ch.get("title", "") else None,
                passage_location=flag.get("location"),
            )
            total_flags += 1

        # Save per-chapter analysis.
        per_ch_dir = voice_dir(mid) / "per_chapter"
        per_ch_dir.mkdir(exist_ok=True)
        (per_ch_dir / f"chapter_{ch['index']:02d}.json").write_text(
            json.dumps({"features": features, "outliers": outliers,
                         "llm_analysis": parsed},
                       indent=2, ensure_ascii=False))

        per_chapter_results.append(parsed)

    # Summary.
    print(f"\n  Analyzed {len(valid_chapters)} chapters")
    print(f"  Flagged passages: {total_flags}")
    print(f"  Pending review: {store.count(mid)} episodes")

    # Compile and save voice profile.
    profile = _compile_profile(mid, per_chapter_results, baseline, delta_results,
                               feature_vectors)
    (voice_dir(mid) / "voice_profile.json").write_text(
        json.dumps(profile, indent=2, ensure_ascii=False))

    md = _render_profile(profile)
    (voice_dir(mid) / "voice_profile.md").write_text(md)
    print(f"  Written: {voice_dir(mid) / 'voice_profile.md'}")

    store.close()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    post_as_webhook = (lambda *a, **k: None)  # messaging stripped in the public build
    post_as_webhook("Voice Clerk",
         f"**Voice profiling complete** for `{mid}`: "
         f"{len(valid_chapters)} chapters analyzed, {total_flags} flagged passages")

    print("\nDone.")
    return 0


def _anchor_flagged_passages(parsed: dict, text: str, mid: str, ch_id: str) -> dict:
    """A3 (S1) route-through-grounding for the voice clerk's bare ``passage`` field.

    Each ``flagged_passages[]`` item carries a verbatim quote with no offsets;
    align it against the full chapter ``text`` and stamp an ``anchor``
    (offsets + the fail-closed per-chapter ``source_id``) plus a
    ``grounding_status`` in place. The per-chapter JSON artifact then reduces to a
    release-safe SpanRef (offsets + source_id, no text) instead of dropping the
    citation; a miss leaves ``anchor=None`` (the passage isn't in the source).
    Mutates and returns ``parsed`` (so a caller can chain); a no-op when there are
    no flags."""
    source_id = chapter_source_id(text, mid)  # hashes the FULL chapter (== ingest sidecar)
    for flag in parsed.get("flagged_passages", []):
        passage = flag.get("passage", "")
        if passage:
            flag["anchor"], flag["grounding_status"] = anchor_for_quote(
                passage, text, chapter_id=ch_id, source_id=source_id)
    return parsed


def _compile_profile(mid: str, results: list[dict],
                     baseline: dict, deltas: list[dict],
                     feature_vectors: list[dict] | None = None) -> dict:
    assessments = [r.get("voice_assessment", "?") for r in results]
    observations = []
    for r in results:
        observations.extend(r.get("voice_observations", []))
    return {
        "manuscript_id": mid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "version": VERSION,
        "chapters_analyzed": len(results),
        "assessment_distribution": {
            v: assessments.count(v) for v in set(assessments)},
        "narration": aggregate_narration(feature_vectors or []),
        "voice_observations": observations[:50],
        "rolling_delta_summary": {
            "mean": round(sum(d["delta"] for d in deltas) / max(len(deltas), 1), 4) if deltas else None,
            "max": max((d["delta"] for d in deltas), default=None),
            "max_chapter": next((d["chapter_id"] for d in deltas
                                 if d["delta"] == max((d2["delta"] for d2 in deltas), default=0)), None) if deltas else None,
        },
        "dspy_status": dspy_optimizers.is_available(),
    }


def _render_profile(profile: dict) -> str:
    lines = [
        f"# Voice Profile — {profile.get('manuscript_id', '?')}",
        f"Generated {profile.get('generated', '?')} | "
        f"{profile.get('chapters_analyzed', '?')} chapters | "
        f"Voice Clerk v{VERSION}",
        "",
        "## Assessment Distribution",
        "",
    ]
    for verdict, count in sorted(profile.get("assessment_distribution", {}).items()):
        lines.append(f"- **{verdict}:** {count} chapters")
    lines.append("")

    # Deterministic narration person — grounds the POV reading so the
    # brief can't mislabel a first-person work as third (or vice versa).
    narr = profile.get("narration") or {}
    if narr.get("dominant", "unknown") != "unknown":
        label = {"first": "first-person", "third": "third-person",
                 "mixed": "mixed / indeterminate"}.get(narr["dominant"], narr["dominant"])
        n_dom = narr.get("distribution", {}).get(narr["dominant"], 0)
        lines.append("## Narration (deterministic — grounds the POV reading)")
        lines.append(f"- Dominant narration: **{label}** "
                     f"({n_dom}/{narr.get('chapters', 0)} chapters by pronoun ratio)")
        if narr.get("shifts"):
            lines.append("- ⚠️ Narration PERSON shifts across chapters — expect multiple "
                         "narrators / a framed structure; assess each narrator on its own "
                         "terms (cross-check the narrative-structure seam).")
        lines.append("")

    delta = profile.get("rolling_delta_summary", {})
    if delta.get("mean") is not None:
        lines.append("## Rolling Stylometry")
        lines.append(f"- Mean Delta: {delta['mean']}")
        lines.append(f"- Max Delta: {delta.get('max')} ({delta.get('max_chapter')})")
        lines.append("")

    obs = profile.get("voice_observations", [])
    if obs:
        lines.append(f"## Voice Observations ({len(obs)})")
        lines.append("")
        for o in obs[:30]:
            lines.append(f"- **{o.get('dimension', '?')}:** "
                         f"{o.get('observation', '')} "
                         f"[{o.get('comparison_to_baseline', '?')}]")
        lines.append("")

    dspy_status = profile.get("dspy_status", {})
    lines.append("## DSPy Status")
    lines.append(f"- dspy: {'available' if dspy_status.get('dspy') else 'unavailable'}")
    lines.append(f"- GEPA: {'available' if dspy_status.get('gepa') else 'unavailable'}")
    lines.append(f"- InferRules: {'available' if dspy_status.get('infer_rules') else 'unavailable'}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI: review
# ---------------------------------------------------------------------------

def cmd_review(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    store = get_episode_store(mid)

    if args.generate:
        pending = store.pending_review(mid)
        if not pending:
            print("No passages pending review.")
            return 0
        template = {
            "_instructions": (
                "Fill in 'verdict' for each item: 'sounds_right', 'sounds_wrong', "
                "or 'intentional_shift'. 'comment' is optional. Then run: "
                f"python3 voice_clerk.py review {mid} --apply <this_file>"
            ),
            "manuscript_id": mid,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "items": [
                {
                    "episode_id": ep["id"],
                    "chapter": ep["chapter"],
                    "passage": ep["passage"][:300],
                    "flag_reason": ep["flag_reason"],
                    "pov_character": ep["pov_character"],
                    "verdict": "",
                    "comment": "",
                }
                for ep in pending
            ],
        }
        out_path = voice_dir(mid) / "review_pending.json"
        out_path.write_text(json.dumps(template, indent=2, ensure_ascii=False))
        print(f"Generated review template: {out_path}")
        print(f"  {len(pending)} passages to review")
        return 0

    if args.apply:
        apply_path = Path(args.apply)
        if not apply_path.exists():
            sys.exit(f"File not found: {apply_path}")
        template = json.loads(apply_path.read_text())
        applied = 0
        for item in template.get("items", []):
            verdict = item.get("verdict", "").strip()
            if not verdict:
                continue
            store.record_verdict(
                item["episode_id"], verdict, item.get("comment"))
            applied += 1
        print(f"Applied {applied} verdicts")
        print(f"  Total reviewed: {len(store.reviewed(mid))}")
        print(f"  Still pending: {len(store.pending_review(mid))}")
        store.close()
        return 0

    # One-off verdicts.
    for verdict_type in ("sounds_right", "sounds_wrong", "intentional_shift"):
        ep_id = getattr(args, verdict_type, None)
        if ep_id:
            store.record_verdict(int(ep_id), verdict_type,
                                 getattr(args, "note", None))
            print(f"Recorded: episode {ep_id} → {verdict_type}")
            store.close()
            return 0

    print("Specify --generate, --apply, or a verdict flag.")
    return 1


# ---------------------------------------------------------------------------
# CLI: distill, evolve
# ---------------------------------------------------------------------------

def cmd_distill(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    store = get_episode_store(mid)
    reviewed = store.reviewed(mid)
    print(f"Distilling principles from {len(reviewed)} reviewed episodes...")

    # NOTE (T-4.4.19, 2026-05-04): legacy `deepseek-chat` alias preserves
    # V4 Flash non-thinking semantics post-2026-04-24 launch. Kept on the
    # alias here because (a) DSPy compilations were optimized against this
    # model name and migrating could invalidate them, (b) LiteLLM thinking-
    # mode passthrough is version-uncertain. Migrate to explicit
    # `deepseek/deepseek-v4-flash` after testing the next optimizer run.
    result = dspy_optimizers.distill_principles(
        reviewed,
        model_name=f"deepseek/deepseek-chat",
        api_key=MODEL_BACKENDS["deepseek"].get("api_key"),
    )

    if result["status"] == "unavailable":
        print(f"  {result['error']}")
        return 1
    if result["status"] == "error":
        print(f"  Error: {result['error']}")
        return 1

    principles = result.get("principles", [])
    print(f"  Distilled {len(principles)} principles")
    for p in principles:
        print(f"    - {p[:100]}")

    (voice_dir(mid) / "principles.json").write_text(
        json.dumps({"principles": principles,
                     "distilled_from": len(reviewed),
                     "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                   indent=2))
    store.close()
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    store = get_episode_store(mid)
    reviewed = store.reviewed(mid)
    current_prompt = load_voice_prompt(mid)
    print(f"Evolving voice prompt from {len(reviewed)} reviewed episodes...")

    result = dspy_optimizers.evolve_voice_prompt(
        reviewed, current_prompt,
        model_name=f"deepseek/deepseek-chat",
        api_key=MODEL_BACKENDS["deepseek"].get("api_key"),
    )

    if result["status"] == "unavailable":
        print(f"  {result['error']}")
        return 1
    if result["status"] == "error":
        print(f"  Error: {result['error']}")
        return 1

    evolved = result.get("evolved_prompt", current_prompt)
    score = result.get("score", 0)
    print(f"  Score: {score:.1%}")
    print(f"  Evolved prompt ({len(evolved)} chars)")

    # Save evolved prompt.
    (voice_dir(mid) / "voice_prompt.txt").write_text(evolved)

    # Save generation history.
    gen_dir = voice_dir(mid) / "gepa_generations"
    gen_dir.mkdir(exist_ok=True)
    gen_num = len(list(gen_dir.glob("gen_*.json"))) + 1
    (gen_dir / f"gen_{gen_num:03d}.json").write_text(
        json.dumps(result, indent=2))

    store.close()
    print(f"  Saved as generation {gen_num}")
    return 0


# ---------------------------------------------------------------------------
# CLI: show, context, stats
# ---------------------------------------------------------------------------

def cmd_show(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    profile_path = voice_dir(mid) / "voice_profile.json"
    if not profile_path.exists():
        print("No voice profile found. Run `listen` first.")
        return 1
    profile = json.loads(profile_path.read_text())
    print(f"=== Voice Profile: {mid} ===")
    print(f"Chapters: {profile.get('chapters_analyzed', '?')}")
    for verdict, count in sorted(profile.get("assessment_distribution", {}).items()):
        print(f"  {verdict}: {count}")
    delta = profile.get("rolling_delta_summary", {})
    if delta.get("mean"):
        print(f"Rolling Delta: mean={delta['mean']}, max={delta.get('max')} ({delta.get('max_chapter')})")
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    parts = []

    # Voice prompt.
    vp = load_voice_prompt(mid)
    if vp and "initial voice description" not in vp.lower():
        parts.append(f"Voice: {vp[:300]}")

    # Principles.
    principles = load_principles(mid)
    if principles:
        parts.append("Voice principles: " + "; ".join(principles[:5]))

    # Episode-based calibration.
    store = get_episode_store(mid)
    fewshot = store.fewshot_context(mid, limit=5)
    if fewshot:
        parts.append(fewshot)
    store.close()

    result = " ".join(parts)
    print(result[:2000] if result else "(no voice context available — run listen first)")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    mid = args.manuscript_id
    store = get_episode_store(mid)
    total = store.count(mid)
    pending = len(store.pending_review(mid))
    reviewed = len(store.reviewed(mid))
    print(f"=== Voice Clerk Stats: {mid} ===")
    print(f"Total episodes: {total}")
    print(f"  Pending review: {pending}")
    print(f"  Reviewed: {reviewed}")
    if reviewed > 0:
        sr = store.count(mid, "sounds_right")
        sw = store.count(mid, "sounds_wrong")
        ish = store.count(mid, "intentional_shift")
        print(f"    sounds_right: {sr}")
        print(f"    sounds_wrong: {sw}")
        print(f"    intentional_shift: {ish}")
    dspy_status = dspy_optimizers.is_available()
    print(f"\nDSPy: {'available' if dspy_status['dspy'] else 'unavailable'}")
    print(f"GEPA: {'available' if dspy_status['gepa'] else 'unavailable'}")
    print(f"InferRules: {'available' if dspy_status['infer_rules'] else 'unavailable'}")
    store.close()
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="voice_clerk",
        description="Voice Clerk — authorial voice learning system (Matrix #64).")
    sub = ap.add_subparsers(dest="command", required=True)

    p_listen = sub.add_parser("listen",
                              help="Analyze manuscript voice (features + LLM).")
    p_listen.add_argument("manuscript_id")
    p_listen.add_argument("--chapters", help="Comma-separated chapter indices or ranges.")
    p_listen.add_argument("--model", default="deepseek",
                          choices=list(MODEL_BACKENDS.keys()))
    add_dsc_cli_args(p_listen, default_scale=0.5)
    p_listen.set_defaults(func=cmd_listen)

    p_show = sub.add_parser("show", help="Display voice profile summary.")
    p_show.add_argument("manuscript_id")
    p_show.set_defaults(func=cmd_show)

    p_review = sub.add_parser("review",
                              help="Review flagged passages.")
    p_review.add_argument("manuscript_id")
    p_review.add_argument("--generate", action="store_true",
                          help="Generate review template for pending passages.")
    p_review.add_argument("--apply", help="Apply verdicts from template file.")
    p_review.add_argument("--sounds-right", dest="sounds_right",
                          help="Mark episode ID as sounds_right.")
    p_review.add_argument("--sounds-wrong", dest="sounds_wrong",
                          help="Mark episode ID as sounds_wrong.")
    p_review.add_argument("--intentional-shift", dest="intentional_shift",
                          help="Mark episode ID as intentional_shift.")
    p_review.add_argument("--note", help="Optional comment.")
    p_review.set_defaults(func=cmd_review)

    p_distill = sub.add_parser("distill",
                               help="Distill principles from reviewed episodes (Layer B).")
    p_distill.add_argument("manuscript_id")
    p_distill.set_defaults(func=cmd_distill)

    p_evolve = sub.add_parser("evolve",
                              help="Evolve voice prompt via GEPA (Layer C).")
    p_evolve.add_argument("manuscript_id")
    p_evolve.set_defaults(func=cmd_evolve)

    p_ctx = sub.add_parser("context",
                           help="Generate voice context for Editorial Clerk.")
    p_ctx.add_argument("manuscript_id")
    p_ctx.set_defaults(func=cmd_context)

    p_stats = sub.add_parser("stats",
                             help="Show episode and DSPy status.")
    p_stats.add_argument("manuscript_id")
    p_stats.set_defaults(func=cmd_stats)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
