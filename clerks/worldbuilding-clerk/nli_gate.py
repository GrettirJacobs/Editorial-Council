"""NLI hallucination gate (T-4.2.9.B Fork 3) — post-build faithfulness audit.

For each accumulated entity that carries a Fork-1 source_span, ask an LLM
judge whether the source text entails the synthesized claim. Verdicts are
written to a faithfulness report; entities are flagged but NOT removed
(soft gate per `feedback_codebase_should_catch_ingest_anomalies.md` —
this is an audit, not an ingest boundary).

Backend: DeepSeek V4 Flash via shared/llm_backends.call_llm. Per
T-4.2.9.B Fork 3 design (community research finding 2026-05-05): for
end-of-build batch gates with low frequency, LLM-as-judge is field
practice; local NLI (HHEM/MiniCheck) is for hot-path/high-QPS use.

Pipeline:
  iterate accumulated → build (premise, claim) per entity →
  classify_triple → aggregate report → write nli_report.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence  # noqa: E402

NLI_SYSTEM_PROMPT = """\
You are an NLI grading model for a fiction-manuscript worldbuilding
extractor. Given a verbatim source span from the manuscript (PREMISE) and
a synthesized worldbuilding claim about an extracted entity (CLAIM),
decide whether the premise supports the claim.

Verdicts:
- "entailment": the premise explicitly or strongly implicitly supports
  every fact in the claim. The claim does not assert anything beyond
  what the premise can ground.
- "contradiction": the premise asserts something that conflicts with at
  least one fact in the claim (different name, wrong number, opposite
  role, mismatched type, etc.).
- "neutral": the premise neither supports nor contradicts the specific
  facts asserted in the claim — the topic is mentioned but the claim's
  details aren't grounded in the premise.

Be strict. A claim like "Council of Twelve, subtype=council" is
"entailment" only if the premise both names the Council of Twelve AND
makes clear it is a council (or the claim's subtype is the obvious
default). If the premise just says "the Council met" you should grade
"neutral" because the count "Twelve" is not in the premise.

Return a JSON object inside a ```json fence:
{
  "verdict": "entailment" | "contradiction" | "neutral",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}
"""


def entity_to_claim(entity: dict) -> str:
    """Synthesize a one-line claim about an entity for NLI grading."""
    parts: list[str] = []
    etype = entity.get("type", "?")
    name = entity.get("name", "?")
    subtype = entity.get("subtype")
    desc = entity.get("description", "")
    if subtype:
        parts.append(f"{etype}({subtype}): {name}")
    else:
        parts.append(f"{etype}: {name}")
    if desc:
        # Cap so the claim doesn't dominate the premise's information budget
        parts.append(f"— {desc[:300]}")
    # Specific scalar fields that are easy targets for hallucination
    for k in ("office_of", "domain", "statement", "when_relative", "owned_by"):
        v = entity.get(k)
        if v:
            parts.append(f"[{k}={v}]")
    return " ".join(parts)


def classify_triple(premise: str, claim: str,
                    timeout: int = 120) -> dict:
    """Call the LLM judge once. Returns a verdict dict.

    On call failure or unparseable output, returns a verdict dict with
    verdict="error" and a `reason` describing what failed. Caller
    aggregates these as "judge errored" rows in the report.
    """
    user_prompt = (
        f"PREMISE (verbatim source span):\n{premise.strip()}\n\n"
        f"CLAIM (synthesized worldbuilding claim):\n{claim.strip()}\n\n"
        "Grade the relationship per the system rubric. Output JSON only."
    )
    raw = call_llm(user_prompt, system=NLI_SYSTEM_PROMPT)
    if not raw:
        return {"verdict": "error", "confidence": 0.0,
                "reason": "judge_no_response"}
    parsed = parse_json_fence(raw)
    if not parsed or "verdict" not in parsed:
        return {"verdict": "error", "confidence": 0.0,
                "reason": f"unparseable_judge_output: {raw[:200]!r}"}
    v = (parsed.get("verdict") or "").strip().lower()
    if v not in {"entailment", "contradiction", "neutral"}:
        return {"verdict": "error", "confidence": 0.0,
                "reason": f"unrecognized_verdict: {v!r}"}
    try:
        conf = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    return {"verdict": v,
            "confidence": max(0.0, min(1.0, conf)),
            "reason": (parsed.get("reason") or "")[:300]}


def audit_accumulated(accumulated: dict, manuscripts_root: Path, mid: str,
                      *, max_entities: int | None = None,
                      progress_every: int = 25,
                      ) -> dict:
    """Run the NLI gate over every entity that carries a source_span.

    For each (entity, span) pair, fetches the verbatim premise from disk
    when the span has a char_interval (faithful to the live source) and
    falls back to the recorded extraction_text otherwise. Premise is
    truncated to 800 chars (judge context budget) — Fork-1 spans are
    typically ≤200 chars so truncation rarely fires.
    """
    chapter_text_cache: dict[str, str] = {}

    def _premise_for(span: dict) -> str:
        """Resolve a Fork-1 source_span to verbatim source text."""
        ch_idx = span.get("chapter")
        ci = span.get("char_interval") or {}
        ext_text = (span.get("extraction_text") or "").strip()
        if ch_idx is None:
            return ext_text
        # Find the chapter slug → text path. Use a small cache to avoid
        # re-reading text.txt for every entity in the same chapter.
        slug = chapter_text_cache.get(f"_slug_{ch_idx}")
        if slug is None:
            manifest_path = manuscripts_root / mid / "manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text())
            except (OSError, json.JSONDecodeError):
                return ext_text
            for c in manifest.get("chapters", []):
                if c.get("index") == ch_idx:
                    slug = c.get("slug", "")
                    break
            slug = slug or ""
            chapter_text_cache[f"_slug_{ch_idx}"] = slug
        if not slug:
            return ext_text
        cache_key = f"text_{ch_idx}"
        text = chapter_text_cache.get(cache_key)
        if text is None:
            tpath = manuscripts_root / mid / "chapters" / slug / "text.txt"
            try:
                text = tpath.read_text(encoding="utf-8")
            except OSError:
                text = ""
            chapter_text_cache[cache_key] = text
        if not text:
            return ext_text
        start = ci.get("start")
        end = ci.get("end")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            return text[start:end]
        return ext_text

    targets: list[tuple[dict, dict]] = []
    for uid, e in accumulated.items():
        spans = e.get("source_spans") or []
        if not spans:
            continue
        for sp in spans:
            targets.append((e, sp))

    if max_entities is not None:
        targets = targets[:max_entities]

    print(f"  NLI gate: {len(targets)} (entity, span) targets to audit "
          f"(skipped {sum(1 for _ in accumulated.values() if not _.get('source_spans'))} "
          f"with no source_spans)", file=sys.stderr)

    rows: list[dict] = []
    tally = {"entailment": 0, "contradiction": 0, "neutral": 0, "error": 0}
    t0 = time.time()
    for i, (entity, span) in enumerate(targets):
        premise = _premise_for(span)[:800]
        if not premise:
            tally["error"] += 1
            rows.append({
                "uid": entity.get("uid"),
                "name": entity.get("name"),
                "type": entity.get("type"),
                "chapter": span.get("chapter"),
                "verdict": "error",
                "confidence": 0.0,
                "reason": "empty_premise",
            })
            continue
        claim = entity_to_claim(entity)
        verdict = classify_triple(premise, claim)
        v = verdict["verdict"]
        tally[v] = tally.get(v, 0) + 1
        rows.append({
            "uid": entity.get("uid"),
            "name": entity.get("name"),
            "type": entity.get("type"),
            "chapter": span.get("chapter"),
            "alignment_status": span.get("alignment_status"),
            "premise": premise,
            "claim": claim,
            **verdict,
        })
        if (i + 1) % progress_every == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            print(f"    [{i+1}/{len(targets)}] {rate:.1f}/s tally={tally}",
                  file=sys.stderr)

    elapsed = time.time() - t0
    flagged = [r for r in rows
               if r["verdict"] == "contradiction"
               or (r["verdict"] == "neutral" and r["confidence"] >= 0.7)]
    return {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z",
                                     time.localtime(t0)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(elapsed, 1),
        "n_audited": len(rows),
        "tally": tally,
        "n_flagged": len(flagged),
        "flagged_uids": [r["uid"] for r in flagged],
        "rows": rows,
    }


def write_report(report: dict, out_dir: Path) -> Path:
    """Write the report to <out_dir>/nli_report.json (overwrites)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nli_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return out_path
