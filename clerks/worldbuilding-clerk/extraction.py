"""World element extraction — per-chapter LangExtract Pass-1 pipeline + Pass-2 relationships.

Pass 1 uses LangExtract (Apache 2.0, Google) for char-span source-grounding
(T-4.2.9.B Fork 1). Each extracted entity carries a verbatim source span
(`char_interval`) and an `alignment_status` grade — the faithfulness audit
trail that addresses F25/F27/F34 diagnostic-vs-artifact lessons.

Pass 2 (relationships) keeps the legacy call_llm path; relationship extraction
is constrained-vocabulary classification, not span-grounded extraction.

Does NOT duplicate what the Continuity Clerk extracts (individual character
traits, scene events).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import (  # noqa: E402
    call_llm, parse_json_fence, get_backend, MODEL_BACKENDS,
)
from schema import (RELATIONSHIP_TYPES,  # noqa: E402
                    coerce_concept_subtype, coerce_office_subtype,
                    coerce_faction_subtype, coerce_item_subtype,
                    coerce_narrative_status, coerce_reveal_kind)
import provenance  # noqa: E402 — A3 clean-room: stamp source_id on extractions

import langextract as lx  # noqa: E402
from langextract import data as lx_data, factory as lx_factory  # noqa: E402

SYSTEM_PROMPT = """\
Extract STRUCTURAL worldbuilding elements from this fiction text — the \
systems, rules, and deep structures that govern the fictional world. Skip \
individual character traits and scene-level events (the Continuity Clerk \
handles those).

Use one of these extraction_class values:
- political_structure: a COLLECTIVE (kingdom, council, guild, family, \
religion, military, school, tribe, government, organization).
- office: a ROLE, SEAT, POSITION, TITLE, or FORMAL STATUS held by an \
individual within a collective. Record the collective in attributes.office_of.
- cultural_system: a custom, value, or kinship pattern tied to a culture \
(record culture in attributes.culture).
- world_rule: a constraint or law of the world (magic, social, physical, \
political, economic, religious). Record domain in attributes.
- world_history: a backstory event predating this chapter's action.
- economic_structure: trade, currency, taxation, resource flow.
- geographic_relationship: between two locations; relationship is one of \
distance | contains | borders | route. Record attributes.from and \
attributes.to.
- language: an ACTUAL LANGUAGE (Welsh, English, sign language, Morse \
code). Not supernatural/technological communication.
- concept: an ABSTRACT pattern not covered above — magic system, technology, \
religion-as-belief-system, custom, law, economy, species. Not a named \
person; not a specific physical object.
- item: a SPECIFIC countable physical object or named artifact with plot \
weight (transcript, briefcase, regalia). Not casually mentioned mundane \
objects.
- rule_violation: a stated or implicit rule being broken.

Boundary tests:
- A faction is a *group acting as a unit*; an office is *one person's role* \
inside that group. "Council of Twelve" is a political_structure; "Westmark \
Seat" is an office whose office_of = "Council of Twelve".
- A concept is an *abstract pattern* ("Talk Radio", "covert operations as a \
class"); an item is *a thing you can point at* ("the transcript", "the \
briefcase").

For each extraction:
- extraction_text MUST be a verbatim substring of the source. Never a list, \
dict, summary, or paraphrase — only a string copied from the source.
- attributes is a flat JSON object whose values are strings (or, for \
speakers/participants/possible_explanations, a list of strings).
- Tag attributes.source_type as "explicit" (stated), "implicit" \
(consistently obeyed but never stated), or "uncertain" (suggested).

Empty output is fine — not every chapter reveals new world structure. Keep \
descriptions concise (1-2 sentences).
"""


# Maps LangExtract extraction_class (singular) → legacy 11-category dict keys
# (plural) consumed by extraction_to_entities(). New classes can be added here
# without touching the converter.
_LX_CATEGORY_MAP: dict[str, str] = {
    "political_structure": "political_structures",
    "office": "offices",
    "cultural_system": "cultural_systems",
    "world_rule": "world_rules",
    "world_history": "world_history",
    "economic_structure": "economic_structures",
    "geographic_relationship": "geographic_relationships",
    "language": "languages",
    "concept": "concepts",
    "item": "items",
    "rule_violation": "rule_violations_observed",
}

_ALL_CATEGORIES: list[str] = list(_LX_CATEGORY_MAP.values()) + [
    # Backwards-compat key: older LLMs occasionally emitted this; kept so cached
    # JSONs from before T-4.2.9.B still round-trip through extraction_to_entities.
    "languages_communication",
]


def _make_langextract_examples() -> list:
    """Few-shot examples spanning all 11 extraction classes.

    Two short, dense passages chosen to show class boundaries (Concept vs Item;
    political_structure vs office) and verbatim extraction_text discipline.
    """
    ex1_text = (
        "The Council of Twelve had ruled Vargard for three centuries. "
        "Each Patriarch held the Westmark Seat by hereditary right. "
        "Magic users were forbidden from holding office. "
        "The Patriarchs spoke Old Vargic in council, though common folk "
        "used Trade Tongue. The Bloodstone of Westmark was the Seat's "
        "regalia."
    )
    ex1 = lx_data.ExampleData(
        text=ex1_text,
        extractions=[
            lx_data.Extraction(
                extraction_class="political_structure",
                extraction_text="Council of Twelve",
                attributes={"subtype": "council",
                            "description": "Ruling body of Vargard for three centuries",
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="office",
                extraction_text="Westmark Seat",
                attributes={"subtype": "hereditary_position",
                            "description": "Seat held by a Patriarch by hereditary right",
                            "office_of": "Council of Twelve",
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="world_rule",
                extraction_text="Magic users were forbidden from holding office",
                attributes={"domain": "political",
                            "statement": "Magic users may not hold office",
                            "evidence": "Magic users were forbidden from holding office",
                            "source_type": "explicit",
                            "confidence": "established"},
            ),
            lx_data.Extraction(
                extraction_class="language",
                extraction_text="Old Vargic",
                attributes={"speakers": ["Patriarchs"],
                            "features": "Council formal language",
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="language",
                extraction_text="Trade Tongue",
                attributes={"speakers": ["common folk"],
                            "features": "Vernacular",
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="item",
                extraction_text="Bloodstone of Westmark",
                attributes={"subtype": "artifact",
                            "description": "Regalia of the Westmark Seat",
                            "owned_by": "Westmark Seat",
                            "source_type": "explicit"},
            ),
        ],
    )

    ex2_text = (
        "Long before the founding, the Sundering had cracked the eastern "
        "coast. The Saltwise people still observed mourning rites for the "
        "drowned cities. Salt-tax flowed from Marrowport to Highgate by "
        "river barge — a three-day journey. Highgate sat within the "
        "Saltwise homeland. When the Patriarch was found bearing magic, "
        "the rule forbidding magic-users from office had been broken. "
        "Tidewalking was widely believed to be impossible, but rumor "
        "claimed the Saltwise had once practiced it."
    )
    ex2 = lx_data.ExampleData(
        text=ex2_text,
        extractions=[
            lx_data.Extraction(
                extraction_class="world_history",
                extraction_text="the Sundering had cracked the eastern coast",
                attributes={"event": "The Sundering",
                            "when_relative": "long before the founding",
                            "significance": "Drowned eastern cities; ongoing mourning rites",
                            "source_type": "explicit",
                            "narrative_status": "off_page_canonical"},
            ),
            lx_data.Extraction(
                extraction_class="cultural_system",
                extraction_text="The Saltwise people still observed mourning rites for the drowned cities",
                attributes={"culture": "Saltwise",
                            "element_type": "mourning rite",
                            "description": "Ongoing rites for cities lost in the Sundering",
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="economic_structure",
                extraction_text="Salt-tax flowed from Marrowport to Highgate by river barge",
                attributes={"element": "salt-tax",
                            "description": "Tax flow Marrowport→Highgate via barge",
                            "participants": ["Marrowport", "Highgate"],
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="geographic_relationship",
                extraction_text="Highgate sat within the Saltwise homeland",
                attributes={"from": "Highgate",
                            "to": "Saltwise homeland",
                            "relationship": "contains",
                            "detail": "Highgate within Saltwise territory",
                            "source_type": "explicit"},
            ),
            lx_data.Extraction(
                extraction_class="rule_violation",
                extraction_text="the rule forbidding magic-users from office had been broken",
                attributes={"rule_statement": "Magic users may not hold office",
                            "violation": "Patriarch found bearing magic",
                            "possible_explanations": ["Concealment", "Late-onset awakening"]},
            ),
            lx_data.Extraction(
                extraction_class="concept",
                extraction_text="Tidewalking",
                attributes={"name": "Tidewalking",
                            "subtype": "magic_system",
                            "description": "Practice widely believed impossible; rumored Saltwise origin",
                            "source_type": "uncertain"},
            ),
        ],
    )
    return [ex1, ex2]


def _build_langextract_config(backend_key: str):
    """Build a langextract ModelConfig for the active openai-compat backend.

    Reuses MODEL_BACKENDS shared config (model_id, base_url, api_key) so
    LangExtract dispatches to the same provider as call_llm().
    """
    cfg = MODEL_BACKENDS.get(backend_key)
    if not cfg or cfg.get("type") != "openai":
        raise RuntimeError(
            f"backend '{backend_key}' is not OpenAI-compatible; "
            f"LangExtract Pass-1 requires deepseek/minimax/openai. "
            f"Set CLERK_BACKEND or pass --backend.")
    api_key = cfg.get("api_key", "")
    if not api_key:
        raise RuntimeError(f"no api_key on backend '{backend_key}'")
    return lx_factory.ModelConfig(
        model_id=cfg["model_id"],
        provider="OpenAILanguageModel",
        provider_kwargs={
            "api_key": api_key,
            "base_url": cfg["base_url"],
        },
    )


def _serialize_char_interval(ci) -> dict | None:
    """LangExtract CharInterval → JSON-safe dict, or None."""
    if ci is None:
        return None
    start = getattr(ci, "start_pos", None)
    end = getattr(ci, "end_pos", None)
    if start is None or end is None:
        return None
    return {"start": int(start), "end": int(end)}


def _langextract_to_categories(annotated_doc, source_id=None) -> dict[str, list[dict]]:
    """Convert a LangExtract AnnotatedDocument into the legacy 11-category dict.

    Each category item dict contains:
      - the legacy attribute fields (entity, subtype, description, ...) drawn
        from `attributes`;
      - `extraction_text`: verbatim source substring (for audit);
      - `char_interval`: {start, end} into the source text (for audit);
      - `alignment_status`: MATCH_EXACT | MATCH_FUZZY | MATCH_LESSER | None;
      - `source_id` (A3 clean-room, S1): the chapter's fail-closed provenance id,
        so `char_interval + source_id` is a release-safe SpanRef once the verbatim
        `extraction_text` is dropped for a public build.
    """
    categories: dict[str, list[dict]] = {cat: [] for cat in _ALL_CATEGORIES}
    extractions = getattr(annotated_doc, "extractions", []) or []
    for e in extractions:
        cat = _LX_CATEGORY_MAP.get(e.extraction_class)
        if cat is None:
            continue
        attrs = dict(e.attributes or {})
        # Inject the source-grounding fields into each item dict so the audit
        # trail propagates through extraction_to_entities() and downstream.
        attrs["extraction_text"] = e.extraction_text
        attrs["char_interval"] = _serialize_char_interval(
            getattr(e, "char_interval", None))
        align = getattr(e, "alignment_status", None)
        attrs["alignment_status"] = (
            align.value if hasattr(align, "value") else
            (align.name if hasattr(align, "name") else
             (str(align) if align is not None else None))
        )
        if source_id is not None:
            attrs["source_id"] = source_id
        categories[cat].append(attrs)
    return categories


def extract_chapter(mid: str, chapter: dict, manuscripts_root: Path,
                    continuity: dict, world_context: str) -> dict | None:
    """Extract world elements from one chapter via LangExtract Pass-1.

    Returns the legacy 11-category dict augmented with char-span audit fields.
    `extraction_to_entities()` consumes the dict shape unchanged; the audit
    fields propagate through into entity records when present.
    """
    ch_idx = chapter["index"]
    slug = chapter["slug"]
    text_path = manuscripts_root / mid / "chapters" / slug / "text.txt"

    if not text_path.exists():
        return None
    chapter_text = text_path.read_text(encoding="utf-8")
    if not chapter_text.strip():
        return None

    backend_key = get_backend()
    try:
        lx_cfg = _build_langextract_config(backend_key)
    except RuntimeError as e:
        print(f"  [ch {ch_idx}] LangExtract config error: {e}", file=sys.stderr)
        return None

    # LangExtract handles its own chunking via max_char_buffer; no truncation.
    # Prior world context is passed as additional_context so it's appended to
    # the prompt without polluting the per-extraction examples.
    additional_ctx = (
        f"PRIOR WORLD MODEL (what has been established so far):\n{world_context}"
        if world_context else None
    )

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            result = lx.extract(
                text_or_documents=chapter_text,
                prompt_description=SYSTEM_PROMPT,
                examples=_make_langextract_examples(),
                config=lx_cfg,
                use_schema_constraints=False,  # Gemini-only; non-Gemini falls back to JSON-mode
                fence_output=True,
                max_char_buffer=int(os.environ.get("WB_LX_CHUNK", "8000")),
                max_workers=int(os.environ.get("WB_LX_WORKERS", "4")),
                additional_context=additional_ctx,
                show_progress=False,
                temperature=0.0,
            )
            if isinstance(result, list):
                result = result[0] if result else None
            if result is None:
                time.sleep(2 * (attempt + 1))
                continue

            categories = _langextract_to_categories(
                result, provenance.source_id_for(chapter_text, mid))
            return {
                "chapter_index": ch_idx,
                "chapter_title": chapter.get("title", slug),
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "agent": backend_key,
                "extraction_engine": "langextract",
                **categories,
            }
        except Exception as e:  # langextract may raise provider errors; retry
            last_err = e
            time.sleep(2 * (attempt + 1))

    print(f"  [ch {ch_idx}] LangExtract failed after 3 attempts: {last_err}",
          file=sys.stderr)
    return None


_SLUG_MAX = 96  # cap so f"{prefix}_{slug}.md" stays well under the 255-byte filename limit


def _slugify(name: str) -> str:
    """Convert a name to a slug for use as a UID.

    Long names are truncated to a filesystem-safe length with a short stable
    hash suffix for uniqueness. An extracted entity name can be a mis-extracted
    run-on sentence (: a ~280-char 'Faction' name overflowed the 255-byte
    filename limit → OSError 36 crashed the whole worldbuilding stage at the
    wiki-write step). Names under the cap are unaffected — byte-identical slug —
    so existing UIDs and cross-chapter accumulation matching are preserved; only
    pathologically long names change, and they change deterministically (the
    hash is of the full slug, so the same name always yields the same UID)."""
    import re
    import hashlib
    if not isinstance(name, str):
        # The LLM occasionally emits an entity name as a list/number instead of
        # a string (e.g. ["Paris", "France"]); coerce defensively so one odd
        # field can't AttributeError the whole worldbuilding extraction
        # (extraction.py:587 _slugify crash on hugo_ninety_three et al.).
        name = " ".join(str(x) for x in name) if isinstance(name, (list, tuple)) else str(name)
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    if len(slug) > _SLUG_MAX:
        digest = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:8]
        slug = f"{slug[:_SLUG_MAX]}_{digest}"
    return slug


def _content_uid(prefix: str, text: str) -> str:
    """Opaque content-derived UID for entities whose natural key is a fragment
    of source prose — world_rule ``statement`` and world_history ``event``.

    A readable slug (the old ``rule_{slugify(statement[:40])}`` / ``evt_…`` form)
    carries paraphrased-or-verbatim source text into the public lorebook's
    STRUCTURE: uids survive ``reduce_to_release_safe`` (which strips registered
    text *values*, not dict keys/identifiers), so the fragment would ship in a
    public build. A hash decouples the uid from the text while staying
    deterministic — the same statement always yields the same uid, so
    cross-chapter accumulation still merges and Pass-2 relationship UIDs still
    resolve (A3 fix-at-source). Name-derived uids (fac_/off_/loc_/…)
    keep readable slugs by design: short structural identifiers, sub-k8, kept
    human-debuggable."""
    import hashlib
    digest = hashlib.sha1((text or "").strip().lower().encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:16]}"


def _source_spans(item: dict, ch: int) -> list[dict]:
    """Build a source_spans list from a category-item dict.

    LangExtract Pass-1 stamps each item with extraction_text + char_interval +
    alignment_status; this helper packages those into a single list element so
    one entity carries one span per chapter it was extracted from. Empty list
    when the item has no source-grounding fields (e.g. cached pre-T-4.2.9.B
    extractions).
    """
    if not (item.get("char_interval") or item.get("extraction_text")):
        return []
    return [{
        "chapter": ch,
        "extraction_text": item.get("extraction_text"),
        "char_interval": item.get("char_interval"),
        "alignment_status": item.get("alignment_status"),
        # A3 S1: carry the fail-closed source_id stamped onto the item
        # by _langextract_to_categories so the span reduces to a release-safe
        # SpanRef (char_interval + source_id, no quote) once reduce_to_release_safe
        # drops the verbatim extraction_text. Without it the surviving offsets
        # cannot be PD-tier-verified by nonpd_source_ids().
        "source_id": item.get("source_id"),
    }]


def _name_from(item: dict, *keys: str) -> str:
    """Pull a canonical name from a category-item dict.

    Tries each `keys` in order and falls back to the verbatim extraction_text
    so LangExtract output works even when the model omits the legacy-schema
    canonical key (e.g., emits only extraction_text="Council of Twelve" with
    no separate entity/name attribute). Returns "" if all are empty.
    """
    for k in keys:
        v = item.get(k)
        if v:
            return v
    return item.get("extraction_text") or ""


def extraction_to_entities(extraction: dict) -> list[dict]:
    """Convert a per-chapter extraction into a list of world entities for Neo4j."""
    entities = []
    ch = extraction.get("chapter_index", 0)

    for ps in extraction.get("political_structures", []):
        name = _name_from(ps, "entity", "name")
        if not name:
            continue
        uid = f"fac_{_slugify(name)}"
        entities.append({
            "type": "Faction", "uid": uid,
            "name": name,
            "subtype": coerce_faction_subtype(ps.get("subtype", ps.get("type"))),
            "description": ps.get("description", ps.get("hierarchy", "")),
            "source_type": ps.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(ps, ch),
        })

    for off in extraction.get("offices", []):
        name = _name_from(off, "name", "title")
        if not name:
            continue
        uid = f"off_{_slugify(name)}"
        entities.append({
            "type": "Office", "uid": uid,
            "name": name,
            "subtype": coerce_office_subtype(off.get("subtype")),
            "description": off.get("description", ""),
            "office_of": off.get("office_of"),
            "source_type": off.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(off, ch),
        })

    for cs in extraction.get("cultural_systems", []):
        name = _name_from(cs, "culture", "name")
        if not name:
            continue
        uid = f"cul_{_slugify(name)}"
        entities.append({
            "type": "Culture", "uid": uid,
            "name": name,
            "description": cs.get("description", ""),
            "inspired_by": cs.get("inspired_by"),
            "details": [f"{cs.get('element_type', '')}: {cs.get('description', '')}"],
            "source_type": cs.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(cs, ch),
        })

    for wr in extraction.get("world_rules", []):
        statement = _name_from(wr, "statement")
        if not statement:
            continue
        uid = _content_uid("rule", statement)
        entities.append({
            "type": "Rule", "uid": uid,
            "name": statement[:80],
            "domain": wr.get("domain", ""),
            "statement": statement,
            # A3 fix-at-source: description was seeded from `evidence`
            # (or extraction_text) — the verbatim source line (§8: 55% verbatim).
            # Re-source to `statement`, the LLM paraphrase (§8: 1% verbatim); the
            # verbatim line survives only as the span's extraction_text, stripped
            # to a SpanRef on release. Parallels literal_meaning re-prompt.
            "description": statement,
            "source_type": wr.get("source_type", "explicit"),
            "confidence": wr.get("confidence", "mentioned"),
            "source_chapters": [ch],
            "source_spans": _source_spans(wr, ch),
        })

    for wh in extraction.get("world_history", []):
        event = _name_from(wh, "event")
        if not event:
            continue
        uid = _content_uid("evt", event)
        # Chronology fields (T-4.2.6.A) — flattened for Neo4j scalar storage.
        anchor = wh.get("manuscript_anchor") if isinstance(wh.get("manuscript_anchor"), dict) else {}
        reveal = wh.get("reveal_schedule") if isinstance(wh.get("reveal_schedule"), dict) else {}
        anchor_chapter = anchor.get("chapter")
        if anchor_chapter is None:
            anchor_chapter = ch
        entities.append({
            "type": "Event", "uid": uid,
            "name": event[:80],
            # A3 fix-at-source: description was `event` (§8: 22% verbatim,
            # often the raw extracted phrase). Re-source to the synthesized
            # `significance`; the verbatim phrase survives only as the span's
            # extraction_text, stripped to a SpanRef on release.
            "description": wh.get("significance", ""),
            "when_relative": wh.get("when_relative", ""),
            "is_backstory": True,
            "source_type": wh.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(wh, ch),
            "narrative_status": coerce_narrative_status(wh.get("narrative_status")),
            "anchor_chapter": anchor_chapter,
            "anchor_paragraph": anchor.get("paragraph"),
            "anchor_scene_id": anchor.get("scene_id"),
            "reveal_first_mentioned_in": reveal.get("first_mentioned_in"),
            "reveal_fully_revealed_in": reveal.get("fully_revealed_in"),
            "reveal_kind": coerce_reveal_kind(reveal.get("kind")),
        })

    for gr in extraction.get("geographic_relationships", []):
        for loc_name in [gr.get("from", ""), gr.get("to", "")]:
            if loc_name:
                uid = f"loc_{_slugify(loc_name)}"
                entities.append({
                    "type": "Location", "uid": uid,
                    "name": loc_name,
                    "description": "",
                    "source_type": gr.get("source_type", "explicit"),
                    "confidence": "mentioned",
                    "source_chapters": [ch],
                    "source_spans": _source_spans(gr, ch),
                })

    # Languages: narrow category for actual languages only; subtype always "language".
    # "languages_communication" key accepted for backwards-compat with old prompts.
    language_items = (extraction.get("languages", [])
                      + extraction.get("languages_communication", []))
    for lc in language_items:
        name = _name_from(lc, "name", "system")
        if not name:
            continue
        uid = f"con_{_slugify(name)}"
        entities.append({
            "type": "Concept", "uid": uid,
            "name": name,
            "subtype": "language",
            "description": lc.get("features", ""),
            "details": [f"Speakers: {', '.join(str(x) for x in (lc.get('speakers') or []))}"],
            "source_type": lc.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(lc, ch),
        })

    # Concepts: non-language abstract things; subtype validated against allowed set.
    for cc in extraction.get("concepts", []):
        name = _name_from(cc, "name")
        if not name:
            continue
        uid = f"con_{_slugify(name)}"
        entities.append({
            "type": "Concept", "uid": uid,
            "name": name,
            "subtype": coerce_concept_subtype(cc.get("subtype")),
            "description": cc.get("description", ""),
            "source_type": cc.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(cc, ch),
        })

    for it in extraction.get("items", []):
        name = _name_from(it, "name")
        if not name:
            continue
        uid = f"itm_{_slugify(name)}"
        entities.append({
            "type": "Item", "uid": uid,
            "name": name,
            "subtype": coerce_item_subtype(it.get("subtype")),
            "description": it.get("description", ""),
            "owned_by": it.get("owned_by"),
            "source_type": it.get("source_type", "explicit"),
            "confidence": "mentioned",
            "source_chapters": [ch],
            "source_spans": _source_spans(it, ch),
        })

    return entities


# ---------------------------------------------------------------------------
# Pass 2 — Relationship extraction
# ---------------------------------------------------------------------------

RELATIONSHIP_SYSTEM_PROMPT = """\
You are a worldbuilding relationship analyst. Given a chapter from a novel \
and a list of known world entities (with UIDs), identify RELATIONSHIPS \
between entities that are evidenced in this chapter.

You may ONLY reference entities from the provided list. Use their exact UIDs.

Valid relationship types (with allowed source → target):
- WITHIN: Location → Location (geographic hierarchy, e.g. city WITHIN kingdom)
- ROUTE_TO: Location → Location (travel connection; include travel_time and method if mentioned)
- LOCATED_AT: Faction → Location (faction based at or operating from a location)
- MEMBER_OF: Culture → Faction (cultural group affiliated with a faction)
- BELONGS_TO_CULTURE: Faction → Culture (faction rooted in a culture)
- GOVERNS: Faction → Location (faction controls or administers a location)
- CONSTRAINS: Rule → Concept|Faction|Culture|Office (rule limits or governs behavior)
- VIOLATED_BY: Rule → Event (an event contradicts an established rule)
- BEFORE: Event → Event (temporal ordering)
- CAUSES: Event → Event (causal link)
- OCCURS_AT: Event → Location (event happens at a location)
- ORIGINATES_FROM: Culture|Concept → Location (origin point)
- POSSESSES: Faction → Item (faction owns or controls an item)
- OFFICE_OF: Office → Faction (an office/seat/position belongs to a collective)
- OCCURS_AT: Event → Location (event happens at a location, may also link Item → Location for items found/located somewhere)

Return a JSON object (inside a ```json code fence):
{
  "relationships": [
    {
      "from_uid": "exact_uid_from_list",
      "from_label": "Location|Faction|Event|Rule|Culture|Concept|Item|Office",
      "rel_type": "WITHIN|ROUTE_TO|LOCATED_AT|MEMBER_OF|BELONGS_TO_CULTURE|GOVERNS|CONSTRAINS|VIOLATED_BY|BEFORE|CAUSES|OCCURS_AT|ORIGINATES_FROM|POSSESSES|OFFICE_OF",
      "to_uid": "exact_uid_from_list",
      "to_label": "Location|Faction|Event|Rule|Culture|Concept|Item|Office",
      "properties": {"evidence": "brief quote or paraphrase"},
      "confidence": "established|mentioned|implied"
    }
  ]
}

Rules:
- Only include relationships with clear textual evidence
- Do NOT invent entities — only use UIDs from the provided list
- Prefer fewer high-confidence relationships over many speculative ones
- An empty relationships array is fine if the chapter doesn't establish connections
"""


def _format_entity_list(accumulated: dict, max_per_type: int = 80) -> str:
    """Format accumulated entities as a compact list for the LLM prompt."""
    by_type: dict[str, list[str]] = {}
    for uid, e in accumulated.items():
        t = e.get("type", "unknown")
        by_type.setdefault(t, []).append(f"  {uid} — {e.get('name', uid)}")
    lines = []
    for t in sorted(by_type):
        entries = by_type[t][:max_per_type]
        lines.append(f"{t} ({len(by_type[t])}):")
        lines.extend(entries)
    return "\n".join(lines)


def extract_relationships(mid: str, chapter: dict, manuscripts_root: Path,
                          accumulated: dict, world_context: str) -> dict | None:
    """Extract relationships between known entities from one chapter via LLM."""
    ch_idx = chapter["index"]
    slug = chapter["slug"]
    text_path = manuscripts_root / mid / "chapters" / slug / "text.txt"

    if not text_path.exists():
        return None
    chapter_text = text_path.read_text(encoding="utf-8")
    if not chapter_text.strip():
        return None

    entity_list = _format_entity_list(accumulated)

    parts = [
        f"Chapter {ch_idx}: \"{chapter.get('title', slug)}\"\n",
        f"--- KNOWN ENTITIES (use these UIDs only) ---\n{entity_list}\n",
        f"--- Chapter text ---\n{chapter_text[:15000]}",
    ]
    prompt = "\n".join(parts)

    for attempt in range(3):
        raw = call_llm(prompt, system=RELATIONSHIP_SYSTEM_PROMPT)
        if not raw:
            time.sleep(2 * (attempt + 1))
            continue

        parsed = parse_json_fence(raw)
        if parsed is not None and "relationships" in parsed:
            # Validate UIDs against accumulated entities + rel_type against
            # the schema vocabulary (SF-17 — an unlisted LLM rel_type would
            # otherwise reach create_relationship's f-string Cypher; the
            # graph_guard whitelist there is the backstop, this gives the
            # rejection extraction-time provenance in rejected_count).
            valid_rels = []
            for rel in parsed["relationships"]:
                from_uid = rel.get("from_uid", "")
                to_uid = rel.get("to_uid", "")
                if rel.get("rel_type") not in RELATIONSHIP_TYPES:
                    print(f"\n      [ch {ch_idx}] rejected rel_type "
                          f"{rel.get('rel_type')!r}", file=sys.stderr)
                    continue
                # wb fix: require both endpoint LABELS too. A rel with
                # valid uids+rel_type but a missing from_label/to_label passed the
                # old check, got cached, then crashed the replay with
                # KeyError('to_label') (the real cause of the new wb_failed rows).
                # Reject it here so a malformed rel never reaches the cache.
                if not (rel.get("from_label") and rel.get("to_label")):
                    print(f"\n      [ch {ch_idx}] rejected rel missing endpoint "
                          f"label ({rel.get('from_uid')}->{rel.get('to_uid')})",
                          file=sys.stderr)
                    continue
                if from_uid in accumulated and to_uid in accumulated:
                    rel["properties"] = rel.get("properties") or {}
                    rel["properties"]["source_chapter"] = ch_idx
                    valid_rels.append(rel)

            return {
                "chapter_index": ch_idx,
                "chapter_title": chapter.get("title", slug),
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "agent": get_backend(),
                "relationships": valid_rels,
                "rejected_count": len(parsed["relationships"]) - len(valid_rels),
            }

        time.sleep(2 * (attempt + 1))

    print(f"  [ch {ch_idx}] Relationship extraction failed after 3 attempts",
          file=sys.stderr)
    return None
