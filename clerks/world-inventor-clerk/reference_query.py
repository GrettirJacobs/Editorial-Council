"""Reference graph — worldbuilding knowledge base using neo4j-graphrag-python.

Loads and queries reference data (LTO literary themes, RPG SRD content)
into Neo4j with REF_ prefixed labels to avoid collision with manuscript
world data (WB_ prefix) and plot knowledge (no prefix).

Uses neo4j-graphrag-python's SimpleKGPipeline for data loading and
retrieval for context injection.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worldbuilding-clerk"))

from llm_backends import load_api_keys, get_api_key, RightsViolation  # noqa: E402
from world_knowledge import get_neo4j_driver, neo4j_available  # noqa: E402

load_api_keys()


def _assert_pd_only_embeddings(label: str = "reference embeddings") -> None:
    """B3 (A19 INC-3b) fail-closed guard for the OpenAI embeddings path.

    The four ``OpenAIEmbeddings(...)`` sites below construct the embedder DIRECTLY,
    bypassing ``llm_backends`` entirely — so the in-process rights gate never fires
    and ``COUNCIL_LOCAL_ONLY`` / ``COUNCIL_CONTENT_SENSITIVITY`` have zero effect
    (design blocker B3). They embed PD REFERENCE data (D&D SRD / Tolkien legendarium)
    — never manuscript/family text — so a PD default is correct HERE (the asymmetry
    with llm_backends' fail-closed RESTRICTED default is deliberate: this module is
    reference-only). But ``text-embedding-3-small`` runs on OpenAI (``no-train-logs``
    → family-INELIGIBLE), so if a RESTRICTED context ever routes through this module
    (e.g. a manuscript pipeline — which exports COUNCIL_CONTENT_SENSITIVITY=restricted
    via pipeline.py), refuse. ``RightsViolation`` is a RuntimeError, never an OSError,
    so a caller's network-error handling can't swallow it."""
    sensitivity = os.environ.get("COUNCIL_CONTENT_SENSITIVITY", "pd")
    if sensitivity != "pd":
        raise RightsViolation(
            f"{label}: refusing OpenAI embeddings under content_sensitivity="
            f"{sensitivity!r} (§13: the embeddings backend is family-INELIGIBLE; "
            f"this path is PD reference data only)")

# REF_ prefixed labels for reference data.
#
# Two label families:
#   - Literary (Theme/Motif/Archetype/WorldSystem/Government/MagicSystem/EconomicModel):
#     populated by future Tolkien-corpus ingest via the LLM-extraction LOAD path.
#   - SRD-mechanical (Creature/Spell/MagicItem/Equipment/Condition/Race/Class):
#     populated by the direct-MERGE loaders below (load_5e_srd, load_ose_srd).
#
# The QUERY path uses `STARTS WITH 'REF'` (label prefix), so adding labels
# does not require changes to query_dnd_srd or _get_hybrid_retriever.
REF_LABELS = [
    # Literary (LLM-extraction LOAD path, future)
    "REFTheme", "REFMotif", "REFArchetype", "REFWorldSystem",
    "REFGovernment", "REFEconomicModel",
    # SRD-mechanical (direct-MERGE LOAD path)
    "REFCreature", "REFSpell", "REFMagicItem", "REFEquipment",
    "REFCondition", "REFRace", "REFClass", "REFMagicSystem",
]
REF_REL_TYPES = [
    "REF_RELATED_TO", "REF_SUBTYPE_OF", "REF_CONTRASTS_WITH",
    "REF_REQUIRES", "REF_ENABLES",
]

# Tolkien* labels — populated by tolkien_pilot/pilot_tolkien_ingest.py
# ( 2026-05-05). Parallel to REF_LABELS but separate index family.
TOLKIEN_LABELS = [
    "TolkienCharacter", "TolkienLocation", "TolkienEvent",
    "TolkienItem", "TolkienGroup", "TolkienRace", "TolkienLanguage",
]


def _get_pipeline(embedder=None):
    """Create a SimpleKGPipeline for reference data loading.

    Used only by the LOAD path (load_lto, load_rpg_srd). The QUERY path
    (query_dnd_srd / query_tolkien) does not need this factory — it goes
    through HybridCypherRetriever directly.

    Requires neo4j-graphrag package and an Embedder. Returns None if
    either is unavailable. Caller must supply `embedder` (e.g.
    OpenAIEmbeddings, SentenceTransformerEmbeddings) — neo4j-graphrag
    >=1.15 made this required for the SimpleKGPipeline constructor.
    """
    try:
        from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
        from neo4j_graphrag.llm import OpenAILLM
    except ImportError:
        print("neo4j-graphrag not installed. Run: pip install neo4j-graphrag[openai]",
              file=sys.stderr)
        return None

    driver = get_neo4j_driver()
    if not driver:
        return None

    if embedder is None:
        print("_get_pipeline: embedder is required (neo4j-graphrag >=1.15). "
              "Pass an Embedder instance from neo4j_graphrag.embeddings.",
              file=sys.stderr)
        return None

    _assert_pd_only_embeddings("reference extraction LLM")  # B3 symmetry: the OpenAILLM
    # path (DeepSeek, family-INELIGIBLE) bypasses llm_backends just like the embeddings
    # sites — gate it the same way so a restricted context can't route through it.
    api_key = get_api_key("deepseek")
    llm = OpenAILLM(
        model_name="deepseek-v4-flash",
        model_params={
            "max_tokens": 1000,
            "temperature": 0,
            "extra_body": {"thinking": {"type": "disabled"}},
        },
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    pipeline = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=embedder,
        entities=REF_LABELS,
        relations=REF_REL_TYPES,
    )
    return pipeline


# -- Loading reference data --------------------------------------------

def load_lto(data_dir: Path) -> int:
    """Load Literary Theme Ontology data into Neo4j as REF_ nodes.

    Expects LTO theme files (JSON or YAML) in data_dir.
    Returns count of themes loaded.
    """
    pipeline = _get_pipeline()
    if not pipeline:
        return 0

    count = 0
    for f in sorted(data_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text())
            themes = data if isinstance(data, list) else [data]
            for theme in themes:
                name = theme.get("name", theme.get("title", ""))
                desc = theme.get("description", "")
                if not name:
                    continue
                # Use pipeline to extract and load
                text = f"Literary theme: {name}. {desc}"
                pipeline.run(text)
                count += 1
        except Exception as e:
            print(f"  Warning: Failed to load {f.name}: {e}", file=sys.stderr)

    return count


def load_rpg_srd(data_dir: Path) -> int:
    """Load RPG SRD data (5e, PF2e) into Neo4j as REF_ nodes.

    Expects JSON files with structured RPG data.
    Returns count of entries loaded.
    """
    pipeline = _get_pipeline()
    if not pipeline:
        return 0

    count = 0
    for f in sorted(data_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text())
            entries = data if isinstance(data, list) else data.get("results", [data])
            for entry in entries:
                name = entry.get("name", "")
                desc = entry.get("desc", entry.get("description", ""))
                if not name:
                    continue
                text = f"{name}: {desc}" if desc else name
                pipeline.run(text[:2000])
                count += 1
        except Exception as e:
            print(f"  Warning: Failed to load {f.name}: {e}", file=sys.stderr)

    return count


# -- Direct-MERGE loaders (no LLM extraction; for already-structured corpora) --
#
# These bypass SimpleKGPipeline. Used for corpora that arrive pre-structured
# (5e-bits/5e-database JSON; OSE.SRD.Wiki markdown). Cheaper, deterministic,
# idempotent on re-run via MERGE on (label, name).

# 5e-bits/5e-database file → REF_ label (English 2014 SRD).
# Files not listed are skipped (low-value or covered by other categories).
_5E_SRD_FILE_TO_LABEL = {
    "5e-SRD-Spells.json": "REFSpell",
    "5e-SRD-Monsters.json": "REFCreature",
    "5e-SRD-Conditions.json": "REFCondition",
    "5e-SRD-Magic-Items.json": "REFMagicItem",
    "5e-SRD-Equipment.json": "REFEquipment",
    "5e-SRD-Magic-Schools.json": "REFMagicSystem",
    "5e-SRD-Races.json": "REFRace",
    "5e-SRD-Classes.json": "REFClass",
    "5e-SRD-Subclasses.json": "REFClass",
    "5e-SRD-Backgrounds.json": "REFArchetype",
}


def _entry_description(entry: dict, label: str) -> str:
    """Return a non-empty description for a 5e-bits entry.

    Some records (Monsters, Equipment, Races) have no `desc` field but rich
    structured fields. Synthesize a one-line summary so prompt injection
    is never empty for those.
    """
    desc = entry.get("desc") or entry.get("description")
    if isinstance(desc, list):
        desc = " ".join(str(x) for x in desc)
    if isinstance(desc, str) and desc.strip():
        return desc.strip()

    parts: list[str] = []
    if label == "REFCreature":
        size = entry.get("size", "")
        type_ = entry.get("type", "")
        align = entry.get("alignment", "")
        cr = entry.get("challenge_rating", "")
        head = f"A {size} {type_}".strip()
        if head:
            parts.append(head)
        if align:
            parts.append(f"alignment: {align}")
        if cr != "":
            parts.append(f"CR {cr}")
    elif label == "REFEquipment":
        cat = entry.get("equipment_category", {})
        cat_name = cat.get("name") if isinstance(cat, dict) else cat
        wcat = entry.get("weapon_category", "")
        wrange = entry.get("weapon_range", "")
        head = f"{cat_name or ''} {wcat or wrange}".strip()
        if head:
            parts.append(head)
    elif label == "REFRace":
        size = entry.get("size", "")
        speed = entry.get("speed", "")
        if size:
            parts.append(f"{size} race")
        if speed:
            parts.append(f"speed {speed}")
    return ". ".join(parts)


def load_5e_srd(data_dir: Path) -> dict[str, int]:
    """Direct-MERGE loader for 5e-bits SRD content.

    `data_dir` should point at the directory containing 5e-SRD-*.json files
    (typically <repo>/src/2014/en/). Idempotent on re-run via MERGE.

    License: CC-BY 4.0 on the underlying D&D 5.1 SRD content; MIT on the
    5e-bits packaging code. Each MERGEd node carries `source` + `license`
    properties for downstream attribution.

    Returns dict mapping REF_ label → count of MERGEd nodes.
    """
    driver = get_neo4j_driver()
    if not driver:
        return {}

    counts: dict[str, int] = {}
    with driver.session() as session:
        for fname, label in _5E_SRD_FILE_TO_LABEL.items():
            f = data_dir / fname
            if not f.is_file():
                continue
            try:
                data = json.loads(f.read_text())
            except Exception as e:
                print(f"  Warning: failed to parse {fname}: {e}", file=sys.stderr)
                continue
            entries = data if isinstance(data, list) else [data]
            category = fname.replace("5e-SRD-", "").replace(".json", "")
            for entry in entries:
                name = entry.get("name") or ""
                if not name:
                    continue
                desc = _entry_description(entry, label)[:2000]
                session.run(
                    f"MERGE (n:`{label}` {{name: $name}}) "
                    "SET n.description = $desc, "
                    "n.source = $source, n.license = $license, "
                    "n.category = $category",
                    name=name, desc=desc,
                    source="5e SRD 2014",
                    license="CC-BY-4.0",
                    category=category,
                )
                counts[label] = counts.get(label, 0) + 1
    return counts


# OSE.SRD.Wiki subdirectory → REF_ label (markdown content).
_OSE_DIR_TO_LABEL = [
    ("7. Monsters/Monster Stats", "REFCreature"),
    ("4. Magic/Cleric Spells", "REFSpell"),
    ("4. Magic/Magic-User Spells", "REFSpell"),
    ("8. Treasures/Potions", "REFMagicItem"),
    ("8. Treasures/Rings", "REFMagicItem"),
    ("8. Treasures/Rods, Staves, Wands", "REFMagicItem"),
    ("8. Treasures/Miscellaneous", "REFMagicItem"),
    ("2. Classes", "REFClass"),
]
# Class-directory files that are meta/index, not actual class entries.
_OSE_CLASS_SKIP = {"0a. Character Classes.md", "0b. Optional Rules.md"}


def _extract_ose_desc(text: str) -> str:
    """Extract a clean prose description from an OSE markdown file.

    Skip the H1, take everything before the first horizontal rule or
    table row, strip emphasis markers, truncate to 800 chars.
    """
    lines = text.splitlines()
    start = 0
    for i, ln in enumerate(lines):
        if ln.strip().startswith("# "):
            start = i + 1
            break
    out: list[str] = []
    for ln in lines[start:]:
        s = ln.strip()
        if s.startswith("---") or s.startswith("===") or s.startswith("|"):
            break
        out.append(s)
    desc = " ".join(x for x in out if x).strip()
    desc = desc.replace("**", "").replace("*", "")
    return desc[:800]


def load_ose_srd(data_dir: Path) -> dict[str, int]:
    """Direct-MERGE loader for OSE.SRD.Wiki markdown content.

    `data_dir` should point at the OSE.SRD.Wiki repo root. Idempotent on
    re-run via MERGE. License: CC-BY 4.0 (use under the CC arm of the
    dual OGL+CC license).

    Returns dict mapping REF_ label → count of MERGEd nodes.
    """
    driver = get_neo4j_driver()
    if not driver:
        return {}

    counts: dict[str, int] = {}
    with driver.session() as session:
        for subdir, label in _OSE_DIR_TO_LABEL:
            d = data_dir / subdir
            if not d.is_dir():
                continue
            category = subdir.split("/")[-1]
            for f in sorted(d.glob("*.md")):
                if label == "REFClass" and f.name in _OSE_CLASS_SKIP:
                    continue
                name = re.sub(r"^\d+\s*[-.]\s*", "", f.stem).strip()
                if not name:
                    continue
                try:
                    text = f.read_text()
                except Exception as e:
                    print(f"  Warning: failed to read {f.name}: {e}", file=sys.stderr)
                    continue
                desc = _extract_ose_desc(text)
                session.run(
                    f"MERGE (n:`{label}` {{name: $name}}) "
                    "SET n.description = $desc, "
                    "n.source = $source, n.license = $license, "
                    "n.category = $category",
                    name=name, desc=desc,
                    source="OSE SRD",
                    license="CC-BY-4.0",
                    category=category,
                )
                counts[label] = counts.get(label, 0) + 1
    return counts


# -- Embedding pass ----------------------------------------------------

def embed_reference_nodes(batch_size: int = 100) -> dict:
    """Embed REF_* nodes that don't yet have an `n.embedding` property.

    Uses text-embedding-3-small (1536 dims). Idempotent — re-runs skip
    nodes already embedded. Embedded text is `name + description`.

    Returns {"embedded": N, "skipped": M, "total": N+M}.
    """
    try:
        from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
    except ImportError:
        print("neo4j-graphrag not installed.", file=sys.stderr)
        return {}

    api_key = get_api_key("openai")
    if not api_key:
        print("OPENAI_API_KEY not configured. Add it to credentials.env.",
              file=sys.stderr)
        return {}

    driver = get_neo4j_driver()
    if not driver:
        return {}

    _assert_pd_only_embeddings()  # B3: gate the bypassing embeddings path (§13)
    embedder = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    label_clause = "|".join(REF_LABELS)

    embedded = 0
    skipped = 0
    with driver.session() as session:
        # Pull (elementId, name, description) for nodes missing an embedding.
        rows = list(session.run(
            f"MATCH (n) WHERE any(lbl IN labels(n) WHERE lbl STARTS WITH 'REF') "
            f"AND n.embedding IS NULL "
            f"RETURN elementId(n) AS eid, n.name AS name, "
            f"coalesce(n.description, '') AS desc"
        ))
        skipped_rows = session.run(
            f"MATCH (n) WHERE any(lbl IN labels(n) WHERE lbl STARTS WITH 'REF') "
            f"AND n.embedding IS NOT NULL RETURN count(n) AS c"
        ).single()
        skipped = skipped_rows["c"] if skipped_rows else 0

        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            texts = [f"{r['name']}: {r['desc']}".strip(": ") for r in chunk]
            # neo4j-graphrag's OpenAIEmbeddings exposes embed_query (single)
            # but no documented batch interface; the underlying client supports
            # batched input. Loop one-by-one for portability — text-embedding-3-small
            # latency is ~50-150ms/call, acceptable for one-shot ingest.
            for r, text in zip(chunk, texts):
                vec = embedder.embed_query(text[:8000])
                session.run(
                    "MATCH (n) WHERE elementId(n) = $eid "
                    "SET n.embedding = $vec",
                    eid=r["eid"], vec=vec,
                )
                embedded += 1
            print(f"  Embedded {min(i + batch_size, len(rows))}/{len(rows)} "
                  f"({embedded} new, {skipped} skipped)", file=sys.stderr)

    return {"embedded": embedded, "skipped": skipped,
            "total": embedded + skipped}


def embed_tolkien_nodes(batch_size: int = 100) -> dict:
    """Embed Tolkien* nodes that don't yet have an `n.embedding` property.

    Parallel to embed_reference_nodes. Uses text-embedding-3-small (1536 dims).
    Idempotent — re-runs skip nodes already embedded. Embedded text is
    `name + description` (description may be empty for ~66% of pilot nodes).

    Returns {"embedded": N, "skipped": M, "total": N+M}.
    """
    try:
        from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
    except ImportError:
        print("neo4j-graphrag not installed.", file=sys.stderr)
        return {}

    api_key = get_api_key("openai")
    if not api_key:
        print("OPENAI_API_KEY not configured. Add it to credentials.env.",
              file=sys.stderr)
        return {}

    driver = get_neo4j_driver()
    if not driver:
        return {}

    _assert_pd_only_embeddings()  # B3: gate the bypassing embeddings path (§13)
    embedder = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)

    embedded = 0
    skipped = 0
    with driver.session() as session:
        rows = list(session.run(
            "MATCH (n) WHERE any(lbl IN labels(n) WHERE lbl STARTS WITH 'Tolkien') "
            "AND n.embedding IS NULL "
            "RETURN elementId(n) AS eid, n.name AS name, "
            "coalesce(n.description, '') AS desc"
        ))
        skipped_rows = session.run(
            "MATCH (n) WHERE any(lbl IN labels(n) WHERE lbl STARTS WITH 'Tolkien') "
            "AND n.embedding IS NOT NULL RETURN count(n) AS c"
        ).single()
        skipped = skipped_rows["c"] if skipped_rows else 0

        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            texts = [f"{r['name']}: {r['desc']}".strip(": ") for r in chunk]
            for r, text in zip(chunk, texts):
                vec = embedder.embed_query(text[:8000])
                session.run(
                    "MATCH (n) WHERE elementId(n) = $eid "
                    "SET n.embedding = $vec",
                    eid=r["eid"], vec=vec,
                )
                embedded += 1
            print(f"  Embedded {min(i + batch_size, len(rows))}/{len(rows)} "
                  f"({embedded} new, {skipped} skipped)", file=sys.stderr)

    return {"embedded": embedded, "skipped": skipped,
            "total": embedded + skipped}


# -- Index management --------------------------------------------------

def ensure_reference_indexes() -> None:
    """Ensure REF_* fulltext + vector indexes exist.

    HybridCypherRetriever requires both. Idempotent (uses IF NOT EXISTS).
    Vector index is sized for text-embedding-3-small (1536 dims).
    """
    driver = get_neo4j_driver()
    if not driver:
        return
    label_clause = "|".join(REF_LABELS)
    with driver.session() as session:
        session.run(
            f"CREATE FULLTEXT INDEX ref_fulltext_idx IF NOT EXISTS "
            f"FOR (n:{label_clause}) ON EACH [n.name, n.description]"
        ).consume()
        session.run(
            f"CREATE VECTOR INDEX ref_vector_idx IF NOT EXISTS "
            f"FOR (n:{label_clause}) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{"
            f"`vector.dimensions`: 1536, "
            f"`vector.similarity_function`: 'cosine'}}}}"
        ).consume()


def ensure_tolkien_indexes() -> None:
    """Ensure Tolkien* fulltext + vector indexes exist.

    Parallel to ensure_reference_indexes. Required by HybridCypherRetriever.
    Idempotent (uses IF NOT EXISTS). Vector index sized for
    text-embedding-3-small (1536 dims).
    """
    driver = get_neo4j_driver()
    if not driver:
        return
    label_clause = "|".join(TOLKIEN_LABELS)
    with driver.session() as session:
        session.run(
            f"CREATE FULLTEXT INDEX tolkien_fulltext_idx IF NOT EXISTS "
            f"FOR (n:{label_clause}) ON EACH [n.name, n.description]"
        ).consume()
        session.run(
            f"CREATE VECTOR INDEX tolkien_vector_idx IF NOT EXISTS "
            f"FOR (n:{label_clause}) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{"
            f"`vector.dimensions`: 1536, "
            f"`vector.similarity_function`: 'cosine'}}}}"
        ).consume()


# -- Querying reference data -------------------------------------------

_HYBRID_RETRIEVER = None


def _get_hybrid_retriever():
    """Lazy-init the HybridCypherRetriever. Cached at module level."""
    global _HYBRID_RETRIEVER
    if _HYBRID_RETRIEVER is not None:
        return _HYBRID_RETRIEVER

    try:
        from neo4j_graphrag.retrievers import HybridCypherRetriever
        from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
        from neo4j_graphrag.types import RetrieverResultItem
    except ImportError:
        return None

    api_key = get_api_key("openai")
    if not api_key:
        return None
    driver = get_neo4j_driver()
    if not driver:
        return None

    _assert_pd_only_embeddings()  # B3: gate the bypassing embeddings path (§13)
    embedder = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)

    def _format(record) -> "RetrieverResultItem":
        return RetrieverResultItem(
            content=record.get("name", ""),
            metadata={
                "name": record.get("name"),
                "labels": record.get("labels"),
                "description": record.get("description"),
                "related": record.get("related") or [],
                "score": record.get("score"),
            },
        )

    _HYBRID_RETRIEVER = HybridCypherRetriever(
        driver=driver,
        vector_index_name="ref_vector_idx",
        fulltext_index_name="ref_fulltext_idx",
        retrieval_query=(
            "OPTIONAL MATCH (node)-[r]-(related) "
            "WHERE any(lbl IN labels(related) WHERE lbl STARTS WITH 'REF') "
            "RETURN node.name AS name, labels(node) AS labels, "
            "node.description AS description, "
            "collect(DISTINCT {name: related.name, rel: type(r)}) AS related, "
            "score"
        ),
        embedder=embedder,
        result_formatter=_format,
    )
    return _HYBRID_RETRIEVER


_TOLKIEN_HYBRID_RETRIEVER = None


def _get_tolkien_hybrid_retriever():
    """Lazy-init the Tolkien HybridCypherRetriever. Cached at module level.

    Parallel to _get_hybrid_retriever but bound to tolkien_*_idx indexes
    and Tolkien* relationship neighborhood.
    """
    global _TOLKIEN_HYBRID_RETRIEVER
    if _TOLKIEN_HYBRID_RETRIEVER is not None:
        return _TOLKIEN_HYBRID_RETRIEVER

    try:
        from neo4j_graphrag.retrievers import HybridCypherRetriever
        from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
        from neo4j_graphrag.types import RetrieverResultItem
    except ImportError:
        return None

    api_key = get_api_key("openai")
    if not api_key:
        return None
    driver = get_neo4j_driver()
    if not driver:
        return None

    _assert_pd_only_embeddings()  # B3: gate the bypassing embeddings path (§13)
    embedder = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)

    def _format(record) -> "RetrieverResultItem":
        return RetrieverResultItem(
            content=record.get("name", ""),
            metadata={
                "name": record.get("name"),
                "labels": record.get("labels"),
                "description": record.get("description"),
                "related": record.get("related") or [],
                "score": record.get("score"),
            },
        )

    _TOLKIEN_HYBRID_RETRIEVER = HybridCypherRetriever(
        driver=driver,
        vector_index_name="tolkien_vector_idx",
        fulltext_index_name="tolkien_fulltext_idx",
        retrieval_query=(
            "OPTIONAL MATCH (node)-[r]-(related) "
            "WHERE any(lbl IN labels(related) WHERE lbl STARTS WITH 'Tolkien') "
            "RETURN node.name AS name, labels(node) AS labels, "
            "node.description AS description, "
            "collect(DISTINCT {name: related.name, rel: type(r)}) AS related, "
            "score"
        ),
        embedder=embedder,
        result_formatter=_format,
    )
    return _TOLKIEN_HYBRID_RETRIEVER


# ---------------------------------------------------------------------------
# β-MiniMax routing primitives (T-4.2.9.A Proposal B)
# ---------------------------------------------------------------------------
# Per `project_world_inventor_routing_beta_minimax.md`:
#   - Per-corpus query helpers used by the two tools (lookup_dnd_srd /
#     lookup_tolkien) defined in reference_tools.py.
#   - Weighted RRF utility for any future cross-corpus merge.


def query_dnd_srd(query: str, top_k: int = 5) -> list[dict]:
    """Query the D&D SRD (REF_*) corpus via HybridCypherRetriever.

    Returns ranked list of result metadata dicts (highest-scoring first). Each
    dict shape matches the `_format()` formatter in `_get_hybrid_retriever()`:
    `{name, labels, score, description, related}`.

    Returns empty list if the retriever can't initialize (missing OpenAI key,
    indexes not created, etc.) so callers see "no matches" rather than crash.
    """
    retriever = _get_hybrid_retriever()
    if retriever is None:
        return []
    try:
        result = retriever.search(query_text=query, top_k=top_k)
    except Exception as e:
        print(f"    query_dnd_srd failed: {type(e).__name__}: {e}",
              file=sys.stderr)
        return []
    return [item.metadata for item in result.items if item.metadata]


def query_tolkien(query: str, top_k: int = 5) -> list[dict]:
    """Query the Tolkien legendarium (Tolkien*) corpus via HybridCypherRetriever.

    Returns ranked list of result metadata dicts (highest-scoring first).
    Result shape matches query_dnd_srd().
    """
    retriever = _get_tolkien_hybrid_retriever()
    if retriever is None:
        return []
    try:
        result = retriever.search(query_text=query, top_k=top_k)
    except Exception as e:
        print(f"    query_tolkien failed: {type(e).__name__}: {e}",
              file=sys.stderr)
        return []
    return [item.metadata for item in result.items if item.metadata]


def weighted_reciprocal_rank(
    results_per_retriever: dict[str, list[dict]],
    weights: dict[str, float] | None = None,
    k: int = 60,
    top_k: int = 5,
    dedup_key: str = "name",
) -> list[dict]:
    """Reciprocal Rank Fusion across heterogeneous retrievers.

    Per `feedback_rrf_k60_default_for_heterogeneous_retrievers.md` — field
    default 2024-2026 for cross-retriever merge with non-comparable scores.

        rrf_score(item) = sum_r weight[r] / (k + rank_in_r(item))

    where rank is 1-indexed position. Items appearing in multiple retrievers
    accumulate scores (cross-corpus boost). The k=60 constant from Cormack
    2009 SIGIR has held as the field default.

    Args:
        results_per_retriever: Map of retriever-name → ordered list of dicts
            (position 0 = best). Each dict must contain `dedup_key`.
        weights: Per-retriever weight map. Defaults to 1.0 each (uniform).
        k: RRF smoothing constant (60 per Cormack 2009 default).
        top_k: Number of merged results to return.
        dedup_key: Field used to identify same item across retrievers.

    Returns:
        Top-K merged dicts, each with added `rrf_score: float` and
        `source_retrievers: list[str]` fields. Original metadata preserved.
    """
    if weights is None:
        weights = {name: 1.0 for name in results_per_retriever}

    scores: dict = {}  # dedup_key value -> merged dict with rrf_score

    for retriever_name, items in results_per_retriever.items():
        weight = weights.get(retriever_name, 1.0)
        for rank, item in enumerate(items):
            key = item.get(dedup_key)
            if not key:
                continue
            contribution = weight / (k + rank + 1)
            if key in scores:
                scores[key]["rrf_score"] += contribution
                if retriever_name not in scores[key]["source_retrievers"]:
                    scores[key]["source_retrievers"].append(retriever_name)
            else:
                scores[key] = {
                    **item,
                    "rrf_score": contribution,
                    "source_retrievers": [retriever_name],
                }

    sorted_items = sorted(scores.values(),
                          key=lambda x: x["rrf_score"], reverse=True)
    return sorted_items[:top_k]
