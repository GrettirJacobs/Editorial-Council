"""Cross-chapter coreference pass — canonicalize variant phrasings of the same entity.

The per-chapter extractor names entities slightly differently across chapters
(e.g. 'Chief of Internal Maintenance' vs 'Director of the Internal Maintenance
Department'). This pass runs a Memento-pattern tiered ER cascade
(T-4.2.9.B Fork 2): Tier 1 exact (post-normalization) → Tier 2 fuzzy
(rapidfuzz) → Tier 3 phonetic (jellyfish metaphone) → Tier 4 embedding
(OpenAI text-embedding-3-small) → Tier 5 LLM tiebreak (only for ambiguous
pairs). Deterministic tiers auto-decide; LLM is the tiebreak, not the default.

Pipeline:
  find_candidate_pairs (broader blocking: phonetic key OR keyword overlap)
    → classify_pair (tiered cascade) → auto-apply merges
    → validate_cluster_with_llm (only for ambiguous) → apply_merges
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence, MODEL_BACKENDS  # noqa: E402

import jellyfish  # MIT — Metaphone/Soundex
from rapidfuzz import fuzz  # Apache 2.0 — token_sort_ratio

STOPWORDS = {
    'the', 'of', 'a', 'an', 'and', 'or', 'in', 'at', 'to', 'on', 'for',
    'with', 'by', 'as', 'is',
}

# Tier thresholds — tunable. Bands:
#   tier-merge: deterministic same-entity verdict
#   tier-distinct: deterministic different-entity verdict
#   ambiguous: route to LLM tiebreak
_FUZZY_MERGE_THRESHOLD = 95.0   # token_sort_ratio
_FUZZY_DISTINCT_THRESHOLD = 60.0
_PHONETIC_FUZZY_FLOOR = 80.0    # phonetic match alone is not enough
_EMB_MERGE_THRESHOLD = 0.92
_EMB_DISTINCT_THRESHOLD = 0.65


def _content_keywords(name: str) -> frozenset:
    """Extract content keywords from an entity name (lowercased, stopwords removed)."""
    words = re.findall(r'[a-z]+', name.lower())
    return frozenset(w for w in words if w not in STOPWORDS and len(w) > 2)


# ---------------------------------------------------------------------------
# Tiered ER helpers (Memento pattern — T-4.2.9.B Fork 2)
# ---------------------------------------------------------------------------

def _normalize(name: str) -> str:
    """Normalize a name for tier-1 exact comparison: lowercase + strip
    punctuation + collapse whitespace + drop content-stopwords."""
    if not name:
        return ""
    s = name.lower()
    s = re.sub(r"[^\w\s]+", " ", s)
    tokens = [t for t in s.split() if t and t not in STOPWORDS]
    return " ".join(tokens)


def _fuzzy_score(a: str, b: str) -> float:
    """Token-sort fuzzy ratio in [0, 100]. Tolerant of word order + casing."""
    if not a or not b:
        return 0.0
    return float(fuzz.token_sort_ratio(a, b))


def _metaphone(name: str) -> str:
    """Metaphone phonetic key. Empty string if name has no alphabetic content."""
    if not name:
        return ""
    # Strip punctuation; metaphone wants a clean word string
    cleaned = re.sub(r"[^a-zA-Z\s]+", " ", name).strip()
    if not cleaned:
        return ""
    # For multi-word names, concatenate per-word metaphones so "Ft Riley"
    # and "Fort Riley" don't trivially collide on partial matches.
    keys = [jellyfish.metaphone(w) for w in cleaned.split()]
    return "".join(k for k in keys if k)


def _phonetic_match(a: str, b: str) -> bool:
    """True iff full-string metaphone keys are equal AND non-empty."""
    ka, kb = _metaphone(a), _metaphone(b)
    return bool(ka) and ka == kb


# Module-level embedding cache. Keyed by normalized name. Persists across
# classify_pair calls in a single process. NOT serialized to disk — intentional;
# embedding cost is small ($0.02/1M tokens) and freshness > stale cache.
_EMB_CACHE: dict[str, list[float] | None] = {}


def _openai_embed(name: str) -> list[float] | None:
    """Fetch a text-embedding-3-small embedding for `name`. Cached. Returns
    None on missing API key or HTTP failure (caller treats as 'tier skipped')."""
    key = _normalize(name)
    if not key:
        return None
    if key in _EMB_CACHE:
        return _EMB_CACHE[key]
    api_key = MODEL_BACKENDS.get("openai", {}).get("api_key", "")
    if not api_key:
        _EMB_CACHE[key] = None
        return None
    try:
        # Lazy-import: openai package is part of langextract[openai] extras and
        # may not be present in older venvs. We catch ImportError below.
        from openai import OpenAI
    except ImportError:
        _EMB_CACHE[key] = None
        return None
    try:
        client = OpenAI(api_key=api_key)
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=key,
        )
        vec = list(resp.data[0].embedding)
        _EMB_CACHE[key] = vec
        return vec
    except Exception as e:  # network / auth / rate-limit
        print(f"  [embed] {name!r}: {type(e).__name__}: {e}", file=sys.stderr)
        _EMB_CACHE[key] = None
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def classify_pair(e1: dict, e2: dict, *,
                  use_embedding: bool = True) -> tuple[str, dict]:
    """Tiered ER classification of an entity pair.

    Returns ('merge' | 'distinct' | 'ambiguous', evidence_dict). The evidence
    dict carries the tier name and the raw scores so audit logs can explain
    each verdict.

    Tier order:
      1. exact  (post-normalization name equality)
      2. fuzzy  (rapidfuzz token_sort_ratio)
      3. phonetic+fuzzy  (metaphone match AND fuzzy >= floor)
      4. embedding  (OpenAI text-embedding-3-small cosine)
      ambiguous: tiers 1-4 didn't decide → caller routes to LLM tiebreak
    """
    n1, n2 = e1.get("name", ""), e2.get("name", "")
    norm1, norm2 = _normalize(n1), _normalize(n2)

    if norm1 and norm1 == norm2:
        return "merge", {"tier": "exact", "norm": norm1}

    fz = _fuzzy_score(n1, n2)
    if fz >= _FUZZY_MERGE_THRESHOLD:
        return "merge", {"tier": "fuzzy", "fuzzy": fz}

    if _phonetic_match(n1, n2) and fz >= _PHONETIC_FUZZY_FLOOR:
        return "merge", {"tier": "phonetic+fuzzy", "fuzzy": fz}

    if use_embedding:
        v1, v2 = _openai_embed(n1), _openai_embed(n2)
        if v1 is not None and v2 is not None:
            cos = _cosine(v1, v2)
            if cos >= _EMB_MERGE_THRESHOLD:
                return "merge", {"tier": "embedding", "cos": cos, "fuzzy": fz}
            if cos < _EMB_DISTINCT_THRESHOLD and fz < _FUZZY_DISTINCT_THRESHOLD:
                return "distinct", {"tier": "embedding", "cos": cos,
                                    "fuzzy": fz}
            return "ambiguous", {"tier": "embedding", "cos": cos, "fuzzy": fz}

    # No embeddings available. Decide by fuzzy alone.
    if fz < _FUZZY_DISTINCT_THRESHOLD:
        return "distinct", {"tier": "fuzzy", "fuzzy": fz}
    return "ambiguous", {"tier": "fuzzy", "fuzzy": fz}


def find_candidate_pairs_tiered(accumulated: dict, entity_type: str
                                ) -> list[tuple[dict, dict]]:
    """Block entities into pairs that share a phonetic key OR a content
    keyword. Broader than the legacy keyword-only blocking — catches acronym
    cases ("NSA" / "National Security Agency") via embedding-only paths
    that the keyword-overlap blocking misses entirely.

    Returns deduplicated (e1, e2) pairs (uid1 < uid2 ordering).
    """
    entities = [v for v in accumulated.values() if v.get("type") == entity_type]
    if len(entities) < 2:
        return []

    by_kw: dict[str, list[dict]] = defaultdict(list)
    by_ph: dict[str, list[dict]] = defaultdict(list)
    by_first_letter: dict[str, list[dict]] = defaultdict(list)
    for e in entities:
        nm = e.get("name", "")
        for kw in _content_keywords(nm):
            by_kw[kw].append(e)
        ph = _metaphone(nm)
        if ph:
            by_ph[ph].append(e)
        norm = _normalize(nm)
        if norm:
            by_first_letter[norm[0]].append(e)

    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[dict, dict]] = []
    for bucket in (*by_kw.values(), *by_ph.values()):
        if len(bucket) < 2:
            continue
        for i, e1 in enumerate(bucket):
            for e2 in bucket[i + 1:]:
                u1, u2 = e1.get("uid", ""), e2.get("uid", "")
                if not u1 or not u2 or u1 == u2:
                    continue
                key = (u1, u2) if u1 < u2 else (u2, u1)
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((e1, e2))
    return pairs


def find_candidate_clusters(accumulated: dict, entity_type: str) -> list[list[dict]]:
    """Group entities of `entity_type` by keyword overlap. Returns lists of >=2 entities each."""
    entities = [v for v in accumulated.values() if v.get('type') == entity_type]
    kw_groups: dict[frozenset, list[dict]] = defaultdict(list)
    for e in entities:
        kws = _content_keywords(e.get('name', ''))
        if not kws:
            continue
        kw_groups[kws].append(e)

    items = list(kw_groups.items())
    seen_idx: set[int] = set()
    clusters: list[list[dict]] = []
    for i, (kws_a, ents_a) in enumerate(items):
        if i in seen_idx:
            continue
        cluster = list(ents_a)
        for j, (kws_b, ents_b) in enumerate(items):
            if i == j or j in seen_idx:
                continue
            if not kws_a or not kws_b:
                continue
            overlap = kws_a & kws_b
            min_len = min(len(kws_a), len(kws_b))
            # Require >=2 shared content words AND >=60% overlap
            if len(overlap) >= 2 and len(overlap) / min_len >= 0.6:
                cluster.extend(ents_b)
                seen_idx.add(j)
        if len(cluster) >= 2:
            clusters.append(cluster)
        seen_idx.add(i)
    return clusters


class _UnionFind:
    """Minimal disjoint-set for clustering pairs into transitive groups."""
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, u: str) -> None:
        self._parent.setdefault(u, u)

    def find(self, u: str) -> str:
        while self._parent.get(u, u) != u:
            self._parent[u] = self._parent.get(self._parent[u], self._parent[u])
            u = self._parent[u]
        return u

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[ra] = rb

    def components(self) -> dict[str, list[str]]:
        comps: dict[str, list[str]] = defaultdict(list)
        for u in list(self._parent):
            comps[self.find(u)].append(u)
        return comps


def tiered_coreference_for_type(accumulated: dict, entity_type: str, *,
                                use_embedding: bool = True) -> dict:
    """Run the Memento tiered cascade on one entity type.

    Returns a summary with:
      - auto_merge_groups: deterministic merges from tiers 1-4 (no LLM)
      - ambiguous_clusters: list of entity-list clusters that need LLM tiebreak
      - distinct_pairs: pairs explicitly classified as different
      - tier_tally: per-tier verdict counts (audit/observability)
      - n_pairs: total pairs evaluated
    """
    pairs = find_candidate_pairs_tiered(accumulated, entity_type)
    if not pairs:
        return {"auto_merge_groups": [], "ambiguous_clusters": [],
                "distinct_pairs": [], "tier_tally": {}, "n_pairs": 0}

    tier_tally: dict[str, int] = defaultdict(int)
    merge_uf = _UnionFind()
    merge_evidence: list[dict] = []
    distinct_records: list[dict] = []
    ambig_uf = _UnionFind()
    ambig_entity_lookup: dict[str, dict] = {}
    ambig_evidence: list[dict] = []

    for e1, e2 in pairs:
        u1, u2 = e1.get("uid"), e2.get("uid")
        if not u1 or not u2:
            continue
        decision, ev = classify_pair(e1, e2, use_embedding=use_embedding)
        tier = ev.get("tier", "?")
        tier_tally[f"{decision}:{tier}"] += 1
        if decision == "merge":
            merge_uf.add(u1); merge_uf.add(u2); merge_uf.union(u1, u2)
            merge_evidence.append({"a": u1, "b": u2, **ev})
        elif decision == "distinct":
            distinct_records.append({"a": u1, "b": u2, **ev})
        else:  # ambiguous
            ambig_uf.add(u1); ambig_uf.add(u2); ambig_uf.union(u1, u2)
            ambig_entity_lookup[u1] = e1
            ambig_entity_lookup[u2] = e2
            ambig_evidence.append({"a": u1, "b": u2, **ev})

    auto_merge_groups: list[dict] = []
    for comp in merge_uf.components().values():
        if len(comp) < 2:
            continue
        canon_uid = max(comp, key=lambda u: len(accumulated[u].get("name", "")))
        dup_uids = [u for u in comp if u != canon_uid]
        pair_evs = [pe for pe in merge_evidence
                    if pe["a"] in comp and pe["b"] in comp]
        auto_merge_groups.append({
            "canonical_uid": canon_uid,
            "duplicate_uids": dup_uids,
            "reason": (f"deterministic tier merge "
                       f"({len(pair_evs)} pair(s); tiers="
                       + ",".join(sorted({pe.get('tier', '?') for pe in pair_evs}))
                       + ")"),
            "pair_evidence": pair_evs,
        })

    ambiguous_clusters: list[list[dict]] = []
    for comp in ambig_uf.components().values():
        if len(comp) < 2:
            continue
        # Don't re-cluster entities already auto-merged (they'll be remapped
        # to canonical via auto_merge_groups before LLM tiebreak runs)
        already_merged = {
            u for g in auto_merge_groups
            for u in (g["duplicate_uids"] + [g["canonical_uid"]])
        }
        cluster_entities = [ambig_entity_lookup[u] for u in comp
                            if u not in already_merged]
        if len(cluster_entities) >= 2:
            ambiguous_clusters.append(cluster_entities)

    return {
        "auto_merge_groups": auto_merge_groups,
        "ambiguous_clusters": ambiguous_clusters,
        "distinct_pairs": distinct_records,
        "tier_tally": dict(tier_tally),
        "n_pairs": len(pairs),
        "merge_evidence": merge_evidence,
        "ambig_evidence": ambig_evidence,
    }


def _format_entity_for_llm(e: dict, max_desc: int = 200) -> str:
    desc = (e.get('description') or '')[:max_desc]
    chs = ', '.join(str(c) for c in sorted(e.get('source_chapters', []) or []))
    sub = e.get('subtype', '')
    sub_str = f" [{sub}]" if sub else ""
    return f"  - uid={e['uid']!r}{sub_str} name={e.get('name','?')!r} chapters=[{chs}] desc={desc!r}"


COREFERENCE_SYSTEM_PROMPT = """\
You decide whether a set of similarly-named worldbuilding entities are \
DIFFERENT NAMES FOR THE SAME UNDERLYING ENTITY, or whether some are distinct \
things that happen to share words.

Be CONSERVATIVE: when in doubt, do NOT merge. Specifically, do NOT merge:
- A city/town and a military base or installation that share a name (e.g. 'Riley' the town vs 'Ft. Riley' the base — DISTINCT).
- A city and the broader metro area or region (e.g. 'San Francisco' vs 'San Francisco Bay Area' — DISTINCT scopes).
- A building/institution and the people who work there (e.g. 'White House' the institution vs 'White House Staff' the personnel — DISTINCT).
- Distinct sub-cultures or sub-organizations even within the same parent (e.g. 'American Catholic culture' vs 'American business culture' — DISTINCT).
- Two roles within the same org that may sound similar but operate at different levels (e.g. 'Vice President' vs 'Vice President of Sales' vs 'Executive Vice President' — DISTINCT).
- An organization and a specific operation/division of it (e.g. 'NSA' vs 'NSA Group F, OPERATION TRIGGER' — DISTINCT).

DO merge when entities are clearly the same thing referred to with variant phrasings:
- Different formalities of the same name ('Congress' / 'U.S. Congress' / 'United States Congress').
- Punctuation/spelling variants ('Washington D.C.' / 'Washington DC').
- Acronym expansion ('NSA' / 'National Security Agency' / 'National Security Agency (NSA)' — when context is identical).
- Title variants for the same role ('Chief of X' / 'Director of X' / 'Head of X' when context confirms one underlying position held by the same individuals).
- Disambiguation suffixes that point to the same place ('Junction City' / 'Junction City, Kansas').
- Obvious typos or pluralization variants ('Society for Creative Anachronism' / 'Society for Creative Anachronisms').

Return a JSON object inside a ```json code fence:
{
  "merge_groups": [
    {
      "canonical_uid": "uid_of_the_entity_to_keep",
      "duplicate_uids": ["uid_to_merge_1", "uid_to_merge_2"],
      "reason": "brief sentence explaining why they are the same entity"
    }
  ],
  "distinct_pairs": [
    {"uid_a": "...", "uid_b": "...", "reason": "brief sentence on why they are NOT the same"}
  ]
}

Pick the most descriptive variant as canonical. Empty arrays are fine if no merges or no distinct pairs to call out.
"""


def validate_cluster_with_llm(cluster: list[dict], entity_type: str) -> dict | None:
    """Ask the LLM to identify merge groups within a cluster. Returns parsed JSON or None on failure."""
    if len(cluster) < 2:
        return {"merge_groups": [], "distinct_pairs": []}

    parts = [
        f"Entity type: {entity_type}",
        f"Candidate cluster ({len(cluster)} entities):",
        *(_format_entity_for_llm(e) for e in cluster),
    ]
    prompt = "\n".join(parts)

    for attempt in range(3):
        raw = call_llm(prompt, system=COREFERENCE_SYSTEM_PROMPT)
        if not raw:
            time.sleep(1 * (attempt + 1))
            continue
        parsed = parse_json_fence(raw)
        if parsed and "merge_groups" in parsed:
            return parsed
        time.sleep(1 * (attempt + 1))
    return None


def _longest_description(entities: list[dict]) -> str:
    """Pick the longest non-empty description from a set of entities."""
    descs = [e.get('description', '') or '' for e in entities]
    descs = [d for d in descs if d.strip()]
    return max(descs, key=len) if descs else ''


def apply_merge_groups(accumulated: dict, merge_groups: list[dict]) -> dict:
    """Apply a list of merge_group dicts to accumulated. Returns a uid_remap mapping.

    The canonical entity gets:
      - merged source_chapters from all duplicates
      - longest description across all variants
      - merged details list (deduplicated)
    The duplicate entities are removed from accumulated.
    """
    uid_remap: dict[str, str] = {}
    for mg in merge_groups:
        canon_uid = mg["canonical_uid"]
        dup_uids = mg["duplicate_uids"]
        if canon_uid not in accumulated:
            print(f"  WARN: canonical {canon_uid!r} not in accumulated; skipping group", file=sys.stderr)
            continue
        canon = accumulated[canon_uid]
        all_entities = [canon] + [accumulated[u] for u in dup_uids if u in accumulated]

        merged_chs = sorted({c for e in all_entities for c in (e.get('source_chapters') or [])})
        merged_details = list(dict.fromkeys(  # dedup while preserving order
            d for e in all_entities for d in (e.get('details') or [])
        ))
        merged_desc = _longest_description(all_entities)

        canon['source_chapters'] = merged_chs
        if merged_desc:
            canon['description'] = merged_desc
        if merged_details:
            canon['details'] = merged_details

        for u in dup_uids:
            if u in accumulated:
                del accumulated[u]
                uid_remap[u] = canon_uid
    return uid_remap


def remap_relationship_files(per_chapter_dir: Path, uid_remap: dict[str, str]) -> int:
    """Rewrite chapter_NN_rels.json files to use canonical UIDs. Returns number of rels remapped."""
    if not uid_remap:
        return 0
    n_remapped = 0
    for rel_path in per_chapter_dir.glob("chapter_*_rels.json"):
        data = json.loads(rel_path.read_text())
        rels = data.get("relationships", []) or []
        changed = False
        for r in rels:
            for field in ("from_uid", "to_uid"):
                u = r.get(field)
                if u in uid_remap:
                    r[field] = uid_remap[u]
                    n_remapped += 1
                    changed = True
        if changed:
            rel_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return n_remapped


def run_coreference_pass(accumulated_path: Path, per_chapter_dir: Path,
                          types: tuple = ("Faction", "Office", "Culture", "Concept",
                                          "Location", "Item", "Rule", "Event")) -> dict:
    """Full pipeline: find clusters → LLM-validate → merge → remap rel files.

    Returns a summary dict with the merge mapping and counts. Saves a
    coref_mapping.json next to accumulated_entities.json for audit.
    """
    accumulated = json.loads(accumulated_path.read_text())
    summary: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "by_type": {},
        "uid_remap": {},
        "rels_remapped": 0,
    }

    use_emb = os.environ.get("WB_COREF_USE_EMBEDDING", "1") != "0"
    for et in types:
        tiered = tiered_coreference_for_type(accumulated, et, use_embedding=use_emb)
        n_pairs = tiered["n_pairs"]
        auto = tiered["auto_merge_groups"]
        ambig = tiered["ambiguous_clusters"]
        if n_pairs == 0:
            continue
        print(f"  [{et}] tiered: {n_pairs} pairs evaluated → "
              f"{len(auto)} auto-merge group(s), {len(ambig)} ambiguous cluster(s) "
              f"(tiers: {tiered['tier_tally']})")
        type_summary = {
            "n_pairs": n_pairs,
            "auto_merge_groups": auto,
            "ambiguous_clusters": len(ambig),
            "merges": [],
            "llm_failures": 0,
            "distinct_pairs": tiered["distinct_pairs"],
            "tier_tally": tiered["tier_tally"],
        }
        all_merge_groups: list[dict] = list(auto)
        # LLM tiebreak on ambiguous clusters
        for ci, cluster in enumerate(ambig):
            print(f"    ambig cluster {ci+1}/{len(ambig)} ({len(cluster)} entities)... ",
                  end="", flush=True)
            t0 = time.time()
            result = validate_cluster_with_llm(cluster, et)
            elapsed = time.time() - t0
            if result is None:
                print(f"LLM failure ({elapsed:.1f}s)")
                type_summary["llm_failures"] += 1
                continue
            mgs = result.get("merge_groups", []) or []
            distinct = result.get("distinct_pairs", []) or []
            all_merge_groups.extend(mgs)
            type_summary["merges"].extend(mgs)
            type_summary["distinct_pairs"].extend(distinct)
            print(f"{len(mgs)} merge(s), {len(distinct)} distinct ({elapsed:.1f}s)")

        remap = apply_merge_groups(accumulated, all_merge_groups)
        summary["uid_remap"].update(remap)
        type_summary["entities_merged_away"] = len(remap)
        summary["by_type"][et] = type_summary

    rels_remapped = remap_relationship_files(per_chapter_dir, summary["uid_remap"])
    summary["rels_remapped"] = rels_remapped
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary["total_entities_merged_away"] = len(summary["uid_remap"])

    accumulated_path.write_text(json.dumps(accumulated, indent=2, ensure_ascii=False))
    mapping_path = accumulated_path.parent / "coref_mapping.json"
    existing_runs: list = []
    if mapping_path.exists():
        try:
            existing = json.loads(mapping_path.read_text())
            existing_runs = existing if isinstance(existing, list) else [existing]
        except (json.JSONDecodeError, OSError) as e:
            print(f"  WARN: could not parse existing {mapping_path.name}; new run will replace it ({e})", file=sys.stderr)
    existing_runs.append(summary)
    mapping_path.write_text(json.dumps(existing_runs, indent=2, ensure_ascii=False))
    return summary
