"""Cross-chapter character coreference pass — canonicalize variant char_ids
that refer to the same person.

The per-chapter extractor names characters by whatever the prose in that
chapter calls them: ch4 calls Marilyn Gomes by her full name and emits
`char_marilyn_gomes`; ch9 uses only "Marilyn" and emits `char_marilyn`. Both
get filed as separate IDs even though they're the same person. This pass
uses a strict-token-subset heuristic to find candidate clusters, then asks
an LLM to validate each cluster — distinguishing real aliases (marilyn vs
marilyn_gomes — same person) from coincidental name overlaps (simone vs
simone_father — distinct people).

Mirrors the worldbuilding-clerk's Session 2.5 coref pattern. Differences
that matter:
- Single entity type (characters), no per-type loop.
- Relationships are embedded in the per-chapter character record's
  `relationships_active.with` field (no separate `chapter_NN_rels.json`).
- cumulative.json shape is nested:
  `cumulative["characters"][cid]` + `cumulative["relationship_pairs"][cid_a::cid_b]`.

Pipeline:
  find_candidate_clusters → validate_cluster_with_llm → apply_merge_groups
  → remap_per_chapter_files
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Add shared backends to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from llm_backends import call_llm, parse_json_fence  # noqa: E402

from cumulative import _recalculate_significance  # noqa: E402

STOPWORDS = {"the", "of", "a", "an", "and", "or", "new"}
# `new` added 2026-05-02 (F28): private_manuscript_v2 cross-manuscript validation
# surfaced 5 char_new_X / char_X pairs that are draft-extraction artifacts
# of the same underlying character (the second extraction pass tagged
# previously-seen characters as "new"). Treating `new` as a stopword
# canonicalizes the token sets so the heuristic and LLM see the underlying
# identity rather than the draft-versioning prefix.


def _name_tokens(char_id: str) -> frozenset:
    """Strip `char_` prefix, split on underscores, drop stopwords/empties."""
    if char_id.startswith("char_"):
        char_id = char_id[5:]
    return frozenset(t for t in char_id.split("_") if t and t not in STOPWORDS)


def _count_stopword_tokens(char_id: str) -> int:
    """Count stopword tokens in the raw char_id (before stopword removal)."""
    if char_id.startswith("char_"):
        char_id = char_id[5:]
    return sum(1 for t in char_id.split("_") if t and t in STOPWORDS)


def _normalize_canonical_direction(merge_group: dict) -> tuple[dict, bool]:
    """If LLM picked a canonical with more stopword tokens than a duplicate
    that has the same post-stopword token set, swap them.

    F30 fix 2026-05-02: F28 added `new` to STOPWORDS so coref clusters group
    e.g. `char_new_mrs_gonzalez` with `char_mrs_gonzalez`, but the LLM's
    "longest is most descriptive" rule then picked the stopword-prefixed
    variant as canonical — defeating F28's purpose. When two variants have
    identical post-stopword tokens, the one with fewer stopword tokens is
    the better canonical.

    Returns (possibly-rewritten merge_group, swapped_bool).
    """
    canon = merge_group["canonical_char_id"]
    dups = list(merge_group["duplicate_char_ids"])
    canon_stopcount = _count_stopword_tokens(canon)
    if canon_stopcount == 0:
        return merge_group, False
    canon_tokens = _name_tokens(canon)
    best_alt = None
    best_alt_stopcount = canon_stopcount
    for dup in dups:
        if _name_tokens(dup) != canon_tokens:
            continue
        stops = _count_stopword_tokens(dup)
        if stops < best_alt_stopcount:
            best_alt = dup
            best_alt_stopcount = stops
    if best_alt is None:
        return merge_group, False
    new_dups = [d for d in dups if d != best_alt] + [canon]
    new_reason = (
        f"{merge_group.get('reason', '')} [canonical swapped from "
        f"{canon!r} (stopword-prefixed) to {best_alt!r} per F30]"
    ).strip()
    return {
        "canonical_char_id": best_alt,
        "duplicate_char_ids": new_dups,
        "reason": new_reason,
    }, True


def find_candidate_clusters(cumulative: dict) -> list[list[dict]]:
    """Cluster char_ids where one's tokens are a strict subset of another's.

    Returns clusters of >=2 entries each. Each entry: {char_id, tokens, data}
    where `data` points to the cumulative["characters"][char_id] record.
    """
    chars = cumulative.get("characters", {})
    entries = []
    for cid, data in chars.items():
        tokens = _name_tokens(cid)
        if not tokens:
            continue
        entries.append({"char_id": cid, "tokens": tokens, "data": data})

    seen_idx: set[int] = set()
    clusters: list[list[dict]] = []
    for i, a in enumerate(entries):
        if i in seen_idx:
            continue
        cluster = [a]
        for j, b in enumerate(entries):
            if i == j or j in seen_idx:
                continue
            # Subset either direction, INCLUDING equal token sets (F28 fix
            # 2026-05-02): after adding draft-artifact stopwords like `new`,
            # a pair like char_new_liora / char_liora produces equal
            # token sets {liora}. Strict-subset (`<`) would skip them
            # entirely; `<=` keeps them in the cluster for LLM judgment.
            # Self-pair (i == j) is already excluded above.
            if a["tokens"] <= b["tokens"] or b["tokens"] <= a["tokens"]:
                cluster.append(b)
                seen_idx.add(j)
        if len(cluster) >= 2:
            clusters.append(cluster)
            seen_idx.add(i)
    return clusters


def _format_char_for_llm(entry: dict, max_chs: int = 6,
                         max_rels: int = 4, max_patterns: int = 3) -> str:
    """Format a character entry for the LLM merge-decision prompt.

    Surfaces the signals the LLM needs to judge: chapters seen, emotional
    baseline, key relationships, established behavioral patterns.
    """
    cid = entry["char_id"]
    data = entry["data"]
    chs_full = sorted(data.get("chapters_with_state", []))
    chs = chs_full[:max_chs]
    chs_str = ", ".join(str(c) for c in chs) + (
        f" (+{len(chs_full) - max_chs} more)" if len(chs_full) > max_chs else "")
    rk = data.get("reader_knows", {})
    baseline = rk.get("emotional_baseline", "?")
    rels = rk.get("key_relationships", [])[:max_rels]
    patterns = rk.get("established_patterns", [])[:max_patterns]
    return (f"  - char_id={cid!r} chapters=[{chs_str}] "
            f"baseline={baseline!r} rels={rels!r} patterns={patterns!r}")


COREFERENCE_SYSTEM_PROMPT = """\
You decide whether a set of similarly-named character IDs are DIFFERENT NAMES \
FOR THE SAME UNDERLYING CHARACTER, or whether some are distinct people who \
happen to share a name token.

Be CONSERVATIVE: when in doubt, do NOT merge. Specifically, do NOT merge:
- A character and their parent or child (e.g. 'char_simone' vs 'char_simone_father' — DISTINCT people).
- Siblings sharing a surname only (e.g. 'char_jeb_wells' vs 'char_eunice_wells' — different family members).
- A title and a person when context is ambiguous (e.g. 'char_marshal' the role vs 'char_marshal_grettir' — possibly the same, but if signals don't confirm, leave separate).
- Distinct characters whose first names happen to match by coincidence (different chapter ranges, different relationship dynamics, different emotional baselines).

DO merge when char_ids are clearly the same person referred to with name variants:
- First-name-only and full-name when chapter ranges and relationship dynamics overlap (e.g. 'char_marilyn' (ch9, descending humiliation with Wells) and 'char_marilyn_gomes' (ch4-40, manipulative-intimacy with Jeb Wells) — same Marilyn-Wells dynamic, same person).
- Surname-only and full-name when context confirms (e.g. 'char_wells' and 'char_jeb_wells' if same chapters + relationships).
- Nickname/given-name pairs confirmed by context.
- Title vs name when context confirms one person fills both.

Use the chapter ranges, emotional baseline, key relationships, and established patterns to judge. Two char_ids whose chapter ranges overlap with consistent (or complementary, not contradictory) signatures are likely the same person. Two whose signatures clearly conflict (different relationships, different emotional baselines in the same chapters) are likely distinct.

Return a JSON object inside a ```json code fence:
{
  "merge_groups": [
    {
      "canonical_char_id": "char_id_to_keep",
      "duplicate_char_ids": ["char_id_to_merge_1"],
      "reason": "brief sentence explaining why same character"
    }
  ],
  "distinct_pairs": [
    {"char_id_a": "...", "char_id_b": "...", "reason": "brief sentence on why NOT same"}
  ]
}

Pick the most descriptive variant as canonical (typically the longer one, e.g. char_marilyn_gomes over char_marilyn). Empty arrays are fine.
"""


def _vote_merge_pairs(samples: list[dict], n_total: int) -> dict:
    """Aggregate per-pair majority verdicts across LLM samples.

    For each unordered (a, b) pair seen in any sample, count merge votes vs
    distinct votes and emit a single verdict. Strict majority required for
    merge (`m * 2 > n_total`); ties fall through to distinct to preserve the
    conservative-merge bias of the original prompt. Canonical direction wins
    by most-voted across merge samples (with longest-id tiebreak).
    """
    pair_merge_votes: dict[tuple[str, str], int] = {}
    pair_distinct_votes: dict[tuple[str, str], int] = {}
    pair_canon_votes: dict[tuple[str, str], dict[str, int]] = {}
    pair_reasons: dict[tuple[str, str], list[str]] = {}

    for sample in samples:
        seen_in_sample: set[tuple[str, str]] = set()
        for mg in (sample.get("merge_groups") or []):
            canon = mg.get("canonical_char_id")
            if not canon:
                continue
            for dup in (mg.get("duplicate_char_ids") or []):
                if not dup or dup == canon:
                    continue
                key = tuple(sorted([canon, dup]))
                if key in seen_in_sample:
                    continue
                seen_in_sample.add(key)
                pair_merge_votes[key] = pair_merge_votes.get(key, 0) + 1
                pair_canon_votes.setdefault(key, {})
                pair_canon_votes[key][canon] = pair_canon_votes[key].get(canon, 0) + 1
                if mg.get("reason"):
                    pair_reasons.setdefault(key, []).append(mg["reason"])
        for dp in (sample.get("distinct_pairs") or []):
            a, b = dp.get("char_id_a"), dp.get("char_id_b")
            if not a or not b:
                continue
            key = tuple(sorted([a, b]))
            if key in seen_in_sample:
                continue
            seen_in_sample.add(key)
            pair_distinct_votes[key] = pair_distinct_votes.get(key, 0) + 1

    merge_groups_out: list[dict] = []
    distinct_pairs_out: list[dict] = []
    for key in sorted(set(pair_merge_votes) | set(pair_distinct_votes)):
        m = pair_merge_votes.get(key, 0)
        d = pair_distinct_votes.get(key, 0)
        if m > d and m * 2 > n_total:
            canons = pair_canon_votes.get(key, {})
            best_canon = (
                max(canons.items(), key=lambda x: (x[1], len(x[0])))[0]
                if canons else key[0]
            )
            other = key[0] if key[1] == best_canon else key[1]
            reasons = pair_reasons.get(key, [])
            merge_groups_out.append({
                "canonical_char_id": best_canon,
                "duplicate_char_ids": [other],
                "reason": (reasons[0] if reasons else "(no reason)") +
                          f" [voted {m}/{n_total} merge, {d}/{n_total} distinct]",
            })
        else:
            distinct_pairs_out.append({
                "char_id_a": key[0],
                "char_id_b": key[1],
                "reason": f"[voted {d}/{n_total} distinct, {m}/{n_total} merge]",
            })
    return {"merge_groups": merge_groups_out, "distinct_pairs": distinct_pairs_out}


def validate_cluster_with_llm(cluster: list[dict],
                              n_samples: int = 3) -> dict | None:
    """Ask the LLM to identify merge groups within a candidate cluster.

    F29 fix 2026-05-02: temperature=0 alone is insufficient for MoE backends
    (DeepSeek, MiniMax) — same prompt produces different verdicts across runs
    (`char_carol` vs `char_carol_clifford` distinct on dry-run but merged on
    apply; same applied prompt, opposite verdicts). Sample `n_samples` times
    and take per-pair majority via `_vote_merge_pairs`. Conservative bias is
    preserved: ties fall through to distinct.
    """
    if len(cluster) < 2:
        return {"merge_groups": [], "distinct_pairs": []}

    parts = [
        f"Candidate cluster ({len(cluster)} characters):",
        *(_format_char_for_llm(e) for e in cluster),
    ]
    prompt = "\n".join(parts)

    samples: list[dict] = []
    max_attempts = n_samples + 2
    for attempt in range(max_attempts):
        if len(samples) >= n_samples:
            break
        raw = call_llm(prompt, system=COREFERENCE_SYSTEM_PROMPT)
        if not raw:
            time.sleep(1 * (attempt + 1))
            continue
        parsed = parse_json_fence(raw)
        if parsed and "merge_groups" in parsed:
            samples.append(parsed)
            continue
        time.sleep(1 * (attempt + 1))

    if len(samples) < 2:
        return None
    return _vote_merge_pairs(samples, n_total=len(samples))


def apply_merge_groups(cumulative: dict, merge_groups: list[dict]) -> dict:
    """Apply merges to cumulative.characters and cumulative.relationship_pairs.

    For each merge group: each duplicate's state_trajectory + chapters_with_state
    + reader_knows fields fold into the canonical entry. Duplicates are dropped
    from the characters dict. Relationship-pair keys are remapped (and merged
    if two pairs collapse onto the same canonical key).

    Returns char_id_remap dict (duplicate_char_id -> canonical_char_id).
    """
    char_id_remap: dict[str, str] = {}
    chars = cumulative.get("characters", {})
    for mg in merge_groups:
        mg, swapped = _normalize_canonical_direction(mg)
        if swapped:
            print(f"  F30: swapped canonical to {mg['canonical_char_id']!r} "
                  f"(LLM picked stopword-prefixed variant)", file=sys.stderr)
        canon = mg["canonical_char_id"]
        dups = mg["duplicate_char_ids"]
        if canon not in chars:
            print(f"  WARN: canonical {canon!r} not in cumulative; skipping group",
                  file=sys.stderr)
            continue
        canon_entry = chars[canon]
        for dup in dups:
            if dup not in chars:
                continue
            dup_entry = chars[dup]
            canon_entry["state_trajectory"] = (
                canon_entry.get("state_trajectory", []) +
                dup_entry.get("state_trajectory", []))
            canon_entry["chapters_with_state"] = sorted(set(
                canon_entry.get("chapters_with_state", []) +
                dup_entry.get("chapters_with_state", [])))
            canon_rk = canon_entry.setdefault("reader_knows", {})
            dup_rk = dup_entry.get("reader_knows", {})
            for field in ("key_relationships", "unresolved_tensions",
                          "established_patterns"):
                canon_rk[field] = list(dict.fromkeys(
                    canon_rk.get(field, []) + dup_rk.get(field, [])))
            canon_revs = canon_rk.setdefault("revelations", [])
            for r in dup_rk.get("revelations", []):
                if r not in canon_revs:
                    canon_revs.append(r)
            if not canon_rk.get("emotional_baseline") and dup_rk.get("emotional_baseline"):
                canon_rk["emotional_baseline"] = dup_rk["emotional_baseline"]
            del chars[dup]
            char_id_remap[dup] = canon
        canon_entry["state_trajectory"].sort(key=lambda t: t.get("chapter", 0))

    if char_id_remap:
        new_pairs: dict[str, dict] = {}
        for pair_key, pair_data in cumulative.get("relationship_pairs", {}).items():
            try:
                cid_a, cid_b = pair_key.split("::")
            except ValueError:
                new_pairs[pair_key] = pair_data
                continue
            cid_a = char_id_remap.get(cid_a, cid_a)
            cid_b = char_id_remap.get(cid_b, cid_b)
            if cid_a == cid_b:
                # Self-pair after merge — drop (a character can't have a
                # relationship with their alias).
                continue
            new_key = "::".join(sorted([cid_a, cid_b]))
            if new_key in new_pairs:
                new_pairs[new_key]["trajectory"] = sorted(
                    new_pairs[new_key].get("trajectory", []) +
                    pair_data.get("trajectory", []),
                    key=lambda t: t.get("chapter", 0))
            else:
                new_pairs[new_key] = {
                    "trajectory": sorted(
                        list(pair_data.get("trajectory", [])),
                        key=lambda t: t.get("chapter", 0)),
                }
        cumulative["relationship_pairs"] = new_pairs

    _recalculate_significance(cumulative)
    return char_id_remap


def deterministic_new_prefix_merges(cumulative: dict) -> list[dict]:
    """Find `new`-prefix draft artifacts WITHOUT calling the LLM.

    The per-chapter extractor sometimes re-emits an already-seen character
    under a `char_new_<name>` id (F28: the second extraction pass tags
    previously-seen characters as "new"). When a char_id's raw token set is
    exactly another id's tokens PLUS the single token `new`, they are the
    SAME character with certainty — the rock-solid `artifact` tier of
    tools/coref_audit.py, which needs no LLM judgment.

    This is the DETERMINISTIC slice of the coref pass (no LLM, $0). Returns
    merge_groups (canonical = the non-`new` id) ready for apply_merge_groups.
    The harder alias tiers (given-name/full-name, surname, transliteration)
    still need the LLM pass (run_coreference_pass).

    Conservative: a `char_new_X` is collapsed only when EXACTLY ONE non-`new`
    id carries the base token set (an ambiguous base — two ids with the same
    tokens — is left for the LLM/review path, never auto-merged).
    """
    chars = cumulative.get("characters", {})

    def _raw_tokens(cid: str) -> frozenset:
        # Raw tokens, `char_` prefix stripped — `new` is NOT dropped here (it
        # is the signal we key on), unlike _name_tokens which treats it as a
        # stopword for the LLM-clustering path.
        body = cid[5:] if cid.startswith("char_") else cid
        return frozenset(t for t in body.split("_") if t)

    token_map = {cid: _raw_tokens(cid) for cid in chars}
    base_index: dict[frozenset, list[str]] = {}
    for cid, toks in token_map.items():
        if "new" not in toks:
            base_index.setdefault(toks, []).append(cid)

    groups: list[dict] = []
    for cid, toks in sorted(token_map.items()):
        if "new" not in toks:
            continue
        base_tokens = toks - {"new"}
        if not base_tokens:
            continue
        bases = base_index.get(base_tokens, [])
        if len(bases) == 1 and bases[0] != cid:
            groups.append({
                "canonical_char_id": bases[0],
                "duplicate_char_ids": [cid],
                "reason": "deterministic new_-prefix draft artifact "
                          "(F28 extractor re-tag; no-LLM certain merge)",
            })
    return groups


def remap_per_chapter_files(per_chapter_dir: Path,
                            char_id_remap: dict[str, str]) -> int:
    """Rewrite chapter_NN.json files: remap `char_id` and `relationships_active.with`.

    Returns total number of fields remapped (across all chapter files).
    """
    if not char_id_remap:
        return 0
    n_remapped = 0
    for ch_path in sorted(per_chapter_dir.glob("chapter_*.json")):
        if "_dsc_commentary" in ch_path.name:
            continue
        try:
            data = json.loads(ch_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"  WARN: could not parse {ch_path.name}: {e}", file=sys.stderr)
            continue
        characters = data.get("characters", []) or []
        changed = False
        for c in characters:
            cid = c.get("char_id")
            if cid in char_id_remap:
                c["char_id"] = char_id_remap[cid]
                n_remapped += 1
                changed = True
            for rel in c.get("relationships_active", []) or []:
                w = rel.get("with")
                if w in char_id_remap:
                    rel["with"] = char_id_remap[w]
                    n_remapped += 1
                    changed = True
        if changed:
            ch_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return n_remapped


def run_coreference_pass(cumulative_path: Path, per_chapter_dir: Path,
                         dry_run: bool = False) -> dict:
    """Full pipeline. Saves coref_mapping.json next to cumulative.json (audit log).

    If dry_run=True, validates clusters + records proposed merges in the audit
    log but does NOT apply changes to cumulative.json or per_chapter files.
    """
    cumulative = json.loads(cumulative_path.read_text())
    summary: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dry_run": dry_run,
        "char_id_remap": {},
        "fields_remapped": 0,
        "clusters": 0,
        "merges": [],
        "distinct_pairs": [],
        "llm_failures": 0,
    }

    clusters = find_candidate_clusters(cumulative)
    summary["clusters"] = len(clusters)
    print(f"  {len(clusters)} candidate cluster(s)...")

    all_merge_groups: list[dict] = []
    for ci, cluster in enumerate(clusters):
        print(f"    cluster {ci+1}/{len(clusters)} ({len(cluster)} chars: "
              f"{', '.join(e['char_id'] for e in cluster)})... ",
              end="", flush=True)
        t0 = time.time()
        result = validate_cluster_with_llm(cluster)
        elapsed = time.time() - t0
        if result is None:
            print(f"LLM failure ({elapsed:.1f}s)")
            summary["llm_failures"] += 1
            continue
        mgs = result.get("merge_groups", []) or []
        distinct = result.get("distinct_pairs", []) or []
        all_merge_groups.extend(mgs)
        summary["merges"].extend(mgs)
        summary["distinct_pairs"].extend(distinct)
        print(f"{len(mgs)} merge(s), {len(distinct)} distinct ({elapsed:.1f}s)")

    if not dry_run:
        char_id_remap = apply_merge_groups(cumulative, all_merge_groups)
        summary["char_id_remap"] = char_id_remap
        summary["fields_remapped"] = remap_per_chapter_files(
            per_chapter_dir, char_id_remap)
        cumulative_path.write_text(
            json.dumps(cumulative, indent=2, ensure_ascii=False))

    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary["total_merged_away"] = len(summary["char_id_remap"])

    mapping_path = cumulative_path.parent / "coref_mapping.json"
    existing_runs: list = []
    if mapping_path.exists():
        try:
            existing = json.loads(mapping_path.read_text())
            existing_runs = existing if isinstance(existing, list) else [existing]
        except (json.JSONDecodeError, OSError) as e:
            print(f"  WARN: could not parse existing {mapping_path.name}; "
                  f"new run will replace it ({e})", file=sys.stderr)
    existing_runs.append(summary)
    mapping_path.write_text(
        json.dumps(existing_runs, indent=2, ensure_ascii=False))
    return summary
