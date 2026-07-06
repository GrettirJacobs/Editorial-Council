#!/usr/bin/env python3
"""Conservative character coreference for the Continuity Clerk (L2 backlog #6).

`continuity_clerk.merge_inventory` keys characters by the raw extracted name
string, so one person fragments into many inventory entries — anna_karenina
built 196 keys (Anna×8, Vronsky×10, Karenin×8, Dolly×6, Levin×4, Kitty×8) where
the cast is ~a few dozen. The council debate flagged this as a continuity-
pipeline failure (the brief surfaces a meaningless character count).

This module collapses the *provable* fragments of one entity:
  - case / whitespace / punctuation variants ("Anna  Karenina" → "Anna Karenina"),
  - transliteration variants ("Alexey Alexandrovitch" ≡ "Alexey Alexandrovich"),
  - a short form whose tokens are a strict subset of EXACTLY ONE longer name
    ("Karenina" → "Anna Karenina"; "Anna Arkadyevna Karenina" absorbs the
    shorter forms by fixpoint),
  - explicit per-chapter aliases the extractor emits for the same character.

It NEVER merges (the conservative-or-bust guard — both sibling clerks use an
LLM tiebreak for exactly this reason; we stay deterministic by *under*-merging
when ambiguous):
  - two full names sharing only a common given name (Anna Karenina ≠ Anna
    Pavlovna — {anna} is a subset of both, so it is ambiguous and left alone),
  - a bare surname shared by relatives (Levin ⊂ Konstantin Levin AND Nikolay
    Levin → ambiguous → all three kept distinct, so Nikolay never collapses into
    Konstantin),
  - relational descriptors (Kitty's mother, Vronsky's mother, the children).

Deterministic + stdlib only — no LLM, and deliberately NO fuzzy edit-distance
(both are over-merge risks). §7 deterministic-first. No-op-safe on an already
clean inventory.
"""
from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")

# A name that is a relational descriptor rather than a proper name — never a
# merge candidate (it has no stable identity of its own).
_RELATIONAL = re.compile(
    r"('s\b|s'\B|\b(mother|father|son|daughter|wife|husband|children|child|"
    r"brother|sister|aunt|uncle|cousin|nephew|niece|parents|family|widow|"
    r"servant|servants|maid|nurse|landlady|landlord)\b)",
    re.IGNORECASE,
)

# Deterministic transliteration/spelling folding, applied to the normalized
# string so common Russian/Victorian variants of one name compare equal.
_TRANSLIT = [
    ("tch", "ch"), ("kh", "h"), ("ph", "f"),
    ("iy", "y"), ("ii", "y"), ("yi", "y"),
    ("ff", "v"), ("ie", "i"), ("ee", "i"),
]


def _normalize(name) -> str:
    if not isinstance(name, str):
        return ""
    return _WS.sub(" ", _PUNCT.sub(" ", name.lower())).strip()


def _translit(norm: str) -> str:
    s = norm
    for a, b in _TRANSLIT:
        s = s.replace(a, b)
    return _WS.sub(" ", s).strip()


def _tokens(norm: str) -> frozenset:
    return frozenset(t for t in norm.split() if t)


def _is_relational(name) -> bool:
    return bool(_RELATIONAL.search(name or "")) if isinstance(name, str) else True


class _UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _merge_entries(canon: str, members: list, chars: dict) -> dict:
    out = {"details": [], "relationships": [], "chapters_seen": [], "aliases": []}
    first_seen = None
    seen_alias = set()
    for m in members:
        e = chars.get(m) if isinstance(chars.get(m), dict) else {}
        for d in (e.get("details") or []):
            if d and d not in out["details"]:
                out["details"].append(d)
        for r in (e.get("relationships") or []):
            if r and r not in out["relationships"]:
                out["relationships"].append(r)
        for ch in (e.get("chapters_seen") or []):
            if ch not in out["chapters_seen"]:
                out["chapters_seen"].append(ch)
        fs = e.get("first_seen")
        if isinstance(fs, int) and (first_seen is None or fs < first_seen):
            first_seen = fs
        for form in [m] + list(e.get("aliases") or []):
            if form and form != canon and form not in seen_alias:
                seen_alias.add(form)
                out["aliases"].append(form)
    try:
        out["chapters_seen"].sort()
    except TypeError:
        pass
    if first_seen is not None:
        out["first_seen"] = first_seen
    if not out["aliases"]:
        out.pop("aliases")
    return out


def canonicalize_characters(chars: dict):
    """Collapse fragmented character entries.

    Returns (canonical, alias_map):
      canonical: canonical_name -> merged entry (with an "aliases" list of the
                 surface forms that were folded in),
      alias_map: surface_form -> canonical_name for every folded non-canonical key.
    Conservative: only merges provably-same entities; a no-op-safe identity-ish
    transform on an already-clean inventory.
    """
    if not isinstance(chars, dict) or len(chars) < 2:
        return (dict(chars) if isinstance(chars, dict) else {}), {}

    keys = list(chars.keys())
    norm = {k: _normalize(k) for k in keys}
    trans = {k: _translit(norm[k]) for k in keys}
    toks = {k: _tokens(norm[k]) for k in keys}
    relational = {k: (_is_relational(k) or not toks[k]) for k in keys}

    uf = _UnionFind(keys)
    real = [k for k in keys if not relational[k]]

    # Tier 0 — explicit per-chapter aliases (the strongest same-entity signal).
    norm_to_keys: dict = {}
    for k in real:
        norm_to_keys.setdefault(norm[k], []).append(k)
    for k in real:
        entry = chars.get(k)
        if not isinstance(entry, dict):
            continue
        for a in (entry.get("aliases") or []):
            for other in norm_to_keys.get(_normalize(a), []):
                if not relational[other]:
                    uf.union(k, other)

    # Tier 1 — exact-normalized and transliteration-equivalent full strings.
    for index in (norm, trans):
        groups: dict = {}
        for k in real:
            groups.setdefault(index[k], []).append(k)
        for grp in groups.values():
            for other in grp[1:]:
                uf.union(grp[0], other)

    # Tier 2 — a cluster whose token set is a strict subset of EXACTLY ONE other
    # cluster's token set merges into it. Iterated to a fixpoint so nested forms
    # resolve outer-first (Anna Karenina ⊂ Anna Arkadyevna Karenina collapses
    # before the bare "Karenina" has a single superset). Ambiguous subsets
    # (multiple supersets) are left alone — the conservative guard.
    changed = True
    while changed:
        changed = False
        cluster_tokens: dict = {}
        for k in real:
            cluster_tokens.setdefault(uf.find(k), set()).update(toks[k])
        reps = sorted(cluster_tokens, key=lambda r: len(cluster_tokens[r]))
        for r in reps:
            rt = cluster_tokens[r]
            if not rt:
                continue
            supers = {s for s in reps if s != r and cluster_tokens[s] > rt}
            if len(supers) == 1:
                uf.union(supers.pop(), r)
                changed = True
                break

    # Collapse clusters → merged entries.
    clusters: dict = {}
    for k in keys:
        clusters.setdefault(uf.find(k), []).append(k)

    canonical: dict = {}
    alias_map: dict = {}
    for members in clusters.values():
        canon = sorted(members, key=lambda k: (len(toks[k]), len(k), k))[-1]
        canonical[canon] = _merge_entries(canon, members, chars)
        for m in members:
            if m != canon:
                alias_map[m] = canon
    return canonical, alias_map
