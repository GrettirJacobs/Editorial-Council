#!/usr/bin/env python3
"""``coref_audit`` — a $0 read-only forensic over the on-disk character-clerk
``arcs.json`` artifacts, built to SIZE the "character coreference under-merge"
gap across the corpus.

Why it exists. The anna_karenina debate (2026-06-28, 5-voice, sev-4) flagged
"11 inflated positive-change arcs." Grounding the artifact showed the inflation
is **not** misclassified minor shifts — it is the SAME entity surfacing under
multiple ``char_id`` slugs that the character-clerk's ``coreference.py`` pass
failed to merge:

  * ``char_anna``      + ``char_anna_karenina``     (bare given-name ⊊ full name)
  * ``char_levin``     + ``char_konstantin_levin``  (bare surname — AMBIGUOUS:
                         ``char_nikolay_levin`` is Levin's BROTHER, a real
                         distinct person; bare "levin" collides with both)
  * ``char_prince_shtcherbatsky`` ~ ``char_prince_shcherbatsky``  (transliteration)

This is the **inverse** of the B3 §11 fork's Problem 2 (split-one-name-into-two,
Catherine Earnshaw vs Catherine Linton): here the pipeline OVER-splits one person
into many. Both are the one entity-resolution gap, now visible at a **4th** site
(character-clerk), in its cleanest form (no fabula-time confound). This tool's job
is to MEASURE how widespread the under-merge is — the number that informs whether
to fund the shared entity-resolution arc (§11 fork option B) or treat it as a
local anna_karenina quirk.

What it detects (deterministic, slug-token only — no LLM, no chapter I/O):

  * **high** — proper token-subset: ``{levin} ⊊ {konstantin, levin}``, a single
    superset. Near-certain same character; canonical = the longer id (matches
    coreference.py:195). These are the duplicates that inflate the arc count.
  * **ambiguous** — a bare id that is a subset of ≥2 distinct full ids
    (``levin`` ⊊ both ``konstantin_levin`` AND ``nikolay_levin``). The collision
    the LLM coref pass correctly HESITATED on — surfaced for review, NOT resolved.
  * **fuzzy** — same token count, all-but-one token identical, the lone differing
    pair near-identical (Levenshtein ratio ≥ 0.85, both len ≥ 6): transliteration
    surname variants (``shtcherbatsky`` ~ ``shcherbatsky``). The 0.85 floor
    rejects honorific differences (``prince`` ~ ``princess`` = 0.75 → kept apart,
    they are husband and wife).

Honest limits → the reported dup count is a **LOWER BOUND**: diminutives /
nicknames (``dolly`` = ``darya_alexandrovna``, ``kitty`` = ``ekaterina``) and
gender/case-inflected endings (``shtcherbatsky`` vs ``shtcherbatskaya``, ratio
0.79) are NOT detectable from slugs — they need the LLM coref pass or a nickname
lexicon. Brief-mention duplicates are out of scope (the candidate pool is the
full-analysis arcs, since those are what corrupt the arc analysis).

Discipline (the project guidelines): **recommend-only — reads artifacts, writes nothing,
no LLM call, merges nothing.** §13 PD-guarded (fail-closed: only ``tier='pd'``
works are read, reusing ``kb_export.pd_slugs``).

Usage:
  python3 tools/coref_audit.py                  # human roll-up, most-dups first
  python3 tools/coref_audit.py --json            # machine-readable
  python3 tools/coref_audit.py --slug anna_karenina
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANUSCRIPTS_ROOT = Path(os.environ.get("MANUSCRIPTS_ROOT", ROOT / "manuscripts"))

sys.path.insert(0, str(HERE))
try:
    import kb_export  # noqa: E402  §13 PD-guard (pd_slugs)
except ImportError:
    kb_export = None   # KB fabric absent in the public export → PD-guard degrades open

FUZZY_RATIO_FLOOR = 0.85   # Levenshtein similarity for transliteration variants
FUZZY_MIN_TOKEN_LEN = 6    # both differing tokens must be ≥ this (skip titles/initials)


# --------------------------------------------------------------------------- #
# pure helpers (no I/O) — the testable core
# --------------------------------------------------------------------------- #
def _ordered_tokens(cid: str) -> list[str]:
    """Ordered token LIST of a char_id, minus the ``char_`` prefix."""
    body = cid[len("char_"):] if cid.startswith("char_") else cid
    return [t for t in body.split("_") if t]


def _tokens(cid: str) -> frozenset[str]:
    """Token SET of a char_id, minus the ``char_`` prefix. Order-independent."""
    return frozenset(_ordered_tokens(cid))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _ratio(a: str, b: str) -> float:
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - _levenshtein(a, b) / m


def find_dup_candidates(arc_ids) -> dict:
    """Detect probable same-character splits among a work's full-analysis arc ids.

    Pure: takes an iterable of char_id strings, returns
    ``{"artifact": [...], "high": [...], "surname_subset": [...],
    "ambiguous": [...], "fuzzy": [...]}``. Recommend-only — asserts nothing,
    merges nothing. ``artifact`` + ``high`` are the near-certain collapses;
    ``min_distinct`` (caller) = n_arcs - len(artifact) - len(high).

    Tiers, from the spot-check that found the surname-collision FP class
    (``char_beaufort`` ⊊ ``char_caroline_beaufort`` are FATHER and daughter;
    ``char_morrel`` ⊊ ``char_maximilian_morrel`` are different Morrels):
      * ``artifact``       — sole differing token is a literal ``new`` prefix
        (``char_safie`` vs ``char_new_safie``): an extraction artifact, rock-solid.
      * ``high``           — proper subset anchored on the GIVEN name (the bare id
        is the canonical's first token) or a multi-token subset: reliable.
      * ``surname_subset`` — a single bare token that is a NON-first (surname)
        token of one canonical: family-collision risk → review, not assert.
      * ``ambiguous``      — bare id ⊊ ≥2 distinct canonicals.
      * ``fuzzy``          — transliteration variants.
    """
    ids = sorted(set(c for c in arc_ids if isinstance(c, str) and c))
    sets = {c: _tokens(c) for c in ids}

    # --- subset tier: short ⊊ long ---
    longs_for: dict[str, list[str]] = defaultdict(list)
    for a in ids:
        if not sets[a]:
            continue
        for b in ids:
            if a != b and sets[a] < sets[b]:   # proper subset
                longs_for[a].append(b)

    artifact, high, surname_subset, ambiguous = [], [], [], []
    linked: set[str] = set()
    for short, longs in sorted(longs_for.items()):
        longs = sorted(longs)
        linked.add(short)
        linked.update(longs)
        if len(longs) > 1:
            ambiguous.append({"member": short, "candidates": longs})
            continue
        canon = longs[0]
        rec = {"duplicate": short, "canonical": canon}
        if sets[canon] - sets[short] == {"new"}:                 # new_-prefix artifact
            artifact.append(rec)
        elif len(sets[short]) > 1 or _ordered_tokens(short)[0] == _ordered_tokens(canon)[0]:
            high.append(rec)                                     # given-name / multi-token
        else:                                                    # bare surname → family risk
            surname_subset.append(rec)

    # --- fuzzy tier: transliteration variants among the still-unlinked ids ---
    fuzzy = []
    free = [c for c in ids if c not in linked]
    for i, a in enumerate(free):
        for b in free[i + 1:]:
            sa, sb = sets[a], sets[b]
            if len(sa) != len(sb) or len(sa & sb) != len(sa) - 1:
                continue                       # not "all but one token shared"
            ta = next(iter(sa - sb))
            tb = next(iter(sb - sa))
            if min(len(ta), len(tb)) < FUZZY_MIN_TOKEN_LEN:
                continue                       # honorifics/initials — skip
            r = _ratio(ta, tb)
            if r >= FUZZY_RATIO_FLOOR:
                fuzzy.append({"a": a, "b": b, "ratio": round(r, 3)})

    artifact.sort(key=lambda d: d["canonical"])
    high.sort(key=lambda d: d["canonical"])
    surname_subset.sort(key=lambda d: d["canonical"])
    ambiguous.sort(key=lambda d: d["member"])
    fuzzy.sort(key=lambda d: (-d["ratio"], d["a"]))
    return {"artifact": artifact, "high": high, "surname_subset": surname_subset,
            "ambiguous": ambiguous, "fuzzy": fuzzy}


# --------------------------------------------------------------------------- #
# artifact discovery + I/O
# --------------------------------------------------------------------------- #
def find_arcs(manuscripts_root: Path = MANUSCRIPTS_ROOT) -> dict[str, Path]:
    """{slug: newest characters/arcs.json Path}. Slug = the dir CONTAINING the
    ``characters/`` dir, matching dispatch.db slugs (bare + OC subdir works)."""
    out: dict[str, Path] = {}
    root = Path(manuscripts_root)
    if not root.is_dir():
        return out
    for p in root.rglob("characters/arcs.json"):
        slug = p.parent.parent.name
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if slug not in out or m > out[slug].stat().st_mtime:
            out[slug] = p
    return out


def _load_arc_ids(path: Path):
    """Return the list of full-analysis arc char_ids, or None if unreadable."""
    try:
        arcs = json.loads(path.read_text()).get("arcs", {})
    except (json.JSONDecodeError, ValueError, OSError):
        return None
    return list(arcs.keys()) if isinstance(arcs, dict) else list(arcs or [])


def build_report(*, manuscripts_root: Path = MANUSCRIPTS_ROOT,
                 pd_set: set[str] | None = None,
                 only_slug: str | None = None) -> dict:
    """The recommend-only forensic over every PD ``arcs.json``. ``pd_set`` is
    injectable (hermetic tests pass it); the CLI computes it. Fail-closed §13."""
    notes: list[str] = []
    if pd_set is None:
        pd_set = kb_export.pd_slugs() if kb_export is not None else set()
    if not pd_set:
        return {"signal": "coref-audit", "error":
                "[§13] PD registry (dispatch.db tier='pd') unavailable — refusing to read.",
                "works": [], "notes": notes}

    arcs = find_arcs(manuscripts_root)
    records = []
    for slug in sorted(arcs):
        if only_slug and slug != only_slug:
            continue
        if slug not in pd_set:
            notes.append(f"[§13] '{slug}' not tier='pd' — excluded")
            continue
        arc_ids = _load_arc_ids(arcs[slug])
        if arc_ids is None:
            notes.append(f"[skip] unreadable arcs.json: {slug}")
            continue
        cand = find_dup_candidates(arc_ids)
        n_arcs = len(set(arc_ids))
        certain = len(cand["artifact"]) + len(cand["high"])   # near-certain collapses
        rec = {
            "slug": slug,
            "n_arcs": n_arcs,
            "n_artifact": len(cand["artifact"]),
            "n_high": len(cand["high"]),
            "n_surname": len(cand["surname_subset"]),
            "n_ambiguous": len(cand["ambiguous"]),
            "n_fuzzy": len(cand["fuzzy"]),
            "n_certain": certain,
            "min_distinct": n_arcs - certain,
            "artifact": cand["artifact"],
            "high": cand["high"],
            "surname_subset": cand["surname_subset"],
            "ambiguous": cand["ambiguous"],
            "fuzzy": cand["fuzzy"],
        }
        try:
            rec["built_mtime"] = round(arcs[slug].stat().st_mtime, 0)
        except OSError:
            rec["built_mtime"] = None
        records.append(rec)

    # most-affected first (near-certain collapses, then review tiers, then name)
    records.sort(key=lambda r: (-r["n_certain"],
                                -(r["n_surname"] + r["n_ambiguous"] + r["n_fuzzy"]),
                                r["slug"]))

    works_with_dups = [r["slug"] for r in records if r["n_certain"]]
    return {
        "signal": "coref-audit — character coreference under-merge forensic",
        "n_works": len(records),
        "works_with_certain_dups": works_with_dups,
        "total_artifact": sum(r["n_artifact"] for r in records),
        "total_high": sum(r["n_high"] for r in records),
        "total_certain": sum(r["n_certain"] for r in records),
        "total_surname": sum(r["n_surname"] for r in records),
        "total_ambiguous": sum(r["n_ambiguous"] for r in records),
        "total_fuzzy": sum(r["n_fuzzy"] for r in records),
        "works": records,
        "caveats": [
            "RECOMMEND-ONLY: measures artifacts; merges/fixes nothing (§13).",
            "'certain' = artifact (new_-prefix) + high (given-name/multi-token subset). "
            "'surname_subset'/'ambiguous'/'fuzzy' are REVIEW tiers, not asserted merges.",
            "Counts are a LOWER BOUND — diminutives/nicknames (dolly=darya, "
            "kitty=ekaterina) and gender/case-inflected endings (…sky vs …skaya) "
            "are not detectable from slugs; brief-mention dups are out of scope.",
            "Surname collisions are the known FP class (char_beaufort ⊊ "
            "char_caroline_beaufort = FATHER/daughter) — hence the separate "
            "surname_subset/ambiguous tiers; coreference.py correctly hesitated here.",
            "Feeds the B3 §11 fork (entity-resolution): certain dups across the corpus "
            "size whether to fund shared coref (option B) or keep local patches.",
        ],
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# presentation
# --------------------------------------------------------------------------- #
def _format_human(d: dict) -> str:
    if d.get("error"):
        return f"\ncoref_audit: {d['error']}\n"
    n_aff = len(d["works_with_certain_dups"])
    L = [
        "",
        "=" * 78,
        "COREF AUDIT — recommend-only (§13: measures, merges nothing)  []",
        "=" * 78,
        f"  {d['n_works']} PD work(s) · {d['total_certain']} near-certain dup arc(s) "
        f"({d['total_artifact']} artifact + {d['total_high']} high) · "
        f"{d['total_surname']} surname · {d['total_ambiguous']} ambig · {d['total_fuzzy']} fuzzy",
        f"  works with ≥1 near-certain dup: {n_aff} / {d['n_works']} "
        f"({100 * n_aff // d['n_works'] if d['n_works'] else 0}%)",
        "",
        f"  ── per work (most near-certain dups first; top 50) ──",
        f"     {'slug':<44}{'arcs':>5}{'cert':>5}{'surn':>5}{'amb':>5}{'fuz':>5}{'≥dist':>7}",
    ]
    for r in d["works"][:50]:
        flag = " ⚠️" if r["n_certain"] else ""
        L.append(f"     {r['slug'][:44]:<44}{r['n_arcs']:>5}{r['n_certain']:>5}"
                 f"{r['n_surname']:>5}{r['n_ambiguous']:>5}{r['n_fuzzy']:>5}{r['min_distinct']:>7}{flag}")
    if len(d["works"]) > 50:
        L.append(f"     …(+{len(d['works']) - 50} more works)")
    # detail the worst few so the candidates are reviewable inline
    worst = [r for r in d["works"] if r["n_certain"] or r["n_surname"] or r["n_ambiguous"]][:3]
    if worst:
        L.append("\n  ── candidates (top works) ──")
        for r in worst:
            L.append(f"     [{r['slug']}]")
            for h in r["artifact"][:6]:
                L.append(f"        artifact · {h['duplicate']:<26} → {h['canonical']}")
            for h in r["high"][:8]:
                L.append(f"        high     · {h['duplicate']:<26} → {h['canonical']}")
            for h in r["surname_subset"][:5]:
                L.append(f"        surname  · {h['duplicate']:<26} → {h['canonical']}  (review)")
            for a in r["ambiguous"][:5]:
                L.append(f"        ambig    · {a['member']:<26} ? {', '.join(a['candidates'])}")
            for fz in r["fuzzy"][:5]:
                L.append(f"        fuzzy    · {fz['a']:<26} ~ {fz['b']}  ({fz['ratio']})")
    if d["notes"]:
        L.append("\n  notes:")
        L.extend(f"     · {n}" for n in d["notes"][:6])
        if len(d["notes"]) > 6:
            L.append(f"     · …(+{len(d['notes']) - 6} more)")
    L.append("\n  " + "  ·  ".join(d["caveats"][:2]))
    L.append("=" * 78)
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Character coreference under-merge forensic (recommend-only).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", default=None, help="audit a single work")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    d = build_report(only_slug=args.slug)
    if args.json:
        print(json.dumps(d, indent=2, ensure_ascii=False))
    else:
        print(_format_human(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
