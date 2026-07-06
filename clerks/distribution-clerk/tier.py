"""Copyright-tier resolution for the Phase-3 corpus-growth dispatcher.

The corpus mixes **public-domain (OC)** works that may run on ANY worker —
including a future cloud-burst lane — with **in-copyright (IC)** works that must
NEVER leave a local/private worker (the clean-room boundary; the project guidelines,
corpus decisions D1-D8). This module is the single source of truth for "is this
work restricted?", and it **FAILS CLOSED**: a work we cannot positively prove
public-domain is treated as restricted (kept private). Getting this wrong is the
one error the whole partition exists to prevent, so the default is always the
safe one.

A work's tier is read, in order, from:
  1. the slug's leading token — the naming convention is "the name is the
     address": ``IC_*`` -> restricted, ``OC_*`` -> public-domain;
  2. the corpus registries' ``copyright`` field (covers legacy short slugs like
     ``anna_karenina`` that predate the convention);
  3. otherwise -> restricted (fail closed).

Pure stdlib; imported by dispatch.py and its tests.
"""
import json
import os
import sys

# clerks/shared on the path so the registry root (paths.DOCS_ROOT) is shared
# with the rest of the codebase rather than re-derived here.
_SHARED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared")
if _SHARED not in sys.path:
    sys.path.insert(0, os.path.abspath(_SHARED))
import paths  # noqa: E402  (path-dependent import)

RESTRICTED = "restricted"  # in-copyright OR unknown — local/private workers only
PD = "pd"                  # public-domain — any worker, cloud-burst eligible

# (registry filename, default copyright when a row omits the field). The 47-work
# registry is the public-domain corpus (rows predate the `copyright` field, so
# they default OC); the restricted_tier registry is the in-copyright corpus.
_REGISTRIES = (
    ("manuscript_corpus_registry.json", "OC"),
    ("manuscript_corpus_registry_restricted_tier.json", "IC"),
)

_index_cache: dict | None = None


def _registry_index() -> dict:
    """``{slug_or_legacy_slug: 'IC'|'OC'}`` across both registries; cached.

    Best-effort: a missing or garbled registry contributes nothing and never
    raises (mirrors paths._legacy_aliases). Tests can reset the cache via
    ``reset_cache()``."""
    global _index_cache
    if _index_cache is not None:
        return _index_cache
    idx: dict = {}
    for name, default_cp in _REGISTRIES:
        try:
            data = json.loads((paths.DOCS_ROOT / name).read_text())
        except Exception:
            continue
        for m in data.get("manuscripts", []):
            cp = (m.get("copyright") or default_cp).upper()
            for key in (m.get("slug"), m.get("legacy_slug")):
                if key:
                    idx[key] = cp
    _index_cache = idx
    return idx


def reset_cache() -> None:
    """Drop the cached registry index (tests that point DOCS_ROOT elsewhere)."""
    global _index_cache
    _index_cache = None


def classify(slug: str) -> tuple[str, str]:
    """Return ``(tier, source)`` where source is how the tier was decided:
    ``slug-prefix`` (name-is-address), ``registry`` (copyright field), or
    ``fail-closed`` (not positively classified -> treated as restricted).

    The ``fail-closed`` source is the operator's signal that a possibly-public
    work lacks a registry entry: it is SAFE (runs local-only) but suppresses any
    future cloud-burst eligibility until the work is added to the OC registry.

    The ``fail-closed-disagreement`` source is the operator's signal of a
    MISLABEL: an ``OC_`` slug (name-is-address says public-domain, cloud-burst
    eligible) whose authoritative registry row says ``IC``. The slug prefix is a
    naming convention that a human or fetcher can set wrong; the registry's
    ``copyright`` field is the authoritative record. Trusting the prefix here is
    the exact trust hole the partition exists to prevent (it would route
    restricted text to a cloud worker), so a disagreement fails closed."""
    prefix = slug.split("_", 1)[0]
    cp = _registry_index().get(slug)
    if prefix == "IC":
        # A restricted prefix is already the safe side; the registry can only
        # agree or be silent and never loosens it. Stay restricted.
        return RESTRICTED, "slug-prefix"
    if prefix == "OC":
        # Cross-check the convention against the authoritative copyright record:
        # an OC_ slug the registry positively marks IC is a mislabel → fail
        # closed (no cloud egress). Registry silent or OC → trust the prefix.
        if cp == "IC":
            return RESTRICTED, "fail-closed-disagreement"
        return PD, "slug-prefix"
    if cp == "OC":
        return PD, "registry"
    if cp == "IC":
        return RESTRICTED, "registry"
    return RESTRICTED, "fail-closed"


def tier_of(slug: str) -> str:
    """Return ``PD`` or ``RESTRICTED`` for a work slug. Fails closed."""
    return classify(slug)[0]


def worker_can_run(worker: dict, work_tier: str) -> bool:
    """May ``worker`` run a work of ``work_tier``?

    ``tier_eligibility``:
      * ``any``     — local/private worker; runs restricted AND public-domain.
      * ``pd_only`` — non-private/cloud-burst worker; public-domain ONLY.
    A restricted work is admissible only on an ``any`` worker; a public-domain
    work runs anywhere. A disabled worker runs nothing."""
    if not worker.get("enabled", True):
        return False
    eligibility = worker.get("tier_eligibility", "any")
    if work_tier == RESTRICTED:
        return eligibility == "any"
    return True
