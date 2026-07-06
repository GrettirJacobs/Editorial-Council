#!/usr/bin/env python3
"""A3 clean-room provenance — the rights/source_id vocabulary + ingest→emit seam.

This module is **stdlib-only** on purpose: it is the one place ingest
(``mio_clerk.cmd_ingest``) and every evidence-emitting clerk import to stamp a
``source_id`` onto a span — and many clerk venvs do NOT have pydantic, so the
pure vocabulary cannot live in ``contracts.py`` (which does). ``contracts.py``
imports the vocabulary FROM here for its pydantic models + the release gate.

A ``source_id = "<rights_tier>:<content_hash>"``: the content hash names WHICH
source text; the rights tier (PD/IC) says whether a span into it may ship.
**Fail-closed:** a work we cannot positively prove public-domain is IC.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# The rights / source_id vocabulary (stdlib-only; contracts.py re-imports it)
# ---------------------------------------------------------------------------

PD = "pd"            # public-domain — distributable
IC = "ic"            # in-copyright / personal / unknown — never distributable
RIGHTS_TIERS = (PD, IC)


def combine_rights(*tiers: str) -> str:
    """Taint rule PD ⊕ IC = IC, FAIL-CLOSED. A derived artifact is distributable
    only if EVERY source it draws on is provably PD; any non-PD tier (incl.
    unknown/None) — or no provenance at all — taints the result to IC."""
    if not tiers:
        return IC
    return PD if all(t == PD for t in tiers) else IC


def make_source_id(content_hash_: str, rights_tier: str) -> str:
    """A source identity = ``<tier>:<content_hash>`` (tier inline so an offset
    always travels with its rights). Fail-closed: an unrecognized tier → IC."""
    tier = rights_tier if rights_tier in RIGHTS_TIERS else IC
    return f"{tier}:{content_hash_}"


def source_tier(source_id: str | None) -> str:
    """The rights tier of a source_id; fail-closed to IC if absent/malformed."""
    prefix = source_id.split(":", 1)[0] if source_id else ""
    return prefix if prefix in RIGHTS_TIERS else IC


# ---------------------------------------------------------------------------
# The ingest→emit seam (content hash + registry tier → source_id)
# ---------------------------------------------------------------------------

def content_hash(text: str) -> str:
    """sha256 hex of the source text — the WHICH-source half of a source_id."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rights_tier_of(slug: str) -> str:
    """``PD`` iff the dispatcher's tier classifier proves the work public-domain,
    else ``IC`` (fail-closed).

    Reuses ``distribution-clerk/tier.py`` (the SSOT for "is this work
    restricted?"). tier.py speaks ``pd``/``restricted``; we map ``restricted``
    (in-copyright OR unknown) onto ``IC`` explicitly. A missing/garbled
    classifier or registry yields IC and never raises — the safe default."""
    try:
        _dist = Path(__file__).resolve().parents[1] / "distribution-clerk"
        if str(_dist) not in sys.path:
            sys.path.insert(0, str(_dist))
        import tier  # type: ignore
        return PD if tier.tier_of(slug) == tier.PD else IC
    except Exception:
        return IC


def source_id_for(text: str, slug: str) -> str:
    """The ``source_id`` for a span of work ``slug``'s source text: the text's
    content hash tagged with the work's rights tier. Granularity-agnostic — a
    chapter, a scene window, or a whole novel — since the offsets that pair with
    it index whatever text was hashed. The one call ingest and the clerks share
    so an offset always travels with a consistent, fail-closed identity."""
    return make_source_id(content_hash(text), rights_tier_of(slug))


def chapter_source_id(text: str, slug: str) -> str:
    """A chapter's ``source_id`` (the ingest call site); see ``source_id_for``."""
    return source_id_for(text, slug)
