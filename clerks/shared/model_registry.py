#!/usr/bin/env python3
"""Policy-tagged model registry — loader + fail-closed validator (pure stdlib).

The intended single source of truth for novel-craft LLM backends: endpoint +
data-policy + price + fallback in ONE place, so adding a model is one registry
row instead of ~5 edits across 3 files. Design doc:
``design-docs/Rights_Aware_LLM_Router_Design_2026_06_26.md``.

INERT as of INC-2: this module is loaded, validated, and tested, but the
dispatch path (``llm_backends.MODEL_BACKENDS``) is UNCHANGED and does not yet read
it. INC-3 wires the in-process rights gate that consults ``data_policy``; INC-4
wires ``lane_governor`` for free-tier rate/failover and absorbs the free lanes.

The load-bearing field is ``data_policy`` (the project guidelines). It is FAIL-CLOSED:
a backend missing it, or carrying an unrecognized value, raises at load; a
backend whose policy is not provably no-log-and-no-train is family-INELIGIBLE
(PD-only). ``family_eligible`` is DERIVED, never stored, so it can never drift
from ``data_policy``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

# The data-policy ladder. A backend MUST declare exactly one of these.
#   loopback          — local host; the egress guard already protects it.
#   zdr-no-train      — cloud, verified zero-retention AND no-train (e.g. an
#                       OpenRouter endpoint pinned with zdr:true+data_collection:deny).
#   no-train-logs     — does not train on input but DOES log/retain (e.g. OpenAI API).
#   trains-or-unknown — trains on input, OR policy unverified. The fail-closed default.
DATA_POLICIES: frozenset[str] = frozenset(
    {"loopback", "zdr-no-train", "no-train-logs", "trains-or-unknown"}
)

# §13: family/the restricted tier content may touch ONLY no-log AND no-train backends.
FAMILY_ELIGIBLE_POLICIES: frozenset[str] = frozenset({"loopback", "zdr-no-train"})

# Every backend row must carry these (fail-closed if absent).
REQUIRED_FIELDS: tuple[str, ...] = ("type", "data_policy")
VALID_TYPES: frozenset[str] = frozenset({"ollama", "openai"})

# Content-sensitivity tiers a caller may pass to the gate.
SENSITIVITY_PD = "pd"
SENSITIVITY_RESTRICTED = "restricted"


class RegistryError(ValueError):
    """A registry that fails validation. Deliberately loud — a §13 leak would be
    silent, so a malformed policy table must crash at startup, not degrade."""


def _registry_path() -> Path:
    return Path(__file__).with_name("model_registry.json")


def load(path: str | Path | None = None) -> dict:
    """Load + validate the registry, returning the ``backends`` dict (key -> row).

    Raises ``RegistryError`` on any malformed entry (fail-closed)."""
    p = Path(path) if path is not None else _registry_path()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise RegistryError(f"model registry not found at {p}") from e
    except json.JSONDecodeError as e:
        raise RegistryError(f"model registry is not valid JSON: {e}") from e
    backends = raw.get("backends")
    if not isinstance(backends, dict) or not backends:
        raise RegistryError("model registry has no non-empty 'backends' object")
    validate(backends)
    return backends


def validate(backends: dict) -> None:
    """Fail-closed structural + policy validation. Raises ``RegistryError``."""
    if not isinstance(backends, dict) or not backends:
        raise RegistryError("backends must be a non-empty dict")
    for key, row in backends.items():
        if not isinstance(row, dict):
            raise RegistryError(f"backend '{key}': entry must be an object")
        for field in REQUIRED_FIELDS:
            if field not in row:
                raise RegistryError(
                    f"backend '{key}': missing required field '{field}' "
                    f"(fail-closed — every backend must declare a data_policy)"
                )
        if row["type"] not in VALID_TYPES:
            raise RegistryError(
                f"backend '{key}': type '{row['type']}' not in {sorted(VALID_TYPES)}"
            )
        if row["data_policy"] not in DATA_POLICIES:
            raise RegistryError(
                f"backend '{key}': data_policy '{row['data_policy']}' not in "
                f"{sorted(DATA_POLICIES)} (fail-closed)"
            )
        # A loopback policy and a non-loopback host is a contradiction that would
        # let a "local" label mask a cloud egress — reject it.
        if row["data_policy"] == "loopback" and row.get("is_loopback") is False:
            raise RegistryError(
                f"backend '{key}': data_policy 'loopback' but is_loopback=false"
            )


def family_eligible(row: dict) -> bool:
    """May this backend receive family/the restricted tier content? (§13) Derived, fail-closed:
    a missing/unknown policy is NOT eligible."""
    return row.get("data_policy") in FAMILY_ELIGIBLE_POLICIES


def is_eligible(row: dict, content_sensitivity: str) -> bool:
    """Is ``row`` an allowed backend for content of the given sensitivity?

    FAIL-CLOSED: any sensitivity other than the literal ``"pd"`` is treated as
    RESTRICTED, so an unset/garbled sensitivity can never widen the candidate set.
    PD content may go to any validated backend; restricted only to family-eligible."""
    if content_sensitivity == SENSITIVITY_PD:
        return True
    # restricted, unknown, None, typo -> the strict path
    return family_eligible(row)


def eligible_backends(backends: dict, content_sensitivity: str) -> list[str]:
    """The keys of backends allowed for the given content sensitivity (sorted)."""
    return sorted(k for k, row in backends.items() if is_eligible(row, content_sensitivity))


# ── INC-3a: the in-process rights gate (still INERT — nothing calls it yet) ──────
# INC-2 shipped the eligibility PREDICATES above. INC-3a adds the single composing
# entry point + typed exception that INC-3b will invoke at the top of
# ``llm_backends.call_backend``. Building it now (inert, unit-tested) locks the
# signature + RAISE-semantics so the gated hot-path edit is pure wiring. The
# decision LOGIC is the already-tested ``is_eligible``; this only adds the
# loud, un-swallowable failure mode §13 needs (a leak is silent — a block is not).


class RightsViolation(RuntimeError):
    """A route that would send content to a backend ineligible for it (§13).

    Subclasses ``RuntimeError`` to mirror ``llm_backends.LocalOnlyViolation`` — the
    sibling local-only guard that ``llm_backends.py`` comments "must propagate, not
    silently degrade." A §13 leak would be silent, so this must crash the call,
    never collapse to a fallback or a swallowed ``None``."""


class RouteDecision(NamedTuple):
    """The frozen result of an allowed ``decide_route`` (immutable, stdlib)."""

    backend_key: str
    data_policy: str
    family_eligible: bool
    content_sensitivity: str


def decide_route(
    backend_key: str,
    content_sensitivity: str,
    *,
    backends: dict | None = None,
) -> RouteDecision:
    """The rights gate INC-3b will call before dispatching to ``backend_key``.

    Returns a ``RouteDecision`` when the backend may receive content of the given
    sensitivity; RAISES ``RightsViolation`` otherwise. FAIL-CLOSED at every branch:
      * an unknown ``backend_key`` raises (never silently allow an unregistered host);
      * any ``content_sensitivity`` other than the literal ``"pd"`` is treated as
        RESTRICTED (via ``is_eligible``), so an unset/garbled value can only narrow.

    ``backends`` lets a caller pass an already-loaded+validated registry (the
    dispatch path will cache one load per process); default loads + validates."""
    reg = backends if backends is not None else load()
    row = reg.get(backend_key)
    if row is None:
        raise RightsViolation(
            f"unknown backend '{backend_key}' — fail-closed "
            f"(not in the policy registry; refusing to route)"
        )
    if not is_eligible(row, content_sensitivity):
        raise RightsViolation(
            f"backend '{backend_key}' (data_policy={row.get('data_policy')!r}) may "
            f"not receive '{content_sensitivity}' content "
            f"(§13: restricted content is allowed only on family-eligible backends "
            f"{sorted(FAMILY_ELIGIBLE_POLICIES)})"
        )
    return RouteDecision(
        backend_key=backend_key,
        data_policy=row["data_policy"],
        family_eligible=family_eligible(row),
        content_sensitivity=content_sensitivity,
    )


if __name__ == "__main__":  # pragma: no cover — manual inspection helper
    reg = load()
    print(f"loaded {len(reg)} backends; "
          f"family-eligible: {eligible_backends(reg, SENSITIVITY_RESTRICTED)}")
