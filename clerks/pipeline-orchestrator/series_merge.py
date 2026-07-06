"""A11 Inc-3 — series_merge: a bounded cross-volume rollup for multi-volume works.

The flexibility router (``profiles.py``) routes a single work to a stage profile
by (form, scale). A *series* — a PD multi-volume saga such as Dumas's d'Artagnan
romances (Three Musketeers → Twenty Years After → Vicomte de Bragelonne …) — is
analyzed one volume at a time, then rolled up into a single carried state so a
later volume's analysis can see the earlier volumes WITHOUT re-reading them.

The hard constraint (REPORT_4 Inc-3 kill-criterion): the carried-forward typed
state must stay under a bounded char cap **regardless of volume count N** (the
context-collapse risk — a naive concatenation grows unboundedly across a
14-volume series). But a bounded digest that simply *drops* low-frequency detail
is wrong: a promise planted in volume 2 and paid off in volume 11 must survive.

The resolution (REPORT_4 §5 risk 2 — "deterministically re-derivable from spans"):
the bounded thing is the *inline* digest; fidelity is preserved by a SEPARATE,
full span-pointer index. Every planted promise keeps a pointer (planted volume +
span) from which it is deterministically recoverable, so it survives even when it
has been truncated out of — or never entered — the bounded inline digest. Two
layers, two jobs:

  * ``bounded_digest`` — a compact, char-capped inline carry (open promises +
    recurring entities) for the next volume's prompt context;
  * ``span_pointer_index`` + ``entity_map`` — the FULL (uncapped) recovery layer,
    keyed so any planted detail is recoverable by id regardless of the digest cap.

Pure stdlib, deterministic (sorted iteration), no model calls. Consumes per-volume
state as plain JSON dicts, so it is testable on synthetic fixtures fully decoupled
from any real ingest. Scope is intentionally the rollup ONLY — the manifest
``volume_id`` field and control-table series columns are resume/sibling-awareness
concerns deferred to the real-series E2E validation (the project guidelines4, no speculation).
"""
from __future__ import annotations

from typing import Any

DEFAULT_DIGEST_CHAR_CAP = 2000


def _coerce_name(name: Any) -> str:
    """LLM-output-shape defense — a name may arrive as a list/number."""
    if isinstance(name, str):
        return name
    if isinstance(name, (list, tuple)):
        return " ".join(str(x) for x in name)
    return str(name)


def _entity_key(name: str) -> str:
    return " ".join(name.lower().split())


def merge_series(volumes: list[dict], *, series_id: str | None = None,
                 digest_char_cap: int = DEFAULT_DIGEST_CHAR_CAP) -> dict:
    """Roll up per-volume state dicts into one bounded series state.

    Each volume dict may carry ``volume_index`` (int), ``entities``
    (list of ``{name, type?, salience?}``), ``promises`` (list of
    ``{id, text, span}``) and ``payoffs`` (list of ``{promise_id, span}``).
    Missing keys are tolerated — a sparse fixture is valid input.
    """
    vols = sorted(volumes, key=lambda v: v.get("volume_index", 0))
    entity_map: dict[str, dict] = {}
    span_pointer_index: dict[str, dict] = {}

    for v in vols:
        vi = v.get("volume_index", 0)
        for e in v.get("entities") or []:
            name = _coerce_name(e.get("name", "?"))
            key = _entity_key(name)
            if not key:
                continue
            rec = entity_map.get(key)
            if rec is None:
                entity_map[key] = {"name": name, "first_volume": vi,
                                   "volumes": [vi], "mentions": 1}
            else:
                if vi not in rec["volumes"]:
                    rec["volumes"].append(vi)
                rec["mentions"] += 1
        for p in v.get("promises") or []:
            pid = p.get("id")
            if not pid or pid in span_pointer_index:
                continue
            span_pointer_index[pid] = {
                "text": p.get("text", ""),
                "planted_volume": vi,
                "planted_span": p.get("span", ""),
                "status": "open",
                "paid_volume": None,
                "paid_span": None,
            }
        for po in v.get("payoffs") or []:
            entry = span_pointer_index.get(po.get("promise_id"))
            if entry and entry["status"] == "open":
                entry["status"] = "paid"
                entry["paid_volume"] = vi
                entry["paid_span"] = po.get("span", "")

    open_promises = sorted(
        (pid for pid, e in span_pointer_index.items() if e["status"] == "open"),
        key=lambda pid: (span_pointer_index[pid]["planted_volume"], pid))

    return {
        "series_id": series_id,
        "n_volumes": len(vols),
        "volume_indices": [v.get("volume_index", 0) for v in vols],
        "entity_map": entity_map,
        "span_pointer_index": span_pointer_index,
        "open_promises": open_promises,
        "bounded_digest": _build_digest(entity_map, span_pointer_index,
                                        open_promises, digest_char_cap),
    }


_MARKER = "\n… +{n} more (recoverable via span_pointer_index)"


def _build_digest(entity_map: dict, span_pointer_index: dict,
                  open_promises: list[str], cap: int) -> str:
    """A char-capped inline carry. Open promises (most-recent first — what the
    next volume most needs) then recurring entities (most-mentioned first).

    Guarantees ``len(digest) <= cap``. When content is elided, room is reserved
    for the recovery marker FIRST so the marker is never itself truncated (the
    marker is the breadcrumb to the full span_pointer_index / entity_map)."""
    lines: list[str] = []
    for pid in sorted(open_promises,
                      key=lambda p: (-span_pointer_index[p]["planted_volume"], p)):
        e = span_pointer_index[pid]
        lines.append(f"[open promise v{e['planted_volume']}] {pid}: {e['text']}")
    recurring = [r for r in entity_map.values() if len(r["volumes"]) > 1]
    for r in sorted(recurring, key=lambda r: (-r["mentions"], r["name"])):
        vols = "/".join(str(x) for x in sorted(r["volumes"]))
        lines.append(f"[entity v{vols}] {r['name']} (x{r['mentions']})")

    full = "\n".join(lines)
    if len(full) <= cap:
        return full

    # Truncation needed — reserve room for the marker (sized for the worst-case
    # elided count) so fitted lines + marker together stay within the cap.
    budget = max(0, cap - len(_MARKER.format(n=len(lines))))
    out: list[str] = []
    used = 0
    for ln in lines:
        add = len(ln) + (1 if out else 0)  # +1 for the joining newline
        if used + add > budget:
            break
        out.append(ln)
        used += add
    digest = "\n".join(out) + _MARKER.format(n=len(lines) - len(out))
    return digest[:cap]


def recover_promise(merged: dict, promise_id: str) -> dict | None:
    """Recover a planted detail by id from the full span-pointer index — works
    even when the promise was truncated out of (or never entered) the bounded
    inline digest. This is the fidelity guarantee: low-frequency detail is
    deterministically re-derivable from its span pointer regardless of the cap."""
    return merged.get("span_pointer_index", {}).get(promise_id)
