"""Graph-guard — shared safety layer for destructive Neo4j operations.

Audit findings SF-14/15/17 (Full_Codebase_Audit_2026_06_10): every destructive
Cypher op must carry a manuscript_id predicate, label/rel_type identifiers
derived from LLM output must be whitelisted before f-string interpolation
(identifiers cannot be query-parameterized in Cypher — a whitelist is the only
robust answer), and resets must preview + confirm + snapshot first.

This module owns the *mechanism*; each consumer supplies its own *policy*
(allowed label/rel_type sets). Stdlib-only — no new dependencies.

Snapshot mechanism (recon decision, 2026-06-10): driver-side label-scoped
export over Bolt in ONE read transaction. Neo4j CE has no online dump
(`neo4j-admin database dump` requires the DB offline → container stop), and
APOC is not active in the council-neo4j container. With zero concurrent
writers (single-user workstation) a one-transaction Bolt export is a
consistent snapshot. `neo4j-admin database dump` (stop container → throwaway
admin container on the same volume) remains the manual full-fidelity baseline.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class GraphGuardRejection(Exception):
    """An identifier failed whitelist validation. Never interpolate the
    offending value into Cypher; log and skip (or abort) instead."""


def _reject(kind: str, value: object, allowed_note: str) -> GraphGuardRejection:
    msg = f"graph-guard REJECT [{kind}]: {value!r} not in {allowed_note}"
    print(f"  {msg}", file=sys.stderr)
    return GraphGuardRejection(msg)


def safe_label(label: str, allowed: set[str] | frozenset[str]) -> str:
    """Validate a node label before f-string interpolation into Cypher.

    Structural check (identifier charset) + membership in the consumer's
    whitelist. Returns the label unchanged on success; raises
    GraphGuardRejection (already logged to stderr) on failure.
    """
    if not isinstance(label, str) or not _IDENT_RE.match(label) \
            or label not in allowed:
        raise _reject("label", label, f"{len(allowed)}-label whitelist")
    return label


def safe_rel_type(rel_type: str, allowed: set[str] | frozenset[str]) -> str:
    """Validate a relationship type before f-string interpolation into Cypher.

    Same contract as safe_label.
    """
    if not isinstance(rel_type, str) or not _IDENT_RE.match(rel_type) \
            or rel_type not in allowed:
        raise _reject("rel_type", rel_type, f"{len(allowed)}-type whitelist")
    return rel_type


def require_manuscript_scope(manuscript_id: str) -> str:
    """Refuse a destructive op that carries no manuscript scope (SF-15)."""
    if not manuscript_id or not isinstance(manuscript_id, str):
        raise ValueError(
            "graph-guard: destructive op requires a non-empty manuscript_id "
            "(SF-15 — unscoped destructive Cypher is forbidden)")
    return manuscript_id


def confirm_destructive(scope_name: str, preview_lines: list[str],
                        assume_yes: bool = False,
                        input_fn=input) -> bool:
    """Count-preview + typed-id confirmation gate for destructive CLI ops.

    Always prints the preview. With assume_yes (--yes) the gate passes
    non-interactively; otherwise the caller must type `scope_name` exactly.
    Returns True to proceed, False to abort.
    """
    print("  About to DELETE:")
    for line in preview_lines:
        print(f"    {line}")
    if assume_yes:
        print(f"  --yes given; proceeding against '{scope_name}'.")
        return True
    try:
        typed = input_fn(f"  Type '{scope_name}' to confirm deletion: ")
    except (EOFError, KeyboardInterrupt):
        print("\n  Aborted.", file=sys.stderr)
        return False
    if typed.strip() != scope_name:
        print("  Confirmation mismatch — aborted.", file=sys.stderr)
        return False
    return True


def snapshot_labels(driver, labels: set[str] | frozenset[str],
                    out_dir: Path, note: str = "") -> dict:
    """Label-scoped snapshot of nodes + attached relationships to dated JSONL.

    Runs in ONE read transaction so the export is internally consistent.
    Exports every node carrying any of `labels`, plus every relationship with
    at least one endpoint in scope (DETACH DELETE drops those too). Property
    values that aren't JSON-native (neo4j temporals etc.) are stringified.

    Returns {"path": str, "node_count": int, "rel_count": int}.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"graph_snapshot_{stamp}.jsonl"
    label_list = sorted(labels)

    def _export(tx) -> tuple[int, int]:
        node_count = rel_count = 0
        with path.open("w") as fh:
            result = tx.run(
                "MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) "
                "RETURN labels(n) AS labels, properties(n) AS props, "
                "       elementId(n) AS eid",
                labels=label_list)
            for rec in result:
                fh.write(json.dumps(
                    {"type": "node", "eid": rec["eid"],
                     "labels": list(rec["labels"]), "props": rec["props"]},
                    default=str) + "\n")
                node_count += 1
            result = tx.run(
                "MATCH (a)-[r]->(b) "
                "WHERE any(l IN labels(a) WHERE l IN $labels) "
                "   OR any(l IN labels(b) WHERE l IN $labels) "
                "RETURN type(r) AS rel_type, properties(r) AS props, "
                "       elementId(a) AS from_eid, labels(a) AS from_labels, "
                "       a.uid AS from_uid, a.name AS from_name, "
                "       elementId(b) AS to_eid, labels(b) AS to_labels, "
                "       b.uid AS to_uid, b.name AS to_name",
                labels=label_list)
            for rec in result:
                fh.write(json.dumps(
                    {"type": "rel", "rel_type": rec["rel_type"],
                     "props": rec["props"],
                     "from": {"eid": rec["from_eid"],
                              "labels": list(rec["from_labels"]),
                              "uid": rec["from_uid"], "name": rec["from_name"]},
                     "to": {"eid": rec["to_eid"],
                            "labels": list(rec["to_labels"]),
                            "uid": rec["to_uid"], "name": rec["to_name"]}},
                    default=str) + "\n")
                rel_count += 1
            fh.write(json.dumps(
                {"type": "meta", "created": stamp, "note": note,
                 "labels": label_list, "node_count": node_count,
                 "rel_count": rel_count}) + "\n")
        return node_count, rel_count

    with driver.session() as session:
        node_count, rel_count = session.execute_read(_export)
    return {"path": str(path), "node_count": node_count,
            "rel_count": rel_count}
