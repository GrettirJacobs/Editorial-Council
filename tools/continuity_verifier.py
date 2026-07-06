#!/usr/bin/env python3
"""tools/continuity_verifier.py — Stage-0 deterministic Continuity Verifier
(B3 Option A / FINDINGS_AND_DESIGN §3-§4, the research's recommended primary).

A read-only, $0, no-model structural-continuity gate over the plot-clerk SQLite
fact registry (``clerks/plot-clerk/scene_graph.py``: scenes / scene_dependencies
/ facts / change_events, DB at ``<plot-clerk>/projects/<project>/evolution.db``).
FACTTRACK-shaped (arXiv:2407.16347): atomic facts carry validity intervals
(``introduced_in`` / ``consumed_in`` / ``status``), and the structured scaffold —
not model scale — does the work. PLOTTER-shaped (arXiv:2604.21253): the symbolic
layer deterministically VETOES structural violations; no learned synthesizer.

Three deterministic checks (BLOCKER = a structural contradiction the narrative
state machine cannot satisfy):

  status-contradiction   a fact ACTS after its status flipped. The headline case
                         (FACTTRACK validity interval): a ``character_alive`` fact
                         asserting a subject is dead (value false/dead/deceased),
                         followed by that SAME subject acting — being the subject
                         of any fact, or a spatial-relation subject — introduced in
                         a scene strictly LATER in narrative order. Also: any
                         non-``active`` fact (invalidated/retired) that is
                         ``consumed_in`` a scene strictly later than where it was
                         introduced (a fact referenced after it was invalidated).
  backward-requires      a ``requires_fact`` scene_dependency whose PROVIDER scene
                         (``from_scene`` — DEP_TYPES: "Scene B requires a fact
                         introduced in scene A") comes strictly LATER in narrative
                         order than the REQUIRING scene (``to_scene``): the required
                         fact is introduced after the scene that needs it.
  dag-cycle              a directed cycle over ALL scene_dependencies (any dep_type).
                         stdlib ``graphlib.TopologicalSorter`` raises ``CycleError``
                         — no networkx (avoids a pip-install gate; networkx is not
                         an installed dependency).

Narrative order = ``(chapter, position_pct, rowid)`` over active scenes — the same
spine ``SceneGraph.list_scenes`` walks (the gold-bank loader sets both fields with
no ties). A scene missing from the order (removed / null keys) sorts last so an
edge into it is reported, not silently dropped.

Read-only: opens the SQLite DB in ``mode=ro`` via stdlib ``sqlite3`` only — it does
NOT import ``scene_graph`` (which pulls in neo4j), so it runs under system python.
Report-only by default (always exit 0); ``--strict`` exits 1 on any BLOCKER. The
same report-only -> --strict -> council-ci-rung family as ``tools/leak_linter.py``
and ``tools/brief_render_validator.py``.

Usage:
  python3 continuity_verifier.py --project <id> [--summary] [--json] [--strict]
  python3 continuity_verifier.py --db /path/to/evolution.db [...]
"""
from __future__ import annotations

import argparse
import graphlib
import json
import os
import sqlite3
import sys

# The plot-clerk store root (mirrors scene_graph._db_path: <plot-clerk>/projects/<id>/evolution.db).
HERE = os.path.dirname(os.path.abspath(__file__))            # tools/
ROOT = os.path.dirname(HERE)                                 # repo root
PLOT_CLERK = os.path.join(ROOT, "clerks", "plot-clerk")

BLOCKER, WARN = "BLOCKER", "WARN"

# A character_alive fact asserting the subject is NOT alive. The loader/registry
# store the value as free text, so match the dead pole conservatively.
_DEAD_VALUES = ("false", "dead", "deceased", "killed", "no")


PROJECTS_DIR = os.path.join(PLOT_CLERK, "projects")

# Non-linear / frame-narrative opt-out. For works whose NARRATION order
# != fabula (story) time, the status-contradiction rule false-positives (a death
# narrated by prolepsis before story-earlier scenes where the subject is alive).
# Until the verifier is fabula-time aware, status-contradiction findings on these
# works are demoted BLOCKER -> WARN (still printed, no longer gating). Scoped to
# status-contradiction only; dag-cycle / backward-requires stay hard BLOCKERs.
NONLINEAR_REGISTRY = os.path.join(HERE, "data", "nonlinear_works.json")


def load_nonlinear_works() -> dict[str, str]:
    """slug -> reason for every registered non-linear / frame work (or {})."""
    try:
        with open(NONLINEAR_REGISTRY, encoding="utf-8") as fh:
            return dict(json.load(fh).get("non_linear", {}))
    except (OSError, ValueError):
        return {}


def slug_for_db(db_path: str) -> str:
    """The work slug for a DB at projects/<slug>/evolution.db (the parent dir).

    Test copies / gold-bank populates live elsewhere, so their slug won't match the
    registry and they keep full BLOCKER semantics — the opt-out only touches real
    persisted project DBs by name."""
    return os.path.basename(os.path.dirname(os.path.abspath(db_path)))


def db_path_for_project(project_id: str) -> str:
    return os.path.join(PROJECTS_DIR, project_id, "evolution.db")


def all_project_dbs() -> list[tuple[str, str]]:
    """Every persisted plot-clerk project carrying an evolution.db, sorted.

    Non-project dirs (e.g. ``_fanout_logs``) carry no evolution.db and drop out."""
    out: list[tuple[str, str]] = []
    if not os.path.isdir(PROJECTS_DIR):
        return out
    for name in sorted(os.listdir(PROJECTS_DIR)):
        dbp = os.path.join(PROJECTS_DIR, name, "evolution.db")
        if os.path.exists(dbp):
            out.append((name, dbp))
    return out


def _connect_ro(db_path: str) -> sqlite3.Connection:
    """Open the DB strictly read-only (the verifier never writes)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ── narrative order ───────────────────────────────────────────────────────────

def narrative_rank(conn: sqlite3.Connection) -> dict[str, int]:
    """Map scene_id -> ordinal position in narrative order (active scenes).

    Order = (chapter, position_pct, rowid), the same spine list_scenes walks.
    NULL chapter/position_pct sort last (a malformed scene is reported, not
    silently treated as scene 0)."""
    rows = conn.execute(
        "SELECT id, chapter, position_pct FROM scenes "
        "WHERE status = 'active' ORDER BY rowid"
    ).fetchall()

    def key(r):
        ch = r["chapter"] if r["chapter"] is not None else float("inf")
        pct = r["position_pct"] if r["position_pct"] is not None else float("inf")
        return (ch, pct)

    ordered = sorted(rows, key=key)
    return {r["id"]: i for i, r in enumerate(ordered)}


# ── check (a): validity-interval / status contradictions ───────────────────────

def check_status_contradictions(conn: sqlite3.Connection,
                                 rank: dict[str, int]) -> list[tuple]:
    findings: list[tuple] = []

    # (a1) character_alive=dead, then the same subject acts later in the story.
    dead_rows = conn.execute(
        "SELECT id, subject, value, introduced_in FROM facts "
        "WHERE fact_type = 'character_alive'"
    ).fetchall()
    for d in dead_rows:
        if not any(tok in (d["value"] or "").strip().lower() for tok in _DEAD_VALUES):
            continue
        death_rank = rank.get(d["introduced_in"])
        if death_rank is None:
            continue
        subject = d["subject"]

        # The same subject as the subject of ANY fact introduced strictly later.
        later_facts = conn.execute(
            "SELECT id, fact_type, value, introduced_in FROM facts WHERE subject = ?",
            (subject,),
        ).fetchall()
        for f in later_facts:
            if f["id"] == d["id"]:
                continue
            # A later character_alive fact that RE-ASSERTS death is not a
            # contradiction: restating a death in a later scene (e.g. the corpse
            # being handled) is consistent, not a resurrection. Only a status
            # CHANGE (alive after dead) or the subject otherwise acting flags.
            if f["fact_type"] == "character_alive" and any(
                tok in (f["value"] or "").strip().lower() for tok in _DEAD_VALUES
            ):
                continue
            r = rank.get(f["introduced_in"])
            if r is not None and r > death_rank:
                findings.append((
                    BLOCKER, "status-contradiction", f["introduced_in"],
                    f"'{subject}' acts (fact #{f['id']} {f['fact_type']}) in a scene "
                    f"after character_alive=dead (fact #{d['id']}) introduced in "
                    f"'{d['introduced_in']}'",
                ))

        # The same subject as a spatial-relation subject in a later scene.
        sp = conn.execute(
            "SELECT id, scene_id, relation_type FROM spatial_relations WHERE subject = ?",
            (subject,),
        ).fetchall()
        for s in sp:
            r = rank.get(s["scene_id"])
            if r is not None and r > death_rank:
                findings.append((
                    BLOCKER, "status-contradiction", s["scene_id"],
                    f"'{subject}' appears ({s['relation_type']}, spatial #{s['id']}) "
                    f"in a scene after character_alive=dead (fact #{d['id']})",
                ))

    # (a2) a non-active (invalidated/retired) fact consumed in a scene strictly
    # later than where it was introduced — referenced after its status flipped.
    inactive = conn.execute(
        "SELECT id, subject, predicate, status, introduced_in, consumed_in "
        "FROM facts WHERE status != 'active'"
    ).fetchall()
    for f in inactive:
        intro_rank = rank.get(f["introduced_in"])
        try:
            consumed = json.loads(f["consumed_in"] or "[]")
        except (ValueError, TypeError):
            consumed = []
        for scene_id in consumed:
            r = rank.get(scene_id)
            if r is not None and intro_rank is not None and r > intro_rank:
                findings.append((
                    BLOCKER, "status-contradiction", scene_id,
                    f"fact #{f['id']} ({f['subject']}/{f['predicate']}, "
                    f"status={f['status']}) consumed after it was invalidated",
                ))
    return findings


# ── check (b): backward requires_fact edges ────────────────────────────────────

def check_backward_requires(conn: sqlite3.Connection,
                            rank: dict[str, int]) -> list[tuple]:
    findings: list[tuple] = []
    rows = conn.execute(
        "SELECT id, from_scene, to_scene FROM scene_dependencies "
        "WHERE dep_type = 'requires_fact'"
    ).fetchall()
    for e in rows:
        provider = rank.get(e["from_scene"])   # scene that introduces the fact
        requirer = rank.get(e["to_scene"])     # scene that requires it
        if provider is None or requirer is None:
            continue
        if provider > requirer:
            findings.append((
                BLOCKER, "backward-requires", e["to_scene"],
                f"requires_fact edge #{e['id']}: required fact is introduced in "
                f"'{e['from_scene']}' (pos {provider}) LATER than the requiring "
                f"scene '{e['to_scene']}' (pos {requirer})",
            ))
    return findings


# ── check (c): DAG cycles over scene_dependencies ──────────────────────────────

def check_dag_cycles(conn: sqlite3.Connection) -> list[tuple]:
    rows = conn.execute(
        "SELECT from_scene, to_scene FROM scene_dependencies"
    ).fetchall()
    # TopologicalSorter: add(node, *predecessors). An edge from_scene -> to_scene
    # means to_scene depends on from_scene, so from_scene is a predecessor.
    ts = graphlib.TopologicalSorter()
    nodes = set()
    for e in rows:
        nodes.add(e["from_scene"])
        nodes.add(e["to_scene"])
        ts.add(e["to_scene"], e["from_scene"])
    for n in nodes:
        ts.add(n)
    try:
        ts.prepare()
    except graphlib.CycleError as exc:
        # exc.args[1] is the cycle as a node list (last repeats the first).
        cycle = exc.args[1] if len(exc.args) > 1 else []
        scene = cycle[0] if cycle else None
        return [(
            BLOCKER, "dag-cycle", scene,
            "dependency cycle: " + " -> ".join(str(c) for c in cycle),
        )]
    return []


# ── orchestration ───────────────────────────────────────────────────────────

def verify(db_path: str) -> dict:
    conn = _connect_ro(db_path)
    try:
        rank = narrative_rank(conn)
        findings: list[tuple] = []
        findings += check_status_contradictions(conn, rank)
        findings += check_backward_requires(conn, rank)
        findings += check_dag_cycles(conn)
        scenes = conn.execute(
            "SELECT COUNT(*) FROM scenes WHERE status='active'").fetchone()[0]
        deps = conn.execute("SELECT COUNT(*) FROM scene_dependencies").fetchone()[0]
        facts = conn.execute(
            "SELECT COUNT(*) FROM facts WHERE status='active'").fetchone()[0]
    finally:
        conn.close()

    # Non-linear opt-out: on a registered frame work, demote status-contradiction
    # findings BLOCKER -> WARN (they still print; they no longer gate). Narration
    # order != fabula time there, so those findings are not trustworthy as BLOCKERs.
    nonlinear = load_nonlinear_works()
    opted_out = slug_for_db(db_path) in nonlinear
    if opted_out:
        findings = [
            (WARN, rule, sid, f"[non-linear opt-out] {detail}")
            if sev == BLOCKER and rule == "status-contradiction"
            else (sev, rule, sid, detail)
            for sev, rule, sid, detail in findings
        ]

    blockers = [f for f in findings if f[0] == BLOCKER]
    by_rule: dict[str, int] = {}
    for sev, rule, *_ in findings:
        by_rule[rule] = by_rule.get(rule, 0) + 1
    return {
        "db": db_path, "scenes": scenes, "dependencies": deps, "facts": facts,
        "findings": findings, "blockers": blockers, "by_rule": by_rule,
        "opted_out": opted_out, "exit_code": 1 if blockers else 0,
    }


def render(report: dict, summary: bool = False) -> str:
    blk = report["blockers"]
    warns = [f for f in report["findings"] if f[0] == WARN]
    lines = ["=== continuity verifier (B3 Stage-0) ==="]
    lines.append(
        f"db: {report['db']} — {report['scenes']} scene(s), "
        f"{report['dependencies']} dep(s), {report['facts']} fact(s)")
    lines.append(f"verdict: {'❌ DEFECTS' if blk else '✅ CLEAN'} "
                 f"({len(blk)} blocker(s), {len(warns)} warn(s))"
                 f"{'  [non-linear opt-out: status-contradiction -> WARN]' if report.get('opted_out') else ''}")
    if report["by_rule"]:
        lines.append("  by rule: " + ", ".join(
            f"{r}={n}" for r, n in sorted(report["by_rule"].items())))
    if summary:
        return "\n".join(lines)
    for sev, rule, sid, detail in report["findings"]:
        loc = sid if sid else "<none>"
        lines.append(f"  [{sev:<7}] ({rule}) {loc} — {detail}")
    return "\n".join(lines)


def _run_all(strict: bool, as_json: bool) -> int:
    """council-ci mode: verify every persisted plot-clerk project DB.

    Mirrors brief_render_validator --all: report-only prints a per-project verdict
    line and always exits 0; --strict exits 1 if ANY project carries a BLOCKER.
    The dag-cycle check is meaningful even where facts are absent (every project
    carries timeline scene_dependencies), so this is a real corpus-wide gate."""
    projects = all_project_dbs()
    reports = [(proj, verify(dbp)) for proj, dbp in projects]
    total_blk = sum(len(r["blockers"]) for _, r in reports)

    if as_json:
        print(json.dumps({
            "projects": len(reports), "blockers": total_blk,
            "by_project": {
                proj: {"blockers": len(r["blockers"]), "by_rule": r["by_rule"],
                       "scenes": r["scenes"], "dependencies": r["dependencies"],
                       "facts": r["facts"], "opted_out": r.get("opted_out", False)}
                for proj, r in reports},
        }, ensure_ascii=False, indent=2))
    else:
        print("=== continuity verifier --all (plot-clerk projects) ===")
        for proj, r in reports:
            mark = "❌" if r["blockers"] else "✅"
            tag = "  [non-linear opt-out]" if r.get("opted_out") else ""
            print(f"{mark} {proj:<24} {len(r['blockers'])} blocker(s)  "
                  f"({r['scenes']} sc / {r['dependencies']} dep / {r['facts']} facts){tag}")
            for sev, rule, sid, detail in r["blockers"]:
                print(f"    [{sev}] ({rule}) {sid} — {detail}")
        print(f"--- {len(reports)} project(s), {total_blk} blocker(s) "
              f"{'❌ DEFECTS' if total_blk else '✅ CLEAN'} ---")
    return (1 if total_blk else 0) if strict else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--project", help="SceneGraph project_id under clerks/plot-clerk/projects/")
    g.add_argument("--db", help="explicit path to an evolution.db")
    g.add_argument("--all", action="store_true",
                   help="verify EVERY persisted plot-clerk project DB (council-ci mode)")
    ap.add_argument("--summary", action="store_true", help="verdict + per-rule counts only")
    ap.add_argument("--json", action="store_true", help="emit findings as JSON")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on any BLOCKER (default: report-only, always exit 0)")
    args = ap.parse_args(argv)

    if args.all:
        return _run_all(strict=args.strict, as_json=args.json)

    db_path = args.db or db_path_for_project(args.project)
    if not os.path.exists(db_path):
        print(json.dumps({"error": f"no evolution.db at {db_path}"}))
        return 2

    report = verify(db_path)
    if args.json:
        print(json.dumps({
            "db": report["db"], "scenes": report["scenes"],
            "dependencies": report["dependencies"], "facts": report["facts"],
            "by_rule": report["by_rule"], "opted_out": report["opted_out"],
            "exit_code": report["exit_code"],
            "findings": [{"severity": s, "rule": r, "scene_or_fact": sid, "detail": d}
                         for s, r, sid, d in report["findings"]],
        }, ensure_ascii=False, indent=2))
    else:
        print(render(report, summary=args.summary))
    return report["exit_code"] if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
