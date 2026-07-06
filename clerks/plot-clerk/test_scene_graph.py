"""Tests for the Stage-0 spatial scene ontology additions to scene_graph.py
(T-4.2.10.A): the `source_layer` discriminator + the spatial_relations table.

SQLite-only — no Neo4j required (get_driver only connects when called).
Run: ./venv/bin/python test_scene_graph.py
"""
import os
import sqlite3
import tempfile

import scene_graph
from scene_graph import SceneGraph, SPATIAL_RELATION_TYPES

_PASS = 0
_FAIL = 0


def check(cond, label):
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  ok   {label}")
    else:
        _FAIL += 1
        print(f"  FAIL {label}")


def _fresh_graph(tmp, project_id="t"):
    """A SceneGraph rooted in a temp dir so we never touch real projects/."""
    scene_graph.DB_DIR = tmp
    return SceneGraph(project_id)


# ── source_layer ──────────────────────────────────────────────────────

def test_source_layer_default():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "summary")
        check(g.get_scene("s1")["source_layer"] == "actual",
              "add_scene defaults source_layer to 'actual'")
        g.close()


def test_source_layer_explicit():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum", source_layer="intended")
        g.add_scene("s2", 1, "T", "sum", source_layer="simulated")
        check(g.get_scene("s1")["source_layer"] == "intended",
              "add_scene stores source_layer='intended'")
        check(g.get_scene("s2")["source_layer"] == "simulated",
              "add_scene stores source_layer='simulated'")
        g.close()


def test_source_layer_update():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum")  # actual
        changes = g.update_scene("s1", source_layer="intended")
        check(changes.get("source_layer", {}).get("new") == "intended",
              "update_scene reports the source_layer change")
        check(g.get_scene("s1")["source_layer"] == "intended",
              "update_scene persists source_layer")
        g.close()


def test_backward_compat_migration():
    """A project DB created before source_layer existed must migrate on open
    and default its pre-existing rows to 'actual' — no data loss."""
    with tempfile.TemporaryDirectory() as tmp:
        # Hand-build an OLD scenes table (no source_layer) + an existing row,
        # at the exact path _db_path(project_id) will open (nested in projects/).
        scene_graph.DB_DIR = tmp
        proj_dir = os.path.join(tmp, "projects", "old")
        os.makedirs(proj_dir)
        db = os.path.join(proj_dir, "evolution.db")
        c = sqlite3.connect(db)
        c.executescript("""
            CREATE TABLE scenes (
                id TEXT PRIMARY KEY, chapter INTEGER, title TEXT NOT NULL,
                summary TEXT NOT NULL, position_pct REAL, pov TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            INSERT INTO scenes VALUES
                ('old1', 1, 'Old', 'pre-migration row', NULL, NULL,
                 'active', '2026-01-01', '2026-01-01');
        """)
        c.commit()
        c.close()

        g = _fresh_graph(tmp, project_id="old")  # _init_db → _migrate runs
        cols = {r["name"] for r in g.conn.execute("PRAGMA table_info(scenes)")}
        check("source_layer" in cols, "migration adds source_layer column")
        check(g.get_scene("old1")["source_layer"] == "actual",
              "pre-existing row defaults to 'actual' after migration")
        # And the migrated DB still accepts new writes through the column.
        g.add_scene("new1", 2, "New", "post-migration", source_layer="intended")
        check(g.get_scene("new1")["source_layer"] == "intended",
              "migrated DB accepts source_layer on new writes")
        g.close()


# ── spatial relations ──────────────────────────────────────────────────

def test_spatial_all_types():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum")
        for rtype in SPATIAL_RELATION_TYPES:
            g.add_spatial_relation("s1", rtype, "Bastian", "Velmar",
                                   description=f"{rtype} desc")
        rels = g.get_spatial_relations("s1")
        check(len(rels) == len(SPATIAL_RELATION_TYPES),
              f"all {len(SPATIAL_RELATION_TYPES)} spatial relation types persist")
        check({r["relation_type"] for r in rels} == set(SPATIAL_RELATION_TYPES),
              "every relation_type round-trips")
        g.close()


def test_spatial_filter_by_type():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum")
        g.add_spatial_relation("s1", "AT", "Bastian", "Velmar")
        g.add_spatial_relation("s1", "HOLDS", "Bastian", "blade")
        at = g.get_spatial_relations("s1", relation_type="AT")
        check(len(at) == 1 and at[0]["object"] == "Velmar",
              "get_spatial_relations filters by relation_type")
        g.close()


def test_spatial_unknown_type_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum")
        try:
            g.add_spatial_relation("s1", "BENEATH", "a", "b")
            check(False, "unknown relation type should raise ValueError")
        except ValueError:
            check(True, "unknown relation type raises ValueError")
        g.close()


def test_spatial_dedup():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum")
        g.add_spatial_relation("s1", "AT", "Bastian", "Velmar")
        g.add_spatial_relation("s1", "AT", "Bastian", "Velmar")  # dup → ignored
        check(len(g.get_spatial_relations("s1")) == 1,
              "duplicate spatial relation is de-duplicated (INSERT OR IGNORE)")
        g.close()


def test_spatial_scoped_to_scene():
    with tempfile.TemporaryDirectory() as tmp:
        g = _fresh_graph(tmp)
        g.add_scene("s1", 1, "T", "sum")
        g.add_scene("s2", 1, "T", "sum")
        g.add_spatial_relation("s1", "AT", "Bastian", "Velmar")
        check(g.get_spatial_relations("s2") == [],
              "spatial relations are scene-scoped (none leak to other scenes)")
        g.close()


def _run_all():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print(f"\n{_PASS} passed, {_FAIL} failed")
    return _FAIL == 0


if __name__ == "__main__":
    raise SystemExit(0 if _run_all() else 1)
