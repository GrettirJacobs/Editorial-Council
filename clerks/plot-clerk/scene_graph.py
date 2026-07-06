"""Scene graph + fact registry for Evolution mode.

Layer A: Scene graph in Neo4j — scenes as nodes with typed dependency edges.
Layer B: Fact registry in SQLite — character states, knowledge, locations tracked per scene.

Together these two layers answer: "I changed scene X — what breaks?"
"""
import json
import os
import sqlite3
from datetime import datetime, timezone

from knowledge_base import get_driver as get_neo4j_driver

DB_DIR = os.path.dirname(os.path.abspath(__file__))


def _db_path(project_id: str) -> str:
    d = os.path.join(DB_DIR, "projects", project_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "evolution.db")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _init_db(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS scenes (
            id TEXT PRIMARY KEY,
            chapter INTEGER,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            position_pct REAL DEFAULT NULL,
            pov TEXT DEFAULT NULL,
            source_layer TEXT NOT NULL DEFAULT 'actual',
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS scene_dependencies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            from_scene TEXT NOT NULL,
            to_scene TEXT NOT NULL,
            dep_type TEXT NOT NULL,
            description TEXT DEFAULT NULL,
            FOREIGN KEY (from_scene) REFERENCES scenes(id),
            FOREIGN KEY (to_scene) REFERENCES scenes(id),
            UNIQUE(from_scene, to_scene, dep_type)
        );
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact_type TEXT NOT NULL,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            value TEXT NOT NULL,
            introduced_in TEXT NOT NULL,
            consumed_in TEXT DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'active',
            FOREIGN KEY (introduced_in) REFERENCES scenes(id)
        );
        CREATE TABLE IF NOT EXISTS change_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            scene_id TEXT DEFAULT NULL,
            payload_json TEXT NOT NULL,
            branch TEXT NOT NULL DEFAULT 'main',
            timestamp TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS branches (
            name TEXT PRIMARY KEY,
            forked_from TEXT NOT NULL DEFAULT 'main',
            forked_at_event INTEGER,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        );
        CREATE TABLE IF NOT EXISTS spatial_relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scene_id TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            subject TEXT NOT NULL,
            object TEXT NOT NULL,
            description TEXT DEFAULT NULL,
            FOREIGN KEY (scene_id) REFERENCES scenes(id),
            UNIQUE(scene_id, relation_type, subject, object)
        );
    """)
    _migrate(conn)


def _migrate(conn: sqlite3.Connection):
    """Additive, backward-compatible migrations for DBs created before a
    column existed. CREATE TABLE IF NOT EXISTS does not add columns to an
    already-existing table, so older project DBs need the ALTER explicitly."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(scenes)")}
    if "source_layer" not in cols:
        conn.execute(
            "ALTER TABLE scenes ADD COLUMN source_layer TEXT NOT NULL DEFAULT 'actual'"
        )
        conn.commit()


# ─── Dependency types ─────────────────────────────────────────────────

DEP_TYPES = {
    "depends_on": "Scene B structurally depends on scene A",
    "reveals_fact": "Scene A reveals a fact that scene B uses",
    "requires_fact": "Scene B requires a fact introduced in scene A",
    "motivates": "Event in scene A motivates character action in scene B",
    "foreshadows": "Scene A foreshadows events in scene B",
    "timeline": "Scene A must occur before scene B chronologically",
}

# ─── Fact types ───────────────────────────────────────────────────────

FACT_TYPES = {
    "character_alive": "Whether a character is alive",
    "character_location": "Where a character is located",
    "character_knows": "What a character knows (secrets, information)",
    "character_emotion": "A character's emotional state",
    "character_has": "What a character possesses",
    "character_relationship": "Relationship between characters",
    "world_state": "A fact about the world/setting",
    "secret_revealed": "A secret has been revealed to someone",
    "plot_event": "A significant plot event has occurred",
}

# ─── Spatial relation types (Stage-0 spatial scene ontology) ──────────
# Scene-scoped spatial facts: who/what is where, holding what, facing whom.
# These describe the physical staging of a scene, distinct from the
# narrative DEP_TYPES (scene↔scene) and the state FACT_TYPES (per-scene state).

SPATIAL_RELATION_TYPES = {
    "AT": "Subject (character/object) is located at object (a place) in the scene",
    "HOLDS": "Subject (character) is holding/possessing object (an item)",
    "FACING": "Subject is oriented toward object (a character/direction)",
    "ADJACENT_TO": "Subject (place) is spatially adjacent to object (place)",
    "ON_STAGE": "Subject (entity) is present/visible in the scene (object = scene framing)",
}


class SceneGraph:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.conn = sqlite3.connect(_db_path(project_id))
        self.conn.row_factory = sqlite3.Row
        _init_db(self.conn)

    def close(self):
        self.conn.close()

    # ── Scenes ────────────────────────────────────────────────────

    def add_scene(self, scene_id: str, chapter: int, title: str,
                  summary: str, position_pct: float = None,
                  pov: str = None, source_layer: str = "actual") -> str:
        now = _now()
        self.conn.execute(
            "INSERT OR REPLACE INTO scenes "
            "(id, chapter, title, summary, position_pct, pov, source_layer, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
            (scene_id, chapter, title, summary, position_pct, pov, source_layer, now, now),
        )
        self._log_event("scene_added", scene_id, {
            "chapter": chapter, "title": title, "summary": summary,
            "source_layer": source_layer,
        })
        self.conn.commit()
        return scene_id

    def update_scene(self, scene_id: str, **kwargs) -> dict:
        """Update scene fields. Returns dict of what changed."""
        row = self.conn.execute(
            "SELECT * FROM scenes WHERE id = ?", (scene_id,)
        ).fetchone()
        if not row:
            return {"error": f"Scene {scene_id} not found"}

        changes = {}
        for field in ["title", "summary", "chapter", "position_pct", "pov", "source_layer"]:
            if field in kwargs and kwargs[field] != row[field]:
                changes[field] = {"old": row[field], "new": kwargs[field]}

        if not changes:
            return {"message": "No changes detected"}

        sets = ", ".join(f"{k} = ?" for k in kwargs if k in changes)
        vals = [kwargs[k] for k in kwargs if k in changes]
        vals.append(_now())
        vals.append(scene_id)
        self.conn.execute(
            f"UPDATE scenes SET {sets}, updated_at = ? WHERE id = ?", vals,
        )
        self._log_event("scene_changed", scene_id, {"changes": changes})
        self.conn.commit()
        return changes

    def remove_scene(self, scene_id: str, reason: str = ""):
        self.conn.execute(
            "UPDATE scenes SET status = 'removed' WHERE id = ?", (scene_id,)
        )
        self._log_event("scene_removed", scene_id, {"reason": reason})
        self.conn.commit()

    def get_scene(self, scene_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM scenes WHERE id = ?", (scene_id,)
        ).fetchone()
        if not row:
            return None
        return dict(row)

    def list_scenes(self, active_only: bool = True) -> list[dict]:
        query = "SELECT * FROM scenes"
        if active_only:
            query += " WHERE status = 'active'"
        query += " ORDER BY chapter, position_pct"
        return [dict(r) for r in self.conn.execute(query).fetchall()]

    # ── Dependencies ──────────────────────────────────────────────

    def add_dependency(self, from_scene: str, to_scene: str,
                       dep_type: str, description: str = None) -> int:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO scene_dependencies "
            "(from_scene, to_scene, dep_type, description) VALUES (?, ?, ?, ?)",
            (from_scene, to_scene, dep_type, description),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_dependents(self, scene_id: str, max_hops: int = 3) -> list[dict]:
        """Find all scenes that transitively depend on the given scene."""
        visited = set()
        results = []
        queue = [(scene_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_hops:
                continue
            visited.add(current)

            rows = self.conn.execute(
                "SELECT sd.*, s.title, s.chapter, s.summary "
                "FROM scene_dependencies sd "
                "JOIN scenes s ON s.id = sd.to_scene "
                "WHERE sd.from_scene = ? AND s.status = 'active'",
                (current,),
            ).fetchall()

            for r in rows:
                if r["to_scene"] not in visited:
                    results.append({
                        "scene_id": r["to_scene"],
                        "title": r["title"],
                        "chapter": r["chapter"],
                        "dep_type": r["dep_type"],
                        "description": r["description"],
                        "depth": depth + 1,
                        "summary": r["summary"],
                    })
                    queue.append((r["to_scene"], depth + 1))

        return results

    def list_dependencies(self, scene_id: str = None) -> list[dict]:
        if scene_id:
            rows = self.conn.execute(
                "SELECT * FROM scene_dependencies WHERE from_scene = ? OR to_scene = ?",
                (scene_id, scene_id),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM scene_dependencies"
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Facts ─────────────────────────────────────────────────────

    def add_fact(self, fact_type: str, subject: str, predicate: str,
                 value: str, introduced_in: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO facts (fact_type, subject, predicate, value, introduced_in) "
            "VALUES (?, ?, ?, ?, ?)",
            (fact_type, subject, predicate, value, introduced_in),
        )
        self._log_event("fact_added", introduced_in, {
            "fact_id": cur.lastrowid, "type": fact_type,
            "subject": subject, "predicate": predicate, "value": value,
        })
        self.conn.commit()
        return cur.lastrowid

    def consume_fact(self, fact_id: int, scene_id: str):
        """Mark a fact as consumed (used) in a scene."""
        row = self.conn.execute(
            "SELECT consumed_in FROM facts WHERE id = ?", (fact_id,)
        ).fetchone()
        if row:
            consumed = json.loads(row["consumed_in"])
            if scene_id not in consumed:
                consumed.append(scene_id)
                self.conn.execute(
                    "UPDATE facts SET consumed_in = ? WHERE id = ?",
                    (json.dumps(consumed), fact_id),
                )
                self.conn.commit()

    def get_facts_introduced_in(self, scene_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE introduced_in = ? AND status = 'active'",
            (scene_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_facts_consumed_in(self, scene_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE status = 'active'",
        ).fetchall()
        results = []
        for r in rows:
            consumed = json.loads(r["consumed_in"])
            if scene_id in consumed:
                results.append(dict(r))
        return results

    def find_facts_by_subject(self, subject: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE subject = ? AND status = 'active' "
            "ORDER BY id",
            (subject,),
        ).fetchall()
        return [dict(r) for r in rows]

    def invalidate_fact(self, fact_id: int, reason: str = ""):
        self.conn.execute(
            "UPDATE facts SET status = 'invalidated' WHERE id = ?",
            (fact_id,),
        )
        self._log_event("fact_invalidated", None, {
            "fact_id": fact_id, "reason": reason,
        })
        self.conn.commit()

    def find_downstream_fact_consumers(self, scene_id: str) -> list[dict]:
        """Find all scenes that consume facts introduced in the given scene."""
        facts = self.get_facts_introduced_in(scene_id)
        consumers = []
        seen = set()
        for f in facts:
            consumed_in = json.loads(f["consumed_in"])
            for consumer_scene in consumed_in:
                if consumer_scene not in seen:
                    seen.add(consumer_scene)
                    scene = self.get_scene(consumer_scene)
                    if scene and scene["status"] == "active":
                        consumers.append({
                            "scene_id": consumer_scene,
                            "title": scene["title"],
                            "chapter": scene["chapter"],
                            "fact": f"{f['subject']} {f['predicate']} {f['value']}",
                            "fact_type": f["fact_type"],
                        })
        return consumers

    # ── Spatial relations (Stage-0 spatial scene ontology) ────────

    def add_spatial_relation(self, scene_id: str, relation_type: str,
                             subject: str, object: str,
                             description: str = None) -> int:
        if relation_type not in SPATIAL_RELATION_TYPES:
            raise ValueError(f"Unknown spatial relation type: {relation_type}")
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO spatial_relations "
            "(scene_id, relation_type, subject, object, description) "
            "VALUES (?, ?, ?, ?, ?)",
            (scene_id, relation_type, subject, object, description),
        )
        self._log_event("spatial_relation_added", scene_id, {
            "relation_type": relation_type, "subject": subject,
            "object": object,
        })
        self.conn.commit()
        return cur.lastrowid

    def get_spatial_relations(self, scene_id: str,
                              relation_type: str = None) -> list[dict]:
        if relation_type:
            rows = self.conn.execute(
                "SELECT * FROM spatial_relations "
                "WHERE scene_id = ? AND relation_type = ? ORDER BY id",
                (scene_id, relation_type),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM spatial_relations WHERE scene_id = ? ORDER BY id",
                (scene_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Change Events (ESAA) ──────────────────────────────────────

    def _log_event(self, event_type: str, scene_id: str | None, payload: dict,
                   branch: str = "main"):
        self.conn.execute(
            "INSERT INTO change_events "
            "(event_type, scene_id, payload_json, branch, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_type, scene_id, json.dumps(payload), branch, _now()),
        )

    def list_events(self, branch: str = "main", limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM change_events WHERE branch = ? "
            "ORDER BY id DESC LIMIT ?",
            (branch, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ── Branches (What-If) ────────────────────────────────────────

    def create_branch(self, name: str) -> str:
        latest_event = self.conn.execute(
            "SELECT MAX(id) FROM change_events WHERE branch = 'main'"
        ).fetchone()[0]
        self.conn.execute(
            "INSERT INTO branches (name, forked_from, forked_at_event, created_at, status) "
            "VALUES (?, 'main', ?, ?, 'active')",
            (name, latest_event, _now()),
        )
        self.conn.commit()
        return name

    def list_branches(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM branches ORDER BY created_at"
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Neo4j Sync ────────────────────────────────────────────────

    def sync_to_neo4j(self):
        """Push scene graph to Neo4j for graph-based querying."""
        driver = get_neo4j_driver()
        scenes = self.list_scenes()
        deps = self.list_dependencies()

        with driver.session() as s:
            for sc in scenes:
                s.run(
                    "MERGE (sc:Scene {id: $id, project: $proj}) "
                    "SET sc.title = $title, sc.chapter = $ch, "
                    "sc.summary = $sum, sc.position_pct = $pos, sc.pov = $pov, "
                    "sc.source_layer = $layer",
                    id=sc["id"], proj=self.project_id,
                    title=sc["title"], ch=sc["chapter"],
                    sum=sc["summary"], pos=sc["position_pct"],
                    pov=sc["pov"], layer=sc["source_layer"],
                )
                for sr in self.get_spatial_relations(sc["id"]):
                    s.run(
                        "MERGE (e1:Entity {key: $subj, project: $proj}) "
                        "MERGE (e2:Entity {key: $obj, project: $proj}) "
                        "MERGE (e1)-[r:SPATIAL {type: $rtype, scene: $scene}]->(e2) "
                        "SET r.description = $desc",
                        subj=sr["subject"], obj=sr["object"],
                        proj=self.project_id, rtype=sr["relation_type"],
                        scene=sr["scene_id"], desc=sr["description"],
                    )
            for dep in deps:
                s.run(
                    "MATCH (a:Scene {id: $from, project: $proj}), "
                    "      (b:Scene {id: $to, project: $proj}) "
                    "MERGE (a)-[r:DEPENDS {type: $dtype}]->(b) "
                    "SET r.description = $desc",
                    **{"from": dep["from_scene"], "to": dep["to_scene"],
                       "proj": self.project_id, "dtype": dep["dep_type"],
                       "desc": dep["description"]},
                )
        driver.close()

    # ── Stats ─────────────────────────────────────────────────────

    def stats(self) -> dict:
        scenes = self.conn.execute(
            "SELECT COUNT(*) FROM scenes WHERE status='active'"
        ).fetchone()[0]
        deps = self.conn.execute(
            "SELECT COUNT(*) FROM scene_dependencies"
        ).fetchone()[0]
        facts = self.conn.execute(
            "SELECT COUNT(*) FROM facts WHERE status='active'"
        ).fetchone()[0]
        events = self.conn.execute(
            "SELECT COUNT(*) FROM change_events"
        ).fetchone()[0]
        branches = self.conn.execute(
            "SELECT COUNT(*) FROM branches WHERE status='active'"
        ).fetchone()[0]
        return {
            "scenes": scenes, "dependencies": deps,
            "facts": facts, "events": events, "branches": branches,
        }
