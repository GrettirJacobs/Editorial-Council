#!/usr/bin/env python3
"""Populate the Plot Knowledge Graph in Neo4j.

Idempotent — uses MERGE to avoid duplicates on re-run.
Run: python3 populate_knowledge_base.py [--reset]
"""
import argparse
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from graph_guard import confirm_destructive, snapshot_labels  # noqa: E402

# Load shared credentials (stdlib-only — no python-dotenv dependency)
_creds_path = Path.home() / ".config" / "openclaw" / "credentials.env"
if _creds_path.exists():
    for _line in _creds_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", os.getenv("NEO4J_PASSWORD"))

# The plot KB owns exactly these labels (the constraint set below). The reset
# is scoped to them — Neo4j CE has one shared database, and WB* worldbuilding
# nodes for every manuscript live alongside the plot KB (SF-15: the old
# `MATCH (n) DETACH DELETE n` dropped ALL of it).
PLOT_KB_LABELS = frozenset({
    "Framework", "Stage", "PlotDevice", "Archetype", "Genre",
    "CharacterRole", "ProppFunction", "PoltiSituation",
})
SNAPSHOT_DIR = Path(__file__).resolve().parent / "graph_snapshots"


def get_driver():
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    driver.verify_connectivity()
    return driver


def reset_db(driver, assume_yes: bool = False) -> bool:
    """Drop plot-KB nodes (and their relationships) — label-scoped, with
    count preview, typed confirmation, and a snapshot first (SF-15)."""
    labels = sorted(PLOT_KB_LABELS)
    with driver.session() as s:
        result = s.run(
            "MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) "
            "RETURN labels(n)[0] AS label, count(n) AS cnt ORDER BY label",
            labels=labels)
        counts = {r["label"]: r["cnt"] for r in result}
    if not counts:
        print("Plot KB is already empty — nothing to reset.")
        return True
    preview = [f"{label}: {cnt} nodes" for label, cnt in counts.items()]
    preview.append(f"TOTAL: {sum(counts.values())} nodes "
                   "(+ their relationships; WB* worldbuilding data untouched)")
    if not confirm_destructive("plot-kb", preview, assume_yes=assume_yes):
        return False
    snap = snapshot_labels(driver, PLOT_KB_LABELS, SNAPSHOT_DIR,
                           note="pre-reset snapshot (populate --reset)")
    print(f"Snapshot: {snap['path']} "
          f"({snap['node_count']} nodes, {snap['rel_count']} rels)")
    with driver.session() as s:
        s.run("MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) "
              "DETACH DELETE n", labels=labels)
    print("Plot KB reset (label-scoped).")
    return True


def create_constraints(driver):
    """Create uniqueness constraints for node types."""
    constraints = [
        ("Framework", "name"),
        ("Stage", "uid"),
        ("PlotDevice", "name"),
        ("Archetype", "name"),
        ("Genre", "name"),
        ("CharacterRole", "name"),
        ("ProppFunction", "number"),
        ("PoltiSituation", "number"),
    ]
    with driver.session() as s:
        for label, prop in constraints:
            s.run(
                f"CREATE CONSTRAINT IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
            )
    print(f"Created {len(constraints)} constraints.")


# ─── Propp's 31 Functions ────────────────────────────────────────────

PROPP_FUNCTIONS = [
    (1, "Absentation", "β", "A member of the family leaves the home.", "family_member"),
    (2, "Interdiction", "γ", "A prohibition or command is given to the hero.", "authority"),
    (3, "Violation", "δ", "The interdiction is violated.", "hero"),
    (4, "Reconnaissance", "ε", "The villain makes an attempt to get information.", "villain"),
    (5, "Delivery", "ζ", "The villain receives information about the victim.", "villain"),
    (6, "Trickery", "η", "The villain attempts to deceive the victim to take possession of them or their belongings.", "villain"),
    (7, "Complicity", "θ", "The victim is deceived and unwittingly helps the villain.", "hero"),
    (8, "Villainy", "A", "The villain causes harm or injury to a member of the family. (Or: a member of the family lacks something or desires something — Lack.)", "villain"),
    (9, "Mediation", "B", "Misfortune or lack is made known; the hero is approached with a request or command, and is allowed to go or dispatched.", "dispatcher"),
    (10, "Counteraction", "C", "The hero agrees to or decides upon counteraction.", "hero"),
    (11, "Departure", "↑", "The hero leaves home.", "hero"),
    (12, "First Donor Function", "D", "The hero is tested, interrogated, attacked, etc., which prepares the way for receiving a magical agent or helper.", "donor"),
    (13, "Hero's Reaction", "E", "The hero reacts to the actions of the future donor.", "hero"),
    (14, "Acquisition", "F", "The hero acquires the use of a magical agent.", "hero"),
    (15, "Guidance", "G", "The hero is transferred, delivered, or led to the whereabouts of the object of search.", "helper"),
    (16, "Struggle", "H", "The hero and the villain join in direct combat.", "hero"),
    (17, "Branding", "J", "The hero is branded or marked.", "hero"),
    (18, "Victory", "I", "The villain is defeated.", "hero"),
    (19, "Liquidation", "K", "The initial misfortune or lack is liquidated.", "hero"),
    (20, "Return", "↓", "The hero returns.", "hero"),
    (21, "Pursuit", "Pr", "The hero is pursued.", "villain"),
    (22, "Rescue", "Rs", "Rescue of the hero from pursuit.", "helper"),
    (23, "Unrecognized Arrival", "o", "The hero, unrecognized, arrives home or in another country.", "hero"),
    (24, "Unfounded Claims", "L", "A false hero presents unfounded claims.", "false_hero"),
    (25, "Difficult Task", "M", "A difficult task is proposed to the hero.", "dispatcher"),
    (26, "Solution", "N", "The task is resolved.", "hero"),
    (27, "Recognition", "Q", "The hero is recognized.", "hero"),
    (28, "Exposure", "Ex", "The false hero or villain is exposed.", "hero"),
    (29, "Transfiguration", "T", "The hero is given a new appearance.", "hero"),
    (30, "Punishment", "U", "The villain is punished.", "hero"),
    (31, "Wedding", "W", "The hero marries and ascends the throne.", "hero"),
]


def populate_propp(driver):
    with driver.session() as s:
        for num, name, symbol, desc, role in PROPP_FUNCTIONS:
            s.run(
                "MERGE (f:ProppFunction {number: $num}) "
                "SET f.name = $name, f.symbol = $symbol, "
                "f.description = $desc, f.character_role = $role",
                num=num, name=name, symbol=symbol, desc=desc, role=role,
            )
        # FOLLOWS chain
        for i in range(1, 31):
            s.run(
                "MATCH (a:ProppFunction {number: $a}), (b:ProppFunction {number: $b}) "
                "MERGE (a)-[:FOLLOWS]->(b)",
                a=i, b=i + 1,
            )
    print(f"Populated {len(PROPP_FUNCTIONS)} Propp functions.")


# ─── Polti's 36 Dramatic Situations ──────────────────────────────────

POLTI_SITUATIONS = [
    (1, "Supplication", "A persecuted person appeals to a power for deliverance.",
     ["persecutor", "suppliant", "power_in_authority"]),
    (2, "Deliverance", "An unfortunate is rescued.",
     ["threatener", "unfortunate", "rescuer"]),
    (3, "Crime Pursued by Vengeance", "A crime is committed and avenged.",
     ["criminal", "avenger"]),
    (4, "Vengeance Taken for Kin upon Kin", "Family members avenge wrongs against family.",
     ["avenging_kinsman", "guilty_kinsman", "relative"]),
    (5, "Pursuit", "A fugitive is pursued for transgression.",
     ["fugitive", "pursuer"]),
    (6, "Disaster", "A calamity befalls the characters.",
     ["vanquished_power", "victorious_enemy", "messenger"]),
    (7, "Falling Prey to Cruelty or Misfortune", "Someone suffers at another's hands or through fate.",
     ["unfortunate", "master_or_misfortune"]),
    (8, "Revolt", "A tyranny is overthrown.",
     ["tyrant", "conspirator"]),
    (9, "Daring Enterprise", "A bold leader undertakes a dangerous mission.",
     ["bold_leader", "object_of_enterprise", "adversary"]),
    (10, "Abduction", "Someone is carried off by force.",
     ["abductor", "abducted", "guardian"]),
    (11, "The Enigma", "A riddle or puzzle must be solved.",
     ["interrogator", "seeker", "problem"]),
    (12, "Obtaining", "One character tries to obtain something from another.",
     ["solicitor", "adversary_or_arbiter", "object_desired"]),
    (13, "Enmity of Kin", "Hatred between relatives.",
     ["malevolent_kinsman", "hated_kinsman"]),
    (14, "Rivalry of Kin", "Family members compete.",
     ["preferred_kinsman", "rejected_kinsman", "object_of_rivalry"]),
    (15, "Murderous Adultery", "An unfaithful spouse plots murder.",
     ["adulterer", "betrayed_spouse"]),
    (16, "Madness", "A character is driven mad.",
     ["madman", "victim_of_madness"]),
    (17, "Fatal Imprudence", "Curiosity or carelessness leads to disaster.",
     ["imprudent_person", "victim_or_lost_object"]),
    (18, "Involuntary Crimes of Love", "A character unknowingly commits a crime involving a loved one.",
     ["lover", "beloved", "revealer"]),
    (19, "Slaying of Kin Unrecognized", "A character kills a relative without knowing the relationship.",
     ["slayer", "unrecognized_victim"]),
    (20, "Self-Sacrifice for an Ideal", "A character sacrifices themselves for a cause.",
     ["hero", "ideal", "creditor_or_person_sacrificed_for"]),
    (21, "Self-Sacrifice for Kin", "A character sacrifices themselves for a relative.",
     ["hero", "kinsman", "creditor_or_person_sacrificed_for"]),
    (22, "All Sacrificed for Passion", "Everything is given up for love or desire.",
     ["lover", "object_of_passion", "person_or_thing_sacrificed"]),
    (23, "Necessity of Sacrificing Loved Ones", "A loved one must be sacrificed for duty or necessity.",
     ["hero", "beloved_victim", "necessity"]),
    (24, "Rivalry of Superior and Inferior", "An unequal rivalry.",
     ["superior_rival", "inferior_rival", "object_of_rivalry"]),
    (25, "Adultery", "An unfaithful spouse and the consequences.",
     ["deceived_spouse", "adulterer", "accomplice"]),
    (26, "Crimes of Love", "A character commits crimes driven by passion.",
     ["lover", "beloved"]),
    (27, "Discovery of the Dishonour of a Loved One", "A character learns of a loved one's shame.",
     ["discoverer", "guilty_one"]),
    (28, "Obstacles to Love", "Lovers face barriers to their union.",
     ["lover", "beloved", "obstacle"]),
    (29, "An Enemy Loved", "A character loves someone who is their enemy.",
     ["beloved_enemy", "lover", "hater"]),
    (30, "Ambition", "A character is driven by excessive ambition.",
     ["ambitious_person", "thing_coveted", "adversary"]),
    (31, "Conflict with a God", "A mortal struggles against divine power.",
     ["mortal", "immortal"]),
    (32, "Mistaken Jealousy", "Jealousy based on misunderstanding.",
     ["jealous_one", "object_of_jealousy", "supposed_accomplice", "cause_of_mistake"]),
    (33, "Erroneous Judgement", "A wrong judgement is made.",
     ["mistaken_one", "victim_of_mistake", "cause_of_mistake", "guilty_person"]),
    (34, "Remorse", "A character suffers from guilt over a past act.",
     ["culprit", "victim_or_sin", "interrogator"]),
    (35, "Recovery of a Lost One", "A lost person is found again.",
     ["seeker", "one_found"]),
    (36, "Loss of Loved Ones", "A loved one is lost.",
     ["kinsman_slain", "kinsman_spectator", "executioner"]),
]


def populate_polti(driver):
    with driver.session() as s:
        for num, name, desc, elements in POLTI_SITUATIONS:
            s.run(
                "MERGE (p:PoltiSituation {number: $num}) "
                "SET p.name = $name, p.description = $desc, "
                "p.elements = $elements",
                num=num, name=name, desc=desc, elements=elements,
            )
    print(f"Populated {len(POLTI_SITUATIONS)} Polti situations.")


# ─── Major Plot Frameworks ────────────────────────────────────────────

FRAMEWORKS = {
    "Three-Act Structure": {
        "tradition": "classical",
        "source_author": "Syd Field (formalized)",
        "source_year": 1979,
        "description": "Setup, confrontation, resolution. The foundational Western narrative structure.",
        "stages": [
            ("Act 1: Setup", 0.0, 0.25, "Introduce protagonist, world, and central conflict."),
            ("Inciting Incident", 0.10, 0.12, "The event that disrupts the status quo and launches the story."),
            ("Plot Point 1", 0.25, 0.25, "A turning point that spins the action in a new direction into Act 2."),
            ("Act 2: Confrontation", 0.25, 0.75, "Rising action. Protagonist faces escalating obstacles."),
            ("Midpoint", 0.50, 0.50, "A major shift — often a reversal or revelation that raises the stakes."),
            ("Plot Point 2", 0.75, 0.75, "Second turning point that launches Act 3."),
            ("Act 3: Resolution", 0.75, 1.0, "Climax and denouement. The conflict is resolved."),
            ("Climax", 0.85, 0.90, "The moment of highest tension where the central conflict is decided."),
            ("Denouement", 0.95, 1.0, "The aftermath. New equilibrium is established."),
        ],
    },
    "Freytag's Pyramid": {
        "tradition": "classical",
        "source_author": "Gustav Freytag",
        "source_year": 1863,
        "description": "Five-act dramatic structure with a single climax at the center. Exposition, rising action, climax, falling action, denouement.",
        "stages": [
            ("Exposition", 0.0, 0.20, "Introduction of characters, setting, and situation."),
            ("Rising Action", 0.20, 0.50, "Complications and conflicts develop, tension increases."),
            ("Climax", 0.50, 0.50, "The turning point — highest dramatic tension."),
            ("Falling Action", 0.50, 0.80, "Events unfold from the climax toward resolution."),
            ("Denouement", 0.80, 1.0, "Final resolution. Loose ends tied. New normal established."),
        ],
    },
    "Hero's Journey (Campbell/Vogler)": {
        "tradition": "modern",
        "source_author": "Joseph Campbell (1949) / Christopher Vogler (1990s)",
        "source_year": 1949,
        "description": "Cyclical monomyth: hero departs the ordinary world, faces trials, and returns transformed. Vogler distilled Campbell's 17 stages to 12.",
        "stages": [
            ("Ordinary World", 0.0, 0.08, "The hero's normal life before the adventure begins."),
            ("Call to Adventure", 0.08, 0.12, "The hero is presented with a challenge or quest."),
            ("Refusal of the Call", 0.12, 0.15, "The hero hesitates or expresses reluctance."),
            ("Meeting the Mentor", 0.15, 0.20, "The hero gains guidance, training, or equipment."),
            ("Crossing the Threshold", 0.20, 0.25, "The hero commits to the adventure and enters the special world."),
            ("Tests, Allies, Enemies", 0.25, 0.45, "The hero faces challenges, makes friends and foes."),
            ("Approach to the Inmost Cave", 0.45, 0.50, "The hero prepares for the major challenge."),
            ("The Ordeal", 0.50, 0.55, "The hero faces the greatest test — a death and rebirth moment."),
            ("Reward", 0.55, 0.65, "The hero takes possession of the treasure or achievement."),
            ("The Road Back", 0.65, 0.80, "The hero begins the journey home, often pursued."),
            ("Resurrection", 0.80, 0.90, "A final test where the hero is transformed."),
            ("Return with the Elixir", 0.90, 1.0, "The hero returns home changed, bearing gifts or wisdom."),
        ],
    },
    "Save the Cat Beat Sheet": {
        "tradition": "modern",
        "source_author": "Blake Snyder",
        "source_year": 2005,
        "description": "15-beat commercial narrative template with specific position targets. Originally for screenwriting, widely adapted to novels.",
        "stages": [
            ("Opening Image", 0.0, 0.01, "A snapshot of the protagonist's world before the story begins."),
            ("Theme Stated", 0.03, 0.05, "Someone states the story's theme, usually to the protagonist."),
            ("Setup", 0.01, 0.10, "The protagonist's world, flaws, and stakes are established."),
            ("Catalyst", 0.10, 0.10, "The inciting incident that changes everything."),
            ("Debate", 0.10, 0.20, "The protagonist debates whether to accept the challenge."),
            ("Break into Two", 0.20, 0.20, "The protagonist makes a choice and enters a new world."),
            ("B Story", 0.22, 0.22, "A secondary story begins, often a love interest or friendship."),
            ("Fun and Games", 0.20, 0.50, "The promise of the premise — why the audience came."),
            ("Midpoint", 0.50, 0.50, "False victory or false defeat that raises the stakes."),
            ("Bad Guys Close In", 0.50, 0.75, "External pressures increase and internal doubts grow."),
            ("All Is Lost", 0.75, 0.75, "The lowest point. Often a whiff of death."),
            ("Dark Night of the Soul", 0.75, 0.80, "The protagonist processes the loss and finds inner strength."),
            ("Break into Three", 0.80, 0.80, "A new idea or solution emerges from the B Story."),
            ("Finale", 0.80, 0.95, "The protagonist applies lessons learned and defeats the antagonist."),
            ("Final Image", 0.99, 1.0, "Mirror of the opening image showing how things have changed."),
        ],
    },
    "Dan Harmon's Story Circle": {
        "tradition": "modern",
        "source_author": "Dan Harmon",
        "source_year": 1999,
        "description": "Simplified 8-step circular structure derived from Campbell. Emphasizes the cyclical return — the hero comes back changed.",
        "stages": [
            ("You (Comfort Zone)", 0.0, 0.12, "A character is in a zone of comfort or familiarity."),
            ("Need", 0.12, 0.25, "They want something."),
            ("Go (Unfamiliar Situation)", 0.25, 0.37, "They enter an unfamiliar situation."),
            ("Search (Adapt)", 0.37, 0.50, "They adapt to the new situation."),
            ("Find (Get What They Wanted)", 0.50, 0.62, "They get what they wanted."),
            ("Take (Pay the Price)", 0.62, 0.75, "They pay a heavy price for it."),
            ("Return (Changed)", 0.75, 0.87, "They return to their familiar situation."),
            ("Change (New Status Quo)", 0.87, 1.0, "Having changed as a result of the journey."),
        ],
    },
    "Truby's 22 Building Blocks": {
        "tradition": "modern",
        "source_author": "John Truby",
        "source_year": 2007,
        "description": "Character-driven plot structure: 'plot is what character does.' 22 critical structural moments emphasizing internal need vs. external desire.",
        "stages": [
            ("Self-Revelation (Need)", 0.0, 0.05, "The character has a moral and psychological need they don't know about."),
            ("Ghost / Backstory", 0.02, 0.05, "An event from the past that still haunts the character."),
            ("Weakness", 0.03, 0.08, "A flaw the character must overcome."),
            ("Desire", 0.08, 0.12, "What the character consciously wants — the external goal."),
            ("Inciting Event", 0.10, 0.12, "An event that creates the desire."),
            ("Ally / Allies", 0.12, 0.20, "Characters who help on the journey."),
            ("Opponent / Mystery", 0.12, 0.20, "The character who wants the same goal — a true opponent, not just an enemy."),
            ("Fake-Ally Opponent", 0.15, 0.25, "Someone who appears to be an ally but is actually an opponent."),
            ("First Revelation and Decision", 0.20, 0.25, "New information that causes a change in direction."),
            ("Plan", 0.25, 0.30, "The character devises a plan to reach the goal."),
            ("Opponent's Plan / Counterattack", 0.30, 0.40, "The opponent's strategy is revealed or executed."),
            ("Drive", 0.30, 0.50, "The character takes a series of actions to reach the goal."),
            ("Attack by Ally", 0.45, 0.50, "An ally criticizes the hero's methods or moral failings."),
            ("Apparent Defeat", 0.50, 0.55, "The character seems to lose everything."),
            ("Second Revelation and Decision", 0.55, 0.60, "A deeper revelation that changes the character's approach."),
            ("Audience Revelation", 0.60, 0.65, "Information revealed to the audience but not the character."),
            ("Third Revelation and Decision", 0.65, 0.70, "Another shift, often moral."),
            ("Gate / Gauntlet / Visit to Death", 0.70, 0.80, "A narrow passage where the hero faces mortality or ultimate loss."),
            ("Battle", 0.80, 0.90, "The final conflict with the opponent."),
            ("Self-Revelation (Moral/Psychological)", 0.90, 0.92, "The character finally sees their need and changes — or doesn't."),
            ("Moral Decision", 0.92, 0.95, "A choice that proves whether the character has truly changed."),
            ("New Equilibrium", 0.95, 1.0, "The character's new position in the world."),
        ],
    },
    "Kishōtenketsu": {
        "tradition": "non-western",
        "source_author": "Chinese/Japanese tradition (from classical jueju poetry)",
        "source_year": None,
        "description": "Four-act structure WITHOUT conflict as the driving force. Dramatic energy comes from an unexpected twist or recontextualization in the third act, not from escalating struggle.",
        "stages": [
            ("Ki (Introduction)", 0.0, 0.25, "Introduce characters and setting. Establish the baseline."),
            ("Shō (Development)", 0.25, 0.50, "Develop the elements introduced in Ki. Build on the foundation without introducing conflict."),
            ("Ten (Twist)", 0.50, 0.75, "An unexpected element that recontextualizes what came before. Not a conflict — a shift in perspective or new information that surprises."),
            ("Ketsu (Reconciliation)", 0.75, 1.0, "The new element from Ten is reconciled with the setup. The reader sees the whole picture."),
        ],
    },
    "Snowflake Method": {
        "tradition": "modern",
        "source_author": "Randy Ingermanson",
        "source_year": 2004,
        "description": "Recursive fractal outlining: start with one sentence, expand to a paragraph, then a page, then character sheets, then scene list. Not a beat structure but a generative process for developing plot.",
        "stages": [
            ("One-Sentence Summary", 0.0, None, "Distill the entire novel into a single sentence of 15 words or less."),
            ("One-Paragraph Summary", None, None, "Expand to five sentences: setup, three disasters, ending."),
            ("Character Summaries", None, None, "One page per major character: name, motivation, goal, conflict, epiphany."),
            ("One-Page Synopsis", None, None, "Expand each sentence of the paragraph to a full paragraph."),
            ("Character Synopses", None, None, "Full character charts — one page for minor characters, multiple for major."),
            ("Four-Page Synopsis", None, None, "Expand each paragraph of the synopsis to a full page."),
            ("Character Charts", None, None, "Full character development documents."),
            ("Scene List", None, None, "Spreadsheet of every scene: POV character, what happens, conflict, page count."),
            ("Scene Descriptions", None, None, "Multi-paragraph description of each scene."),
            ("First Draft", None, None, "Write the novel from the scene descriptions."),
        ],
    },
}


def populate_frameworks(driver):
    count = 0
    with driver.session() as s:
        for fname, fdata in FRAMEWORKS.items():
            s.run(
                "MERGE (f:Framework {name: $name}) "
                "SET f.tradition = $tradition, f.source_author = $author, "
                "f.source_year = $year, f.description = $desc, "
                "f.stage_count = $sc",
                name=fname, tradition=fdata["tradition"],
                author=fdata["source_author"],
                year=fdata.get("source_year"),
                desc=fdata["description"],
                sc=len(fdata["stages"]),
            )
            prev_uid = None
            for i, (sname, pos_start, pos_end, sdesc) in enumerate(fdata["stages"]):
                uid = f"{fname}::{sname}"
                s.run(
                    "MERGE (st:Stage {uid: $uid}) "
                    "SET st.name = $name, st.sequence = $seq, "
                    "st.position_start = $ps, st.position_end = $pe, "
                    "st.description = $desc, st.framework = $fw",
                    uid=uid, name=sname, seq=i + 1,
                    ps=pos_start, pe=pos_end, desc=sdesc, fw=fname,
                )
                s.run(
                    "MATCH (f:Framework {name: $fw}), (st:Stage {uid: $uid}) "
                    "MERGE (f)-[:HAS_STAGE {sequence: $seq}]->(st)",
                    fw=fname, uid=uid, seq=i + 1,
                )
                if prev_uid:
                    s.run(
                        "MATCH (a:Stage {uid: $a}), (b:Stage {uid: $b}) "
                        "MERGE (a)-[:FOLLOWS]->(b)",
                        a=prev_uid, b=uid,
                    )
                prev_uid = uid
                count += 1
    print(f"Populated {len(FRAMEWORKS)} frameworks with {count} stages.")


# ─── Plot Devices ─────────────────────────────────────────────────────

PLOT_DEVICES = [
    # Setup / Payoff
    ("Foreshadowing", "setup_payoff",
     "Hints or clues planted early that prepare the reader for later events.",
     ["A character mentions fear of water in chapter 2; they nearly drown in chapter 20."]),
    ("Chekhov's Gun", "setup_payoff",
     "If a rifle hangs on the wall in act one, it must be fired by act three. Every element introduced must be used.",
     ["A revolver shown in a desk drawer must become significant later."]),
    ("Plant and Payoff", "setup_payoff",
     "A specific detail is planted early and paid off later, rewarding attentive readers.",
     ["A character's unusual skill is mentioned casually, then saves them in the climax."]),
    ("Setup", "setup_payoff",
     "Establishing information, characters, rules, or context that later events depend on.",
     ["Establishing that magic has a cost before a character pays that cost."]),

    # Misdirection
    ("Red Herring", "misdirection",
     "A misleading clue or element designed to distract from the real truth.",
     ["A suspicious character who turns out to be innocent."]),
    ("Unreliable Narrator", "misdirection",
     "The narrator's account is biased, incomplete, or deliberately deceptive.",
     ["A narrator who omits key facts revealed in the final chapter."]),
    ("MacGuffin", "misdirection",
     "An object or goal that drives the plot but has no intrinsic importance. The characters care; the audience shouldn't.",
     ["The briefcase in Pulp Fiction; the Maltese Falcon."]),

    # Revelation
    ("Anagnorisis", "revelation",
     "A moment of recognition or discovery — the shift from ignorance to knowledge. From Aristotle.",
     ["Oedipus discovering he killed his father and married his mother."]),
    ("Dramatic Irony", "revelation",
     "The audience knows something the characters do not.",
     ["The audience knows the letter is forged; the character trusts it."]),
    ("In Medias Res", "revelation",
     "Starting the story in the middle of the action, then revealing context through flashback or exposition.",
     ["Opening with a battle, then flashing back to show how the war began."]),
    ("Flashback", "revelation",
     "A scene set in an earlier time that reveals context for the present narrative.",
     ["A character remembering a childhood trauma that explains their current fear."]),

    # Reversal
    ("Peripeteia", "reversal",
     "A sudden reversal of fortune — from Aristotle. The moment when circumstances swing from good to bad or bad to good.",
     ["A king at the height of power receives news that destroys everything."]),
    ("Plot Twist", "reversal",
     "An unexpected development that changes the direction or meaning of the story.",
     ["The detective discovers they are the murderer."]),
    ("Betrayal", "reversal",
     "An ally reveals themselves as an opponent, reversing the power dynamic.",
     ["A trusted advisor has been working for the enemy."]),

    # Escalation
    ("Raising the Stakes", "escalation",
     "Each complication increases what the protagonist stands to lose.",
     ["First the job is at risk, then the family, then life itself."]),
    ("Ticking Clock", "escalation",
     "A deadline creates urgency and compresses the narrative.",
     ["The bomb detonates in 24 hours; the antidote expires at midnight."]),
    ("Complication", "escalation",
     "A new obstacle or problem that makes the protagonist's goal harder to achieve.",
     ["The hero's ally is captured, forcing a rescue before the main mission."]),
    ("Cliffhanger", "escalation",
     "A chapter or section ends at a moment of high suspense, compelling the reader to continue.",
     ["The chapter ends with the protagonist falling from a cliff."]),

    # Resolution
    ("Deus Ex Machina", "resolution",
     "An unexpected power, event, or character solves an otherwise unsolvable problem. Generally considered a flaw unless used intentionally.",
     ["An eagle rescues the hero from an inescapable situation."]),
    ("Eucatastrophe", "resolution",
     "A sudden turn of events that ensures the protagonist does not meet a terrible fate. Coined by Tolkien — the 'good catastrophe.'",
     ["The eagles arriving at the Battle of the Five Armies."]),
    ("Poetic Justice", "resolution",
     "Characters receive fitting rewards or punishments based on their moral actions.",
     ["A greedy character loses their fortune; a generous one is rewarded."]),
    ("Denouement", "resolution",
     "The final unraveling of the plot after the climax. Loose ends are tied, the new normal is shown.",
     ["The final chapter showing the characters' lives after the conflict ends."]),
    ("Epiphany", "resolution",
     "A character's sudden realization or insight that resolves an internal conflict.",
     ["A character suddenly understands what truly matters to them."]),
]


def populate_devices(driver):
    with driver.session() as s:
        for name, category, definition, examples in PLOT_DEVICES:
            s.run(
                "MERGE (d:PlotDevice {name: $name}) "
                "SET d.category = $cat, d.definition = $defn, "
                "d.examples = $ex",
                name=name, cat=category, defn=definition, ex=examples,
            )
    print(f"Populated {len(PLOT_DEVICES)} plot devices.")


# ─── Archetypes ───────────────────────────────────────────────────────

ARCHETYPES = [
    # Booker's Seven Basic Plots
    ("Overcoming the Monster", "Booker",
     "Protagonist confronts a great evil threatening the community. The monster is defeated.",
     "rags_to_riches"),
    ("Rags to Riches", "Booker",
     "Protagonist begins in humble circumstances and rises to greatness, often through inner qualities.",
     "rags_to_riches"),
    ("The Quest", "Booker",
     "Protagonist and companions set out on a long journey to find or achieve something vital.",
     "man_in_hole"),
    ("Voyage and Return", "Booker",
     "Protagonist travels to a strange world, experiences it, and returns changed.",
     "man_in_hole"),
    ("Comedy", "Booker",
     "Confusion, misunderstanding, and mistaken identity lead to a joyful resolution where community is restored.",
     "man_in_hole"),
    ("Tragedy", "Booker",
     "Protagonist's fatal flaw leads to their downfall. The destruction is inevitable.",
     "tragedy"),
    ("Rebirth", "Booker",
     "Protagonist is trapped in a dark state (literal or metaphorical) and is redeemed through love, wisdom, or grace.",
     "cinderella"),

    # Tobias's Master Plots (selected key ones)
    ("Quest (Tobias)", "Tobias",
     "The protagonist searches for something (person, place, thing) and the journey transforms them.",
     "man_in_hole"),
    ("Adventure", "Tobias",
     "The journey IS the point, not the destination. Episodic encounters that test the protagonist.",
     "man_in_hole"),
    ("Pursuit", "Tobias",
     "One character chases another. The dynamics of hunter and prey drive the narrative.",
     "man_in_hole"),
    ("Rescue", "Tobias",
     "A character must be saved. The rescuer is the protagonist.",
     "man_in_hole"),
    ("Revenge", "Tobias",
     "Protagonist seeks retribution for a wrong. The moral cost of vengeance is the theme.",
     "tragedy"),
    ("The Riddle", "Tobias",
     "A mystery must be solved. The protagonist's intelligence is tested.",
     "man_in_hole"),
    ("Rivalry", "Tobias",
     "Two characters compete for the same goal. Their conflict drives the narrative.",
     "man_in_hole"),
    ("Transformation", "Tobias",
     "A character undergoes a fundamental physical or psychological change.",
     "cinderella"),
    ("Maturation (Coming of Age)", "Tobias",
     "A young protagonist grows into adulthood through experience.",
     "rags_to_riches"),
    ("Love", "Tobias",
     "Two characters are drawn together despite obstacles. The relationship IS the plot.",
     "cinderella"),
    ("Sacrifice", "Tobias",
     "The protagonist gives up something precious for a greater good.",
     "tragedy"),
    ("Discovery", "Tobias",
     "A character finds the truth about themselves, others, or the world.",
     "man_in_hole"),
    ("Underdog", "Tobias",
     "An apparently disadvantaged protagonist triumphs over superior forces.",
     "rags_to_riches"),
]


def populate_archetypes(driver):
    with driver.session() as s:
        for name, source, desc, arc in ARCHETYPES:
            s.run(
                "MERGE (a:Archetype {name: $name}) "
                "SET a.source = $src, a.description = $desc, "
                "a.emotional_arc = $arc",
                name=name, src=source, desc=desc, arc=arc,
            )
    print(f"Populated {len(ARCHETYPES)} archetypes.")


# ─── Genres ───────────────────────────────────────────────────────────

GENRES = [
    ("Epic Fantasy", "An internally consistent secondary world with magic systems, political structures, and deep lore. Plot often involves a quest or hero's journey across vast timescales with multiple POVs.",
     "HEA or bittersweet resolution expected. Good must triumph, though at cost. Worldbuilding consistency is paramount.",
     "Three-Act, Hero's Journey, Quest archetype dominant.",
     "Subversions: grimdark (no clear hero), anti-quest, moral ambiguity."),
    ("Mystery", "A crime is committed; the protagonist investigates and solves it. Fair-play principle: the reader must have access to all clues needed to solve the case.",
     "The mystery MUST be solved. The solution must be fair and logical. Red herrings are expected but not dishonest ones.",
     "Three-Act with investigation-specific beats: crime, clues, suspects, revelation, solution.",
     "Subversions: unsolved mysteries, unreliable detective, the detective as criminal."),
    ("Romance", "Central love story between identifiable protagonists drives the plot. Must end in HEA (happily ever after) or HFN (happy for now).",
     "The romantic resolution is REQUIRED. No tragic romance endings in genre romance (that's literary fiction). Emotional satisfaction guaranteed.",
     "Four phases: setup, falling in love, retreat/crisis, resolution.",
     "Subversions: enemies-to-lovers, forbidden love, love triangle resolution."),
    ("Thriller", "Life-threatening scenarios with escalating stakes and urgency. Protagonist must stop a terrible outcome under pressure.",
     "High stakes, fast pacing, ticking clock. Protagonist must be active, not passive. Twists expected.",
     "Three-Act with emphasis on escalation. Midpoint often raises stakes dramatically.",
     "Subversions: psychological thriller (internal threat), unreliable protagonist."),
    ("Literary Fiction", "Character interiority and psychological depth prioritized over external action. Plots are often minimal or open-ended. Resolution may be emotional or thematic rather than event-based.",
     "No guaranteed resolution type. Ambiguity is acceptable. The reader contract is about depth of insight, not plot satisfaction.",
     "Often resists frameworks. May use anti-plot structures deliberately.",
     "Not really subversions — literary fiction IS the subversion of genre conventions."),
    ("Horror", "Evokes fear, dread, or unease. Often involves supernatural threats or psychological terror. Familiar spaces become threatening.",
     "The threat must feel genuinely dangerous. Safety expectations are violated. Resolution may be survival, escape, or defeat.",
     "Three-Act with slow build. Horror beats: normalcy, unease, encounter, escalation, confrontation, aftermath.",
     "Subversions: cosmic horror (no resolution possible), psychological horror (the threat is internal)."),
    ("Science Fiction", "Speculative scenarios exploring 'what if?' questions. Futuristic settings, advanced technology, societal implications. Plot often hinges on the ramifications of technological or social change.",
     "Internal consistency of the speculative premise is required. The science (hard or soft) must follow its own rules.",
     "Varies widely. Hard SF often uses discovery/exploration structures. Soft SF often uses character-driven or social-commentary structures.",
     "Subversions: dystopia (society as antagonist), first contact gone wrong, technology as curse."),
]


def populate_genres(driver):
    with driver.session() as s:
        for name, desc, contract, norms, subversions in GENRES:
            s.run(
                "MERGE (g:Genre {name: $name}) "
                "SET g.description = $desc, g.reader_contract = $contract, "
                "g.structural_norms = $norms, g.common_subversions = $subv",
                name=name, desc=desc, contract=contract,
                norms=norms, subv=subversions,
            )
    print(f"Populated {len(GENRES)} genres.")


# ─── Character Roles ──────────────────────────────────────────────────

CHARACTER_ROLES = [
    ("Hero / Protagonist", "Campbell/Vogler",
     "The central character who drives the narrative. Undergoes transformation.",
     "Serves as audience surrogate. Must have both external goal and internal need."),
    ("Mentor", "Campbell/Vogler",
     "Guides and trains the hero. Provides wisdom, equipment, or motivation.",
     "Often must be removed (death, departure) for the hero to stand alone."),
    ("Herald", "Campbell/Vogler",
     "Announces the coming of change. Delivers the call to adventure.",
     "Can be a person, event, or piece of information."),
    ("Threshold Guardian", "Campbell/Vogler",
     "Tests the hero at the boundaries between worlds or stages.",
     "Not necessarily an enemy — may be testing worthiness."),
    ("Shadow", "Campbell/Vogler",
     "The primary antagonist or dark reflection of the hero.",
     "Represents what the hero could become if they fail to grow."),
    ("Trickster", "Campbell/Vogler",
     "Provides comic relief and disrupts the status quo. Challenges conventions.",
     "Serves to puncture pomposity and shift perspective."),
    ("Shapeshifter", "Campbell/Vogler",
     "A character whose loyalty or nature is uncertain. Keeps the hero (and reader) off balance.",
     "Often a love interest or ally whose true allegiance is unclear."),
    ("Ally", "Campbell/Vogler",
     "A companion who supports the hero. Provides skills, loyalty, or emotional grounding.",
     "Often represents aspects of community or friendship."),

    # Propp-specific roles
    ("Villain", "Propp",
     "The character who causes harm, pursues, or deceives.",
     "Creates the central conflict through villainy or pursuit."),
    ("Donor", "Propp",
     "Tests the hero and provides a magical agent or helper upon success.",
     "The hero must earn the gift through correct response."),
    ("Helper", "Propp",
     "Aids the hero in solving tasks, overcoming obstacles, or reaching the goal.",
     "Often received from the donor."),
    ("Princess / Sought-For Person", "Propp",
     "The character sought by the hero. Assigns tasks and recognizes the true hero.",
     "Not necessarily female — represents the goal-as-person."),
    ("Dispatcher", "Propp",
     "Sends the hero on the quest by making the lack or misfortune known.",
     "Bridges the initial situation and the hero's departure."),
    ("False Hero", "Propp",
     "Takes credit for the hero's achievements or usurps the hero's place.",
     "Must be exposed before the true resolution."),
]


def populate_character_roles(driver):
    with driver.session() as s:
        for name, source, desc, function in CHARACTER_ROLES:
            s.run(
                "MERGE (r:CharacterRole {name: $name}) "
                "SET r.source = $src, r.description = $desc, "
                "r.function = $func",
                name=name, src=source, desc=desc, func=function,
            )
    print(f"Populated {len(CHARACTER_ROLES)} character roles.")


# ─── Cross-References (Relationships) ────────────────────────────────

def populate_relationships(driver):
    """Create cross-reference relationships between node types."""
    count = 0
    with driver.session() as s:
        # Genre → Framework conventions
        genre_framework = [
            ("Epic Fantasy", "Hero's Journey (Campbell/Vogler)", "canonical"),
            ("Epic Fantasy", "Three-Act Structure", "common"),
            ("Mystery", "Three-Act Structure", "canonical"),
            ("Romance", "Three-Act Structure", "common"),
            ("Thriller", "Three-Act Structure", "canonical"),
            ("Literary Fiction", "Kishōtenketsu", "adaptable"),
            ("Horror", "Three-Act Structure", "common"),
            ("Horror", "Freytag's Pyramid", "adaptable"),
            ("Science Fiction", "Three-Act Structure", "common"),
            ("Science Fiction", "Hero's Journey (Campbell/Vogler)", "adaptable"),
        ]
        for genre, fw, fit in genre_framework:
            s.run(
                "MATCH (g:Genre {name: $genre}), (f:Framework {name: $fw}) "
                "MERGE (g)-[:CONVENTIONS {fit: $fit}]->(f)",
                genre=genre, fw=fw, fit=fit,
            )
            count += 1

        # Genre → PlotDevice expectations
        genre_device = [
            ("Mystery", "Red Herring", "conventional"),
            ("Mystery", "Anagnorisis", "required"),
            ("Mystery", "Dramatic Irony", "conventional"),
            ("Epic Fantasy", "Foreshadowing", "conventional"),
            ("Epic Fantasy", "Chekhov's Gun", "conventional"),
            ("Epic Fantasy", "Eucatastrophe", "conventional"),
            ("Romance", "Complication", "required"),
            ("Thriller", "Ticking Clock", "conventional"),
            ("Thriller", "Plot Twist", "conventional"),
            ("Thriller", "Cliffhanger", "conventional"),
            ("Thriller", "Raising the Stakes", "required"),
            ("Horror", "Dramatic Irony", "conventional"),
            ("Horror", "Foreshadowing", "conventional"),
            ("Literary Fiction", "Epiphany", "conventional"),
            ("Literary Fiction", "Unreliable Narrator", "optional"),
        ]
        for genre, device, obligation in genre_device:
            s.run(
                "MATCH (g:Genre {name: $genre}), (d:PlotDevice {name: $device}) "
                "MERGE (g)-[:EXPECTS {obligation: $obligation}]->(d)",
                genre=genre, device=device, obligation=obligation,
            )
            count += 1

        # Archetype → Framework mapping
        arch_fw = [
            ("Overcoming the Monster", "Hero's Journey (Campbell/Vogler)", "strong"),
            ("The Quest", "Hero's Journey (Campbell/Vogler)", "strong"),
            ("Voyage and Return", "Hero's Journey (Campbell/Vogler)", "strong"),
            ("Voyage and Return", "Dan Harmon's Story Circle", "strong"),
            ("Tragedy", "Freytag's Pyramid", "strong"),
            ("Rebirth", "Dan Harmon's Story Circle", "moderate"),
            ("Maturation (Coming of Age)", "Hero's Journey (Campbell/Vogler)", "moderate"),
        ]
        for arch, fw, strength in arch_fw:
            s.run(
                "MATCH (a:Archetype {name: $arch}), (f:Framework {name: $fw}) "
                "MERGE (a)-[:MAPS_TO {strength: $strength}]->(f)",
                arch=arch, fw=fw, strength=strength,
            )
            count += 1

        # Archetype → PlotDevice usage
        arch_device = [
            ("Overcoming the Monster", "Raising the Stakes", "always"),
            ("Overcoming the Monster", "Foreshadowing", "often"),
            ("The Quest", "Plant and Payoff", "often"),
            ("The Quest", "Complication", "always"),
            ("Tragedy", "Peripeteia", "always"),
            ("Tragedy", "Anagnorisis", "always"),
            ("Tragedy", "Foreshadowing", "always"),
            ("Rebirth", "Epiphany", "always"),
            ("Revenge", "Peripeteia", "often"),
            ("Revenge", "Dramatic Irony", "often"),
            ("The Riddle", "Red Herring", "often"),
            ("The Riddle", "Anagnorisis", "always"),
        ]
        for arch, device, freq in arch_device:
            s.run(
                "MATCH (a:Archetype {name: $arch}), (d:PlotDevice {name: $device}) "
                "MERGE (a)-[:USES {frequency: $freq}]->(d)",
                arch=arch, device=device, freq=freq,
            )
            count += 1

    print(f"Created {count} cross-reference relationships.")


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Populate Plot Knowledge Graph")
    parser.add_argument("--reset", action="store_true",
                        help="Reset plot-KB labels before populating "
                             "(label-scoped; previews + confirms + snapshots)")
    parser.add_argument("--yes", action="store_true",
                        help="Skip the interactive typed confirmation on --reset")
    args = parser.parse_args()

    driver = get_driver()
    try:
        if args.reset:
            if not reset_db(driver, assume_yes=args.yes):
                print("Reset aborted — exiting without changes.")
                return
        create_constraints(driver)
        populate_propp(driver)
        populate_polti(driver)
        populate_frameworks(driver)
        populate_devices(driver)
        populate_archetypes(driver)
        populate_genres(driver)
        populate_character_roles(driver)
        populate_relationships(driver)

        # Summary
        with driver.session() as s:
            result = s.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count "
                "ORDER BY count DESC"
            )
            print("\n── Knowledge Base Summary ──")
            total = 0
            for record in result:
                print(f"  {record['label']:20s} {record['count']:>4d}")
                total += record["count"]
            rels = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            print(f"  {'TOTAL NODES':20s} {total:>4d}")
            print(f"  {'TOTAL RELATIONSHIPS':20s} {rels:>4d}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
