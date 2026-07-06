#!/usr/bin/env python3
"""World Inventor Clerk — Matrix #85.

Cooperative interactive worldbuilding with the author.
Shares three-pronged knowledge base with Worldbuilding Clerk (#10)
via shared world_knowledge.py module.

Uses shared llm_backends.py for multi-model support.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add venv site-packages
VENV_SITE = Path(__file__).resolve().parent / "venv" / "lib"
for p in sorted(VENV_SITE.glob("python*/site-packages")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Add shared backends and worldbuilding-clerk
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worldbuilding-clerk"))

from llm_backends import (  # noqa: E402
    set_backend, get_backend, backend_choices, backend_label,
    load_api_keys,
)
from world_knowledge import neo4j_available  # noqa: E402

from inventor_state import InventorState  # noqa: E402
from conversation import conversation_turn_beta  # noqa: E402
from events import EventStore  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent / "projects"


# ---------------------------------------------------------------------------
# Interactive session
# ---------------------------------------------------------------------------

HELP_TEXT = """\
World Inventor Clerk — Interactive Commands:
  (text)         Talk to the clerk
  /show          Show current world state summary
  /checklist     Show what's established and what's missing
  /declarations  Show explicit world declarations
  /implications  Show open implications
  /questions     Show open questions
  /mode <m>      Switch mode: seed, develop, audit
  /set <k> <v>   Manually set a checklist value
  /graph         Show Neo4j entity/relationship counts
  /export json   Export world state as JSON
  /stats         Show session statistics
  /help          Show this help
  /quit          Exit
"""


def _format_checklist(state: InventorState) -> str:
    items = state.checklist_status()
    lines = []
    for item in items:
        mark = "[x]" if item["filled"] else "[ ]"
        val = f" — {item['value']}" if item["filled"] else ""
        pri = f" ({item['priority']})" if not item["filled"] else ""
        lines.append(f"  {mark} {item['label']}{val}{pri}")
    return "\n".join(lines)


def _format_declarations(state: InventorState) -> str:
    decls = state.list_declarations()
    if not decls:
        return "  (no declarations yet)"
    lines = []
    for d in decls:
        uid_note = f" [{d['uid']}]" if d["uid"] else ""
        lines.append(f"  {d['entity_type']}: {d['name']}{uid_note}")
        if d["description"]:
            lines.append(f"    {d['description'][:80]}")
    return "\n".join(lines)


def _format_implications(state: InventorState) -> str:
    impls = state.list_open_implications()
    if not impls:
        return "  (no open implications)"
    lines = []
    for i in impls:
        lines.append(f"  [{i['severity']}] {i['description']}")
    return "\n".join(lines)


def _format_questions(state: InventorState) -> str:
    qs = state.list_open_questions()
    if not qs:
        return "  (no open questions)"
    lines = []
    for q in qs:
        domain = f" ({q['domain']})" if q["domain"] else ""
        lines.append(f"  - {q['question']}{domain}")
    return "\n".join(lines)


def _show_graph_counts(project_id: str) -> str:
    if not neo4j_available():
        return "  Neo4j unavailable"
    from world_knowledge import get_world_summary, get_relationship_counts
    summary = get_world_summary(project_id)
    # F27 fix (2026-05-02): scope by project_id (= manuscript_id). Inventor
    # already uses project_id for summary scoping above; matching that.
    rel_counts = get_relationship_counts(project_id)
    lines = ["  Entities:"]
    for cat, items in sorted(summary.items()):
        if items:
            lines.append(f"    {cat}: {len(items)}")
    if rel_counts:
        lines.append("  Relationships:")
        for rtype, count in sorted(rel_counts.items(), key=lambda x: -x[1]):
            lines.append(f"    {rtype}: {count}")
    else:
        lines.append("  Relationships: 0")
    return "\n".join(lines)


def interactive_session(project_id: str, initial_mode: str = "seed") -> int:
    """Run an interactive worldbuilding session."""
    state = InventorState(project_id)
    mode = initial_mode
    estore = EventStore(PROJECT_DIR / project_id / "events.db")
    estore.append(project_id, "session_started", get_backend(),
                  {"mode": mode})

    neo_status = "connected" if neo4j_available() else "unavailable"
    print(f"World Inventor Clerk — {project_id} [{backend_label()}]")
    print(f"  Mode: {mode} | Neo4j: {neo_status}")
    print(f"  Type /help for commands, /quit to exit.\n")

    # Show current state if resuming
    summary = state.state_summary()
    if summary != "No world development state yet.":
        print(f"  Resuming: {summary}\n")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.startswith("/"):
            cmd_parts = user_input.split(None, 2)
            cmd = cmd_parts[0].lower()

            if cmd == "/quit":
                break
            elif cmd == "/help":
                print(HELP_TEXT)
            elif cmd == "/show":
                print(state.state_summary())
            elif cmd == "/checklist":
                print(_format_checklist(state))
            elif cmd == "/declarations":
                print(_format_declarations(state))
            elif cmd == "/implications":
                print(_format_implications(state))
            elif cmd == "/questions":
                print(_format_questions(state))
            elif cmd == "/mode":
                if len(cmd_parts) > 1 and cmd_parts[1] in ("seed", "develop", "audit"):
                    mode = cmd_parts[1]
                    estore.append(project_id, "mode_changed", get_backend(),
                                  {"mode": mode})
                    print(f"  Mode: {mode}")
                else:
                    print("  Usage: /mode seed|develop|audit")
            elif cmd == "/set":
                if len(cmd_parts) >= 3:
                    state.set(cmd_parts[1], cmd_parts[2])
                    print(f"  Set {cmd_parts[1]} = {cmd_parts[2]}")
                else:
                    print("  Usage: /set <key> <value>")
            elif cmd == "/graph":
                print(_show_graph_counts(project_id))
            elif cmd == "/export":
                fmt = cmd_parts[1] if len(cmd_parts) > 1 else "json"
                if fmt == "json":
                    export = {
                        "project_id": project_id,
                        "state": state.get_all_state(),
                        "declarations": state.list_declarations(),
                        "implications": state.list_open_implications(),
                        "questions": state.list_open_questions(),
                        "stats": state.stats(),
                    }
                    out_path = PROJECT_DIR / project_id / "export.json"
                    out_path.write_text(json.dumps(export, indent=2, ensure_ascii=False))
                    print(f"  Exported to {out_path}")
                else:
                    print("  Supported formats: json")
            elif cmd == "/stats":
                s = state.stats()
                print(f"  Checklist: {s['checklist_filled']}/{s['checklist_total']}")
                print(f"  Declarations: {s['declarations']}")
                print(f"  Open implications: {s['open_implications']}")
                print(f"  Open questions: {s['open_questions']}")
                print(f"  Conversation turns: {s['conversation_turns']}")
                print(f"  Rejected ideas: {s['rejected_ideas']}")
            else:
                print(f"  Unknown command: {cmd}. Type /help for commands.")
            continue

        # Conversation turn
        print("  thinking...", end="", flush=True)
        response = conversation_turn_beta(state, user_input, mode=mode)
        print("\r" + " " * 15 + "\r", end="")  # Clear "thinking..."
        print(f"\nclerk> {response}\n")

    estore.append(project_id, "session_ended", get_backend(),
                  {"mode": mode, "stats": state.stats()})
    estore.close()
    state.close()
    print("Session ended.")
    return 0


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_seed(args: argparse.Namespace) -> int:
    return interactive_session(args.project_id, "seed")


def cmd_develop(args: argparse.Namespace) -> int:
    return interactive_session(args.project_id, "develop")


def cmd_audit(args: argparse.Namespace) -> int:
    return interactive_session(args.project_id, "audit")


def cmd_show(args: argparse.Namespace) -> int:
    state = InventorState(args.project_id)
    print(state.state_summary())
    print()
    print("Checklist:")
    print(_format_checklist(state))
    print()
    print("Declarations:")
    print(_format_declarations(state))
    state.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = InventorState(args.project_id)
    s = state.stats()
    print(f"World Inventor — {args.project_id}")
    print(f"  Checklist: {s['checklist_filled']}/{s['checklist_total']}")
    print(f"  Declarations: {s['declarations']}")
    print(f"  Open implications: {s['open_implications']}")
    print(f"  Open questions: {s['open_questions']}")
    print(f"  Conversation turns: {s['conversation_turns']}")
    state.close()
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="world_inventor",
        description="World Inventor Clerk — cooperative worldbuilding (Matrix #85).")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("seed", help="Seed mode — declare foundational elements.")
    p.add_argument("project_id")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("develop", help="Develop mode — deepen a world aspect.")
    p.add_argument("project_id")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.set_defaults(func=cmd_develop)

    p = sub.add_parser("audit", help="Audit mode — cross-reference with manuscript.")
    p.add_argument("project_id")
    p.add_argument("--model", default="deepseek", choices=backend_choices())
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("show", help="Show world state.")
    p.add_argument("project_id")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("status", help="Show session statistics.")
    p.add_argument("project_id")
    p.set_defaults(func=cmd_status)

    args = ap.parse_args(argv)
    set_backend(getattr(args, "model", "deepseek"))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
