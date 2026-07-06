"""Tool definitions for world-inventor-clerk's β-MiniMax retrieval architecture.

Two distinct tools per Anthropic's "Writing Tools for Agents" guidance: natural
subdivisions (different schemas, different authority, different licensing) =
distinct tools. NOT one tool with corpus_filter enum.

Per `project_world_inventor_routing_beta_minimax.md` (T-4.2.9.A Proposal B).
Consumed by `conversation_turn_beta()` in conversation.py.
"""
from __future__ import annotations

from reference_query import query_dnd_srd, query_tolkien


# OpenAI tool-call schemas. Each tool exposes a single `query` string parameter;
# the LLM forms its own query phrasing from conversation context. Descriptions
# follow Anthropic's tool-writing guidance: concrete distinct purpose with
# usage hints AND explicit anti-overlap notes ("NOT for X — use other_tool").

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_dnd_srd",
            "description": (
                "Search the Dungeons & Dragons SRD reference graph (mechanics, "
                "spells, magic items, classes, races, conditions, creatures). "
                "Use when the author asks about RPG mechanics, spell effects, "
                "creature stats, magical item properties, or class abilities. "
                "NOT for narrative/legendarium content — use lookup_tolkien for "
                "Middle-earth canon."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Natural-language query against REF_* nodes via "
                            "hybrid fulltext+vector retrieval. Examples: "
                            "'healing magic', 'fire damage spells', 'humanoid "
                            "creatures with stealth abilities'."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_tolkien",
            "description": (
                "Search the Tolkien legendarium reference graph (characters, "
                "locations, events, items, groups, races, languages from "
                "Middle-earth canon). Use when the author asks about Tolkien's "
                "world, narrative events, or character relationships. NOT for "
                "RPG mechanics — use lookup_dnd_srd for D&D content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Natural-language query against Tolkien* nodes via "
                            "hybrid fulltext+vector retrieval. Examples: 'ring "
                            "of power', 'kings of Gondor', 'War of the Ring "
                            "events', 'elven languages and their relationships'."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def _format_results(results: list[dict], max_chars: int = 2000) -> str:
    """Format retrieval results as compact text for the tool message.

    One entry per result: name, labels, description, top related neighbors.
    Truncated to max_chars to bound tool-message payload size.
    """
    if not results:
        return "No matching entries found."

    lines: list[str] = []
    seen: set = set()
    for r in results:
        name = r.get("name", "")
        if not name or name in seen:
            continue
        seen.add(name)
        labels = r.get("labels") or []
        label_str = "/".join(l for l in labels if l) if labels else "Unknown"
        desc = (r.get("description") or "").strip()[:200]
        related = r.get("related") or []
        rel_names = [rel.get("name") for rel in related
                     if isinstance(rel, dict) and rel.get("name")][:3]
        rel_note = f" Related: {', '.join(rel_names)}." if rel_names else ""
        lines.append(f"- {name} [{label_str}]: {desc}{rel_note}")

    text = "\n".join(lines)
    return text[:max_chars]


def execute_tool_call(name: str, arguments: dict) -> str:
    """Dispatch a tool call by name; returns text content for the tool message.

    Per `feedback_silent_except_hides_latent_bugs.md`: known tool names dispatch
    cleanly; unknown raises ValueError rather than silently returning empty.
    """
    if name == "lookup_dnd_srd":
        query = (arguments.get("query") or "").strip()
        if not query:
            return "Error: missing required `query` argument."
        return _format_results(query_dnd_srd(query, top_k=5))

    if name == "lookup_tolkien":
        query = (arguments.get("query") or "").strip()
        if not query:
            return "Error: missing required `query` argument."
        return _format_results(query_tolkien(query, top_k=5))

    raise ValueError(f"Unknown tool name: {name}")
