"""World Inventor Clerk — conversational worldbuilding engine.

Follows the scaffold_engine.py pattern from the Plot Generator Clerk:
two LLM calls per turn (creative response + silent state extraction),
event-sourced state, knowledge base injection.

The author leads. The clerk deepens, questions, and connects.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "shared")))
sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "worldbuilding-clerk")))

from llm_backends import call_llm, call_llm_with_tools, parse_json_fence, load_api_keys  # noqa: E402
from world_knowledge import (  # noqa: E402
    neo4j_available, upsert_entity, create_relationship,
    get_world_model_context,
)
from inventor_state import InventorState  # noqa: E402
from implication_engine import discover_implications  # noqa: E402
from gap_detector import gap_summary  # noqa: E402

load_api_keys()

# -- Mode definitions --------------------------------------------------

MODES = {"seed", "develop", "audit"}
DEFAULT_MODE = "seed"

# -- System prompts ----------------------------------------------------

def _load_soul() -> str:
    """Load SOUL.md from disk. Falls back to minimal prompt if missing."""
    soul_path = Path(__file__).resolve().parent / "SOUL.md"
    if soul_path.exists():
        return soul_path.read_text(encoding="utf-8")
    return (
        "You are a worldbuilding collaborator. The author leads; "
        "you deepen, question, and connect. Never invent unprompted — "
        "ask about implications and consequences instead."
    )


SYSTEM_PROMPT_BASE = _load_soul()

MODE_PROMPTS = {
    "seed": """\
## Current mode: SEED
The author is declaring foundational elements. Focus on implications and \
deepening questions. Don't go broad — go deep on what was just declared. \
Each declaration is a seed; help the author see what grows from it.\
""",
    "develop": """\
## Current mode: DEVELOP
The author is deepening a specific world aspect. Use an internal checklist \
of sub-elements appropriate to the domain. For a culture: governance, \
economy, religion, art, food, family structure, conflict resolution, \
relationship to land. For a magic system: source, cost, limits, societal \
impact, who can use it, how it's taught. Ask about gaps naturally — \
don't interrogate sequentially.\
""",
    "audit": """\
## Current mode: AUDIT
Cross-referencing the author's world model with manuscript data. Focus on \
consistency and gaps between what's been invented and what's been written. \
Lead with what's working well before addressing gaps.\
""",
}

# -- State extraction (silent) ----------------------------------------

def extract_state_updates(response: str, user_message: str,
                          state: InventorState) -> list[dict]:
    """Ask the LLM to extract world declarations from the conversation.

    Runs separately from the creative response to avoid contaminating
    the conversation with metadata.
    """
    current = state.get_all_state()
    prompt = f"""Given this worldbuilding conversation, extract any world \
declarations or decisions that were established.

Author said: "{user_message}"

Current world state: {json.dumps(current, indent=2)}

Extract ONLY what was EXPLICITLY stated or clearly agreed upon.

Respond in JSON:
{{
  "updates": [
    {{"key": "genre|setting_era|geography_scope|magic_system|political_structure|cultures|economic_basis|cosmology|languages|history_depth",
      "value": "the established value (brief)",
      "confidence": "high|medium"}}
  ],
  "world_elements": [
    {{"type": "Location|Culture|Rule|Faction|Concept|Event|Item",
      "name": "element name",
      "description": "brief description",
      "source_type": "explicit"}}
  ],
  "open_questions": [
    {{"question": "unanswered question from the conversation",
      "domain": "geography|culture|politics|magic|economics|history|cosmology|language"}}
  ]
}}

Only include items with high or medium confidence. Empty arrays are fine."""

    raw = call_llm(prompt)
    if not raw:
        return []

    parsed = parse_json_fence(raw)
    if not parsed:
        return []

    applied = []

    # Apply state updates
    for update in parsed.get("updates", []):
        if update.get("confidence") == "high":
            key = update.get("key")
            value = update.get("value")
            if key and value:
                state.set(key, value)
                applied.append({"type": "state", "key": key, "value": value})

    # Create world elements in Neo4j and state
    for elem in parsed.get("world_elements", []):
        name = elem.get("name", "")
        etype = elem.get("type", "Concept")
        if not name:
            continue

        # Generate UID using same slugify pattern as worldbuilding clerk
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower().strip()).strip("_")
        prefix = {
            "Location": "loc", "Faction": "fac", "Culture": "cul",
            "Rule": "rule", "Event": "evt", "Concept": "con", "Item": "item",
        }.get(etype, "con")
        uid = f"{prefix}_{slug}"

        # Write to Neo4j (T-4.2.7: stamp manuscript_id for scoped reads)
        props = {"name": name}
        if elem.get("description"):
            props["description"] = elem["description"]
        props["source"] = "world_inventor"
        props["manuscript_id"] = state.project_id
        upsert_entity(etype, uid, props)

        # Write to state
        state.add_declaration(etype, name, elem.get("description", ""), uid)
        applied.append({"type": "entity", "entity_type": etype,
                         "name": name, "uid": uid})

        # Discover implications from the new entity
        implications = discover_implications(uid, etype)
        for impl in implications:
            state.add_implication(
                impl["type"], impl["description"],
                impl.get("entity_uid"), impl.get("severity", "medium"))
            applied.append({"type": "implication",
                             "description": impl["description"]})

    # Surface open questions
    for q in parsed.get("open_questions", []):
        question = q.get("question", "")
        if question:
            state.add_question(question, q.get("domain"))
            applied.append({"type": "question", "question": question})

    return applied


# ---------------------------------------------------------------------------
# Conversation turn — β-MiniMax routing (T-4.2.9.A Proposal B)
# ---------------------------------------------------------------------------
# Per `project_world_inventor_routing_beta_minimax.md`:
#   - MiniMax M2.7 primary creative LLM, V4 Flash fallback (provider-retry).
#   - Two tools (lookup_dnd_srd, lookup_tolkien) per Anthropic guidance.
#   - Small deterministic seed in system prompt (~200 chars).
#   - Tool-message injection (automatic via tool-call protocol).

from reference_tools import TOOL_SCHEMAS, execute_tool_call  # noqa: E402
from instrumentation import ToolCallStats  # noqa: E402

MAX_TOOL_CALL_ITERATIONS = 5  # bound on tool-call loop per turn (thrash defense)


def _build_seed_context(state: InventorState, mode: str) -> str:
    """Compact deterministic seed (~200-400 chars) for the system prompt.

    Per Anthropic's "augmented LLM with seeded context" canonical pattern. The
    seed gives the LLM enough orientation to decide which tools to call;
    expensive retrieval happens only via the LLM's tool-call decisions.
    """
    if neo4j_available():
        ctx = get_world_model_context(state.project_id, max_chars=300) or ""
    else:
        ctx = ""
    if not ctx:
        ctx = "(No world entities established yet.)"
    return f"Mode: {mode}.\n## Currently established world:\n{ctx}"


def conversation_turn_beta(
    state: InventorState,
    user_message: str,
    mode: str = "seed",
    stats: ToolCallStats | None = None,
) -> str:
    """β-MiniMax tool-call conversation turn.

    LLM-driven retrieval over `lookup_dnd_srd` and `lookup_tolkien`. Per
    `project_world_inventor_routing_beta_minimax.md`.

    Args:
        state: InventorState (event-sourced world model).
        user_message: Author's latest message.
        mode: One of MODES (seed/develop/audit).
        stats: Optional ToolCallStats for telemetry. Created internally if
            None; caller is responsible for `.write()` at session end if it
            wants the JSONL summary persisted.

    Returns:
        Clerk's response text. Tool-call iterations are invisible to caller —
        only the final assistant content is returned.
    """
    if mode not in MODES:
        mode = DEFAULT_MODE
    if stats is None:
        stats = ToolCallStats(session_id=state.project_id)

    state.log_message("user", user_message)
    stats.record_turn()

    # System prompt: SOUL.md + mode prompt + small deterministic seed.
    seed = _build_seed_context(state, mode)
    mode_prompt = MODE_PROMPTS.get(mode, MODE_PROMPTS["seed"])
    system_prompt = f"{SYSTEM_PROMPT_BASE}\n{mode_prompt}\n\n{seed}"

    # Build conversation messages (system + recent history + new user message).
    recent = state.recent_conversation(turns=4)
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    # `recent` already includes the just-logged user_message at the tail; rebuild
    # cleanly to avoid duplicate user content.
    for turn in recent[:-1]:
        messages.append({
            "role": "user" if turn["role"] == "user" else "assistant",
            "content": turn["content"],
        })
    messages.append({"role": "user", "content": user_message})

    # Tool-call loop. Bounded by MAX_TOOL_CALL_ITERATIONS.
    final_content = ""
    for _ in range(MAX_TOOL_CALL_ITERATIONS):
        result = call_llm_with_tools(
            messages=messages,
            tools=TOOL_SCHEMAS,
            backend="minimax",
            fallback_backend="deepseek",
        )
        if result is None:
            return "I'm having trouble connecting right now. Could you try again?"

        if result.get("fallback_invoked"):
            stats.record_fallback()
            # V4 Flash fallback degrades to plain-text (no tools per
            # feedback_deepseek_v4_flash_toolcall_unreliable.md). Use whatever
            # content came back; this turn loses retrieval-augmented depth.
            final_content = result.get("content") or ""
            break

        tool_calls = result.get("tool_calls") or []
        content = result.get("content") or ""

        if not tool_calls:
            # Model produced final response without tool calls (or after them).
            final_content = content
            break

        # Append assistant message including its tool_calls so the next round
        # has correct conversation history.
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        })

        # Execute each tool call; append a tool message per call.
        for tc in tool_calls:
            tc_id = tc.get("id", "")
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            args_str = fn.get("arguments", "{}")
            try:
                arguments = (json.loads(args_str)
                             if isinstance(args_str, str) else args_str)
            except json.JSONDecodeError:
                arguments = {}

            stats.record_tool_call(name, arguments)

            try:
                tool_output = execute_tool_call(name, arguments)
            except ValueError as e:
                tool_output = f"Error: {e}"

            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": tool_output,
            })
    else:
        # Exhausted MAX_TOOL_CALL_ITERATIONS without final assistant content.
        # Surface a polite fallback rather than silent empty response.
        import sys as _sys
        print(f"    conversation_turn_beta: iteration limit "
              f"({MAX_TOOL_CALL_ITERATIONS}) exhausted", file=_sys.stderr)
        final_content = ("I'm working through this — could you ask in a more "
                         "specific way?")

    # Strip any <think> blocks (DeepSeek fallback may still emit them despite
    # thinking_mode=disabled).
    final_content = re.sub(r"<think>.*?</think>", "", final_content,
                           flags=re.DOTALL).strip()

    state.log_message("assistant", final_content)

    # Run state extraction silently (existing function — unchanged behavior).
    extract_state_updates(final_content, user_message, state)

    return final_content
