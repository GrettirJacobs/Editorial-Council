"""Lightweight β-MiniMax instrumentation for world-inventor-clerk.

Per `feedback_hybrid_rag_theater_risk_instrumentation.md` — required telemetry
to validate routing decisions post-ship. Lightweight version: skips the heavy
counterfactual logging (we're not running parallel deterministic+agentic paths)
but retains the load-bearing pieces:

- Tool-call counter (per tool name, per session).
- Thrash detector (consecutive identical queries to same tool).
- Fallback-invocation rate (MiniMax → V4 Flash, signal of token exhaustion or
  provider degradation).

Writes one JSONL line per session to `instrumentation.jsonl` next to this file.
Post-hoc analysis is just `jq` over the log.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

INSTRUMENTATION_LOG = Path(__file__).resolve().parent / "instrumentation.jsonl"


@dataclass
class ToolCallStats:
    """Per-session aggregator for β-MiniMax telemetry.

    Created at conversation start; finalized via `write()` at session end.
    """

    session_id: str
    started_at: float = field(default_factory=time.time)
    total_turns: int = 0
    tool_call_counts: dict = field(default_factory=dict)  # tool_name -> count
    fallback_invoked_count: int = 0
    thrash_events: list = field(default_factory=list)

    # Internal: last few queries per tool for thrash detection.
    _recent_calls: dict = field(default_factory=dict)

    def record_turn(self) -> None:
        """Record one full conversation turn (creative LLM call)."""
        self.total_turns += 1

    def record_tool_call(self, name: str, arguments: dict) -> None:
        """Record one tool invocation; flag thrash if same query repeats."""
        self.tool_call_counts[name] = self.tool_call_counts.get(name, 0) + 1

        query = (arguments.get("query") or "").strip().lower()
        if not query:
            return

        recent = self._recent_calls.setdefault(name, [])
        if recent and recent[-1] == query:
            consecutive = sum(1 for q in recent if q == query) + 1
            self.thrash_events.append({
                "tool": name,
                "query": query,
                "at_turn": self.total_turns,
                "consecutive_count": consecutive,
            })
        recent.append(query)
        if len(recent) > 3:
            recent.pop(0)

    def record_fallback(self) -> None:
        """Record one fallback invocation (MiniMax → V4 Flash plain-text)."""
        self.fallback_invoked_count += 1

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": time.time(),
            "total_turns": self.total_turns,
            "tool_call_counts": dict(self.tool_call_counts),
            "fallback_invoked_count": self.fallback_invoked_count,
            "thrash_event_count": len(self.thrash_events),
            "thrash_events": self.thrash_events,
        }

    def write(self, log_path: Path = INSTRUMENTATION_LOG) -> None:
        """Append session summary as one JSONL line. Idempotent at process end."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.to_dict()) + "\n")
