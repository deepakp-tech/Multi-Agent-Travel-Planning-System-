"""Progress events for a graph run, from LangGraph's "tasks" stream mode.

`graph.astream(..., stream_mode="tasks", version="v2")` emits one chunk when a node
(task) starts, with its input, and one when it ends, with its result, error and
interrupts (verified against langgraph 1.2.2). They become small, client-safe events:

  node_start / node_end        {node, seconds, status}
  specialist_start / _end      {agent, redo, seconds, status, facts}
  review_redo                  {agents, round}
  clarification / approval     the run paused for the user
  result                       the same JSON as the non-streaming endpoints
  error                        generic text + request id (sent by the route)

Only names, counts, statuses and timings leave this module: never raw node output,
prompts or exception text. The JSON endpoints consume the same generator, so both
paths run the graph the same way.
"""

import time
from collections.abc import AsyncIterator
from typing import Any

from app.observability import TokenUsageLogger


class NodeTimings:
    """Wall-clock seconds and runs per node (specialists as "specialist:<agent>")."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, float]] = {}

    def begin(self, node: str) -> None:
        self.rows.setdefault(node, {"runs": 0, "seconds": 0.0})  # rows in start order

    def add(self, node: str, seconds: float) -> None:
        self.begin(node)
        self.rows[node]["runs"] += 1
        self.rows[node]["seconds"] += seconds


def usage_rows(timings: NodeTimings, tokens: TokenUsageLogger) -> list[dict[str, Any]]:
    """Per-node runs, seconds, LLM calls and tokens, in the order nodes first ran."""
    names = list(dict.fromkeys([*timings.rows, *tokens.by_node]))
    rows = []
    for name in names:
        t = timings.rows.get(name, {"runs": 0, "seconds": 0.0})
        u = tokens.by_node.get(name, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        rows.append(
            {
                "node": name,
                "runs": int(t["runs"]),
                "seconds": round(t["seconds"], 1),
                "llm_calls": u["calls"],
                "input_tokens": u["input_tokens"],
                "output_tokens": u["output_tokens"],
            }
        )
    return rows


def _interrupt_value(item: Any) -> dict[str, Any]:
    value = item.get("value") if isinstance(item, dict) else getattr(item, "value", item)
    return value if isinstance(value, dict) else {}


async def graph_events(
    graph, graph_input: Any, config: dict[str, Any], timings: NodeTimings
) -> AsyncIterator[dict[str, Any]]:
    """Run the graph and yield progress events; exceptions propagate to the caller."""
    started: dict[str, tuple[str, float]] = {}
    async for chunk in graph.astream(graph_input, config, stream_mode="tasks", version="v2"):
        data = chunk.get("data") or {}
        task_id, name = data.get("id"), data.get("name", "")
        if "input" in data:  # task start
            task_input = data.get("input") or {}
            if name == "specialist" and isinstance(task_input, dict):
                agent = str(task_input.get("task", ""))
                started[task_id] = (f"specialist:{agent}", time.perf_counter())
                timings.begin(f"specialist:{agent}")
                yield {
                    "event": "specialist_start",
                    "agent": agent,
                    "redo": bool(task_input.get("instruction")),
                }
            else:
                started[task_id] = (name, time.perf_counter())
                timings.begin(name)
                yield {"event": "node_start", "node": name}
            continue

        key, t0 = started.pop(task_id, (name, time.perf_counter()))
        seconds = round(time.perf_counter() - t0, 2)
        timings.add(key, seconds)
        result = data.get("result") if isinstance(data.get("result"), dict) else {}
        interrupts = [_interrupt_value(i) for i in data.get("interrupts") or []]
        failed = data.get("error") is not None
        if key.startswith("specialist:"):
            agent = key.split(":", 1)[1]
            agent_result = (result.get("results") or {}).get(agent) or {}
            yield {
                "event": "specialist_end",
                "agent": agent,
                "seconds": seconds,
                "status": "failed" if failed else agent_result.get("status", "failed"),
                "facts": len(agent_result.get("facts") or []),
            }
        else:
            status = "failed" if failed else "paused" if interrupts else "done"
            yield {"event": "node_end", "node": name, "seconds": seconds, "status": status}
        if name == "review" and result.get("tasks"):
            yield {
                "event": "review_redo",
                "agents": [t["task"] for t in result["tasks"]],
                "round": result.get("review_round"),
            }
        for value in interrupts:
            kind = value.get("type")
            if kind == "clarification":
                yield {"event": "clarification", "questions": len(value.get("questions") or [])}
            elif kind == "approval":
                yield {"event": "approval", "revision": value.get("revision", 0)}
