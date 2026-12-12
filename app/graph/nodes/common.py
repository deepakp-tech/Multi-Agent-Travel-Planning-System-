"""Helpers shared by the nodes."""

import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig

logger = logging.getLogger("app.graph")

Node = Callable[[Any], Awaitable[dict[str, Any]]]


def run_label(config: RunnableConfig | None) -> str:
    """Short thread label for log lines (last 6 chars of the thread id)."""
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "")
    return str(thread_id)[-6:] or "-"


def logged_node(name: str, node: Node):
    """Wrap a node to log its start, end and duration with the run's thread label.

    The wrapper declares `config` so LangGraph passes the RunnableConfig in; it does
    not use functools.wraps, because LangGraph inspects the signature to decide that.
    """

    async def wrapper(state, config: RunnableConfig):
        label = run_label(config)
        # Parallel Send branches share a node name; add the task so they can be told apart.
        shown = f"{name}:{state['task']}" if isinstance(state, dict) and "task" in state else name
        started = time.perf_counter()
        logger.info("[%s] node_start %s", label, shown)
        try:
            return await node(state)
        finally:
            logger.info("[%s] node_end   %s %.1fs", label, shown, time.perf_counter() - started)

    wrapper.__name__ = name
    return wrapper


def constraints_text(state) -> str:
    """Trip constraints as compact JSON for prompts (unknown fields left out)."""
    constraints = state.get("trip_constraints") or {}
    known = {key: value for key, value in constraints.items() if value not in (None, [], "")}
    return json.dumps(known, ensure_ascii=False) if known else "none stated"


def numbered_facts(results: dict[str, dict]) -> list[tuple[str, str, dict]]:
    """(fact_id, agent, fact) for every specialist fact, numbered F1, F2, ... in order."""
    facts = [(agent, fact) for agent, r in results.items() for fact in r.get("facts", [])]
    return [(f"F{i}", agent, fact) for i, (agent, fact) in enumerate(facts, start=1)]


def results_text(state) -> str:
    """Specialist results for prompts: summary + numbered, sourced facts, never raw output."""
    results = state.get("results") or {}
    ids = {id(fact): fact_id for fact_id, _, fact in numbered_facts(results)}
    blocks = []
    for agent, result in results.items():
        lines = [f"[{agent}] status={result.get('status')}"]
        if result.get("summary"):
            lines.append(result["summary"])
        lines += [
            f"- {ids[id(f)]}: {f['text']} (source: {f['source']})" for f in result.get("facts", [])
        ]
        if result.get("error"):
            lines.append(f"Not available: {result['error']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) or "No specialist results."


def _money(amount: float | None, currency: str) -> str:
    return "not available" if amount is None else f"{currency} {amount:,.0f}"


def budget_text(budget: dict | None) -> str:
    """Budget lines, each labelled "from tool" (with its source) or "estimate"."""
    if not budget:
        return "No budget estimate."
    currency = budget.get("currency", "")
    lines = []
    for line in budget.get("lines", []):
        label = "from tool" if line["basis"] == "from_tool" else "estimate"
        source = f", {line['source']}" if line.get("source") else ""
        lines.append(f"- {line['item']}: {_money(line['amount'], currency)} ({label}{source})")
    lines.append(f"Total: {_money(budget.get('total'), currency)} (computed from the lines above)")
    if budget.get("verdict"):
        lines.append(f"Fits the budget: {budget['verdict']}")
    if budget.get("notes"):
        lines.append(f"Notes: {budget['notes']}")
    return "\n".join(lines)


def issues_text(state) -> str:
    """Unresolved review issues, for prompts that must be honest about missing data."""
    issues = state.get("review_issues") or []
    return "\n".join(f"- {i['agent']}: {i['problem']}" for i in issues) or "none"


def feedback_text(state) -> str:
    """The user's latest revision feedback (wrapped as data), or "" on a first draft."""
    feedback = (state.get("human_feedback") or "").strip()
    if not state.get("revision") or not feedback:
        return ""
    return f"<user_feedback>{feedback}</user_feedback>"
