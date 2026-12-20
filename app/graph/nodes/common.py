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


CURRENCY_SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}


def _indian_grouping(amount: float) -> str:
    """1,00,000 style (lakh, crore), as the UI shows rupees."""
    digits = f"{abs(amount):.0f}"
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        head, groups = head[:-2], [head[-2:], *groups]
    number = ",".join([g for g in [head, *groups] if g] + [tail])
    return f"-{number}" if amount < 0 else number


def money(amount: float | None, currency: str | None) -> str:
    """₹1,00,000 for INR (Indian grouping); $, €, £ symbols; "THB 1,200" for other codes."""
    if amount is None:
        return "not available"
    if currency == "INR":
        return f"₹{_indian_grouping(round(amount))}"
    symbol = CURRENCY_SYMBOLS.get(currency or "")
    return f"{symbol}{amount:,.0f}" if symbol else f"{currency or ''} {amount:,.0f}".strip()


def budget_text(budget: dict | None) -> str:
    """Budget lines, each labelled "from tool" (with its source) or "estimate"."""
    if not budget:
        return "No budget estimate."
    currency = budget.get("currency", "")
    lines = []
    for line in budget.get("lines", []):
        label = "from tool" if line["basis"] == "from_tool" else "estimate"
        source = f", {line['source']}" if line.get("source") else ""
        lines.append(f"- {line['item']}: {money(line['amount'], currency)} ({label}{source})")
    lines.append(f"Total: {money(budget.get('total'), currency)} (computed from the lines above)")
    if budget.get("verdict"):
        lines.append(f"Fits the budget: {budget['verdict']}")
    if budget.get("over_by"):
        lines.append(f"Over budget by {money(budget['over_by'], currency)}")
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


def _month_name(year_month: str) -> str:
    year, month = year_month.split("-")
    names = "January February March April May June July August September October November December"
    return f"{names.split()[int(month) - 1]} {year}"


def plan_notes(state) -> list[str]:
    """What could not be planned because a required detail is still missing (code-written)."""
    c = state.get("trip_constraints") or {}
    if not c.get("destination"):
        return ["Nothing researched: no destination provided."]
    if state.get("request_scope", "full_plan") != "full_plan":
        return []
    notes = []
    if not c.get("origin"):
        notes.append("Flights not planned: starting city not provided.")
    elif (c.get("transport_pref") or "").lower() in ("train", "road", "bus", "car"):
        notes.append(f"Flights not planned: you prefer to travel by {c['transport_pref']}.")
    if not (c.get("start_date") or c.get("travel_month")):
        notes.append("Travel dates not provided: weather shown is the current forecast.")
    if not c.get("budget_amount"):
        notes.append("No budget provided: costs are estimates, not checked against a budget.")
    return notes


def planning_for(constraints: dict, full_plan: bool = True) -> str:
    """One line summarising the final constraints, so wrong values are easy to spot.

    For a narrow question (full_plan=False) only the known values are shown.
    """
    c = constraints or {}
    travelers, days = c.get("travelers"), c.get("duration_days")
    parts = [
        c.get("destination") or "destination not provided",
        f"{travelers} traveller{'s' if travelers != 1 else ''}"
        if travelers
        else "travellers not provided",
        f"{days} day{'s' if days != 1 else ''}" if days else "days not provided",
        f"from {c['origin']}" if c.get("origin") else "origin not provided",
    ]
    if c.get("start_date"):
        parts.append(f"starting {c['start_date']}")
    elif c.get("travel_month"):
        parts.append(f"in {_month_name(c['travel_month'])}")
    else:
        parts.append("dates not provided")
    if c.get("budget_amount"):
        scope = "per person" if c.get("budget_scope") == "per_person" else "total"
        parts.append(f"budget {money(c['budget_amount'], c.get('budget_currency'))} {scope}")
    else:
        parts.append("budget not provided")
    if c.get("places"):
        parts.append("places: " + ", ".join(c["places"]))
    if c.get("interests"):
        parts.append("interests: " + ", ".join(c["interests"]))
    if c.get("pace"):
        parts.append(f"{c['pace']} pace")
    if not full_plan:
        parts = [p for p in parts if "not provided" not in p]
    return "**Planning for:** " + " · ".join(parts)


def budget_warning(budget: dict | None) -> str | None:
    """ "Over budget by ₹X" line (code-written), or None when the plan fits or can't be checked."""
    if not budget or not budget.get("over_by"):
        return None
    currency = budget.get("currency")
    return (
        f"**Over budget by {money(budget['over_by'], currency)}**: the estimate is "
        f"{money(budget.get('total'), currency)} against a budget of "
        f"{money(budget.get('limit'), currency)}."
    )


def plan_header(state) -> str:
    """Code-written header for every draft and final plan, as separate blocks: the
    constraints actually used, an over-budget warning, the assumptions taken from
    suggestions, and what could not be planned."""
    full_plan = state.get("request_scope", "full_plan") == "full_plan"
    blocks = [planning_for(state.get("trip_constraints") or {}, full_plan)]
    warning = budget_warning(state.get("budget"))
    if warning:
        blocks.append(f"> {warning}")
    if state.get("assumptions"):
        blocks.append(
            "**Assumptions** (suggested, not confirmed; tell me if any are wrong):\n"
            + "\n".join(f"- {a}" for a in state["assumptions"])
        )
    notes = plan_notes(state)
    if notes:
        blocks.append("**Not planned:**\n" + "\n".join(f"- {n}" for n in notes))
    return "\n\n".join(blocks) + "\n\n---\n\n"
