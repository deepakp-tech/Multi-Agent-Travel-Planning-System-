"""Budget node.

It reads only the compact specialist results (summaries + sourced facts), never raw
tool output. The budget is structured: the model classifies each figure as
"from_tool" or "estimate" and gives it a category; the code (not the model) adds up
the total and the per-category totals and checks them against the user's budget,
including by how much the plan is over it.

The itinerary node is in itinerary.py.
"""

import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.nodes.common import (
    constraints_text,
    feedback_text,
    money,
    numbered_facts,
    results_text,
)
from app.graph.state import TravelState
from app.schemas import BUDGET_CATEGORIES, BudgetEstimate

logger = logging.getLogger(__name__)

BUDGET_SYSTEM = """\
You are a careful travel budget analyst. Build a cost breakdown for the whole group and
the whole trip: transport, accommodation, food, local transport, activities.
- basis "from_tool" only when a specialist fact states that figure; put that fact's ID
  (e.g. F3) in `fact_id`. Scale it (e.g. per night x nights) only with numbers from the
  facts and the constraints.
- Everything else is basis "estimate", with a realistic amount for the destination.
- Give every line a category: transport, stay, food, local, activities or other.
- Use the user's budget currency if one is given. Do not add a total: it is computed.
- If user feedback is given, follow it (e.g. leave out flights the user skipped).
- notes: at most 40 words."""


def budget_status(total: float | None, constraints: dict, currency: str) -> dict:
    """The budget check, computed by code: limit, fits, over_by and a one-line verdict.

    `limit` is the whole group's budget (a per-person budget times the travellers);
    `over_by` is how much the total exceeds it (None when it fits or can't be checked).
    """
    amount = constraints.get("budget_amount")
    unknown = {"limit": None, "fits": None, "over_by": None}
    if amount is None or total is None:
        return unknown | {"verdict": "unclear (no budget or no total)"}
    if constraints.get("budget_currency") not in (None, currency):
        return unknown | {"verdict": "unclear (different currency)"}
    per_person = constraints.get("budget_scope") == "per_person"
    limit = amount * (constraints.get("travelers") or 1) if per_person else amount
    if total <= limit:
        verdict = f"yes (limit {money(limit, currency)})"
        return {"limit": limit, "fits": True, "over_by": None, "verdict": verdict}
    over_by = total - limit
    verdict = f"no: over budget by {money(over_by, currency)} (limit {money(limit, currency)})"
    return {"limit": limit, "fits": False, "over_by": over_by, "verdict": verdict}


def totals_by_category(lines: list[dict]) -> list[dict]:
    """Per-category totals, split into figures from tools and estimates (for the bar)."""
    rows = []
    for category in BUDGET_CATEGORIES:
        tool = sum(
            line["amount"] or 0
            for line in lines
            if line["category"] == category and line["basis"] == "from_tool"
        )
        estimate = sum(
            line["amount"] or 0
            for line in lines
            if line["category"] == category and line["basis"] == "estimate"
        )
        if tool or estimate:
            total = tool + estimate
            rows.append({"category": category, "amount": total, "tool": tool, "estimate": estimate})
    return rows


def verify_budget_sources(estimate: BudgetEstimate, results: dict) -> list[dict]:
    """Resolve each from_tool line's fact ID to that fact's source URL.

    A line whose ID doesn't name a real fact is relabelled "estimate". Returns plain
    dicts with `source` filled in for verified lines.
    """
    sources = {fact_id: fact["source"] for fact_id, _, fact in numbered_facts(results)}
    lines = []
    for line in estimate.lines:
        source = sources.get((line.fact_id or "").strip().upper())
        if line.basis == "from_tool" and source is None:
            logger.info(
                "Budget line %r cites unknown fact %r: estimate", line.item[:40], line.fact_id
            )
            line = line.model_copy(update={"basis": "estimate", "fact_id": None})
        lines.append(line.model_dump(mode="json") | {"source": source if line.fact_id else None})
    return lines


def _with_feedback(prompt: str, state: TravelState) -> str:
    feedback = feedback_text(state)
    return f"{prompt}\n\nUser feedback on the previous draft:\n{feedback}" if feedback else prompt


def make_budget_node(llm: BaseChatModel):
    estimator = llm.with_structured_output(
        BudgetEstimate, method="json_schema", strict=True
    ).with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)

    async def budget_agent(state: TravelState):
        estimate: BudgetEstimate = await estimator.ainvoke(
            [
                SystemMessage(content=BUDGET_SYSTEM),
                HumanMessage(
                    content=_with_feedback(
                        f"Trip constraints: {constraints_text(state)}\n\n"
                        f"Specialist results:\n{results_text(state)}",
                        state,
                    )
                ),
            ]
        )
        lines = verify_budget_sources(estimate, state.get("results") or {})
        amounts = [line["amount"] for line in lines if line["amount"] is not None]
        total = sum(amounts) if amounts else None
        status = budget_status(total, state.get("trip_constraints") or {}, estimate.currency)
        budget = estimate.model_dump(mode="json") | {
            "lines": lines,
            "total": total,
            "by_category": totals_by_category(lines),
            # from_tool lines the model wrote, and how many cited no real fact (relabelled)
            "citation_stats": {
                "cited": sum(line.basis == "from_tool" for line in estimate.lines),
                "cleared": sum(line.basis == "from_tool" for line in estimate.lines)
                - sum(line["basis"] == "from_tool" for line in lines),
            },
            **status,
        }
        return {
            "budget": budget,
            "messages": [AIMessage(content="Budget estimate created.")],
        }

    return budget_agent
