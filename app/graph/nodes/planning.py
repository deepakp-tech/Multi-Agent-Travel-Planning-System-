"""Budget and itinerary nodes.

Both read only the compact specialist results (summaries + sourced facts), never raw
tool output. The budget is structured: the model classifies each figure as
"from_tool" or "estimate", and the code (not the model) adds up the total and checks
it against the user's budget.
"""

import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.nodes.common import (
    budget_text,
    constraints_text,
    feedback_text,
    issues_text,
    numbered_facts,
    plan_notes,
    results_text,
)
from app.graph.state import TravelState
from app.schemas import BudgetEstimate

logger = logging.getLogger(__name__)

BUDGET_SYSTEM = """\
You are a careful travel budget analyst. Build a cost breakdown for the whole group and
the whole trip: transport, accommodation, food, local transport, activities.
- basis "from_tool" only when a specialist fact states that figure; put that fact's ID
  (e.g. F3) in `fact_id`. Scale it (e.g. per night x nights) only with numbers from the
  facts and the constraints.
- Everything else is basis "estimate", with a realistic amount for the destination.
- Use the user's budget currency if one is given. Do not add a total: it is computed.
- If user feedback is given, follow it (e.g. leave out flights the user skipped).
- notes: at most 40 words."""

ITINERARY_SYSTEM = """\
You are an expert travel planner. Write a practical day-by-day itinerary in Markdown.
- Build the activities from the experiences_agent facts (name the attractions) and match
  the interests, places and pace in the constraints.
- Use the specialist facts and the budget lines as given. Never invent prices, flight
  numbers, hotel names or forecasts; where something is missing say "not available
  from tools".
- Keep the budget labels ("from tool" / "estimate") when you mention a figure.
- Use the budget total and "fits the budget" verdict exactly as given; never recompute
  them.
- If there are known gaps, say briefly what is missing. Do not plan anything listed under
  "Not planned". If no dates are given, do not state calendar dates (use Day 1, Day 2).
- If user feedback is given, apply it: this draft replaces the previous one.
- At most 450 words. This is a draft for the user to review."""


def _verdict(total: float | None, constraints: dict, currency: str) -> str:
    amount = constraints.get("budget_amount")
    if amount is None or total is None:
        return "unclear (no budget or no total)"
    if constraints.get("budget_currency") not in (None, currency):
        return "unclear (different currency)"
    per_person = constraints.get("budget_scope") == "per_person"
    limit = amount * (constraints.get("travelers") or 1) if per_person else amount
    return f"{'yes' if total <= limit else 'no'} (limit {currency} {limit:,.0f})"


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
        budget = estimate.model_dump(mode="json") | {
            "lines": lines,
            "total": total,
            "verdict": _verdict(total, state.get("trip_constraints") or {}, estimate.currency),
        }
        return {
            "budget": budget,
            "messages": [AIMessage(content="Budget estimate created.")],
        }

    return budget_agent


def make_itinerary_node(llm: BaseChatModel):
    async def itinerary_agent(state: TravelState):
        prompt = _with_feedback(
            f"Request: {state['user_query']}\n\n"
            f"Trip constraints: {constraints_text(state)}\n\n"
            f"Specialist results:\n{results_text(state)}\n\n"
            f"Budget:\n{budget_text(state.get('budget'))}\n\n"
            f"Known gaps:\n{issues_text(state)}\n\n"
            f"Not planned:\n{chr(10).join(plan_notes(state)) or 'none'}",
            state,
        )
        response = await llm.ainvoke(
            [SystemMessage(content=ITINERARY_SYSTEM), HumanMessage(content=prompt)]
        )
        return {
            "itinerary": str(response.content),
            "messages": [AIMessage(content="Draft itinerary created for human review.")],
        }

    return itinerary_agent
