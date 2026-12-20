"""Itinerary node: a structured ItineraryPlan, checked by code.

The model returns stops, legs, days and items (strict structured output). The code then
checks what the model cannot be trusted with:
  * every source_id must name a real specialist fact (F1, F2, ...); an unknown one is
    cleared and a "tool" cost becomes an "estimate", as the budget does with fact IDs;
  * day numbers are put in order, calendar dates are computed from the start date (and
    left out when there is none), and stops are checked against the trip length;
  * an over-budget plan always says so in its summary.
Problems that can't be fixed are listed in plan["warnings"] and shown with the plan.

The draft, the final plan and the PDF are rendered from the result (app/render.py), so
there is no separate model-written write-up that could disagree with it.
"""

import logging
from datetime import date, timedelta

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.nodes.common import (
    budget_text,
    constraints_text,
    feedback_text,
    issues_text,
    money,
    numbered_facts,
    plan_notes,
    results_text,
)
from app.graph.state import TravelState
from app.render import render_plan
from app.schemas import MAX_PLAN_DAYS, ItineraryPlan

logger = logging.getLogger(__name__)

ITINERARY_SYSTEM = """\
You are an expert travel planner. Return the trip plan as structured data.
- days: one entry per trip day (the trip length in the constraints, 3 if unknown, at most
  14), each with 2-5 items in slot order (morning, afternoon, evening, night). Name the
  attractions, food and stays from the specialist facts (experiences_agent first) and
  match the interests, places and pace in the constraints.
- stops: the overnight cities in order; nights add up to the trip's nights (days - 1);
  arrive_day is the trip day of arrival.
- legs: the journeys in order, from the starting city if known (and back to it at the
  end). Do not plan anything listed under "Not planned" (e.g. no flights).
- source_id: the ID of the fact (e.g. F3) an item or leg comes from, or null.
- cost: the group's cost. cost_basis "tool" only when that fact states the figure;
  otherwise a realistic "estimate" (free sights cost 0). Never invent flight numbers,
  hotel names, prices or forecasts that are not in the facts.
- date: always null (dates are filled in from the start date).
- summary: at most 60 words. If the budget says it is over budget, say so and name the
  biggest saving.
- tips: at most 5 short practical tips from the facts (weather, booking, customs).
- For a narrow question (request_scope specific_question), answer it in the summary and
  tips, and leave stops, legs and days empty.
- If user feedback is given, apply it: this plan replaces the previous one."""


def check_plan(plan: ItineraryPlan, state: TravelState) -> dict:
    """Validate a model-written plan against the facts and the constraints (pure).

    Returns the plan as a JSON dict with `warnings` added.
    """
    constraints = state.get("trip_constraints") or {}
    budget = state.get("budget") or {}
    known = {fact_id for fact_id, _, _ in numbered_facts(state.get("results") or {})}
    data = plan.model_dump(mode="json")
    warnings: list[str] = []

    # Citations the model wrote, and how many named no real fact (cleared below). The
    # eval harness reads these: after clearing, every remaining citation is valid.
    stats = {"cited": 0, "cleared": 0}

    def source(value: str | None, where: str) -> str | None:
        fact_id = (value or "").strip().upper() or None
        stats["cited"] += bool(fact_id)
        if fact_id and fact_id not in known:
            stats["cleared"] += 1
            logger.info("Itinerary %s cites unknown fact %r: cleared", where, value)
            return None
        return fact_id

    for leg in data["legs"]:
        leg["source_id"] = source(leg["source_id"], f"leg {leg['from_city']}->{leg['to_city']}")
        leg["cost_basis"] = "tool" if leg["source_id"] and leg["cost"] is not None else "estimate"

    days = sorted(data["days"], key=lambda d: d["day"])
    if [d["day"] for d in days] != list(range(1, len(days) + 1)):
        warnings.append("Day numbers were out of order and have been renumbered.")
    start = constraints.get("start_date")
    for number, day in enumerate(days, start=1):
        day["day"] = number
        # Dates come from code: the model never states calendar dates.
        day["date"] = (
            (date.fromisoformat(start) + timedelta(days=number - 1)).isoformat() if start else None
        )
        for item in day["items"]:
            item["source_id"] = source(item["source_id"], f"day {number} item")
            if item["cost_basis"] == "tool" and not item["source_id"]:
                item["cost_basis"] = "estimate"
    data["days"] = days

    wanted = constraints.get("duration_days")
    if days and wanted and len(days) != min(wanted, MAX_PLAN_DAYS):
        warnings.append(f"The plan has {len(days)} days; the trip is {wanted} days.")
    if wanted and wanted > MAX_PLAN_DAYS:
        warnings.append(f"Only the first {MAX_PLAN_DAYS} days are planned in detail.")

    stops = sorted(data["stops"], key=lambda s: s["arrive_day"])
    for stop in stops:
        stop["arrive_day"] = min(max(stop["arrive_day"], 1), max(len(days), 1))
        stop["nights"] = max(stop["nights"], 0)
    data["stops"] = stops
    nights = sum(stop["nights"] for stop in stops)
    if stops and days and nights not in (len(days) - 1, len(days)):
        warnings.append(f"The stops add up to {nights} nights for a {len(days)}-day plan.")
    day_cities = {d["city"].lower() for d in days}
    for stop in stops:
        if days and stop["city"].lower() not in day_cities:
            warnings.append(f"{stop['city']} is a stop but no day is spent there.")

    if budget.get("over_by") and "budget" not in data["summary"].lower():
        # Added by code so an over-budget plan always says so, whatever the model wrote.
        data["summary"] += (
            f" This plan is over budget by {money(budget['over_by'], budget.get('currency'))};"
            " see the budget for where to save."
        )
    data["warnings"] = warnings
    data["citation_stats"] = stats
    return data


def make_itinerary_node(llm: BaseChatModel):
    planner = llm.with_structured_output(
        ItineraryPlan, method="json_schema", strict=True
    ).with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)

    async def itinerary_agent(state: TravelState):
        prompt = (
            f"Request: {state['user_query']}\n\n"
            f"request_scope: {state.get('request_scope', 'full_plan')}\n\n"
            f"Trip constraints: {constraints_text(state)}\n\n"
            f"Specialist results:\n{results_text(state)}\n\n"
            f"Budget:\n{budget_text(state.get('budget'))}\n\n"
            f"Known gaps:\n{issues_text(state)}\n\n"
            f"Not planned:\n{chr(10).join(plan_notes(state)) or 'none'}"
        )
        feedback = feedback_text(state)
        if feedback:
            prompt += f"\n\nUser feedback on the previous draft:\n{feedback}"
        plan: ItineraryPlan = await planner.ainvoke(
            [SystemMessage(content=ITINERARY_SYSTEM), HumanMessage(content=prompt)]
        )
        data = check_plan(plan, state)
        if data["warnings"]:
            logger.info("Itinerary checks: %s", "; ".join(data["warnings"]))
        return {
            "itinerary_plan": data,
            "itinerary": render_plan(data, state),
            "messages": [AIMessage(content="Draft itinerary created for human review.")],
        }

    return itinerary_agent
