"""Supervisor: picks the specialists and extracts typed trip constraints.

Runs only after the guardrail has allowed the request. One structured call replaces
the old free-text JSON parsing and the separate "extract the destination" call the
weather agent used to make.
"""

import logging
from datetime import date

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.state import TravelState
from app.schemas import SupervisorPlan

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM = """\
You are the supervisor of a travel-planning team. Today is {today}.

1. Choose the specialists this request needs:
   - flight_agent: getting there by air (flights, airports, airlines, routes)
   - hotel_agent: where to stay
   - weather_agent: weather, season, forecast, what to pack
   A full trip plan usually needs all three. Leave flight_agent out when no origin is
   given and the user does not ask about flights.
   A budget check and the itinerary always run afterwards; do not choose them.

2. Extract the trip constraints exactly as the user stated them. Use null for anything
   not stated; never guess. Resolve relative dates ("next Friday") against today.
   budget_currency is an ISO 4217 code (₹, Rs or rupees -> INR). budget_scope is
   "per_person" only if the user says so; a budget for a group is "total".

3. Write `reasoning` as one short sentence."""


def make_supervisor_node(llm: BaseChatModel):
    # Only malformed output is retried. Other errors (rate limits, outages) propagate:
    # silently running every agent with empty constraints would hide the failure.
    planner = llm.with_structured_output(
        SupervisorPlan, method="json_schema", strict=True
    ).with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)

    async def supervisor(state: TravelState):
        plan: SupervisorPlan = await planner.ainvoke(
            [
                SystemMessage(content=SUPERVISOR_SYSTEM.format(today=date.today().isoformat())),
                HumanMessage(content=f"<user_request>\n{state['user_query']}\n</user_request>"),
            ]
        )
        logger.info(
            "Supervisor plan: agents=%s destination=%s budget=%s %s",
            plan.selected_agents,
            plan.constraints.destination,
            plan.constraints.budget_amount,
            plan.constraints.budget_currency,
        )
        return {
            "selected_agents": list(plan.selected_agents),
            "trip_constraints": plan.constraints.model_dump(mode="json"),
            "supervisor_reasoning": plan.reasoning.strip(),
            "messages": [AIMessage(content="Supervisor created the agent plan.")],
        }

    return supervisor
