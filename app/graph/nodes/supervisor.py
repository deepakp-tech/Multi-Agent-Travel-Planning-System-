"""Supervisor node with the input guardrail (split into its own node in Step 3)."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from app.graph.nodes.common import (
    AGENT_ORDER,
    KNOWN_AGENTS,
    empty_constraints,
    json_from_llm,
    llm_text,
)
from app.graph.state import TravelState

logger = logging.getLogger(__name__)

GUARDRAIL_PROMPT = """
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

SUPERVISOR_PROMPT = """
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": [
    "flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"
  ],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""


def make_supervisor_node(llm: BaseChatModel):
    async def supervisor_agent(state: TravelState):
        query = state["user_query"]
        llm_calls = state.get("llm_calls", 0)

        # Fail open on parser/model errors (original behaviour; fixed in Step 3).
        try:
            guardrail_raw = await llm_text(
                llm,
                "You are the input guardrail for a travel-planning application. "
                "Return strict JSON only.",
                GUARDRAIL_PROMPT.format(query=query),
            )
            guardrail_result = json_from_llm(guardrail_raw)
            allowed = bool(guardrail_result.get("allowed", True))
            guardrail_reason = str(guardrail_result.get("reason", "")).strip()
            llm_calls += 1
        except Exception as exc:
            logger.warning("Guardrail fallback used: %s", type(exc).__name__)
            allowed = True
            guardrail_reason = "Guardrail validation fallback allowed the request."

        if not allowed:
            reason = guardrail_reason or (
                "TripMate AI can only help with travel-planning requests. "
                "Please ask about a destination, flight, hotel, weather, budget, "
                "or itinerary."
            )
            return {
                "guardrail_allowed": False,
                "guardrail_reason": reason,
                "selected_agents": [],
                "trip_constraints": empty_constraints(),
                "supervisor_reasoning": reason,
                "final_response": reason,
                "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
                "llm_calls": llm_calls,
            }

        try:
            supervisor_raw = await llm_text(
                llm,
                "You route work to travel specialist agents. Return strict JSON only.",
                SUPERVISOR_PROMPT.format(query=query),
            )
            parsed = json_from_llm(supervisor_raw)
            requested_agents = parsed.get("selected_agents", [])
            selected_agents = [
                name for name in AGENT_ORDER if name in requested_agents and name in KNOWN_AGENTS
            ]

            # The itinerary agent integrates whichever specialist results were selected.
            if "itinerary_agent" not in selected_agents:
                selected_agents.append("itinerary_agent")

            constraints = empty_constraints()
            parsed_constraints = parsed.get("trip_constraints", {})
            if isinstance(parsed_constraints, dict):
                constraints.update(parsed_constraints)

            reasoning = str(parsed.get("reasoning", "")).strip()
            llm_calls += 1
        except Exception as exc:
            logger.warning("Supervisor fallback used: %s", type(exc).__name__)
            selected_agents = AGENT_ORDER.copy()
            constraints = empty_constraints()
            reasoning = (
                "Supervisor parsing failed, so the original full travel workflow "
                "was selected as a safe fallback."
            )

        return {
            "guardrail_allowed": True,
            "guardrail_reason": guardrail_reason,
            "selected_agents": selected_agents,
            "trip_constraints": constraints,
            "supervisor_reasoning": reasoning,
            "messages": [AIMessage(content="Supervisor created the agent plan.")],
            "llm_calls": llm_calls,
        }

    return supervisor_agent
