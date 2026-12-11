"""Flight, hotel and weather nodes.

Step 2: async, using tools bound to the persistent MCP sessions. Behaviour is
otherwise unchanged (fixed tool calls, raw results in prompts); Step 4 turns these
into real tool-calling agents with compact typed results.
"""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from app.graph.state import TravelState
from app.mcp.client import find_tool

logger = logging.getLogger(__name__)

FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


def make_flight_node(llm: BaseChatModel, tools: list[BaseTool]):
    async def flight_agent(state: TravelState):
        query = state["user_query"]
        try:
            airports = await find_tool(tools, "list_airports").ainvoke({})
            airlines = await find_tool(tools, "list_airlines").ainvoke({})
            logger.debug("AIRPORTS: %s", str(airports)[:500])
            logger.debug("AIRLINES: %s", str(airlines)[:500])

            prompt = FLIGHT_AGENT_PROMPT.format(
                query=query,
                airport_data=str(airports)[:3000],
                airline_data=str(airlines)[:3000],
            )
            response = await llm.ainvoke(
                [
                    SystemMessage(content="You are an expert travel flight planner."),
                    HumanMessage(content=prompt),
                ]
            )
            flight_data = response.content
        except Exception as exc:
            flight_data = f"Flight information unavailable: {exc}"

        return {
            "flight_results": flight_data,
            "messages": [AIMessage(content="Flight recommendations generated")],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    return flight_agent


def make_hotel_node(tools: list[BaseTool]):
    async def hotel_agent(state: TravelState):
        query = f"Best hotels for {state['user_query']}"
        try:
            hotel_results = await find_tool(tools, "tavily_search").ainvoke({"query": query})
        except Exception as exc:
            logger.warning("Hotel agent MCP error: %s", type(exc).__name__)
            hotel_results = (
                "Live hotel search is temporarily unavailable. "
                "Provide general accommodation and neighborhood "
                "guidance based on the destination and clearly "
                "label it as non-live advice."
            )

        return {
            "hotel_results": hotel_results,
            "messages": [AIMessage(content="Hotel information processed.")],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    return hotel_agent


async def extract_destination(llm: BaseChatModel, query: str) -> str:
    prompt = f"""
Extract only the destination city or country from the travel request.

Travel request:
{query}

Return only the destination name.
Do not add any explanation.
"""
    destination = str((await llm.ainvoke(prompt)).content).strip()
    if not destination:
        raise ValueError("The destination could not be extracted.")
    return destination


def make_weather_node(llm: BaseChatModel, tools: list[BaseTool]):
    async def weather_agent(state: TravelState):
        city = await extract_destination(llm, state["user_query"])
        try:
            weather_data = await find_tool(tools, "get_current_weather").ainvoke({"city": city})
            forecast_data = await find_tool(tools, "get_forecast").ainvoke({"city": city})
            weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""
        except Exception as exc:
            logger.warning("Weather agent MCP error: %s", type(exc).__name__)
            weather_results = (
                f"Live weather information for {city} "
                "is temporarily unavailable. Give general "
                "seasonal guidance and advise the traveler "
                "to verify the forecast before departure."
            )

        return {
            "weather_results": weather_results,
            "messages": [AIMessage(content="Weather information processed.")],
        }

    return weather_agent
