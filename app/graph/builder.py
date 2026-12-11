"""Graph construction and routing (original sequential topology; parallel fan-out in Step 5)."""

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.graph.nodes.approval import human_approval_agent, make_final_node
from app.graph.nodes.blocked import guardrail_blocked_agent
from app.graph.nodes.common import AGENT_ORDER, logged_node
from app.graph.nodes.planning import make_budget_node, make_itinerary_node
from app.graph.nodes.specialists import make_flight_node, make_hotel_node, make_weather_node
from app.graph.nodes.supervisor import make_supervisor_node
from app.graph.state import TravelState

ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"
    selected = _selected_agents(state)
    return selected[0] if selected else "itinerary_agent"


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)
        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent
        return "itinerary_agent"

    return route


def build_graph(
    llm: BaseChatModel,
    tools: dict[str, list[BaseTool]],
    checkpointer: Checkpointer,
):
    """Build and compile the graph once at startup.

    `tools` maps MCP server name -> tools bound to that server's persistent session;
    a missing or empty entry means the server is unavailable.
    """
    nodes = {
        "supervisor": make_supervisor_node(llm),
        "guardrail_blocked": guardrail_blocked_agent,
        "flight_agent": make_flight_node(llm, tools.get("aviationstack", [])),
        "hotel_agent": make_hotel_node(tools.get("tavily", [])),
        "weather_agent": make_weather_node(llm, tools.get("weather", [])),
        "budget_agent": make_budget_node(llm),
        "itinerary_agent": make_itinerary_node(llm),
        "human_approval": human_approval_agent,
        "final_agent": make_final_node(llm),
    }

    graph = StateGraph(TravelState)
    for name, node in nodes.items():
        graph.add_node(name, logged_node(name, node))

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)
    for agent in ("flight_agent", "hotel_agent", "weather_agent", "budget_agent"):
        graph.add_conditional_edges(agent, route_after_agent(agent), ROUTE_MAP)

    graph.add_edge("itinerary_agent", "human_approval")
    graph.add_edge("human_approval", "final_agent")
    graph.add_edge("final_agent", END)
    graph.add_edge("guardrail_blocked", END)

    return graph.compile(checkpointer=checkpointer)
