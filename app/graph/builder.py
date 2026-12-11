"""Graph construction and routing.

START -> guardrail -> supervisor --Send--> specialist (one branch per selected agent,
in parallel) -> budget -> itinerary -> human_approval (interrupt) -> final -> END
guardrail (not allowed) -> blocked -> END

Each Send carries its own payload (task, constraints, query), so one generic
"specialist" node serves flight, hotel and weather. Every branch writes only its own
key of `results` (merged by the merge_results reducer), and budget runs once, after
all branches of the superstep have finished.
"""

from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer, Send

from app.config import Settings
from app.graph.nodes.approval import human_approval_agent, make_final_node
from app.graph.nodes.blocked import blocked
from app.graph.nodes.common import logged_node
from app.graph.nodes.guardrail import make_guardrail_node
from app.graph.nodes.planning import make_budget_node, make_itinerary_node
from app.graph.nodes.specialists import make_specialist_runner
from app.graph.nodes.supervisor import make_supervisor_node
from app.graph.state import SpecialistTask, TravelState
from app.llm import Models
from app.schemas import SPECIALISTS


def route_after_guardrail(state: TravelState) -> str:
    # Fail closed: a missing flag means the guardrail did not explicitly allow it.
    return "supervisor" if state.get("guardrail_allowed") is True else "blocked"


def dispatch(state: TravelState) -> list[Send] | str:
    """One Send per selected specialist (run in parallel); straight to budget if none."""
    selected = [name for name in SPECIALISTS if name in (state.get("selected_agents") or [])]
    if not selected:
        return "budget_agent"
    return [
        Send(
            "specialist",
            SpecialistTask(
                task=name,
                constraints=state.get("trip_constraints") or {},
                user_query=state["user_query"],
            ),
        )
        for name in selected
    ]


def make_specialist_node(run_specialist):
    async def specialist(task: SpecialistTask):
        result = await run_specialist(task["task"], task["constraints"], task["user_query"])
        return {"results": {task["task"]: result}}

    return specialist


def build_graph(
    models: Models,
    tools: dict[str, list[BaseTool]],
    checkpointer: Checkpointer,
    settings: Settings,
):
    """Build and compile the graph once at startup.

    `tools` maps MCP server name -> tools bound to that server's persistent session;
    a missing or empty entry means the server is unavailable.
    """
    run_specialist = make_specialist_runner(models.specialist, tools, settings)
    nodes = {
        "guardrail": make_guardrail_node(models.guardrail),
        "blocked": blocked,
        "supervisor": make_supervisor_node(models.supervisor),
        "specialist": make_specialist_node(run_specialist),
        "budget_agent": make_budget_node(models.writer),
        "itinerary_agent": make_itinerary_node(models.writer),
        "human_approval": human_approval_agent,
        "final_agent": make_final_node(models.writer),
    }

    graph = StateGraph(TravelState)
    for name, node in nodes.items():
        if name == "specialist":
            # The node's input is the Send payload, not the graph state.
            graph.add_node(name, logged_node(name, node), input_schema=SpecialistTask)
        else:
            graph.add_node(name, logged_node(name, node))

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_after_guardrail, ["supervisor", "blocked"])
    graph.add_conditional_edges("supervisor", dispatch, ["specialist", "budget_agent"])
    graph.add_edge("specialist", "budget_agent")
    graph.add_edge("budget_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "human_approval")
    graph.add_edge("human_approval", "final_agent")
    graph.add_edge("final_agent", END)
    graph.add_edge("blocked", END)

    return graph.compile(checkpointer=checkpointer)
