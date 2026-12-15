"""Graph construction and routing.

START -> guardrail -> intake -> clarify -> ask_user (interrupt "clarification") -> supervisor
                               clarify -> supervisor   (nothing to ask)
supervisor --Send--> specialist (parallel) -> review
review --Send--> specialist (redo, max_review_rounds)  |  review -> budget
budget -> itinerary -> human_approval (interrupt)
human_approval -> final -> END   (approved, or max_revisions reached; no LLM call)
human_approval -> supervisor (revision mode, re-runs only what the feedback changes;
                  no second clarification round)
guardrail (not allowed) -> blocked -> END

`tasks` in state lists the specialists to run next (first pass, review redo or
revision); `dispatch` turns it into one Send per task, or goes straight to budget when
there are none. Each Send carries its own payload, so one generic "specialist" node
serves flight, hotel and weather. Every branch writes only its own key of `results`
(merged by the merge_results reducer); review runs once, after all branches finish.
"""

from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer, Send

from app.config import Settings
from app.graph.nodes.approval import make_approval_node, make_final_node
from app.graph.nodes.blocked import blocked
from app.graph.nodes.clarify import ask_user, make_clarify_node, route_after_clarify
from app.graph.nodes.common import logged_node
from app.graph.nodes.guardrail import make_guardrail_node
from app.graph.nodes.intake import make_intake_node
from app.graph.nodes.itinerary import make_itinerary_node
from app.graph.nodes.planning import make_budget_node
from app.graph.nodes.review import make_review_node
from app.graph.nodes.specialists import make_specialist_runner
from app.graph.nodes.supervisor import make_supervisor_node
from app.graph.state import SpecialistTask, TravelState
from app.llm import Models
from app.schemas import SPECIALISTS


def route_after_guardrail(state: TravelState) -> str:
    # Fail closed: a missing flag means the guardrail did not explicitly allow it.
    return "intake" if state.get("guardrail_allowed") is True else "blocked"


def dispatch(state: TravelState) -> list[Send] | str:
    """One Send per pending task (run in parallel); straight to budget if there are none.

    Used after the supervisor (first pass or revision) and after review (redo).
    """
    instructions = {t["task"]: t.get("instruction", "") for t in state.get("tasks") or []}
    pending = [name for name in SPECIALISTS if name in instructions]
    if not pending:
        return "budget_agent"
    return [
        Send(
            "specialist",
            SpecialistTask(
                task=name,
                constraints=state.get("trip_constraints") or {},
                user_query=state["user_query"],
                instruction=instructions[name],
            ),
        )
        for name in pending
    ]


def make_specialist_node(run_specialist):
    async def specialist(task: SpecialistTask):
        result = await run_specialist(
            task["task"], task["constraints"], task["user_query"], task.get("instruction", "")
        )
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
    run_specialist = make_specialist_runner(
        models.specialist, tools, settings, {"experiences_agent": models.experiences}
    )
    nodes = {
        "guardrail": make_guardrail_node(models.guardrail),
        "blocked": blocked,
        "intake": make_intake_node(models.supervisor),
        "clarify": make_clarify_node(models.clarifier, settings.home_country),
        "ask_user": ask_user,
        "supervisor": make_supervisor_node(models.supervisor),
        "specialist": make_specialist_node(run_specialist),
        "review": make_review_node(models.specialist, settings),
        "budget_agent": make_budget_node(models.writer),
        "itinerary_agent": make_itinerary_node(models.itinerary),
        "human_approval": make_approval_node(settings.max_revisions),
        "final_agent": make_final_node(settings.max_revisions),
    }
    options = {
        # The node's input is the Send payload, not the graph state.
        "specialist": {"input_schema": SpecialistTask},
        # human_approval routes with Command(goto=...); declared so the diagram shows it.
        "human_approval": {"destinations": ("final_agent", "supervisor")},
    }

    graph = StateGraph(TravelState)
    for name, node in nodes.items():
        graph.add_node(name, logged_node(name, node), **options.get(name, {}))

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_after_guardrail, ["intake", "blocked"])
    graph.add_edge("intake", "clarify")
    graph.add_conditional_edges("clarify", route_after_clarify, ["ask_user", "supervisor"])
    graph.add_edge("ask_user", "supervisor")
    graph.add_conditional_edges("supervisor", dispatch, ["specialist", "budget_agent"])
    graph.add_edge("specialist", "review")
    graph.add_conditional_edges("review", dispatch, ["specialist", "budget_agent"])
    graph.add_edge("budget_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "human_approval")
    graph.add_edge("final_agent", END)
    graph.add_edge("blocked", END)

    return graph.compile(checkpointer=checkpointer)
