"""Human-in-the-loop approval and the final answer.

human_approval pauses the graph with interrupt() and routes on the user's answer:
approved, or the revision limit reached -> final_agent; changes requested ->
supervisor (revision mode), with the feedback and the revision count in state.

The final answer is the approved plan itself, rendered by code: no LLM call, so it
cannot drift from what the user approved (and it saves a large call per plan).
"""

from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.types import Command, interrupt

from app.graph.nodes.common import plan_header
from app.graph.state import TravelState

APPROVAL_REQUEST = (
    "Please review the draft itinerary. Approve it to create the final plan, "
    "or describe the changes you want."
)


def make_approval_node(max_revisions: int):
    async def human_approval(state: TravelState) -> Command[Literal["final_agent", "supervisor"]]:
        # Nothing may happen before interrupt(): on resume the node runs again from the
        # top, so any side effect here would happen twice. Never wrap it in try/except.
        revision = state.get("revision", 0)
        answer = interrupt(
            {
                "type": "approval",
                "question": "Do you approve this itinerary?",
                # The header is written by code from the final constraints, so a wrong
                # value (or an assumption) is visible before the user approves.
                "draft_itinerary": plan_header(state) + state.get("itinerary", ""),
                "itinerary_plan": state.get("itinerary_plan"),
                "approval_request": APPROVAL_REQUEST,
                "plan": {
                    "selected_agents": state.get("selected_agents", []),
                    "constraints": state.get("trip_constraints", {}),
                    "reasoning": state.get("supervisor_reasoning", ""),
                },
                "agent_status": {
                    agent: result.get("status")
                    for agent, result in (state.get("results") or {}).items()
                },
                "unresolved_issues": state.get("review_issues", []),
                "assumptions": state.get("assumptions", []),
                "revision": revision,
                "max_revisions": max_revisions,
                "agents_run": state.get("agents_run", []),
                "expected_response": {"approved": True, "feedback": "Changes, if not approved"},
            }
        )
        approved = bool(answer.get("approved", False))
        feedback = str(answer.get("feedback", "")).strip()
        if approved or revision >= max_revisions:
            note = "Draft approved." if approved else "Revision limit reached."
            return Command(
                goto="final_agent",
                update={
                    "approved": approved,
                    "human_feedback": feedback,
                    "revision_limit_reached": not approved,
                    "messages": [AIMessage(content=note)],
                },
            )
        return Command(
            goto="supervisor",
            update={
                "approved": False,
                "human_feedback": feedback,
                "revision": revision + 1,
                "review_round": 0,
                "messages": [AIMessage(content=f"Revision {revision + 1} requested.")],
            },
        )

    return human_approval


def limit_note(max_revisions: int, feedback: str) -> str:
    note = (
        f"\n\n---\n**Note:** the revision limit ({max_revisions}) was reached, "
        "so this is the last draft"
    )
    return note + (f"; your latest feedback was not applied: “{feedback}”." if feedback else ".")


def make_final_node(max_revisions: int):
    async def final_agent(state: TravelState):
        final = plan_header(state) + state.get("itinerary", "")
        if state.get("revision_limit_reached"):
            # Added by code, so the user is always told, whatever the model writes.
            final += limit_note(max_revisions, state.get("human_feedback", ""))
        note = "Final plan ready." if state.get("approved") else "Final plan (last draft) ready."
        return {"final_response": final, "messages": [AIMessage(content=note)]}

    return final_agent
