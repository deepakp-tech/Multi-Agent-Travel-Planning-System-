"""Graph state.

Values are plain JSON-compatible types. Typed models (app/schemas.py) are validated
at node boundaries and stored with `model_dump(mode="json")`: the checkpointer then
never has to deserialize custom classes, and results go to the API as-is.
"""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage


def merge_results(left: dict[str, dict] | None, right: dict[str, dict] | None) -> dict[str, dict]:
    """Reducer for `results`: each specialist adds its own key.

    Parallel branches each return {"<agent>": {...}}; LangGraph applies their updates
    with this function, so no branch overwrites another's result.
    """
    return {**(left or {}), **(right or {})}


class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Guardrail (missing guardrail_allowed is treated as blocked)
    guardrail_allowed: bool
    guardrail_category: str
    guardrail_reason: str

    # Supervisor
    selected_agents: list[str]  # specialists only; budget + itinerary always run
    trip_constraints: dict[str, Any]  # TripConstraints.model_dump(mode="json")
    supervisor_reasoning: str

    # Specialists: agent name -> AgentResult.model_dump(mode="json")
    results: Annotated[dict[str, dict], merge_results]

    # Budget (BudgetEstimate + computed total/verdict) and itinerary
    budget: dict[str, Any]
    itinerary: str

    # Human-in-the-loop
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: int


class SpecialistTask(TypedDict):
    """Payload of the Send that starts one specialist branch (Step 5)."""

    task: str
    constraints: dict[str, Any]
    user_query: str
