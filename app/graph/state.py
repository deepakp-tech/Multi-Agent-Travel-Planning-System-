"""Graph state.

Values are plain JSON-compatible types. Typed models (app/schemas.py) are validated
at node boundaries and stored with `model_dump(mode="json")`: the checkpointer then
never has to deserialize custom classes, and results go to the API as-is.
"""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage

# Value that deletes an agent's result in the `results` reducer (e.g. "skip flights").
# None rather than a custom object: state must stay JSON-serialisable.
DROP_RESULT = None


def merge_results(
    left: dict[str, dict] | None, right: dict[str, dict | None] | None
) -> dict[str, dict]:
    """Reducer for `results`: each specialist adds or replaces its own key.

    Parallel branches each return {"<agent>": {...}}; LangGraph applies their updates
    with this function, so no branch overwrites another's result. A value of
    DROP_RESULT removes that agent's result.

    A failed result never replaces a usable one: if a redo fails (e.g. rate-limited),
    the previous attempt is kept, marked "partial" with a note, so it stays visible.
    """
    merged = dict(left or {})
    for agent, result in (right or {}).items():
        previous = merged.get(agent)
        if result is DROP_RESULT:
            merged.pop(agent, None)
        elif (
            result.get("status") == "failed"
            and previous
            and previous.get("status") in ("ok", "partial")
        ):
            note = f"retry failed ({result.get('error') or 'no result'}); kept the earlier result"
            merged[agent] = previous | {"status": "partial", "error": note}
        else:
            merged[agent] = result
    return merged


class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Guardrail (missing guardrail_allowed is treated as blocked)
    guardrail_allowed: bool
    guardrail_category: str
    guardrail_reason: str

    # Intake + clarification (Step 7b)
    destination_kind: str  # city | region | country | unknown
    request_scope: str  # full_plan | specific_question
    questions: list[dict]  # ClarificationQuestion dicts asked in the one clarification round
    assumptions: list[str]  # values taken from suggestions, shown in the draft and final plan
    assumed_fields: list[str]  # question fields those assumptions came from (for the UI)
    clarified: bool

    # Supervisor
    selected_agents: list[str]  # specialists in the plan; budget + itinerary always run
    trip_constraints: dict[str, Any]  # TripConstraints.model_dump(mode="json")
    supervisor_reasoning: str

    # Specialists to run next: [{"task", "instruction"}]. Written by the supervisor (first
    # pass or revision) and by review (redo); `dispatch` turns it into Sends.
    tasks: list[dict[str, str]]
    agents_run: list[str]  # specialists run in the current pass, redos included

    # Specialists: agent name -> AgentResult.model_dump(mode="json")
    results: Annotated[dict[str, dict], merge_results]

    # Review: rounds used in this pass, and problems left unresolved ([{"agent","problem"}])
    review_round: int
    review_issues: list[dict[str, str]]

    # Budget (BudgetEstimate + computed total, by_category, limit, fits, over_by, verdict)
    budget: dict[str, Any]
    # Itinerary: the checked ItineraryPlan (+ warnings) and its code-rendered Markdown
    itinerary_plan: dict[str, Any]
    itinerary: str

    # Human-in-the-loop
    approval_request: str
    approved: bool
    human_feedback: str
    revision: int  # number of "request changes" loops so far
    revision_limit_reached: bool
    final_response: str

    llm_calls: int


class SpecialistTask(TypedDict):
    """Payload of the Send that starts one specialist branch."""

    task: str
    constraints: dict[str, Any]
    user_query: str
    instruction: str  # "" on a first attempt; what to fix on a redo or revision
