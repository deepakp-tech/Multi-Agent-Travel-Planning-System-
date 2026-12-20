"""Response node for requests the guardrail did not allow."""

from langchain_core.messages import AIMessage

from app.graph.state import TravelState

DEFAULT_REASON = "This request was blocked by the travel input guardrail."


async def blocked(state: TravelState):
    reason = state.get("guardrail_reason") or DEFAULT_REASON
    return {"final_response": reason, "messages": [AIMessage(content=reason)]}
