"""Response node for requests blocked by the guardrail."""

from langchain_core.messages import AIMessage

from app.graph.state import TravelState


async def guardrail_blocked_agent(state: TravelState):
    reason = (
        state.get("final_response")
        or state.get("guardrail_reason")
        or "This request was blocked by the travel input guardrail."
    )
    return {"final_response": reason, "messages": [AIMessage(content=reason)]}
