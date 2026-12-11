"""Human-in-the-loop approval and final response nodes (original behaviour; Step 7 loops back)."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from app.graph.nodes.common import budget_text, constraints_text, results_text
from app.graph.state import TravelState


async def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except: LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )
    return {
        "approved": bool(review.get("approved", False)),
        "human_feedback": str(review.get("feedback", "")).strip(),
        "messages": [AIMessage(content="Human approval step completed.")],
    }


def make_final_node(llm: BaseChatModel):
    async def final_agent(state: TravelState):
        if state.get("approved", False):
            review_instruction = (
                "The user approved the draft. Preserve its decisions while polishing it."
            )
        else:
            feedback = state.get("human_feedback", "") or "Improve the draft before finalizing it."
            review_instruction = f"""
The user requested a revision. Apply this feedback carefully:
{feedback}
"""

        final_prompt = f"""
Generate the final travel response for the user.

Human Review:
{review_instruction}

User Request:
{state["user_query"]}

Supervisor Constraints:
{constraints_text(state)}

Specialist Results (facts with sources):
{results_text(state)}

Budget (each figure labelled "from tool" or "estimate"):
{budget_text(state.get("budget"))}

Draft Itinerary:
{state.get("itinerary", "")}

Format the final answer beautifully using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- Be clear and practical.
- Never invent prices or facts; keep the "from tool" / "estimate" labels on figures.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
- Incorporate the human feedback when revision was requested.
"""
        response = await llm.ainvoke(
            [
                SystemMessage(content="You are a professional AI travel booking assistant."),
                HumanMessage(content=final_prompt),
            ]
        )
        return {
            "final_response": response.content,
            "messages": [response],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    return final_agent
