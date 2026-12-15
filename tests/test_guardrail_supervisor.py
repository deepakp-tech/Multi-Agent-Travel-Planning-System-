"""Step 3: typed schemas, the fail-closed guardrail and the structured supervisor."""

import pytest
from langchain_core.utils.function_calling import convert_to_json_schema
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.builder import build_graph, route_after_guardrail
from app.graph.nodes.guardrail import BLOCKED_MESSAGES, MAX_QUERY_CHARS, UNAVAILABLE
from app.llm import Models
from app.schemas import (
    AgentResult,
    BudgetEstimate,
    DraftQuestions,
    GuardrailDecision,
    IntakeResult,
    ItineraryPlan,
    ReviewVerdict,
    RevisionPlan,
    SupervisorPlan,
    TripConstraints,
)
from tests.fakes import (
    ALL_AGENTS,
    BUDGET,
    FULL_GOA,
    FakeChatModel,
    fake_settings,
    intake,
    itinerary,
    plan,
)

GOA = "5 days in Goa from Bhubaneswar under ₹40,000 for 2 people"
TRAVEL = {"category": "travel", "reason": "Trip planning request."}


async def run(llm: FakeChatModel, query: str):
    graph = build_graph(Models.single(llm), {}, InMemorySaver(), fake_settings())
    config = {"configurable": {"thread_id": "t"}}
    nodes = []
    async for update in graph.astream({"user_query": query}, config, stream_mode="updates"):
        nodes.extend(update)
    state = (await graph.aget_state(config)).values
    return nodes, state


# --- schemas -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹", "INR"),
        ("Rs.", "INR"),
        ("rupees", "INR"),
        ("inr", "INR"),
        ("EUR", "EUR"),
        ("$$$", None),
    ],
)
def test_currency_is_normalised_to_iso_4217(raw, expected):
    data = FULL_GOA | {"budget_currency": raw}
    assert TripConstraints.model_validate(data).budget_currency == expected


def test_unknown_or_impossible_values_become_null():
    data = FULL_GOA | {
        "budget_amount": None,
        "start_date": "next week",
        "travel_month": "January",
        "travelers": 0,
    }
    constraints = TripConstraints.model_validate(data)
    assert constraints.budget_currency is None  # no amount -> no currency/scope
    assert constraints.budget_scope is None
    assert constraints.start_date is None
    assert constraints.travel_month is None
    assert constraints.travelers is None


def test_supervisor_plan_dedupes_agents_in_canonical_order():
    result = SupervisorPlan.model_validate(plan(["weather_agent", "flight_agent", "weather_agent"]))
    assert result.selected_agents == ["flight_agent", "weather_agent"]


def _assert_strict(node: dict, path: str = "$") -> None:
    if node.get("type") == "object":
        assert node.get("additionalProperties") is False, path
        assert set(node.get("required", [])) == set(node["properties"]), path
    for key, value in node.items():
        children = value if isinstance(value, list) else [value]
        for child in children:
            if isinstance(child, dict):
                _assert_strict(child, f"{path}.{key}")


@pytest.mark.parametrize(
    "schema",
    [
        GuardrailDecision,
        IntakeResult,
        SupervisorPlan,
        DraftQuestions,
        AgentResult,
        ReviewVerdict,
        RevisionPlan,
        BudgetEstimate,
        ItineraryPlan,
    ],
)
def test_schemas_are_valid_for_groq_strict_mode(schema):
    """Strict mode needs every property required and no extra properties, at every level."""
    _assert_strict(convert_to_json_schema(schema, strict=True))


# --- guardrail -----------------------------------------------------------------


def test_missing_guardrail_flag_routes_to_blocked():
    assert route_after_guardrail({}) == "blocked"
    assert route_after_guardrail({"guardrail_allowed": "yes"}) == "blocked"


async def test_off_topic_request_is_blocked_before_the_supervisor():
    llm = FakeChatModel(
        {"GuardrailDecision": [{"category": "off_topic", "reason": "Not about travel."}]}
    )
    nodes, state = await run(llm, "write my homework")
    assert nodes == ["guardrail", "blocked"]
    assert llm.calls == ["GuardrailDecision"]
    assert state["guardrail_allowed"] is False
    assert state["guardrail_category"] == "off_topic"
    # The user sees the fixed message, not the model's (steerable) reason.
    assert state["final_response"] == BLOCKED_MESSAGES["off_topic"]


async def test_guardrail_fails_closed_when_the_model_errors():
    llm = FakeChatModel({"GuardrailDecision": [RuntimeError("429 rate limited")]})
    nodes, state = await run(llm, GOA)
    assert nodes == ["guardrail", "blocked"]
    assert state["guardrail_category"] == "unavailable"
    assert state["final_response"] == UNAVAILABLE


async def test_guardrail_retries_malformed_output_once():
    llm = FakeChatModel(
        {
            "GuardrailDecision": [{"category": "maybe"}, TRAVEL],
            "IntakeResult": [intake()],
            "SupervisorPlan": [plan([])],
            "BudgetEstimate": [BUDGET],
            "ItineraryPlan": [itinerary()],
        },
    )
    _, state = await run(llm, GOA)
    assert llm.calls[:2] == ["GuardrailDecision", "GuardrailDecision"]
    assert state["guardrail_allowed"] is True


async def test_guardrail_fails_closed_after_repeated_malformed_output():
    llm = FakeChatModel({"GuardrailDecision": [{"category": "maybe"}, {"allowed": True}]})
    nodes, state = await run(llm, GOA)
    assert nodes == ["guardrail", "blocked"]
    assert state["guardrail_category"] == "unavailable"


async def test_overlong_request_is_blocked_without_an_llm_call():
    llm = FakeChatModel()
    nodes, state = await run(llm, "Goa " * MAX_QUERY_CHARS)
    assert nodes == ["guardrail", "blocked"]
    assert llm.calls == []
    assert state["guardrail_category"] == "too_long"


# --- supervisor ----------------------------------------------------------------


async def test_allowed_request_runs_selected_specialists_then_pauses_for_approval():
    llm = FakeChatModel(
        {
            "GuardrailDecision": [TRAVEL],
            "IntakeResult": [intake(budget_currency="₹")],
            "SupervisorPlan": [plan()],
            "BudgetEstimate": [BUDGET],
            "ItineraryPlan": [itinerary("draft itinerary")],
        },
    )
    nodes, state = await run(llm, GOA)
    assert nodes == [
        "guardrail",
        "intake",
        "clarify",  # everything known: no clarification interrupt
        "supervisor",
        *["specialist"] * 4,
        "review",
        "budget_agent",
        "itinerary_agent",
        "__interrupt__",
    ]
    constraints = state["trip_constraints"]
    assert constraints["budget_amount"] == 40000
    assert constraints["budget_currency"] == "INR"
    assert constraints["budget_scope"] == "total"
    assert constraints["travelers"] == 2
    assert state["itinerary_plan"]["summary"] == "draft itinerary"
    assert state["itinerary"].startswith("## Trip summary\n\ndraft itinerary")
    # No MCP tools in tests: every specialist fails permanently, so review notes it
    # instead of re-dispatching (and makes no LLM call).
    assert [i["agent"] for i in state["review_issues"]] == ALL_AGENTS


async def test_unselected_specialists_are_skipped():
    llm = FakeChatModel(
        {
            "GuardrailDecision": [TRAVEL],
            "IntakeResult": [intake(scope="specific_question")],
            "SupervisorPlan": [plan(["weather_agent"])],
            "BudgetEstimate": [BUDGET],
            "ItineraryPlan": [itinerary("draft itinerary")],
        },
    )
    nodes, state = await run(llm, "What should I pack for Goa?")
    assert nodes[:7] == [
        "guardrail",
        "intake",
        "clarify",
        "supervisor",
        "specialist",
        "review",
        "budget_agent",
    ]
    assert list(state["results"]) == ["weather_agent"]


async def test_supervisor_errors_are_not_hidden():
    """A supervisor failure surfaces instead of silently running every agent."""
    llm = FakeChatModel(
        {
            "GuardrailDecision": [TRAVEL],
            "IntakeResult": [intake()],
            "SupervisorPlan": [RuntimeError("Groq outage")],
        }
    )
    with pytest.raises(RuntimeError, match="Groq outage"):
        await run(llm, GOA)
