"""Steps 6-7: tool-result cache, review + re-dispatch, human revision loop.

All offline: fake models, a scripted specialist runner, no API keys.
"""

import logging

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.types import CallToolResult, TextContent

from app.api.routes import _serialize_result
from app.graph import builder
from app.graph.builder import build_graph
from app.graph.nodes import approval
from app.graph.nodes.approval import make_approval_node
from app.graph.nodes.review import check_results, make_review_node, place_words
from app.graph.nodes.supervisor import apply_revision
from app.graph.state import DROP_RESULT, merge_results
from app.llm import Models
from app.mcp.interceptors import ToolResultCache
from app.schemas import RevisionPlan, TripConstraints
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

GOA = {**TripConstraints.empty().model_dump(), "destination": "Goa", "origin": "Bhubaneswar"}
ALL = ["flight_agent", "hotel_agent", "weather_agent"]
TRAVEL = {"category": "travel", "reason": "ok"}
FIRST_PASS = {
    "GuardrailDecision": [TRAVEL],
    "IntakeResult": [intake()],  # everything known: no clarification
    "SupervisorPlan": [plan()],
}


def ok(agent: str, text: str = "Goa fact 30°C ₹2,500", status: str = "ok", error=None) -> dict:
    return {
        "agent": agent,
        "status": status,
        "summary": f"{agent} research for Goa",
        "facts": [{"text": text, "source": "https://example.com/goa"}] if text else [],
        "sources": ["https://example.com/goa"] if text else [],
        "error": error,
    }


def failed(agent: str, error: str = "timed out after 90s") -> dict:
    return {
        "agent": agent,
        "status": "failed",
        "summary": "",
        "facts": [],
        "sources": [],
        "error": error,
    }


# --- tool-result cache -----------------------------------------------------------


class FakeRequest:
    def __init__(self, name="tavily_search", args=None, server_name="tavily"):
        self.name, self.args, self.server_name = name, args or {}, server_name


def counting_handler(text='{"results": [1]}', is_error=False):
    calls = []

    async def handler(request):
        calls.append(request.args)
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=is_error)

    return handler, calls


async def test_cache_hit_on_same_normalised_args_and_miss_on_new_ones(caplog):
    cache = ToolResultCache(ttl_seconds=60)
    handler, calls = counting_handler()
    with caplog.at_level(logging.INFO, logger="app.mcp.interceptors"):
        first = await cache(FakeRequest(args={"query": "Goa hotels"}), handler)
        again = await cache(FakeRequest(args={"query": "  goa   HOTELS ", "x": None}), handler)
    assert len(calls) == 1  # second call answered from the cache
    assert again.content[0].text == first.content[0].text
    assert "tool_cache hit tavily.tavily_search" in caplog.text

    await cache(FakeRequest(args={"query": "Goa weather"}), handler)
    await cache(FakeRequest(name="other_tool", args={"query": "Goa hotels"}), handler)
    assert len(calls) == 3  # different args or tool: no collision


async def test_cache_entries_expire_after_ttl():
    now = [1000.0]
    cache = ToolResultCache(ttl_seconds=60, clock=lambda: now[0])
    handler, calls = counting_handler()
    await cache(FakeRequest(args={"q": 1}), handler)
    now[0] += 59
    await cache(FakeRequest(args={"q": 1}), handler)
    assert len(calls) == 1
    now[0] += 2  # 61 s after the first call
    await cache(FakeRequest(args={"q": 1}), handler)
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("text", "is_error"),
    [('{"ok": false, "error": "rate_limit_reached"}', False), ("boom", True)],
)
async def test_errors_are_never_cached(text, is_error):
    cache = ToolResultCache(ttl_seconds=60)
    handler, calls = counting_handler(text, is_error)
    await cache(FakeRequest(), handler)
    await cache(FakeRequest(), handler)
    assert len(calls) == 2


async def test_cache_can_be_disabled_and_is_bounded():
    handler, calls = counting_handler()
    disabled = ToolResultCache(ttl_seconds=0)
    await disabled(FakeRequest(), handler)
    await disabled(FakeRequest(), handler)
    assert len(calls) == 2

    small = ToolResultCache(ttl_seconds=60, max_entries=2)
    for i in range(3):
        await small(FakeRequest(args={"q": i}), handler)
    await small(FakeRequest(args={"q": 0}), handler)  # evicted: oldest of three
    assert len(calls) == 2 + 4


# --- deterministic review --------------------------------------------------------


def test_place_words_skip_generic_words():
    assert place_words("North Goa, India") == ["goa"]
    assert place_words("New Delhi") == ["delhi"]


def test_failed_result_is_redone_with_a_refined_instruction():
    [finding] = check_results(["flight_agent"], {"flight_agent": failed("flight_agent")}, GOA)
    assert finding.redo
    assert "timed out after 90s" in finding.instruction


def test_failure_a_retry_cannot_fix_is_noted_not_redone():
    error = "no tools available (MCP server not running)"
    [finding] = check_results(["hotel_agent"], {"hotel_agent": failed("hotel_agent", error)}, GOA)
    assert not finding.redo


def test_missing_result_is_redone():
    [finding] = check_results(["weather_agent"], {}, GOA)
    assert finding.redo


def test_result_about_another_place_is_redone():
    wrong = ok("hotel_agent") | {"summary": "Hotels in Jaipur", "sources": []}
    wrong["facts"] = [{"text": "Jaipur hotel ₹2,000", "source": "https://x.com/jaipur"}]
    [finding] = check_results(["hotel_agent"], {"hotel_agent": wrong}, GOA)
    assert finding.redo and "Goa" in finding.instruction


def test_partial_result_is_accepted_and_noted():
    partial = ok("flight_agent", "IndiGo flies Bhubaneswar-Goa", "partial", "fares not found")
    [finding] = check_results(["flight_agent"], {"flight_agent": partial}, GOA)
    assert not finding.redo and "fares not found" in finding.problem


def test_partial_result_missing_critical_info_is_redone():
    with_budget = GOA | {"budget_amount": 40000}
    no_price = ok("hotel_agent", "Taj Fort Aguada is in Candolim, Goa", "partial")
    [finding] = check_results(["hotel_agent"], {"hotel_agent": no_price}, with_budget)
    assert finding.redo and "price" in finding.problem
    no_temp = ok("weather_agent", "Goa will be sunny", "partial")
    [finding] = check_results(["weather_agent"], {"weather_agent": no_temp}, GOA)
    assert finding.redo


def test_good_results_pass():
    results = {a: ok(a) for a in ALL}
    assert check_results(ALL, results, GOA) == []


# --- review node -----------------------------------------------------------------


def review_state(results, round_=0, tasks=ALL):
    return {
        "results": results,
        "trip_constraints": GOA,
        "selected_agents": ALL,
        "tasks": [{"task": t, "instruction": ""} for t in tasks],
        "agents_run": list(tasks),
        "review_round": round_,
    }


async def test_review_redoes_only_the_failed_specialist():
    review = make_review_node(FakeChatModel(), fake_settings())
    results = {"flight_agent": failed("flight_agent"), **{a: ok(a) for a in ALL[1:]}}
    update = await review(review_state(results))
    assert [t["task"] for t in update["tasks"]] == ["flight_agent"]
    assert update["review_round"] == 1
    assert update["review_issues"] == []


async def test_review_stops_redoing_after_the_round_limit():
    review = make_review_node(FakeChatModel(), fake_settings(max_review_rounds=1))
    state = review_state({"flight_agent": failed("flight_agent")}, 1, ["flight_agent"])
    update = await review(state)
    assert update["tasks"] == []  # -> budget
    [issue] = update["review_issues"]
    assert issue["agent"] == "flight_agent" and "not fixed after 1" in issue["problem"]


async def test_review_llm_check_runs_only_when_deterministic_checks_pass():
    llm = FakeChatModel(
        {"ReviewVerdict": [{"redo": [{"agent": "hotel_agent", "problem": "Hotels for 1, not 2."}]}]}
    )
    review = make_review_node(llm, fake_settings())
    update = await review(review_state({a: ok(a) for a in ALL}))
    assert llm.calls == ["ReviewVerdict"]
    assert update["tasks"] == [
        {
            "task": "hotel_agent",
            "instruction": (
                "A reviewer rejected the previous result: Hotels for 1, not 2. Fix this."
            ),
        }
    ]

    # A deterministic redo already decided: no tokens spent on the LLM check.
    llm2 = FakeChatModel()
    results = {"flight_agent": failed("flight_agent"), **{a: ok(a) for a in ALL[1:]}}
    await make_review_node(llm2, fake_settings())(review_state(results))
    assert llm2.calls == []


async def test_review_llm_check_can_be_disabled_and_fails_open():
    off = FakeChatModel()
    await make_review_node(off, fake_settings(review_llm_enabled=False))(
        review_state({a: ok(a) for a in ALL})
    )
    assert off.calls == []

    broken = FakeChatModel({"ReviewVerdict": [RuntimeError("busy")]})
    update = await make_review_node(broken, fake_settings())(review_state({a: ok(a) for a in ALL}))
    assert update["tasks"] == []  # accepted


# --- approval routing + interrupt payload ----------------------------------------


@pytest.fixture
def approval_answer(monkeypatch):
    """Run the approval node outside a graph: interrupt() returns the scripted answer."""

    async def answer_with(answer: dict, revision: int, max_revisions: int = 2):
        captured = {}

        def fake_interrupt(payload):
            captured.update(payload)
            return answer

        monkeypatch.setattr(approval, "interrupt", fake_interrupt)
        state = {
            "itinerary": "draft",
            "revision": revision,
            "selected_agents": ALL,
            "trip_constraints": GOA,
            "results": {"flight_agent": ok("flight_agent", status="partial")},
            "review_issues": [{"agent": "flight_agent", "problem": "partial: no fares"}],
            "agents_run": ["flight_agent"],
        }
        return await make_approval_node(max_revisions)(state), captured

    return answer_with


async def test_approve_goes_to_final(approval_answer):
    command, _ = await approval_answer({"approved": True}, revision=0)
    assert command.goto == "final_agent" and command.update["approved"] is True


async def test_reject_goes_back_to_supervisor_with_feedback(approval_answer):
    command, _ = await approval_answer({"approved": False, "feedback": "cheaper"}, revision=0)
    assert command.goto == "supervisor"
    assert command.update["revision"] == 1
    assert command.update["review_round"] == 0
    assert command.update["human_feedback"] == "cheaper"


async def test_reject_at_the_revision_limit_goes_to_final(approval_answer):
    command, _ = await approval_answer({"approved": False, "feedback": "more"}, revision=2)
    assert command.goto == "final_agent"
    assert command.update["revision_limit_reached"] is True


async def test_interrupt_payload_has_draft_plan_status_and_issues(approval_answer):
    _, payload = await approval_answer({"approved": True}, revision=1)
    assert payload["type"] == "approval"
    assert payload["draft_itinerary"].startswith("**Planning for:** Goa")  # code header
    assert payload["draft_itinerary"].endswith("draft")
    assert payload["plan"]["selected_agents"] == ALL
    assert payload["plan"]["constraints"]["destination"] == "Goa"
    assert payload["agent_status"] == {"flight_agent": "partial"}
    [issue] = payload["unresolved_issues"]
    assert issue == {"agent": "flight_agent", "problem": "partial: no fares"}
    assert payload["revision"] == 1 and payload["max_revisions"] == 2


# --- revision plan + reducer deletion --------------------------------------------


def revision(rerun=(), drop=(), constraints=None) -> RevisionPlan:
    return RevisionPlan(
        constraints=TripConstraints(**(constraints or GOA)),
        rerun=[{"agent": a, "instruction": i} for a, i in rerun],
        drop=list(drop),
        reasoning="r",
    )


def test_merge_results_deletes_on_drop_sentinel():
    both = {"flight_agent": {"s": 1}, "hotel_agent": {"s": 2}}
    merged = merge_results(both, {"flight_agent": DROP_RESULT})
    assert merged == {"hotel_agent": {"s": 2}}
    assert merge_results(merged, {"weather_agent": DROP_RESULT}) == merged  # absent: no-op


def test_revision_applies_drop_list_and_keeps_untouched_results():
    state = {"trip_constraints": GOA, "selected_agents": ALL, "results": {a: ok(a) for a in ALL}}
    update = apply_revision(
        revision(rerun=[("hotel_agent", "cheaper hotels")], drop=["flight_agent"]), state
    )
    assert update["selected_agents"] == ["hotel_agent", "weather_agent"]
    assert update["tasks"] == [{"task": "hotel_agent", "instruction": "cheaper hotels"}]
    assert update["results"] == {"flight_agent": DROP_RESULT}  # weather untouched
    assert merge_results(state["results"], update["results"]).keys() == {
        "hotel_agent",
        "weather_agent",
    }


def test_drop_wins_over_rerun_and_changed_constraints_force_reruns():
    state = {"trip_constraints": GOA, "selected_agents": ALL, "results": {}}
    update = apply_revision(
        revision(
            rerun=[("flight_agent", "x")],
            drop=["flight_agent"],
            constraints=GOA | {"destination": "Kerala"},
        ),
        state,
    )
    # Destination changed: hotel and weather re-run even though the model didn't list them.
    assert [t["task"] for t in update["tasks"]] == ["hotel_agent", "weather_agent"]
    assert "destination" in update["tasks"][0]["instruction"]


# --- whole graph: redo, then a human revision ------------------------------------


@pytest.fixture
def scripted_runner(monkeypatch):
    """Specialist runner: flight fails on its first attempt; every call is recorded."""
    calls = []

    async def run(task, constraints, query, instruction=""):
        calls.append((task, instruction))
        if task == "flight_agent" and len([c for c in calls if c[0] == task]) == 1:
            return failed(task)
        return ok(task)

    monkeypatch.setattr(builder, "make_specialist_runner", lambda *_: run)
    return calls


async def test_only_the_failed_specialist_is_redispatched(scripted_runner):
    llm = FakeChatModel(
        FIRST_PASS | {"BudgetEstimate": [BUDGET], "ItineraryPlan": [itinerary()]},
    )
    graph = build_graph(Models.single(llm), {}, InMemorySaver(), fake_settings())
    config = {"configurable": {"thread_id": "redo"}}
    nodes = []
    async for update in graph.astream({"user_query": "Goa"}, config, stream_mode="updates"):
        nodes.extend(update)
    assert nodes == [
        "guardrail",
        "intake",
        "clarify",
        "supervisor",
        *["specialist"] * 4,
        "review",
        "specialist",  # flight only
        "review",
        "budget_agent",
        "itinerary_agent",
        "__interrupt__",
    ]
    assert [c[0] for c in scripted_runner].count("flight_agent") == 2
    assert [c[0] for c in scripted_runner].count("hotel_agent") == 1
    assert "timed out" in scripted_runner[-1][1]  # the redo got a refined instruction
    state = (await graph.aget_state(config)).values
    assert {a: r["status"] for a, r in state["results"].items()} == dict.fromkeys(ALL_AGENTS, "ok")
    # No LLM review: round 1 had a deterministic redo, round 2 has no redo budget left.
    assert "ReviewVerdict" not in llm.calls


async def test_reject_reruns_only_what_the_feedback_changes_then_approve(scripted_runner):
    llm = FakeChatModel(
        {
            **FIRST_PASS,
            "RevisionPlan": [
                {
                    "constraints": FULL_GOA,  # unchanged: no forced reruns
                    "rerun": [{"agent": "hotel_agent", "instruction": "Cheaper hotels."}],
                    "drop": ["flight_agent"],
                    "reasoning": "r",
                }
            ],
            "ReviewVerdict": [{"redo": []}],
            "BudgetEstimate": [BUDGET, BUDGET],
            "ItineraryPlan": [itinerary("draft 1"), itinerary("draft 2")],
        },
    )
    graph = build_graph(Models.single(llm), {}, InMemorySaver(), fake_settings())
    config = {"configurable": {"thread_id": "rev"}}
    await graph.ainvoke({"user_query": "Goa"}, config)
    scripted_runner.clear()

    nodes = []
    feedback = "find a cheaper hotel and skip flights"
    resume = Command(resume={"approved": False, "feedback": feedback})
    async for update in graph.astream(resume, config, stream_mode="updates"):
        nodes.extend(update)
    assert nodes == [
        "human_approval",
        "supervisor",
        "specialist",
        "review",
        "budget_agent",
        "itinerary_agent",
        "__interrupt__",
    ]
    assert scripted_runner == [("hotel_agent", "Cheaper hotels.")]
    state = (await graph.aget_state(config)).values
    assert set(state["results"]) == {"hotel_agent", "weather_agent", "experiences_agent"}
    assert state["revision"] == 1 and state["itinerary_plan"]["summary"] == "draft 2"
    assert state["agents_run"] == ["hotel_agent"]

    calls_before_final = len(llm.calls)
    result = await graph.ainvoke(Command(resume={"approved": True}), config)
    assert result["final_response"].startswith("**Planning for:** Goa")
    # The final plan is the approved draft, rendered by code: no LLM call.
    assert "## Trip summary\n\ndraft 2" in result["final_response"]
    assert len(llm.calls) == calls_before_final
    body = _serialize_result(result, "rev")
    assert body["revision"] == 1 and body["requires_approval"] is False


async def test_revision_limit_ends_with_the_last_draft_and_a_note(scripted_runner):
    llm = FakeChatModel(
        FIRST_PASS | {"BudgetEstimate": [BUDGET], "ItineraryPlan": [itinerary("draft 1")]},
    )
    graph = build_graph(Models.single(llm), {}, InMemorySaver(), fake_settings(max_revisions=0))
    config = {"configurable": {"thread_id": "limit"}}
    await graph.ainvoke({"user_query": "Goa"}, config)
    result = await graph.ainvoke(
        Command(resume={"approved": False, "feedback": "add a spa day"}), config
    )
    assert "---\n\n## Trip summary\n\ndraft 1" in result["final_response"]
    assert "revision limit (0) was reached" in result["final_response"]
    assert "add a spa day" in result["final_response"]
