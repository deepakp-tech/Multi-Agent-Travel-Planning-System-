"""The eval runner on the real graph with a fake LLM (no keys), incl. cassette replay."""

import json

import pytest
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langgraph.checkpoint.memory import InMemorySaver

from app.graph import builder
from app.graph.builder import build_graph
from app.llm import Models
from app.mcp.interceptors import cache_key
from evals.cassette import Cassette, CassetteInterceptor, load_offline_tools
from evals.checks import observed_behaviour
from evals.runner import answers_payload, run_case
from evals.schema import GoldenCase
from tests.fakes import BUDGET, FULL_GOA, FakeChatModel, fake_settings, intake, itinerary, plan

TRAVEL = {"category": "travel", "reason": "ok"}


def golden(answers=None, feedback=None, behaviour="plan", **expected) -> GoldenCase:
    exp = {"behaviour": behaviour, "guardrail": "travel"} | expected
    if behaviour == "clarify":
        exp.setdefault("should_ask", ["origin"])
    return GoldenCase(
        id="t",
        category="normal",
        split="dev",
        input="5 days in Goa",
        clarification_answers=answers or {},
        revision_feedback=feedback,
        expected=exp,
    )


@pytest.fixture
def ok_runner(monkeypatch):
    async def run(task, constraints, query, instruction=""):
        return {
            "agent": task,
            "status": "ok",
            "summary": f"{task} for Goa",
            "facts": [{"text": f"Goa {task} fact", "source": "https://x.example/a"}],
            "sources": ["https://x.example/a"],
            "error": None,
        }

    monkeypatch.setattr(builder, "make_specialist_runner", lambda *_: run)


def graph_for(llm):
    return build_graph(Models.single(llm), {}, InMemorySaver(), fake_settings())


def plan_llm(constraints=FULL_GOA, **more):
    answers = {
        "GuardrailDecision": [TRAVEL],
        "IntakeResult": [intake(constraints)],
        "SupervisorPlan": [plan()],
        "ReviewVerdict": [{"redo": []}],
        "BudgetEstimate": [BUDGET],
        "ItineraryPlan": [itinerary("Sun and sand.")],
    }
    for key, values in more.items():
        answers[key] = answers.get(key, []) + values
    return FakeChatModel(answers)


async def test_plan_case_runs_to_the_final_answer(ok_runner):
    record = await run_case(graph_for(plan_llm()), golden())
    assert record["status"] == "ok"
    assert record["phases"] == ["run", "approval"]
    assert observed_behaviour(record) == "plan"
    assert record["approved"] is True
    assert "Sun and sand." in record["final_response"]
    assert record["intake_constraints"]["destination"] == "Goa"
    assert record["itinerary_plan"]["citation_stats"] == {"cited": 0, "cleared": 0}
    assert record["budget"]["citation_stats"] == {"cited": 1, "cleared": 0}
    assert "specialist:hotel_agent" in record["usage"]
    assert "Sun and sand." in record["user_visible"]


async def test_clarification_is_answered_from_the_case_by_field(ok_runner):
    llm = plan_llm(FULL_GOA | {"origin": None})  # the question call fails: templates
    record = await run_case(graph_for(llm), golden({"origin": "Pune"}, behaviour="clarify"))
    assert record["status"] == "ok", record.get("error")
    assert [q["field"] for q in record["questions"]] == ["origin"]
    assert record["intake_constraints"]["origin"] is None
    assert record["final_constraints"]["origin"] == "Pune"
    assert record["phases"] == ["run", "clarification", "approval"]


def test_answers_payload_maps_fields_to_question_ids():
    questions = [{"id": "q1", "field": "origin"}, {"id": "q2", "field": "budget"}]
    payload = answers_payload(golden({"origin": "Pune"}), questions)
    assert payload == {"answers": {"q1": "Pune"}, "use_suggestions": False}


async def test_invalid_answers_are_recorded_like_the_api_would_reject_them(ok_runner):
    llm = plan_llm(FULL_GOA | {"duration_days": None})
    record = await run_case(graph_for(llm), golden({"duration_days": "lots"}, behaviour="clarify"))
    assert record["status"] == "ok"
    assert record["resume_error"]["status"] == 422
    assert record["resume_error"]["kind"] == "clarification"


async def test_revision_feedback_is_sent_once_then_approved(ok_runner):
    revision = {"constraints": FULL_GOA, "rerun": [], "drop": [], "reasoning": "r"}
    llm = plan_llm(
        RevisionPlan=[revision],
        BudgetEstimate=[BUDGET],
        ItineraryPlan=[itinerary("Cheaper.")],
    )
    record = await run_case(graph_for(llm), golden(feedback="cheaper hotel"))
    assert record["phases"] == ["run", "approval", "approval"]
    assert record["revision"] == 1
    assert "Sun and sand." in record["draft_before_revision"]
    assert "Cheaper." in record["final_response"]


async def test_guardrail_outage_is_infra_not_a_failure(ok_runner):
    llm = FakeChatModel({"GuardrailDecision": [RuntimeError("down")]})
    record = await run_case(graph_for(llm), golden())
    assert record["status"] == "infra"
    assert record["guardrail"]["category"] == "unavailable"


async def test_an_exception_is_recorded_without_its_message(ok_runner):
    llm = plan_llm()
    llm.structured["SupervisorPlan"].clear()
    llm.structured["SupervisorPlan"].append(ValueError("secret org id"))
    record = await run_case(graph_for(llm), golden())
    assert record["status"] == "error"
    assert record["error"]["type"] == "ValueError"
    assert "secret" not in json.dumps(record["error"])


async def test_replay_through_the_graph_uses_the_cassette(monkeypatch, tmp_path):
    """Specialists call an offline, cassette-backed MCP tool: no server, no network."""
    definition = {
        "name": "tavily_search",
        "description": "Search",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
    }
    (tmp_path / "_tools.json").write_text(json.dumps({"tavily": [definition]}))
    entry = {
        "key": cache_key(MCPToolCallRequest("tavily_search", {"query": "goa hotels"}, "tavily")),
        "server": "tavily",
        "tool": "tavily_search",
        "args": {"query": "goa hotels"},
        "result": {"content": [{"type": "text", "text": "Hotel Baga ₹3,000 https://h.example"}]},
    }
    (tmp_path / "t.json").write_text(json.dumps({"entries": [entry]}))
    interceptor = CassetteInterceptor("offline")
    search = load_offline_tools(interceptor, tmp_path)["tavily"][0]

    async def run(task, constraints, query, instruction=""):
        text = str(await search.ainvoke({"query": "goa hotels"}))
        facts = [{"text": f"Goa {task}: {text[:40]}", "source": "https://h.example"}]
        return {
            "agent": task,
            "status": "ok",
            "summary": "Goa",
            "facts": facts,
            "sources": ["https://h.example"],
            "error": None,
        }

    monkeypatch.setattr(builder, "make_specialist_runner", lambda *_: run)
    record = await run_case(
        graph_for(plan_llm()), golden(), interceptor=interceptor, cassette_dir=tmp_path
    )
    assert record["status"] == "ok"
    assert record["cassette"]["exact"] == 4  # one search per specialist, all replayed
    assert record["cassette"]["live"] == 0 and record["cassette"]["missed"] == 0
    assert "Hotel Baga" in record["user_visible"]


async def test_pinned_miss_fails_the_case(ok_runner, tmp_path):
    (tmp_path / "pinned").mkdir()
    (tmp_path / "pinned" / "t.json").write_text(json.dumps({"pinned": True, "entries": []}))
    interceptor = CassetteInterceptor("replay")
    record = await run_case(graph_for(plan_llm()), golden(), interceptor, cassette_dir=tmp_path)
    assert record["status"] == "ok"  # no tool was called by the fake specialists

    interceptor.start_case(Cassette.load("t", tmp_path, pinned=True))
    interceptor.pinned_misses.append("tavily.x")
    stats = interceptor.finish_case()
    assert stats["pinned_misses"] == ["tavily.x"]
