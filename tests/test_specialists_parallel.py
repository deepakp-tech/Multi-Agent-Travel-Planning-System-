"""Steps 4-5: specialist agents, tool-result cap, rate-limit gate, Send fan-out, API errors.

All offline: fake models, fake tools, no API keys.
"""

import asyncio
import json
import time

import groq
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Send
from mcp.types import CallToolResult, TextContent

from app.api.routes import BUSY_MESSAGE, router
from app.graph import builder
from app.graph.builder import build_graph, dispatch
from app.graph.nodes.planning import verify_budget_sources
from app.graph.nodes.specialists import keep_traceable, make_specialist_runner
from app.graph.state import merge_results
from app.llm import (
    TOOL_USE_FAILED_RETRIES,
    LLMBusyError,
    LLMRequestTooLargeError,
    Models,
    RateLimitGate,
)
from app.mcp.interceptors import ResultSizeCap, cap_text
from app.schemas import AgentResult, BudgetEstimate
from tests.fakes import (
    ALL_AGENTS,
    BUDGET,
    FakeChatModel,
    fake_settings,
    intake,
    itinerary,
    plan,
)

CONSTRAINTS = {"destination": "Goa", "origin": "Bhubaneswar"}


@tool
async def get_forecast(city: str) -> str:
    """Forecast for a city."""
    return '{"city": "Goa", "max_c": 33, "source": "weatherapi.com"}'


def result(agent="hotel_agent", facts=(), status="ok", summary="Goa results") -> AgentResult:
    return AgentResult(
        agent=agent,
        status=status,
        summary=summary,
        facts=[{"text": t, "source": s} for t, s in facts],
        sources=[],
        error=None,
    )


# --- dispatch + reducer ----------------------------------------------------------


def test_dispatch_sends_one_branch_per_pending_task():
    sends = dispatch(
        {
            "tasks": [
                {"task": "weather_agent", "instruction": ""},
                {"task": "flight_agent", "instruction": "Fix it."},
            ],
            "trip_constraints": CONSTRAINTS,
            "user_query": "Goa trip",
        }
    )
    assert all(isinstance(send, Send) and send.node == "specialist" for send in sends)
    assert [send.arg["task"] for send in sends] == ["flight_agent", "weather_agent"]
    assert sends[0].arg["constraints"] == CONSTRAINTS
    assert sends[0].arg["instruction"] == "Fix it."


def test_dispatch_goes_straight_to_budget_without_tasks():
    assert dispatch({"tasks": [], "user_query": "q"}) == "budget_agent"


def test_merge_results_keeps_every_branch():
    merged = merge_results({"flight_agent": {"status": "ok"}}, {"hotel_agent": {"status": "ok"}})
    merged = merge_results(merged, {"weather_agent": {"status": "failed"}})
    assert set(merged) == {"flight_agent", "hotel_agent", "weather_agent"}


async def test_specialists_run_concurrently_and_all_results_are_merged(monkeypatch):
    async def slow_runner(task, constraints, query, instruction=""):
        await asyncio.sleep(0.3)
        return result(agent=task).model_dump(mode="json")

    monkeypatch.setattr(builder, "make_specialist_runner", lambda *_: slow_runner)
    llm = FakeChatModel(
        {
            "GuardrailDecision": [{"category": "travel", "reason": "ok"}],
            "IntakeResult": [intake()],
            "SupervisorPlan": [plan()],
            "BudgetEstimate": [BUDGET],
            "ItineraryPlan": [itinerary()],
        },
    )
    settings = fake_settings(review_llm_enabled=False)
    graph = build_graph(Models.single(llm), {}, InMemorySaver(), settings)
    config = {"configurable": {"thread_id": "p"}}
    started = time.perf_counter()
    await graph.ainvoke({"user_query": "Goa"}, config)
    elapsed = time.perf_counter() - started
    state = (await graph.aget_state(config)).values
    assert set(state["results"]) == set(ALL_AGENTS)
    assert elapsed < 0.8  # four 0.3 s branches in parallel, not 1.2 s in sequence
    assert llm.calls.count("BudgetEstimate") == 1  # budget joins once, after all branches


# --- specialist failures -----------------------------------------------------------


class ExplodingModel(GenericFakeChatModel):
    def bind_tools(self, *args, **kwargs):
        return self

    async def _agenerate(self, *args, **kwargs):
        raise RuntimeError("Groq said: organization org_secret123 over limit")


class SlowModel(ExplodingModel):
    async def _agenerate(self, *args, **kwargs):
        await asyncio.sleep(5)


async def test_failing_specialist_returns_failed_without_exception_text():
    run = make_specialist_runner(
        ExplodingModel(messages=iter([])), {"weather": [get_forecast]}, fake_settings()
    )
    out = await run("weather_agent", CONSTRAINTS, "Goa weather")
    assert out["status"] == "failed"
    assert out["error"] == "unexpected error (RuntimeError)"
    assert "org_secret123" not in json.dumps(out)


async def test_slow_specialist_times_out():
    settings = fake_settings(specialist_timeout_seconds=0.2)
    run = make_specialist_runner(
        SlowModel(messages=iter([])), {"weather": [get_forecast]}, settings
    )
    out = await run("weather_agent", CONSTRAINTS, "Goa weather")
    assert out == AgentResult.failed("weather_agent", "timed out after 0.2s").model_dump()


async def test_specialist_without_tools_fails_without_an_llm_call():
    run = make_specialist_runner(ExplodingModel(messages=iter([])), {}, fake_settings())
    out = await run("hotel_agent", CONSTRAINTS, "Goa hotels")
    assert out["status"] == "failed"
    assert "no tools" in out["error"]


def test_untraceable_facts_are_dropped():
    checked = keep_traceable(
        result(facts=[("Hotel A ₹4,199/night", "https://h.example/a"), ("Made up", "web_search")]),
        tool_outputs=['{"url": "https://h.example/a", "content": "₹4,199"}'],
        api_tools_called=set(),
    )
    assert [f.source for f in checked.facts] == ["https://h.example/a"]
    assert checked.status == "partial"


def test_api_tool_name_is_a_valid_source_only_if_called():
    facts = [("Max 33°C", "get_forecast")]
    assert keep_traceable(result(facts=facts), [], {"get_forecast"}).facts
    assert keep_traceable(result(facts=facts), [], set()).status == "failed"


def test_budget_fact_ids_resolve_to_sources():
    estimate = BudgetEstimate.model_validate(BUDGET)  # hotel line cites F1
    results = {"hotel_agent": result(facts=[("₹3,000/night", "https://h")]).model_dump()}
    lines = verify_budget_sources(estimate, results)
    assert lines[1]["basis"] == "from_tool" and lines[1]["source"] == "https://h"
    assert lines[0]["source"] is None
    unverified = verify_budget_sources(estimate, {})  # F1 doesn't exist
    assert unverified[1]["basis"] == "estimate" and unverified[1]["source"] is None


# --- tool-result cap ---------------------------------------------------------------


def test_cap_compacts_json_and_keeps_useful_fields():
    tavily = {
        "query": "goa hotels",
        "response_time": 1.2,
        "results": [
            {
                "title": f"Hotel {i}",
                "url": f"https://h/{i}",
                "content": "x" * 900,
                "raw_content": "y" * 20000,
                "score": 0.9,
            }
            for i in range(10)
        ],
    }
    capped = json.loads(cap_text(json.dumps(tavily), 5000))
    assert len(capped["results"]) == 5
    assert "raw_content" not in capped["results"][0] and "score" not in capped["results"][0]
    assert capped["results"][0]["url"] == "https://h/0"
    assert len(capped["results"][0]["content"]) <= 401


def test_cap_truncates_plain_text_with_a_marker():
    capped = cap_text("z" * 3000, 1000)
    assert capped.startswith("z" * 1000) and capped.endswith("[truncated 2000 chars]")


async def test_interceptor_caps_every_text_block():
    async def handler(_request):
        return CallToolResult(
            content=[TextContent(type="text", text="a" * 5000)], structuredContent={"a": 1}
        )

    request = type("Req", (), {"server_name": "tavily", "name": "tavily_search"})()
    out = await ResultSizeCap(100)(request, handler)
    assert len(out.content[0].text) < 130
    assert out.structuredContent is None


# --- rate-limit gate ---------------------------------------------------------------


def _groq_error(status: int, headers: dict | None = None):
    response = httpx.Response(
        status, headers=headers or {}, request=httpx.Request("POST", "https://api.groq.com")
    )
    cls = groq.RateLimitError if status == 429 else groq.APIStatusError
    return cls("error", response=response, body=None)


async def test_gate_retries_429_after_retry_after():
    calls = []

    async def call():
        calls.append(time.perf_counter())
        if len(calls) == 1:
            raise _groq_error(429, {"retry-after": "0.05"})
        return "ok"

    assert await RateLimitGate(2, 2, 5).run(call, "m") == "ok"
    assert calls[1] - calls[0] >= 0.05


async def test_gate_fails_fast_when_retry_after_is_too_long():
    async def call():
        raise _groq_error(429, {"retry-after": "45"})

    started = time.perf_counter()
    with pytest.raises(LLMBusyError):
        await RateLimitGate(2, 2, max_wait_seconds=20).run(call, "m")
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("code", ["tool_use_failed", "json_validate_failed"])
async def test_gate_retries_malformed_output_a_bounded_number_of_times(code):
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
    bad = groq.BadRequestError("error", response=response, body={"error": {"code": code}})
    calls = []

    async def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise bad
        return "ok"

    assert await RateLimitGate(2, 0, 1).run(flaky, "m") == "ok"

    attempts = []

    async def always_bad_counted():
        attempts.append(1)
        raise bad

    with pytest.raises(groq.BadRequestError):  # bounded: the third failure surfaces
        await RateLimitGate(2, 0, 1).run(always_bad_counted, "m")
    assert len(attempts) == 1 + TOOL_USE_FAILED_RETRIES


async def test_gate_retries_connection_errors_and_5xx(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    request = httpx.Request("POST", "https://api.groq.com")
    errors = [
        groq.APIConnectionError(request=request),
        groq.InternalServerError("boom", response=httpx.Response(503, request=request), body=None),
    ]

    async def flaky():
        if errors:
            raise errors.pop(0)
        return "ok"

    assert await RateLimitGate(2, 5, 20).run(flaky, "m") == "ok"

    async def down():
        raise groq.APIConnectionError(request=request)

    with pytest.raises(LLMBusyError):  # bounded, like 429s
        await RateLimitGate(2, 2, 20).run(down, "m")


async def _no_sleep(_seconds):
    return None


async def test_gate_caps_total_waiting_time():
    async def call():
        raise _groq_error(429, {"retry-after": "0.1"})

    gate = RateLimitGate(2, max_retries=100, max_wait_seconds=5, max_total_wait_seconds=0.25)
    with pytest.raises(LLMBusyError):
        await gate.run(call, "m")


async def test_gate_does_not_retry_413():
    async def call():
        raise _groq_error(413)

    with pytest.raises(LLMRequestTooLargeError):
        await RateLimitGate(2, 2, 5).run(call, "m")


async def test_gate_limits_concurrent_calls():
    gate, active, peak = RateLimitGate(2, 0, 1), 0, 0

    async def call():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1

    await asyncio.gather(*(gate.run(call, "m") for _ in range(6)))
    assert peak == 2


# --- API error responses -----------------------------------------------------------


class FailingGraph:
    def __init__(self, exc):
        self.exc = exc

    async def astream(self, *_args, **_kwargs):
        raise self.exc
        yield  # an async generator, like the real astream


def _client(exc) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.graph = FailingGraph(exc)
    return TestClient(app)


def test_client_never_receives_exception_text():
    secret = "Error code: 413 - organization `org_01secret` on tokens per minute"
    response = _client(RuntimeError(secret)).post("/api/travel", json={"message": "Goa"})
    body = response.json()
    assert response.status_code == 500
    assert "org_01secret" not in response.text and "413" not in body["error"]
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_rate_limited_request_gets_a_busy_message():
    response = _client(LLMBusyError("openai/gpt-oss-120b")).post(
        "/api/travel", json={"message": "Goa"}
    )
    assert response.status_code == 503
    assert response.json()["error"] == BUSY_MESSAGE
