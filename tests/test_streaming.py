"""Step 10: progress streaming (SSE), usage rows and the graph diagram, without API keys."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.api.routes import router
from app.graph import builder
from app.graph.builder import build_graph
from app.llm import LLMBusyError, Models
from tests.fakes import BUDGET, FakeChatModel, fake_settings, intake, itinerary, plan

TRAVEL = {"category": "travel", "reason": "ok"}


def parse_sse(text: str) -> list[dict]:
    """Events of an SSE body, checking that each frame's event name matches its data."""
    events = []
    for frame in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        data = json.loads(lines["data"])
        assert data["event"] == lines["event"]
        events.append(data)
    return events


def client_for(graph) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.graph = graph
    return TestClient(app)


# --- event mapping with a scripted fake graph ------------------------------------


class ScriptedGraph:
    """Replays "tasks" stream chunks, then reports a pending approval interrupt."""

    def __init__(self, chunks, error: Exception | None = None):
        self.chunks, self.error = chunks, error

    async def astream(self, _input, _config, stream_mode=None, version=None):
        assert stream_mode == "tasks" and version == "v2"
        for chunk in self.chunks:
            yield {"type": "tasks", "ns": (), "data": chunk}
        if self.error:
            raise self.error

    async def aget_state(self, _config):
        interrupt = SimpleNamespace(value={"type": "approval", "draft_itinerary": "d"})
        return SimpleNamespace(values={"user_query": "q"}, interrupts=(interrupt,))


def start(task_id, name, task_input=None):
    return {"id": task_id, "name": name, "input": task_input or {}, "triggers": ()}


def end(task_id, name, result=None, interrupts=(), error=None):
    return {
        "id": task_id,
        "name": name,
        "error": error,
        "result": result or {},
        "interrupts": list(interrupts),
    }


HOTEL_OK = {"hotel_agent": {"status": "ok", "facts": [{"text": "t", "source": "u"}] * 3}}
SCRIPT = [
    start("g", "guardrail"),
    end("g", "guardrail", {"guardrail_allowed": True}),
    start("h1", "specialist", {"task": "hotel_agent", "instruction": ""}),
    start("w1", "specialist", {"task": "weather_agent", "instruction": ""}),
    end("w1", "specialist", {"results": {"weather_agent": {"status": "failed", "facts": []}}}),
    end("h1", "specialist", {"results": HOTEL_OK}),
    start("r", "review"),
    end(
        "r",
        "review",
        {"tasks": [{"task": "weather_agent", "instruction": "retry"}], "review_round": 1},
    ),
    start("w2", "specialist", {"task": "weather_agent", "instruction": "retry"}),
    end("w2", "specialist", {"results": {"weather_agent": {"status": "partial", "facts": []}}}),
    start("a", "human_approval"),
    end("a", "human_approval", interrupts=[{"value": {"type": "approval", "revision": 0}}]),
]


def test_stream_event_sequence_from_task_chunks():
    response = client_for(ScriptedGraph(SCRIPT)).post("/api/travel/stream", json={"message": "q"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    summary = [(e["event"], e.get("node") or e.get("agent") or e.get("agents")) for e in events]
    assert summary == [
        ("run_start", None),
        ("node_start", "guardrail"),
        ("node_end", "guardrail"),
        ("specialist_start", "hotel_agent"),
        ("specialist_start", "weather_agent"),
        ("specialist_end", "weather_agent"),
        ("specialist_end", "hotel_agent"),
        ("node_start", "review"),
        ("node_end", "review"),
        ("review_redo", ["weather_agent"]),
        ("specialist_start", "weather_agent"),
        ("specialist_end", "weather_agent"),
        ("node_start", "human_approval"),
        ("node_end", "human_approval"),
        ("approval", None),
        ("result", None),
    ]
    by_type = {}
    for e in events:
        by_type.setdefault(e["event"], []).append(e)
    hotel_end = by_type["specialist_end"][1]
    assert hotel_end["status"] == "ok" and hotel_end["facts"] == 3
    assert by_type["specialist_start"][2]["redo"] is True
    assert by_type["node_end"][-1]["status"] == "paused"
    result = by_type["result"][0]["result"]
    assert result["requires_approval"] is True
    assert result["thread_id"] == events[0]["thread_id"]
    assert [row["node"] for row in result["usage"]] == [
        "guardrail",
        "specialist:hotel_agent",
        "specialist:weather_agent",
        "review",
        "human_approval",
    ]
    weather = result["usage"][2]
    assert weather["runs"] == 2  # first attempt + redo


def test_stream_errors_become_a_generic_error_event():
    secret = "org_ABC123 https://api.example/?key=SECRET"
    graph = ScriptedGraph(SCRIPT[:2], error=RuntimeError(secret))
    events = parse_sse(client_for(graph).post("/api/travel/stream", json={"message": "q"}).text)
    assert events[-1]["event"] == "error"
    assert events[-1]["status"] == 500 and len(events[-1]["request_id"]) == 12
    assert "SECRET" not in json.dumps(events) and "org_ABC123" not in json.dumps(events)


def test_stream_busy_error_says_try_again():
    graph = ScriptedGraph([], error=LLMBusyError("m"))
    events = parse_sse(client_for(graph).post("/api/travel/stream", json={"message": "q"}).text)
    assert events[-1]["status"] == 503 and "busy" in events[-1]["error"]


def test_empty_message_is_rejected_before_streaming():
    response = client_for(ScriptedGraph([])).post("/api/travel/stream", json={"message": "  "})
    assert response.status_code == 400


# --- the real graph with fake models ----------------------------------------------


@pytest.fixture
def ok_runner(monkeypatch):
    async def run(task, constraints, query, instruction=""):
        return {
            "agent": task,
            "status": "ok",
            "summary": f"{task} for Goa",
            "facts": [{"text": f"Goa {task} fact", "source": "https://x.com/a"}],
            "sources": ["https://x.com/a"],
            "error": None,
        }

    monkeypatch.setattr(builder, "make_specialist_runner", lambda *_: run)


def goa_graph():
    llm = FakeChatModel(
        {
            "GuardrailDecision": [TRAVEL],
            "IntakeResult": [intake()],
            "SupervisorPlan": [plan()],
            "ReviewVerdict": [{"redo": []}],
            "BudgetEstimate": [BUDGET],
            "ItineraryPlan": [itinerary("Sun and sand.")],
        }
    )
    return build_graph(Models.single(llm), {}, InMemorySaver(), fake_settings())


def test_real_graph_streams_to_approval_then_resumes_to_final(ok_runner):
    client = client_for(goa_graph())
    events = parse_sse(client.post("/api/travel/stream", json={"message": "Goa"}).text)
    names = [e["event"] for e in events]
    assert names.count("specialist_start") == 4 == names.count("specialist_end")
    assert names[-2:] == ["approval", "result"]
    result = events[-1]["result"]
    assert result["itinerary_plan"]["summary"] == "Sun and sand."
    assert [s["n"] for s in result["sources"]] == [1, 2, 3, 4]
    assert result["guardrail"] == {"category": "travel", "allowed": True}
    assert result["final"] is False

    resumed = client.post(
        "/api/travel/resume/stream",
        json={"thread_id": result["thread_id"], "type": "approval", "payload": {"approved": True}},
    )
    final = parse_sse(resumed.text)
    assert [e.get("node") for e in final if e["event"] == "node_start"] == [
        "human_approval",
        "final_agent",
    ]
    assert final[-1]["result"]["final"] is True
    assert "## Trip summary\n\nSun and sand." in final[-1]["result"]["answer"]


def test_resume_stream_validates_before_streaming(ok_runner):
    client = client_for(goa_graph())
    nothing = client.post(
        "/api/travel/resume/stream",
        json={"thread_id": "none", "type": "approval", "payload": {"approved": True}},
    )
    assert nothing.status_code == 409 and nothing.json()["success"] is False


def test_graph_endpoint_returns_mermaid(ok_runner):
    body = client_for(goa_graph()).get("/api/graph").json()
    assert body["mermaid"].startswith("---") or "graph TD" in body["mermaid"]
    assert "guardrail" in body["mermaid"] and "human_approval" in body["mermaid"]
