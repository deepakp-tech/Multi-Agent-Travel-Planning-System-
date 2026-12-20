"""HTTP API: plan creation, resuming a paused plan, progress streaming, graph diagram.

A run pauses at an interrupt of one of two types: "clarification" (questions before
planning) or "approval" (the draft). POST /api/travel/resume resumes either, after
checking that the type matches what the thread is waiting for and validating the
payload; /api/travel/approve is a thin wrapper kept for older clients.

POST /api/travel/stream and /api/travel/resume/stream do the same as /api/travel and
/api/travel/resume but answer with Server-Sent Events (progress, then the same JSON
as a final "result" event). They are POST because they take a body; the browser reads
them with fetch() rather than EventSource (which only does GET). All four endpoints
run the graph through the same event generator (app/api/events.py).
"""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.api.events import NodeTimings, graph_events, usage_rows
from app.config import APP_NAME, SERVICE_ID
from app.graph.nodes.clarify import validate_answers
from app.graph.nodes.common import budget_text, plan_notes
from app.llm import LLMBusyError
from app.observability import TokenUsageLogger
from app.render import source_list

logger = logging.getLogger(__name__)
router = APIRouter()


class TravelRequest(BaseModel):
    # Every new plan gets a fresh thread; a thread_id sent by older clients is ignored.
    message: str


class ApprovalPayload(BaseModel):
    approved: bool
    feedback: str = Field(default="", max_length=1000)


class ApprovalRequest(ApprovalPayload):
    thread_id: str = Field(min_length=1)


class ClarificationPayload(BaseModel):
    answers: dict[str, Any] = Field(default_factory=dict, max_length=12)
    use_suggestions: bool = False


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    type: Literal["clarification", "approval"]
    payload: dict[str, Any] = Field(default_factory=dict)


class ResumeError(Exception):
    """A resume request the client must fix (wrong type, invalid answers)."""

    def __init__(self, status: int, error: str, **extra: Any):
        super().__init__(error)
        self.status, self.error, self.extra = status, error, extra


def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    payload = getattr(interrupts[0], "value", interrupts[0])
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    kind = (interrupt_payload or {}).get("type")
    if kind == "clarification":
        answer = "A few quick questions before I plan your trip."
    elif interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get("itinerary", "")

    return {
        "thread_id": thread_id,
        "answer": answer,
        # What the run is waiting for: None, or the interrupt payload with its "type".
        "requires_input": interrupt_payload,
        "requires_approval": kind == "approval",
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "results": result.get("results", {}),
        "budget": result.get("budget", {}),
        "budget_results": budget_text(result.get("budget")) if result.get("budget") else "",
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        # Step 10: the structured plan the UI renders, and its numbered sources.
        "itinerary_plan": result.get("itinerary_plan"),
        "sources": source_list(result.get("results") or {}),
        "final": bool(result.get("final_response")) and not interrupt_payload,
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", False),
        "guardrail_category": result.get("guardrail_category", ""),
        "guardrail_reason": result.get("guardrail_reason", ""),
        # The category only: the model-written reason stays in the server log.
        "guardrail": {
            "category": result.get("guardrail_category", ""),
            "allowed": result.get("guardrail_allowed", False),
        },
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        # Step 6-7: which specialists ran in this pass, what review left unresolved,
        # and where the human revision loop stands.
        "agents_run": result.get("agents_run", []),
        "assumptions": result.get("assumptions", []),
        "assumed_fields": result.get("assumed_fields", []),
        "not_planned": plan_notes(result) if result.get("trip_constraints") else [],
        "review_issues": result.get("review_issues", []),
        "revision": result.get("revision", 0),
        "revision_limit_reached": result.get("revision_limit_reached", False),
        "llm_calls": result.get("llm_calls", 0),
    }


def _run_config(thread_id: str) -> tuple[dict[str, Any], TokenUsageLogger]:
    usage = TokenUsageLogger(run_label=thread_id[-6:])
    return {"configurable": {"thread_id": thread_id}, "callbacks": [usage]}, usage


async def execute(graph, graph_input: Any, thread_id: str, kind: str) -> AsyncIterator[dict]:
    """Run (or resume) the graph: progress events, then one "result" event.

    Exceptions propagate; the caller turns them into a generic error.
    """
    config, usage = _run_config(thread_id)
    timings = NodeTimings()
    started = time.perf_counter()
    logger.info("[%s] %s_start", thread_id[-6:], kind)
    yield {"event": "run_start", "thread_id": thread_id}
    try:
        async for event in graph_events(graph, graph_input, config, timings):
            yield event
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    finally:
        logger.info(
            "[%s] %s_end %.1fs llm_calls=%d in_tokens=%d out_tokens=%d",
            thread_id[-6:],
            kind,
            time.perf_counter() - started,
            usage.totals["calls"],
            usage.totals["input_tokens"],
            usage.totals["output_tokens"],
        )
    values = dict(snapshot.values) | {"__interrupt__": list(snapshot.interrupts or ())}
    result = _serialize_result(values, thread_id) | {
        "usage": usage_rows(timings, usage),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    yield {"event": "result", "result": result}


async def _collect(events: AsyncIterator[dict]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    async for event in events:
        if event["event"] == "result":
            result = event["result"]
    return result


def _new_run(user_input: str) -> tuple[str, dict[str, Any]]:
    thread_id = f"user_{uuid.uuid4().hex}"
    return thread_id, {"messages": [HumanMessage(content=user_input)], "user_query": user_input}


async def run_travel_agent(graph, user_input: str) -> dict[str, Any]:
    """Start a new travel-planning run (always on a new thread) and pause at human approval."""
    thread_id, graph_input = _new_run(user_input)
    return await _collect(execute(graph, graph_input, thread_id, "run"))


async def pending_interrupt(graph, thread_id: str) -> dict[str, Any] | None:
    """The payload of the interrupt this thread is waiting on, or None."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    for item in snapshot.interrupts or ():
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            return value
    return None


def _validated_payload(kind: str, pending: dict[str, Any], payload: dict[str, Any]) -> dict:
    """The resume value for the graph, or ResumeError (400/422) for the client."""
    try:
        if kind == "approval":
            data = ApprovalPayload.model_validate(payload)
        else:
            data = ClarificationPayload.model_validate(payload)
    except ValueError:
        raise ResumeError(422, "Invalid request.") from None
    if kind == "approval":
        feedback = data.feedback.strip()
        if not data.approved and not feedback:
            raise ResumeError(400, "Please provide revision feedback when rejecting the draft.")
        return {"approved": data.approved, "feedback": feedback}
    # Answers are checked against the questions actually asked, before the graph resumes,
    # so a bad answer gets a field error and the run stays paused at the same questions.
    _, errors = validate_answers(pending.get("questions") or [], data.answers)
    if errors:
        raise ResumeError(422, "Please check the highlighted answers.", field_errors=errors)
    return {"answers": data.answers, "use_suggestions": data.use_suggestions}


async def check_resume(graph, thread_id: str, kind: str, payload: dict[str, Any]) -> dict:
    """The validated resume value, or ResumeError (409 nothing pending / wrong type,
    400/422 invalid payload). Runs before any streaming starts."""
    pending = await pending_interrupt(graph, thread_id)
    if pending is None:
        raise ResumeError(409, "This plan is not waiting for input.")
    if pending.get("type") != kind:
        raise ResumeError(
            409,
            f"This plan is waiting for {pending.get('type')}, not {kind}.",
            expected_type=pending.get("type"),
        )
    return _validated_payload(kind, pending, payload)


async def resume_travel_agent(
    graph, thread_id: str, kind: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Resume a paused thread with the answer to its pending interrupt."""
    value = await check_resume(graph, thread_id, kind, payload)
    return await _collect(execute(graph, Command(resume=value), thread_id, f"resume_{kind}"))


BUSY_MESSAGE = "The AI service is busy right now. Please try again in a minute."
FAILED_MESSAGE = "Something went wrong while planning your trip. Please try again."


def _error_body(exc: Exception, action: str) -> tuple[int, dict[str, Any]]:
    """Log the full error server-side; give the client only a generic message + request ID.

    Exception text can contain provider details (e.g. the Groq organization ID) or URLs,
    so it never goes to the client. The request ID links the two.
    """
    request_id = uuid.uuid4().hex[:12]
    busy = isinstance(exc, LLMBusyError)
    if busy:
        logger.warning("[req %s] %s failed: model busy (%s)", request_id, action, exc)
    else:
        logger.exception("[req %s] %s failed", request_id, action)
    return 503 if busy else 500, {
        "success": False,
        "error": BUSY_MESSAGE if busy else FAILED_MESSAGE,
        "request_id": request_id,
    }


def _error_response(exc: Exception, action: str) -> JSONResponse:
    status, body = _error_body(exc, action)
    return JSONResponse(
        status_code=status, content=body, headers={"X-Request-ID": body["request_id"]}
    )


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def _event_stream(events: AsyncIterator[dict], action: str) -> StreamingResponse:
    async def body() -> AsyncIterator[str]:
        try:
            async for event in events:
                yield _sse(event)
        except Exception as exc:  # after the first byte, errors can only be events
            status, error = _error_body(exc, action)
            yield _sse({"event": "error", "status": status, **error})

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        # no-transform/X-Accel-Buffering: keep proxies from buffering the stream
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post("/api/travel")
async def travel_planner(request_data: TravelRequest, request: Request):
    try:
        user_message = request_data.message.strip()
        if not user_message:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Message cannot be empty."},
            )
        result = await run_travel_agent(request.app.state.graph, user_input=user_message)
        return JSONResponse(content={"success": True, **result})
    except Exception as exc:
        return _error_response(exc, "travel request")


@router.post("/api/travel/resume")
async def resume_plan(request_data: ResumeRequest, request: Request):
    return await _resume(request, request_data.thread_id, request_data.type, request_data.payload)


@router.post("/api/travel/approve")
async def approve_travel_plan(request_data: ApprovalRequest, request: Request):
    """Kept for older clients: same as resume with type "approval"."""
    payload = {"approved": request_data.approved, "feedback": request_data.feedback}
    return await _resume(request, request_data.thread_id, "approval", payload)


@router.post("/api/travel/stream")
async def travel_planner_stream(request_data: TravelRequest, request: Request):
    user_message = request_data.message.strip()
    if not user_message:
        return JSONResponse(
            status_code=400, content={"success": False, "error": "Message cannot be empty."}
        )
    thread_id, graph_input = _new_run(user_message)
    events = execute(request.app.state.graph, graph_input, thread_id, "run")
    return _event_stream(events, "travel request")


@router.post("/api/travel/resume/stream")
async def resume_plan_stream(request_data: ResumeRequest, request: Request):
    graph, thread_id, kind = request.app.state.graph, request_data.thread_id, request_data.type
    try:
        value = await check_resume(graph, thread_id, kind, request_data.payload)
    except ResumeError as exc:
        return JSONResponse(
            status_code=exc.status, content={"success": False, "error": exc.error, **exc.extra}
        )
    except Exception as exc:
        return _error_response(exc, kind)
    events = execute(graph, Command(resume=value), thread_id, f"resume_{kind}")
    return _event_stream(events, kind)


@router.get("/api/graph")
async def graph_diagram(request: Request):
    """The compiled graph as Mermaid source (computed once; the graph never changes)."""
    state = request.app.state
    if getattr(state, "graph_mermaid", None) is None:
        state.graph_mermaid = state.graph.get_graph().draw_mermaid()
    return {"mermaid": state.graph_mermaid}


async def _resume(request: Request, thread_id: str, kind: str, payload: dict) -> JSONResponse:
    try:
        result = await resume_travel_agent(request.app.state.graph, thread_id, kind, payload)
        return JSONResponse(content={"success": True, **result})
    except ResumeError as exc:
        return JSONResponse(
            status_code=exc.status, content={"success": False, "error": exc.error, **exc.extra}
        )
    except Exception as exc:
        return _error_response(exc, kind)


@router.get("/health")
async def health_check(request: Request):
    state = request.app.state
    return {
        "status": "ok",
        "service": SERVICE_ID,
        "message": f"{APP_NAME} API is running",
        "storage": state.storage,
        "mcp_tools": {server: len(tools) for server, tools in state.mcp_tools.items()},
        "features": [
            "input_guardrail",
            "clarifying_questions",
            "supervisor_agent",
            "review",
            "human_in_the_loop",
            "structured_itinerary",
            "progress_streaming",
        ],
    }


@router.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})
