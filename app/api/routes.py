"""HTTP routes: the planner page, plan creation, and human approval."""

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import APP_NAME, PROJECT_ROOT, SERVICE_ID
from app.graph.nodes.common import budget_text
from app.llm import LLMBusyError
from app.observability import TokenUsageLogger

logger = logging.getLogger(__name__)
router = APIRouter()
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))


class TravelRequest(BaseModel):
    # Every new plan gets a fresh thread; a thread_id sent by older clients is ignored.
    message: str


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = Field(default="", max_length=1000)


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

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get("itinerary", "")

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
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
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", False),
        "guardrail_category": result.get("guardrail_category", ""),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        # Step 6-7: which specialists ran in this pass, what review left unresolved,
        # and where the human revision loop stands.
        "agents_run": result.get("agents_run", []),
        "review_issues": result.get("review_issues", []),
        "revision": result.get("revision", 0),
        "revision_limit_reached": result.get("revision_limit_reached", False),
        "llm_calls": result.get("llm_calls", 0),
    }


def _run_config(thread_id: str) -> tuple[dict[str, Any], TokenUsageLogger]:
    usage = TokenUsageLogger(run_label=thread_id[-6:])
    return {"configurable": {"thread_id": thread_id}, "callbacks": [usage]}, usage


def _log_run_end(kind: str, thread_id: str, started: float, usage: TokenUsageLogger) -> None:
    logger.info(
        "[%s] %s_end %.1fs llm_calls=%d in_tokens=%d out_tokens=%d",
        thread_id[-6:],
        kind,
        time.perf_counter() - started,
        usage.totals["calls"],
        usage.totals["input_tokens"],
        usage.totals["output_tokens"],
    )


async def run_travel_agent(graph, user_input: str) -> dict[str, Any]:
    """Start a new travel-planning run (always on a new thread) and pause at human approval."""
    thread_id = f"user_{uuid.uuid4().hex}"
    config, usage = _run_config(thread_id)
    started = time.perf_counter()
    logger.info("[%s] run_start", thread_id[-6:])
    try:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=user_input)], "user_query": user_input},
            config=config,
        )
    finally:
        _log_run_end("run", thread_id, started, usage)
    return _serialize_result(result, thread_id)


async def resume_travel_agent(
    graph, thread_id: str, approved: bool, feedback: str = ""
) -> dict[str, Any]:
    """Resume the paused LangGraph thread after human review."""
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")
    config, usage = _run_config(thread_id)
    started = time.perf_counter()
    logger.info("[%s] resume_start approved=%s", thread_id[-6:], approved)
    try:
        result = await graph.ainvoke(
            Command(resume={"approved": approved, "feedback": feedback.strip()}),
            config=config,
        )
    finally:
        _log_run_end("resume", thread_id, started, usage)
    return _serialize_result(result, thread_id)


BUSY_MESSAGE = "The AI service is busy right now. Please try again in a minute."
FAILED_MESSAGE = "Something went wrong while planning your trip. Please try again."


def _error_response(exc: Exception, action: str) -> JSONResponse:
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
    return JSONResponse(
        status_code=503 if busy else 500,
        content={
            "success": False,
            "error": BUSY_MESSAGE if busy else FAILED_MESSAGE,
            "request_id": request_id,
        },
        headers={"X-Request-ID": request_id},
    )


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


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


@router.post("/api/travel/approve")
async def approve_travel_plan(request_data: ApprovalRequest, request: Request):
    try:
        if not request_data.approved and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft.",
                },
            )
        result = await resume_travel_agent(
            request.app.state.graph,
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
        )
        return JSONResponse(content={"success": True, **result})
    except Exception as exc:
        return _error_response(exc, "approval")


@router.get("/health")
async def health_check(request: Request):
    state = request.app.state
    return {
        "status": "ok",
        "service": SERVICE_ID,
        "message": f"{APP_NAME} API is running",
        "storage": state.storage,
        "mcp_tools": {server: len(tools) for server, tools in state.mcp_tools.items()},
        "features": ["input_guardrail", "supervisor_agent", "human_in_the_loop"],
    }


@router.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})
