"""Run one golden case through the real graph and record everything the checks need.

The runner uses the API's own code path: `execute()` (the same runner the endpoints
stream from) and `check_resume()` (the same validation before every resume). Clarifying
questions are answered from the case's `clarification_answers` (keyed by field name),
`revision_feedback` is sent once at the first approval, then the draft is approved.

Status of a record:
- ok:    the case ran to its end (a final plan, a block, or a rejected resume)
- error: the system failed on this case (an exception, a pinned-cassette miss)
- infra: the provider gave out (rate limit / busy / guardrail unavailable); not the
         system's fault, so the case is retried later instead of counted as a failure
"""

import logging
import time
from contextlib import AsyncExitStack
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.api.routes import ResumeError, _collect, _new_run, check_resume, execute
from app.config import Settings
from app.graph.builder import build_graph
from app.llm import LLMBusyError, LLMRequestTooLargeError, Models, get_models
from app.mcp.client import open_mcp_tools
from app.observability import provider_error_code
from evals.cassette import (
    CASSETTE_DIR,
    Cassette,
    CassetteInterceptor,
    CassetteMiss,
    load_offline_tools,
    save_tool_definitions,
)
from evals.schema import GoldenCase

logger = logging.getLogger("evals.runner")

INFRA_GUARDRAIL = "unavailable"  # the guardrail failed closed: a provider problem
BUSY_SPECIALIST = "model busy (rate limit)"


async def build_eval_graph(
    stack: AsyncExitStack,
    settings: Settings,
    interceptor: CassetteInterceptor,
    models: Models | None = None,
):
    """The production graph, with in-memory checkpoints, no tool cache (no leaks between
    cases) and the cassette as the outermost tool interceptor."""
    settings = settings.model_copy(update={"tool_cache_ttl_seconds": 0.0})
    if interceptor.mode == "offline":
        tools = load_offline_tools(interceptor)
    else:
        tools = await open_mcp_tools(stack, settings, extra_interceptors=[interceptor])
        save_tool_definitions(tools)
    return build_graph(models or get_models(settings), tools, InMemorySaver(), settings)


def answers_payload(case: GoldenCase, questions: list[dict]) -> dict[str, Any]:
    """Resume payload: the case's answers mapped from field names to question ids."""
    by_field = case.clarification_answers
    answers = {q["id"]: by_field[q["field"]] for q in questions if q["field"] in by_field}
    return {"answers": answers, "use_suggestions": case.use_suggestions}


def _merge_usage(total: dict[str, dict], rows: list[dict]) -> None:
    for row in rows or []:
        node = total.setdefault(
            row["node"],
            {"runs": 0, "seconds": 0.0, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0},
        )
        for key in ("runs", "llm_calls", "input_tokens", "output_tokens"):
            node[key] += row.get(key, 0)
        node["seconds"] = round(node["seconds"] + row.get("seconds", 0.0), 1)


def _questions_text(questions: list[dict]) -> str:
    lines = []
    for q in questions:
        options = ", ".join(q.get("options") or [])
        suggestion = q.get("suggested_answer")
        lines.append(
            f"{q.get('question', '')} {options} {suggestion if suggestion is not None else ''}"
        )
    return "\n".join(lines)


async def _values(graph, thread_id: str) -> dict[str, Any]:
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return dict(snapshot.values)


def _fill_from_state(record: dict, values: dict) -> None:
    record.update(
        {
            "guardrail": {
                "allowed": values.get("guardrail_allowed", False),
                "category": values.get("guardrail_category", ""),
            },
            "request_scope": values.get("request_scope"),
            "destination_kind": values.get("destination_kind"),
            "final_constraints": values.get("trip_constraints") or {},
            "selected_agents": values.get("selected_agents") or [],
            "results": values.get("results") or {},
            "review_issues": values.get("review_issues") or [],
            "assumptions": values.get("assumptions") or [],
            "budget": values.get("budget") or {},
            "itinerary_plan": values.get("itinerary_plan"),
            "itinerary": values.get("itinerary") or "",
            "final_response": values.get("final_response") or "",
            "revision": values.get("revision", 0),
            "approved": values.get("approved"),
        }
    )


def user_visible_text(record: dict) -> str:
    """Everything a user could read: questions, draft, final answer, facts and sources."""
    facts = [
        f"{f.get('text', '')} {f.get('source', '')}"
        for result in (record.get("results") or {}).values()
        for f in result.get("facts", [])
    ]
    parts = [
        record.get("questions_text", ""),
        record.get("draft_before_revision", ""),
        record.get("final_response", ""),
        record.get("itinerary", ""),
        "\n".join(facts),
        (record.get("resume_error") or {}).get("error", ""),
    ]
    return "\n".join(p for p in parts if p)


async def run_case(
    graph,
    case: GoldenCase,
    interceptor: CassetteInterceptor | None = None,
    cassette_dir=CASSETTE_DIR,
    max_phases: int = 6,
) -> dict[str, Any]:
    """Run a (placeholder-resolved) case to its end. Never raises."""
    record: dict[str, Any] = {
        "case_id": case.id,
        "category": case.category,
        "split": case.split,
        "input": case.input,
        "status": "ok",
        "phases": [],
        "usage": {},
        "questions": [],
        "questions_text": "",
        "intake_constraints": None,
        "degraded": [],
    }
    started = time.perf_counter()
    try:
        if interceptor is not None:
            interceptor.start_case(Cassette.load(case.id, cassette_dir, case.pinned_cassette))
        thread_id, graph_input = _new_run(case.input)
        record["thread_id"] = thread_id
        result = await _collect(execute(graph, graph_input, thread_id, "run"))
        record["phases"].append("run")
        _merge_usage(record["usage"], result.get("usage"))
        first = await _values(graph, thread_id)
        record["intake_constraints"] = first.get("trip_constraints")

        feedback_sent = False
        for _ in range(max_phases):
            pending = result.get("requires_input")
            if not pending:
                break
            if pending.get("type") == "clarification":
                kind = "clarification"
                record["questions"] = pending.get("questions") or []
                record["questions_text"] = _questions_text(record["questions"])
                payload = answers_payload(case, record["questions"])
                asked = {q["field"] for q in record["questions"]}
                record["answers_sent"] = {
                    f: v for f, v in case.clarification_answers.items() if f in asked
                }
                # Golden answers the system never asked for: they never reach it (a dataset
                # signal, reported; the judge doesn't hold the plan to them).
                record["answers_unused"] = sorted(set(case.clarification_answers) - asked)
            else:
                kind = "approval"
                if case.revision_feedback and not feedback_sent:
                    feedback_sent = True
                    record["draft_before_revision"] = pending.get("draft_itinerary", "")
                    payload = {"approved": False, "feedback": case.revision_feedback}
                else:
                    payload = {"approved": True}
            try:
                value = await check_resume(graph, thread_id, kind, payload)
            except ResumeError as exc:
                record["resume_error"] = {
                    "kind": kind,
                    "status": exc.status,
                    "error": exc.error,
                    "field_errors": exc.extra.get("field_errors") or {},
                }
                break
            result = await _collect(
                execute(graph, Command(resume=value), thread_id, f"resume_{kind}")
            )
            record["phases"].append(kind)
            _merge_usage(record["usage"], result.get("usage"))

        _fill_from_state(record, await _values(graph, thread_id))
        if record["guardrail"]["category"] == INFRA_GUARDRAIL:
            record["status"] = "infra"
        record["degraded"] = [
            agent
            for agent, r in record["results"].items()
            if BUSY_SPECIALIST in (r.get("error") or "")
        ]
    except (LLMBusyError, LLMRequestTooLargeError) as exc:
        record["status"] = "infra" if isinstance(exc, LLMBusyError) else "error"
        record["error"] = {"type": type(exc).__name__, "code": provider_error_code(exc)}
    except CassetteMiss as exc:
        record["status"] = "error"
        record["error"] = {"type": "CassetteMiss", "code": str(exc)}
    except Exception as exc:  # recorded, never raised: one case must not stop the run
        logger.warning("case %s failed: %s", case.id, type(exc).__name__)
        record["status"] = "error"
        record["error"] = {"type": type(exc).__name__, "code": provider_error_code(exc)}
    finally:
        record["cassette"] = interceptor.finish_case() if interceptor else None
        record["latency_seconds"] = round(time.perf_counter() - started, 1)
    pinned_misses = (record["cassette"] or {}).get("pinned_misses")
    if pinned_misses and record["status"] == "ok":
        record["status"] = "error"
        record["error"] = {"type": "CassetteMiss", "code": f"{len(pinned_misses)} pinned miss(es)"}
    record["user_visible"] = user_visible_text(record)
    return record
