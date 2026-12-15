"""Logging setup and per-node LLM token logging.

TokenUsageLogger is a LangChain callback handler passed in the graph's run config.
Callbacks propagate to every chat-model call inside the graph, and LangGraph adds
the current node to the callback metadata, so each LLM call is logged with:
  - node: the graph node that made the call
  - est_in: estimated prompt tokens (chars / 4), logged before the call so the size
    is known even when the provider rejects the request (e.g. Groq 413)
  - in / out: actual token counts from usage_metadata, after the call
"""

import contextlib
import json
import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

logger = logging.getLogger("app.llm_usage")


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx logs full request URLs at INFO; some MCP/API URLs contain keys.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _node_name(metadata: dict[str, Any] | None) -> str:
    """Outermost graph node for this call, plus the agent inside it when that differs.

    e.g. "supervisor", or "specialist:hotel_agent" for a create_agent run inside the
    parallel specialist node (create_agent tags its calls with lc_agent_name).
    """
    metadata = metadata or {}
    namespace = metadata.get("langgraph_checkpoint_ns") or ""
    node = (
        namespace.split("|")[0].split(":")[0]
        if namespace
        else metadata.get("langgraph_node", "unknown")
    )
    agent = metadata.get("lc_agent_name")
    return f"{node}:{agent}" if agent and agent != node else node


def _estimate_tokens(messages: list[BaseMessage], invocation_params: dict[str, Any]) -> int:
    """~chars/4 over what is actually sent: messages, tool calls, and the JSON schema
    (response_format) and tool definitions, which travel outside the messages."""
    chars = sum(
        len(str(message.content)) + len(str(getattr(message, "tool_calls", "") or ""))
        for message in messages
    )
    for key in ("response_format", "tools"):
        if invocation_params.get(key):
            chars += len(json.dumps(invocation_params[key], default=str))
    return chars // 4


def provider_error_code(error: BaseException) -> str:
    """The provider's machine-readable error code (e.g. "tool_use_failed"), if any.

    Safe to log, unlike the message, which can contain organization IDs.
    """
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and inner.get("code"):
            return str(inner["code"])
    return "-"


class TokenUsageLogger(AsyncCallbackHandler):
    """Logs estimated and actual token usage for every chat-model call in a run."""

    def __init__(self, run_label: str = "") -> None:
        self.run_label = run_label
        self._calls: dict[UUID, tuple[str, int, float]] = {}
        self.totals = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        # The same counts per node, for the "Under the hood" view.
        self.by_node: dict[str, dict[str, int]] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        node = _node_name(metadata)
        params = kwargs.get("invocation_params") or {}
        estimate = _estimate_tokens(messages[0], params) if messages else 0
        self._calls[run_id] = (node, estimate, time.perf_counter())
        logger.info("[%s] llm_start node=%s est_in=%d", self.run_label, node, estimate)

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        node, estimate, started = self._calls.pop(run_id, ("unknown", 0, time.perf_counter()))
        usage: dict[str, Any] = {}
        with contextlib.suppress(IndexError, AttributeError):
            usage = response.generations[0][0].message.usage_metadata or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        self.totals["input_tokens"] += input_tokens
        self.totals["output_tokens"] += output_tokens
        self.totals["calls"] += 1
        row = self.by_node.setdefault(node, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        row["calls"] += 1
        row["input_tokens"] += input_tokens
        row["output_tokens"] += output_tokens
        logger.info(
            "[%s] llm_end   node=%s est_in=%d in=%d out=%d %.1fs",
            self.run_label,
            node,
            estimate,
            input_tokens,
            output_tokens,
            time.perf_counter() - started,
        )

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        node, estimate, started = self._calls.pop(run_id, ("unknown", 0, time.perf_counter()))
        logger.warning(
            "[%s] llm_error node=%s est_in=%d status=%s code=%s error=%s %.1fs",
            self.run_label,
            node,
            estimate,
            getattr(error, "status_code", "-"),
            provider_error_code(error),
            type(error).__name__,
            time.perf_counter() - started,
        )
