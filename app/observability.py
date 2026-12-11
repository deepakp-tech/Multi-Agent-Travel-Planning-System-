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
    """Outermost graph node for this call (e.g. 'specialist' even inside a nested agent)."""
    metadata = metadata or {}
    namespace = metadata.get("langgraph_checkpoint_ns") or ""
    if namespace:
        return namespace.split("|")[0].split(":")[0]
    return metadata.get("langgraph_node", "unknown")


def _estimate_tokens(messages: list[BaseMessage]) -> int:
    chars = sum(len(str(message.content)) for message in messages)
    return chars // 4


class TokenUsageLogger(AsyncCallbackHandler):
    """Logs estimated and actual token usage for every chat-model call in a run."""

    def __init__(self, run_label: str = "") -> None:
        self.run_label = run_label
        self._calls: dict[UUID, tuple[str, int, float]] = {}
        self.totals = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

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
        estimate = _estimate_tokens(messages[0]) if messages else 0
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
            "[%s] llm_error node=%s est_in=%d status=%s error=%s %.1fs",
            self.run_label,
            node,
            estimate,
            getattr(error, "status_code", "-"),
            type(error).__name__,
            time.perf_counter() - started,
        )
