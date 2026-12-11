"""Helpers shared by the nodes."""

import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

logger = logging.getLogger("app.graph")

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]
KNOWN_AGENTS = set(AGENT_ORDER)

Node = Callable[[Any], Awaitable[dict[str, Any]]]


def run_label(config: RunnableConfig | None) -> str:
    """Short thread label for log lines (last 6 chars of the thread id)."""
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "")
    return str(thread_id)[-6:] or "-"


def logged_node(name: str, node: Node):
    """Wrap a node to log its start, end and duration with the run's thread label.

    The wrapper declares `config` so LangGraph passes the RunnableConfig in; it does
    not use functools.wraps, because LangGraph inspects the signature to decide that.
    """

    async def wrapper(state, config: RunnableConfig):
        label = run_label(config)
        started = time.perf_counter()
        logger.info("[%s] node_start %s", label, name)
        try:
            return await node(state)
        finally:
            logger.info("[%s] node_end   %s %.1fs", label, name, time.perf_counter() - started)

    wrapper.__name__ = name
    return wrapper


async def llm_text(llm: BaseChatModel, system_prompt: str, user_prompt: str) -> str:
    response = await llm.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    return str(response.content)


def json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model (replaced in Step 3)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")
    return json.loads(text[start : end + 1])


def empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }
