"""Flight, hotel, weather and experiences specialists: real tool-calling agents.

Each specialist is a LangChain `create_agent` ReAct loop, built once at startup,
with a curated tool list and a typed result (AgentResult). Only that compact
result goes into graph state; raw tool output never leaves the agent.
"""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import LLMBusyError, LLMRequestTooLargeError
from app.observability import provider_error_code
from app.schemas import SPECIALISTS, AgentResult, SpecialistName

logger = logging.getLogger("app.graph.specialists")

# aviationstack tools that work on the free plan (probed Dec 2026, one call each).
# list_airports/airlines/routes/taxes, historical and random_* return
# function_access_restricted; future schedules fail inside the server.
# get_flight_status works but needs a flight number; flights_with_airline can't filter
# by route, so it is left out.
AVIATIONSTACK_ALLOWED = ("flight_arrival_departure_schedule", "get_flight_status")
WEATHER_TOOLS = ("get_current_weather", "get_forecast")

RULES = """\
Rules:
- Use only facts from tool results in this conversation. Give every fact its source:
  for web_search, the URL of the result it came from (never "web_search"); for other
  tools, the tool name. Facts without a matching source are discarded.
- Never guess prices, schedules, ratings or availability. If the tools don't give it,
  say "not available from tools".
- Call tools with arguments specific to this trip (city names, airport codes, dates).
  Make at most {max_calls} tool calls in total.
- Finish by calling AgentResult with agent="{agent}": a summary of at most 60 words and
  at most 6 facts, each under 20 words. Keep the JSON simple and valid."""

PROMPTS: dict[SpecialistName, str] = {
    "flight_agent": """\
You research how to get from the origin to the destination by air. Today is {today}.
Tools:
- web_search: airlines flying the route, typical flight time, fare ranges (cite URLs).
- flight_arrival_departure_schedule: TODAY's live departure board of an airport (IATA
  code). Optional, at most once, only to confirm which airlines fly from the origin.
- get_flight_status: status of one flight number you found. Optional.
The aviation API has a tiny quota; if it returns an error, continue with web_search.
""",
    "hotel_agent": """\
You find places to stay at the destination that fit the travellers, the budget and the
stay_type in the constraints (and the places, if listed).
Tool: web_search. Prefer named hotels or areas with prices per night; give a price only
if a search result states it, with that result's URL.
""",
    "weather_agent": """\
You report the weather for the trip. Today is {today}.
Tools: get_forecast (up to 14 days ahead) and get_current_weather.
If the trip starts within 14 days, or no date or month is given, use get_forecast for
the trip length. If it starts later (or only a later travel_month is given), use
get_current_weather and say the forecast for the travel dates is not available from
tools. Add short packing advice based on the data.
""",
    "experiences_agent": """\
You find things to do at the destination that match the interests, the places and the
pace in the constraints. Tool: web_search. Search for specific attractions and
experiences (e.g. "Jaisalmer desert safari Sam sand dunes", "Amber Fort Jaipur tickets").
Name each attraction and where it is; give opening hours, entry fees or prices only if
a search result states them, with that result's URL.
""",
}
MAX_TOOL_CALLS = {"flight_agent": 2, "hotel_agent": 2, "weather_agent": 2, "experiences_agent": 2}


class WebSearchArgs(BaseModel):
    query: str = Field(description="Short, specific search query.")


def web_search_tool(tavily_search: BaseTool) -> BaseTool:
    """A one-argument wrapper around Tavily search.

    The MCP tavily_search schema has ~15 optional parameters (~1,000 tokens), sent with
    every agent step. This wrapper exposes only `query` and fixes the rest to cheap,
    small settings, so the agent can't ask for raw page content either.
    """

    async def web_search(query: str) -> Any:
        return await tavily_search.ainvoke(
            {"query": query, "max_results": 5, "search_depth": "basic"}
        )

    return StructuredTool.from_function(
        coroutine=web_search,
        name="web_search",
        description="Search the web. Returns titles, URLs and short snippets.",
        args_schema=WebSearchArgs,
    )


def curate_tools(task: SpecialistName, mcp_tools: dict[str, list[BaseTool]]) -> list[BaseTool]:
    by_name = {tool.name: tool for tools in mcp_tools.values() for tool in tools}
    web = [web_search_tool(by_name["tavily_search"])] if "tavily_search" in by_name else []
    if task == "flight_agent":
        return web + [by_name[name] for name in AVIATIONSTACK_ALLOWED if name in by_name]
    if task in ("hotel_agent", "experiences_agent"):
        return web
    return [by_name[name] for name in WEATHER_TOOLS if name in by_name]


def failure_message(exc: BaseException, timeout: float) -> str:
    """Short, non-sensitive reason. Never the exception text: it can carry org IDs or URLs."""
    if isinstance(exc, TimeoutError):
        return f"timed out after {timeout:g}s"
    if isinstance(exc, GraphRecursionError):
        return "stopped: too many steps"
    if isinstance(exc, LLMBusyError):
        return "model busy (rate limit)"
    if isinstance(exc, LLMRequestTooLargeError):
        return "request too large for the model"
    return f"unexpected error ({type(exc).__name__})"


WEB_TOOLS = frozenset({"web_search"})


def keep_traceable(
    result: AgentResult, tool_outputs: list[str], api_tools_called: set[str]
) -> AgentResult:
    """Drop facts whose source can't be found in this run's tool output.

    A fact is kept if its source (a URL or other identifier) appears in one of the tool
    results, or names an API tool that was actually called. The model is asked for
    this in the prompt; this check enforces it.
    """
    corpus = "\n".join(tool_outputs)

    def traceable(source: str) -> bool:
        source = source.strip().rstrip("/")
        return bool(source) and (source in api_tools_called or source in corpus)

    facts = [fact for fact in result.facts if traceable(fact.source)]
    dropped = len(result.facts) - len(facts)
    if not dropped:
        return result
    logger.info("Dropped %d untraceable fact(s) from %s", dropped, result.agent)
    status = "partial" if result.status == "ok" else result.status
    if not facts and result.status != "failed":
        status = "failed"
    return result.model_copy(
        update={
            "facts": facts,
            "sources": [s for s in result.sources if traceable(s)],
            "status": status,
        }
    )


# Failures that a retry can't fix: review notes them instead of re-dispatching.
NO_TOOLS_ERROR = "no tools available (MCP server not running)"
PERMANENT_ERRORS = frozenset({NO_TOOLS_ERROR})


def _task_message(
    task: SpecialistName, constraints: dict, user_query: str, instruction: str = ""
) -> str:
    known = {k: v for k, v in (constraints or {}).items() if v not in (None, [], "")}
    message = (
        f"Trip constraints: {json.dumps(known, ensure_ascii=False)}\n"
        f"Original request: <user_request>{user_query}</user_request>\n"
    )
    if instruction:
        message += f"Instruction for this attempt: {instruction}\n"
    return message + f"Do your {task.replace('_', ' ')} research now."


SpecialistRunner = Callable[..., Awaitable[dict]]


def make_specialist_runner(
    llm: BaseChatModel,
    mcp_tools: dict[str, list[BaseTool]],
    settings: Settings,
    llm_overrides: dict[str, BaseChatModel] | None = None,
) -> SpecialistRunner:
    """Build the agents once; return `run(task, constraints, query, instruction)`.

    `llm_overrides` gives a specialist its own model (experiences runs on the 120b model,
    a separate tokens-per-minute bucket). `run` returns an AgentResult dict, never raises.
    """
    agents = {}
    for task in SPECIALISTS:
        tools = curate_tools(task, mcp_tools)
        if not tools:
            agents[task] = None
            continue
        prompt = PROMPTS[task] + "\n" + RULES
        agents[task] = create_agent(
            (llm_overrides or {}).get(task, llm),
            tools,
            system_prompt=prompt.format(
                today=date.today().isoformat(), agent=task, max_calls=MAX_TOOL_CALLS[task]
            ),
            # Explicit ToolStrategy: with a bare schema create_agent picks the provider's
            # native JSON mode for gpt-oss, which Groq rejects alongside tools.
            response_format=ToolStrategy(AgentResult),
            name=task,
        )
        logger.info("Specialist %s ready with tools: %s", task, [t.name for t in tools])

    timeout = settings.specialist_timeout_seconds

    async def run(
        task: SpecialistName, constraints: dict, user_query: str, instruction: str = ""
    ) -> dict:
        started = time.perf_counter()
        logger.info("specialist_start %s%s", task, " (with instruction)" if instruction else "")
        tool_calls = 0
        agent = agents.get(task)
        try:
            if agent is None:
                result = AgentResult.failed(task, NO_TOOLS_ERROR)
            else:
                async with asyncio.timeout(timeout):
                    out = await agent.ainvoke(
                        {
                            "messages": [
                                HumanMessage(
                                    _task_message(task, constraints, user_query, instruction)
                                )
                            ]
                        },
                        {"recursion_limit": settings.specialist_recursion_limit},
                    )
                tool_calls = sum(
                    isinstance(m, ToolMessage) and m.name != "AgentResult" for m in out["messages"]
                )
                result = out["structured_response"].model_copy(update={"agent": task})
        except Exception as exc:
            code = provider_error_code(exc)
            logger.warning("Specialist %s failed: %s code=%s", task, type(exc).__name__, code)
            result = AgentResult.failed(task, failure_message(exc, timeout))
        logger.info(
            "specialist_end   %s status=%s tool_calls=%d facts=%d %.1fs",
            task,
            result.status,
            tool_calls,
            len(result.facts),
            time.perf_counter() - started,
        )
        return result.model_dump(mode="json")

    return run
