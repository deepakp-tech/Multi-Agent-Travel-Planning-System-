"""MCP client: one persistent session per server, opened once at app startup.

Why: in langchain-mcp-adapters 0.3.0, tools loaded with `client.get_tools()` (no
session) open a NEW session for every tool call, which relaunches stdio servers
(a `uvx` / Python subprocess) each time. Instead we enter `client.session(name)`
once in the FastAPI lifespan's AsyncExitStack and bind the tools to that session
with `load_mcp_tools`. The sessions close when the app shuts down.

A server that is misconfigured or fails to start is logged and skipped: its
agent gets an empty tool list instead of taking the whole app down.
"""

import asyncio
import logging
import os
import shutil
import sys
from collections.abc import Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from app.config import Settings
from app.mcp.interceptors import ResultSizeCap, ToolResultCache

logger = logging.getLogger(__name__)

SERVER_NAMES = ("tavily", "aviationstack", "weather")
WEATHER_SERVER_PATH = Path(__file__).resolve().parent / "servers" / "weather_server.py"
STARTUP_TIMEOUT_SECONDS = 60  # first `uvx` run may download the package

McpTools = dict[str, list[BaseTool]]


def _aviationstack_command() -> tuple[str, list[str]] | None:
    """Use the installed binary if present (Docker image), otherwise run it via uvx."""
    installed = shutil.which("aviationstack-mcp")
    if installed:
        return installed, []
    uvx = shutil.which("uvx")
    if uvx:
        return uvx, ["aviationstack-mcp"]
    return None


def _subprocess_env(**updates: str) -> dict[str, str]:
    """Copy the current environment and add the API keys a stdio server needs."""
    return {**os.environ, **updates}


def build_connections(settings: Settings) -> tuple[dict[str, dict], dict[str, str]]:
    """Return (connections for configured servers, {server: reason} for skipped ones)."""
    connections: dict[str, dict] = {}
    skipped: dict[str, str] = {}

    if settings.tavily_api_key is None:
        skipped["tavily"] = "TAVILY_API_KEY is not set"
    else:
        key = settings.tavily_api_key.get_secret_value()
        connections["tavily"] = {
            "transport": "streamable_http",
            # TODO(Step 8): move the key out of the URL.
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={key}",
        }

    aviation_command = _aviationstack_command()
    if settings.aviation_stack_api_key is None:
        skipped["aviationstack"] = "AVIATION_STACK_API_KEY is not set"
    elif aviation_command is None:
        skipped["aviationstack"] = "uvx not found (install uv: https://docs.astral.sh/uv/)"
    else:
        command, args = aviation_command
        connections["aviationstack"] = {
            "transport": "stdio",
            "command": command,
            "args": args,
            "env": _subprocess_env(
                AVIATION_STACK_API_KEY=settings.aviation_stack_api_key.get_secret_value()
            ),
        }

    if settings.weather_api_key is None:
        skipped["weather"] = "WEATHER_API_KEY is not set"
    else:
        connections["weather"] = {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(WEATHER_SERVER_PATH)],
            "env": _subprocess_env(WEATHER_API_KEY=settings.weather_api_key.get_secret_value()),
        }

    return connections, skipped


async def open_mcp_tools(
    stack: AsyncExitStack, settings: Settings, extra_interceptors: Sequence[Any] = ()
) -> McpTools:
    """Start one session per MCP server (kept open by `stack`) and load its tools.

    `extra_interceptors` go outside the cache and the size cap (the eval harness records
    and replays tool results there, so it stores exactly what the agent saw).
    """
    connections, skipped = build_connections(settings)
    tools: McpTools = {name: [] for name in SERVER_NAMES}

    for name, reason in skipped.items():
        logger.warning("MCP server '%s' disabled: %s", name, reason)

    client = MultiServerMCPClient(connections)
    size_cap = ResultSizeCap(settings.tool_result_max_chars)
    # Shared by all servers and runs. First in the list = outermost, so the cache
    # stores results that are already capped.
    cache = ToolResultCache(settings.tool_cache_ttl_seconds, settings.tool_cache_max_entries)
    logger.info("Tool result cache: %s", f"ttl={cache.ttl:g}s" if cache.enabled else "disabled")
    for name in connections:
        try:
            # asyncio.timeout (not wait_for) keeps the session in this task: the MCP
            # stdio transport uses anyio cancel scopes, which must be entered and
            # exited by the same task (the lifespan task).
            async with asyncio.timeout(STARTUP_TIMEOUT_SECONDS):
                session = await stack.enter_async_context(client.session(name))
                interceptors = [*extra_interceptors, cache, size_cap]
                tools[name] = await load_mcp_tools(
                    session, server_name=name, tool_interceptors=interceptors
                )
            logger.info(
                "MCP server '%s' started: %d tools (%s)",
                name,
                len(tools[name]),
                ", ".join(tool.name for tool in tools[name]),
            )
        except Exception as exc:
            logger.warning(
                "MCP server '%s' failed to start (%s); continuing without its tools",
                name,
                type(exc).__name__,
            )
    return tools


def find_tool(tools: list[BaseTool], name: str) -> BaseTool:
    tool = next((item for item in tools if item.name == name), None)
    if tool is None:
        available = ", ".join(sorted(item.name for item in tools)) or "none"
        raise RuntimeError(f"MCP tool '{name}' is not available. Available tools: {available}")
    return tool
