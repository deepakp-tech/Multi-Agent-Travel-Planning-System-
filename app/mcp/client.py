"""MCP client configuration and tool helpers.

NOTE (Step 1, unchanged behaviour): tools are loaded without a persistent session,
so every tool call opens a new MCP session (and relaunches stdio servers).
Step 2 replaces this with one persistent session per server.
"""

import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import get_settings

WEATHER_SERVER_PATH = Path(__file__).resolve().parent / "servers" / "weather_server.py"


def _aviationstack_command() -> tuple[str, list[str]]:
    """Use the installed binary if present (Docker image), otherwise run it via uvx."""
    installed = shutil.which("aviationstack-mcp")
    if installed:
        return installed, []
    return shutil.which("uvx") or "uvx", ["aviationstack-mcp"]


def _subprocess_env(**updates: str | None) -> dict[str, str]:
    """Copy the current environment and add the API keys a stdio server needs."""
    env = os.environ.copy()
    for key, value in updates.items():
        if value:
            env[key] = value
    return env


def _secret(value) -> str | None:
    return value.get_secret_value() if value is not None else None


@lru_cache
def get_mcp_client() -> MultiServerMCPClient:
    settings = get_settings()
    tavily_key = _secret(settings.tavily_api_key) or ""
    aviation_command, aviation_args = _aviationstack_command()
    return MultiServerMCPClient(
        {
            "tavily": {
                "transport": "streamable_http",
                # TODO(Step 8): move the key out of the URL.
                "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={tavily_key}",
            },
            "aviationstack": {
                "transport": "stdio",
                "command": aviation_command,
                "args": aviation_args,
                "env": _subprocess_env(
                    AVIATION_STACK_API_KEY=_secret(settings.aviation_stack_api_key),
                ),
            },
            "weather": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(WEATHER_SERVER_PATH)],
                "env": _subprocess_env(WEATHER_API_KEY=_secret(settings.weather_api_key)),
            },
        }
    )


def _check_server_prerequisites(server_name: str) -> None:
    settings = get_settings()
    if server_name == "tavily" and settings.tavily_api_key is None:
        raise RuntimeError("TAVILY_API_KEY is missing. Add it to the project .env file.")
    if server_name == "aviationstack":
        if settings.aviation_stack_api_key is None:
            raise RuntimeError(
                "AVIATION_STACK_API_KEY is missing. Add it to the project .env file."
            )
        if shutil.which("aviationstack-mcp") is None and shutil.which("uvx") is None:
            raise RuntimeError("uvx was not found. Install uv (https://docs.astral.sh/uv/).")
    if server_name == "weather":
        if settings.weather_api_key is None:
            raise RuntimeError("WEATHER_API_KEY is missing. Add it to the project .env file.")
        if not WEATHER_SERVER_PATH.is_file():
            raise FileNotFoundError(f"Weather MCP server not found: {WEATHER_SERVER_PATH}")


async def _get_server_tool(server_name: str, tool_name: str):
    """Load one tool from one MCP server, so a broken server doesn't affect the others."""
    _check_server_prerequisites(server_name)
    tools = await get_mcp_client().get_tools(server_name=server_name)
    tool = next((item for item in tools if item.name == tool_name), None)
    if tool is None:
        available = ", ".join(sorted(item.name for item in tools)) or "none"
        raise RuntimeError(
            f"MCP tool '{tool_name}' was not found on server '{server_name}'. "
            f"Available tools: {available}"
        )
    return tool


async def get_all_tools() -> None:
    """Connection test: list the tools of each MCP server independently."""
    for server_name in ("tavily", "aviationstack", "weather"):
        try:
            tools = await get_mcp_client().get_tools(server_name=server_name)
            names = ", ".join(tool.name for tool in tools) or "no tools"
            print(f"{server_name}: OK -> {names}")
        except Exception as exc:
            print(f"{server_name}: FAILED -> {type(exc).__name__}: {exc}")


async def tavily_mcp_search(query: str):
    tool = await _get_server_tool("tavily", "tavily_search")
    return await tool.ainvoke({"query": query})


async def aviation_mcp_call(tool_name: str, tool_args: dict[str, Any] | None = None):
    tool = await _get_server_tool("aviationstack", tool_name)
    return await tool.ainvoke(tool_args or {})


async def weather_mcp_search(city: str):
    tool = await _get_server_tool("weather", "get_current_weather")
    return await tool.ainvoke({"city": city})


async def forecast_mcp_search(city: str):
    tool = await _get_server_tool("weather", "get_forecast")
    return await tool.ainvoke({"city": city})
