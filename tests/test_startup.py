"""Step 2: async startup helpers and an async graph run, without API keys or network."""

from contextlib import AsyncExitStack

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from app import checkpointer as checkpointer_module
from app.checkpointer import open_checkpointer
from app.config import Settings
from app.graph.builder import build_graph
from app.mcp.client import open_mcp_tools


@pytest.fixture
def settings(monkeypatch):
    for key in ("DATABASE_URL", "TAVILY_API_KEY", "AVIATION_STACK_API_KEY", "WEATHER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return Settings(_env_file=None)


async def test_checkpointer_falls_back_to_memory_without_url(settings, caplog):
    async with AsyncExitStack() as stack:
        saver, storage = await open_checkpointer(stack, settings)
    assert storage == "memory"
    assert isinstance(saver, InMemorySaver)
    assert "IN-MEMORY" in caplog.text


async def test_checkpointer_falls_back_to_memory_when_unreachable(settings, monkeypatch, caplog):
    monkeypatch.setattr(checkpointer_module, "POOL_OPEN_TIMEOUT_SECONDS", 1)
    unreachable = settings.model_copy(
        update={"database_url": SecretStr("postgresql://user:secret@127.0.0.1:1/db")}
    )
    async with AsyncExitStack() as stack:
        _, storage = await open_checkpointer(stack, unreachable)
    assert storage == "memory"
    assert "secret" not in caplog.text  # connection details never logged


async def test_mcp_servers_without_keys_get_empty_tool_lists(settings, caplog):
    async with AsyncExitStack() as stack:
        tools = await open_mcp_tools(stack, settings)
    assert tools == {"tavily": [], "aviationstack": [], "weather": []}
    assert "disabled" in caplog.text


async def test_graph_runs_async_blocked_path():
    """The guardrail blocks an off-topic request; the async graph ends without other LLM calls."""
    llm = GenericFakeChatModel(
        messages=iter([AIMessage(content='{"allowed": false, "reason": "Not a travel request."}')])
    )
    graph = build_graph(llm, {}, InMemorySaver())
    result = await graph.ainvoke(
        {"messages": [], "user_query": "write my homework"},
        {"configurable": {"thread_id": "t1"}},
    )
    assert result["guardrail_allowed"] is False
    assert result["final_response"] == "Not a travel request."
