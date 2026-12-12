"""Sahayatri: FastAPI application entry point.

Run with:  uvicorn app.main:app --reload

Startup (lifespan) opens long-lived resources once, on an AsyncExitStack that
closes them in reverse order at shutdown:
  1. settings (fails fast if GROQ_API_KEY is missing)
  2. checkpointer: Postgres connection pool, or in-memory fallback (logged loudly)
  3. one persistent MCP session per server; tools are bound to those sessions
  4. the LangGraph graph, compiled once and shared by all requests (app.state.graph)
"""

import logging
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.checkpointer import open_checkpointer
from app.config import APP_NAME, APP_TAGLINE, PROJECT_ROOT, configure_ssl, get_settings
from app.graph.builder import build_graph
from app.llm import get_models
from app.mcp.client import open_mcp_tools
from app.observability import configure_logging

configure_logging()
configure_ssl()
logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    async with AsyncExitStack() as stack:
        checkpointer, storage = await open_checkpointer(stack, settings)
        mcp_tools = await open_mcp_tools(stack, settings)

        app.state.storage = storage
        app.state.mcp_tools = mcp_tools
        app.state.graph = build_graph(get_models(settings), mcp_tools, checkpointer, settings)
        logger.info(
            "Startup complete: agent_model=%s specialist_model=%s guardrail_model=%s "
            "llm_concurrency=%d storage=%s",
            settings.agent_model,
            settings.specialist_model,
            settings.guardrail_model,
            settings.llm_concurrency,
            storage,
        )
        yield
        logger.info("Shutting down: closing MCP sessions and database pool")


app = FastAPI(
    title=APP_NAME,
    description=(
        f"{APP_TAGLINE}. LangGraph multi-agent travel planner with a supervisor, "
        "guardrails, parallel tool-calling specialists and human-in-the-loop review."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "static")), name="static")
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
