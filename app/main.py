"""FastAPI application entry point.

Run with:  uvicorn app.main:app --reload
"""

import nest_asyncio
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.checkpointer import build_checkpointer
from app.config import PROJECT_ROOT, configure_ssl, get_settings
from app.graph.builder import build_graph

# Kept from the original project so the synchronous nodes can call async MCP
# helpers with asyncio.run() inside FastAPI's loop. Removed in Step 2.
nest_asyncio.apply()
configure_ssl()

# Fails fast with a validation error if GROQ_API_KEY is missing.
settings = get_settings()

app = FastAPI(
    title="TripMate AI",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
)
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "static")), name="static")
app.include_router(router)

# Compiled once at import (moved into a lifespan handler in Step 2).
app.state.graph = build_graph(build_checkpointer(settings))


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
