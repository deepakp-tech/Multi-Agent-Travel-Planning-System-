# Project context for Claude Code

## What this is
A multi-agent travel-planning system built with LangGraph + MCP + FastAPI.
It started from an open-source demo (entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL)
and is being redesigned ("Tier 1 rework") into a properly agentic, async, typed system.
Keep one honest credit line to the original in the README. Work happens on the `rework` branch.

Target graph: guardrail -> supervisor --Send--> specialist(flight|hotel|weather, parallel) -> review
(re-dispatch, max 2 rounds) -> budget -> itinerary -> approval (interrupt) -> final; rejected -> supervisor
(revision mode, max 2). Blocked -> blocked -> END.

## Stack (check installed versions in requirements.txt before writing code)
- Python 3.11 (`.python-version`), venv created with `uv venv` + `uv pip install`
- langgraph 1.x (StateGraph, Send, Command, interrupt), langgraph-checkpoint-postgres (AsyncPostgresSaver)
- langchain 1.x (`from langchain.agents import create_agent`), langchain-groq
- langchain-mcp-adapters (MultiServerMCPClient, load_mcp_tools), mcp (FastMCP)
- FastAPI + Uvicorn, psycopg 3 + psycopg_pool, pydantic v2, pydantic-settings
- MCP servers: Tavily (search), aviationstack-mcp (stdio via uvx), custom weather server (FastMCP, stdio, WeatherAPI.com via WEATHER_API_KEY)

## Rules
- Verify every library API against the INSTALLED version (read the package source in .venv/lib/python3.11/site-packages
  or the official docs) before using it. Do not rely on memory for LangGraph / LangChain / MCP adapter signatures.
- Async everywhere. Never use asyncio.run() inside the app or nest_asyncio.
- All LLM outputs that are parsed must use Pydantic models via with_structured_output or create_agent(response_format=...).
- Agents must never invent prices or facts: only facts from tool results, with sources; otherwise say "not available from tools".
- Never log or print API keys or URLs that contain keys.
- Keep the app runnable after every step.
- **Git: never run `git commit` or `git push`.** At the end of each step leave changes uncommitted, show `git status`
  plus a short diff summary, and suggest a commit message; the user commits and pushes. `.env` must never be staged.
- Docker: keep the Dockerfile consistent with code changes, but do not build or verify it for now.
- Keep the per-node LLM token logging (app/observability.py) in place: it feeds before/after prompt sizes in the README.
- Do not add new external services or paid APIs without asking.
- Tests must run without API keys (use fake/mocked LLMs).
- Use ruff for lint/format.

## Commands
- Setup: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt`
- Run app: `.venv/bin/uvicorn app.main:app --reload`
- Tests: `.venv/bin/pytest -q`
- Lint: `.venv/bin/ruff check . && .venv/bin/ruff format --check .`

## Verified library / provider facts (Dec 2026, installed versions)
- **Groq models**: `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` are RETIRED. Available with tool calling:
  `openai/gpt-oss-120b`, `openai/gpt-oss-20b`. Model names come from settings (AGENT_MODEL, GUARDRAIL_MODEL).
- **Groq free-tier limits**: 8,000 tokens/minute and 1,000 requests/day *per model*. Never paste raw tool output into
  prompts; keep agent outputs as compact typed summaries. Spreading roles across two models doubles TPM headroom.
- **create_agent + response_format on Groq**: gpt-oss profiles report `structured_output=True`, so a bare schema
  auto-selects ProviderStrategy (native json_schema), and Groq rejects it with tools: "json mode cannot be combined
  with tool/function calling". ALWAYS pass `response_format=ToolStrategy(Schema)` for agents that have tools.
- **with_structured_output on Groq** (no tools): use `method="json_schema"`. The default `function_calling` sometimes
  fails on gpt-oss-120b with 400 "Tool choice is required, but model did not call a tool".
- **MCP adapters 0.3.0**: tools loaded via `client.get_tools()` (no session) open a NEW session on EVERY tool call
  (tools.py ~L460), which relaunches stdio servers each time. Use one persistent `client.session(name)` per server +
  `load_mcp_tools(session, server_name=...)`, entered/exited in the same task (FastAPI lifespan + AsyncExitStack).
- **Send fan-in**: all Send branches in a superstep finish before the shared downstream node (`specialist -> review`)
  runs once. `StateGraph.add_node(..., defer=True)` exists if a node must wait for uneven branches.
- **AsyncPostgresSaver(conn)** accepts an `AsyncConnectionPool` (pool kwargs: autocommit=True, prepare_threshold=0,
  row_factory=dict_row). Call `await saver.setup()` once at startup.
- **Command(goto=...)** returned from a node: declare `destinations=(...)` in add_node so the graph diagram is correct.
- **aviationstack free plan**: `list_airports` / `list_airlines` return `function_access_restricted`. Check each tool
  against the free plan before relying on it; fares are never available.
- **Key leaks via httpx**: httpx logs every request URL at INFO and puts the URL in exception text. Any API whose key
  goes in the query string (WeatherAPI.com) must set the `httpx`/`httpcore` loggers to WARNING and build error
  messages without the URL.
- **Groq 429 under concurrency**: concurrent runs share the per-model 8k TPM bucket. The groq client retries 429s
  itself (max_retries=2), which shows up as ~60 s stalls before the error.
- **Node wrappers**: LangGraph passes `config` only if the node's signature declares it; a wrapper that uses
  functools.wraps exposes the wrapped signature instead (see `logged_node`).

## TODO
- **TODO: verify Docker build before deploy.** The image has never been built: check that `docker build` succeeds and
  that the aviationstack MCP server (installed with `uv tool install --python 3.13`) starts inside the container.
- Step 4: cap the size of each MCP tool result (tool interceptor/wrapper) so one large response can't exceed Groq limits.
- Step 4/5 acceptance: a full end-to-end request completes on the Groq free tier without a 413; report before/after
  itinerary prompt token counts.
