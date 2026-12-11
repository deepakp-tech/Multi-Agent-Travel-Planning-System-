# Multi-Agent Travel Planner (LangGraph + MCP + FastAPI)

> Work in progress: this project is being reworked step by step on the `rework` branch.
> A full README (architecture, design decisions) comes at the end of the rework.

Based on the open-source demo
[entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL](https://github.com/entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL).

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/) (`uvx` also launches the aviationstack MCP server).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
cp .env.example .env   # then fill in your keys
```

| Variable | Required | Used for |
|---|---|---|
| `GROQ_API_KEY` | yes | LLM (Groq) |
| `AGENT_MODEL`, `SPECIALIST_MODEL`, `GUARDRAIL_MODEL` | no | Groq model names (defaults: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `openai/gpt-oss-20b`) |
| `LLM_CONCURRENCY` | no | LLM calls in flight across all requests (default 2) |
| `TOOL_RESULT_MAX_CHARS` | no | Cap per MCP tool result (default 2000) |
| `DATABASE_URL` | no | PostgreSQL checkpoints; in-memory if unset |
| `TAVILY_API_KEY` | no | hotel / web search |
| `AVIATION_STACK_API_KEY` | no | flight data |
| `WEATHER_API_KEY` | no | weather (WeatherAPI.com) |

## Run

```bash
.venv/bin/uvicorn app.main:app --reload       # http://127.0.0.1:8000
curl localhost:8000/health                    # storage: postgres|memory, MCP tool counts
```

With Docker:

```bash
docker build -t travel-planner .
docker run --rm -p 8000:8000 --env-file .env travel-planner
```

## Develop

```bash
.venv/bin/pytest -q
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

## Layout

```
app/
  main.py              FastAPI app
  config.py            settings (pydantic-settings)
  llm.py               chat models per role + rate-limit gate (semaphore, retry-after retries)
  schemas.py           Pydantic contracts for LLM output (guardrail, plan, AgentResult, budget)
  checkpointer.py      LangGraph checkpointer (Postgres pool, or in-memory fallback)
  observability.py     logging + per-node LLM token logging
  api/routes.py        HTTP endpoints
  graph/               state, builder, nodes/ (guardrail -> supervisor -Send-> specialists -> ...)
  mcp/client.py        one persistent MCP session per server, opened at startup
  mcp/interceptors.py  caps the size of every MCP tool result
  mcp/servers/         custom weather MCP server (WeatherAPI.com)
templates/, static/    web UI
tests/
```
