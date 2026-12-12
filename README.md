# Sahayatri

**Your multi-agent travel companion.** A multi-agent travel planner built with LangGraph, MCP and FastAPI.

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
| `TOOL_CACHE_TTL_SECONDS` | no | In-memory cache of tool results (default 1800; 0 disables) |
| `REVIEW_LLM_ENABLED` | no | Cheap LLM check in the review step (default true) |
| `EXPERIENCES_MODEL` | no | Model for the experiences agent (default `openai/gpt-oss-120b`, a separate rate-limit bucket) |
| `HOME_COUNTRY` | no | Hint for suggested destinations/currency in clarifying questions (default India) |
| `MAX_REVIEW_ROUNDS`, `MAX_REVISIONS` | no | Review re-dispatch rounds (default 1); human revision loops (default 2) |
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
docker build -t sahayatri .
docker run --rm -p 8000:8000 --env-file .env sahayatri
```

## Graph

```
guardrail -> intake -> clarify -> ask_user (interrupt: questions with suggested answers)
  -> supervisor --Send--> specialist (flight | hotel | weather | experiences, parallel) -> review
review --Send--> specialist   (redo failed / off-target results, MAX_REVIEW_ROUNDS)
review -> budget -> itinerary -> human_approval (interrupt)
human_approval -> final                       (approved, or MAX_REVISIONS reached)
human_approval -> supervisor (revision mode)  (re-runs only what the feedback changes)
guardrail -> blocked                          (off-topic, harmful, prompt injection)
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
  graph/               state, builder, nodes/ (see the graph below)
  mcp/client.py        one persistent MCP session per server, opened at startup
  mcp/interceptors.py  tool-result cache (TTL) + size cap for every MCP tool result
  mcp/servers/         custom weather MCP server (WeatherAPI.com)
templates/, static/    web UI
tests/
```
