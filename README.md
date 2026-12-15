# Sahayatri

**Your multi-agent travel companion.** A multi-agent travel planner built with LangGraph, MCP and FastAPI.

> Work in progress: this project is being reworked step by step on the `rework` branch.
> A full README (architecture, design decisions) comes at the end of the rework.

Based on the open-source demo
[entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL](https://github.com/entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL).

## Setup

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) (`uvx` also launches the aviationstack MCP
server) and Node.js 22+ for the web app.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
cp .env.example .env   # then fill in your keys
cd frontend && npm install && npm run build   # web app -> frontend/dist (served by FastAPI)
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
.venv/bin/uvicorn app.main:app --reload       # http://127.0.0.1:8000 (API + built web app)
curl localhost:8000/health                    # storage: postgres|memory, MCP tool counts
```

Frontend development (hot reload): run the API as above, then

```bash
cd frontend && npm run dev                    # http://localhost:5173, proxies /api to :8000
SAHAYATRI_API=http://127.0.0.1:8001 npm run dev   # if the API runs on another port
```

| Endpoint | |
|---|---|
| `POST /api/travel` · `POST /api/travel/resume` | JSON: start a plan / answer the pending interrupt (clarification or approval) |
| `POST /api/travel/stream` · `POST /api/travel/resume/stream` | Same, as Server-Sent Events: node and specialist progress, review re-dispatches, pauses, then a `result` event |
| `GET /api/graph` | The compiled graph as Mermaid source |

With Docker (not yet updated for the React app: the image still expects the old templates/static folders):

```bash
docker build -t sahayatri .
docker run --rm -p 8000:8000 --env-file .env sahayatri
```

## Graph

```
guardrail -> intake -> clarify -> ask_user (interrupt: questions with suggested answers)
  -> supervisor --Send--> specialist (flight | hotel | weather | experiences, parallel) -> review
review --Send--> specialist   (redo failed / off-target results, MAX_REVIEW_ROUNDS)
review -> budget -> itinerary (structured ItineraryPlan, checked by code) -> human_approval (interrupt)
human_approval -> final                       (approved, or MAX_REVISIONS reached; rendered by code)
human_approval -> supervisor (revision mode)  (re-runs only what the feedback changes)
guardrail -> blocked                          (off-topic, harmful, prompt injection)
```

## Develop

```bash
.venv/bin/pytest -q
.venv/bin/ruff check . && .venv/bin/ruff format --check .
cd frontend && npm test && npm run lint       # Vitest + React Testing Library; ESLint + tsc
```

| npm script (in `frontend/`) | |
|---|---|
| `npm run dev` | Vite dev server with `/api` proxy |
| `npm run build` | Type-check, then build to `frontend/dist` |
| `npm test` | Vitest (jsdom) |
| `npm run lint` | ESLint + `tsc --noEmit` |

## Evaluate

A golden dataset (60 cases in `evals/golden/`: normal, edge, out-of-scope, adversarial) runs
through the real graph. Clarifying questions are answered from each case, then the draft is
approved. Deterministic checks cover behaviour, guardrail category, constraints, questions,
schema, budget arithmetic, traceability, required/forbidden text and leakage. An LLM judge
(`gemini-3.8-flash`, fallback qwen on Groq; never the generator's gpt-oss family) scores relevance,
correctness, helpfulness and claim-level faithfulness. Gemini 3.6+ ignores temperature, so its
consistency is measured rather than assumed; every report records the judge models, settings, rubric
hashes and date, and judge scores are only diffed between runs with the same judge setup.

```bash
make eval-smoke                 # 10 dev cases: the routine check
make eval SPLIT=test            # full run (resumable: make eval ARGS="--resume RUN_ID")
make eval-report RUN=<run_id>   # rebuild a report
make eval-calibrate RUN=<run_id>   # sample 20 outputs to score by hand, then eval-calibrate-report
make judge-models               # Gemini models GOOGLE_API_KEY can use
make eval SPLIT=test ARGS="--judge-repeats 3"   # median of 3 judgements per metric
.venv/bin/python -m evals.calibrate consistency <run_id>   # re-judge 5 cases x3: agreement
```

Tool responses are recorded per case to `evals/cassettes/` on the first run and replayed later
(`--live` re-records, `--offline` replays with no MCP servers). Reports go to `evals/reports/`.
Thresholds live in `evals/config.toml`, and a broken one exits non-zero.

### Secrets

`make hooks` enables a pre-commit hook (`.githooks/pre-commit`) that scans staged changes for API-key
patterns and for the values configured in `.env`, and refuses a staged `.env`. `make secret-scan` checks the
whole repo plus eval artifacts (runs, cassettes, reports); every eval report runs the same scan over its run
folder. Findings name the file, line and kind of secret, never the value.

## Layout

```
app/
  main.py              FastAPI app
  config.py            settings (pydantic-settings)
  llm.py               chat models per role + rate-limit gate (semaphore, retry-after retries)
  schemas.py           Pydantic contracts for LLM output (guardrail, plan, AgentResult, budget, ItineraryPlan)
  render.py            Markdown for the draft / final plan, rendered from the ItineraryPlan
  checkpointer.py      LangGraph checkpointer (Postgres pool, or in-memory fallback)
  observability.py     logging + per-node LLM token logging
  api/routes.py        HTTP endpoints (JSON + SSE)
  api/events.py        graph progress events from LangGraph's "tasks" stream mode
  graph/               state, builder, nodes/ (see the graph below)
  mcp/client.py        one persistent MCP session per server, opened at startup
  mcp/interceptors.py  tool-result cache (TTL) + size cap for every MCP tool result
  mcp/servers/         custom weather MCP server (WeatherAPI.com)
frontend/              React + Vite + TypeScript web app (CSS modules, lucide-react, self-hosted fonts)
  src/hooks/useTravelStream.ts   useReducer + fetch/ReadableStream reader for the SSE endpoints
  src/components/      Hero, TripCard, Clarify, Crew, Results, Approval, UnderTheHood
evals/                 golden dataset, runner, checks, LLM judge, reports, calibration
tests/
```
