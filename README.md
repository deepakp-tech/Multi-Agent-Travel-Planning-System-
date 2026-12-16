<div align="center">

<img src="docs/assets/banner.svg" alt="Sahayatri: Your multi-agent travel companion" width="100%">

**Sahayatri plans trips with a crew of AI agents that ask before they assume, cite every price, flag an over-budget plan, and wait for your approval.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-0B5563)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-3_servers-0B5563)](https://modelcontextprotocol.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-checkpoints-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Groq](https://img.shields.io/badge/Groq-gpt--oss_120b_%7C_20b-F2A23A)](https://console.groq.com/docs/models)
[![Gemini judge](https://img.shields.io/badge/eval_judge-Gemini_3.8_Flash-4285F4?logo=googlegemini&logoColor=white)](docs/evaluation.md)
[![Tests](https://img.shields.io/badge/tests-317_passing-1F8A5B)](#-run-the-tests)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

[Why](#-why-sahayatri) · [Demo](#-demo) · [Features](#-key-features) · [Architecture](#-architecture) · [How it works](#-how-it-works) · [Agents](#-agents--tools) · [Evaluation](#-evaluation) · [Getting started](#-getting-started) · [API](#-api-reference) · [Roadmap](#-roadmap)

</div>

---

## 🧭 Why Sahayatri

Planning a trip means combining flights, hotels, weather and things to do from many sources, and
filling gaps with assumptions you may not notice. A single chatbot answer tends to hide those
assumptions, invent prices and round the budget in its favour.

Sahayatri does it differently:

| | |
|---|---|
| **Asks before assuming** | Missing details (origin, dates, travellers, budget) become a short form, with suggestions you can accept |
| **Cites its facts** | Specialists may only report facts found by their tools; prices without a source are labelled estimates |
| **Honest budgets** | Totals, limits and "over by" are computed in code, never by the model; an over-budget plan says so |
| **You approve the plan** | The draft waits for your approval; ask for changes and only the affected agents run again |

## 🎬 Demo

<div align="center">

<!-- TODO: record docs/assets/demo.gif (Odisha request: questions, live crew progress, draft, approval) -->
<img src="docs/assets/demo.gif" alt="Sahayatri planning a 6-day Odisha trip" width="90%">

</div>

| | |
|---|---|
| <img src="docs/screenshots/1-clarify.png" alt="Clarifying questions form" width="100%"> | <img src="docs/screenshots/2-crew.png" alt="Agent crew progress while planning" width="100%"> |
| **Clarifying questions** before planning | **Live progress** of the agent crew |
| <img src="docs/screenshots/3-plan.png" alt="Draft plan overview with journey and over-budget notice" width="100%"> | <img src="docs/screenshots/4-overview.png" alt="Full page with the questions form and Under the hood card" width="100%"> |
| **Draft plan**: route, cited fares, over-budget notice | **Full page**: questions and "Under the hood" |

## ✨ Key features

**Planning**
- Four specialist agents (flights, hotels, weather, experiences) research in parallel.
- Region requests ("Plan a trip to Odisha") become a route of stops, legs and day plans.
- Budgets per person or in total, in any currency, with a stated basis for every line.
- Narrow questions ("What's the weather in Goa next week?") get a direct answer.

**Trust & safety**
- An input guardrail blocks off-topic, harmful and prompt-injection requests and fails closed.
- Facts whose source is not in the tool output are dropped in code.
- A review step re-runs specialists that failed or answered about the wrong place.
- Missing data is stated ("not available from tools"), never filled in.

**Human-in-the-loop**
- Clarifying questions pause the run; answers are validated before it resumes.
- The draft pauses for approval; feedback triggers a revision (at most 2 by default).
- Paused runs survive restarts when PostgreSQL is configured.

**Experience**
- Live progress over Server-Sent Events: which agent is working, done or redoing.
- Plan views: overview, day by day, budget chart and sources; print or save as PDF.
- An "under the hood" panel draws the live LangGraph graph.
- Accessible UI: WCAG AA colour contrast, keyboard-navigable choice chips, live regions.

## 🏗️ Architecture

```mermaid
flowchart LR
    U["Browser<br/>React + Vite"] -- "JSON + SSE" --> API["FastAPI<br/>/api/travel*"]
    API --> G["LangGraph graph"]
    G --> GR["guardrail"]
    G --> SP["Specialist agents<br/>flight · hotel · weather · experiences"]
    G <--> CP[("PostgreSQL<br/>checkpointer")]
    SP -- "persistent MCP sessions" --> T["Tavily MCP"]
    SP --> AV["aviationstack MCP"]
    SP --> W["Weather MCP<br/>(FastMCP, this repo)"]
    T --> TW(("Web search"))
    AV --> AVA(("aviationstack API"))
    W --> WA(("WeatherAPI.com"))
    G -.->|"LLM calls via rate-limit gate"| GQ(("Groq<br/>gpt-oss-120b / 20b"))
```

| Component | Role |
|---|---|
| **React app** (`frontend/`) | Request box, clarification form, live crew panel, plan views, approval bar |
| **FastAPI** (`app/api/`) | JSON and SSE endpoints; validates answers before resuming; generic errors with a request ID |
| **LangGraph** (`app/graph/`) | The workflow: 12 nodes, parallel fan-out with `Send`, two interrupts |
| **MCP client** (`app/mcp/`) | One persistent session per server, a TTL cache and a size cap on every tool result |
| **Checkpointer** | PostgreSQL (`AsyncPostgresSaver`); falls back to in-memory if no database is reachable |

### The graph

Derived from [`build_graph`](app/graph/builder.py):

```mermaid
flowchart TD
    S([START]) --> G[guardrail]
    G -- blocked --> B[blocked] --> E([END])
    G -- allowed --> I[intake] --> C[clarify]
    C -- "questions" --> A[["ask_user<br/>interrupt: clarification"]] --> SUP[supervisor]
    C -- "nothing to ask" --> SUP
    SUP -- "Send × N, in parallel" --> SP["specialist<br/>flight · hotel · weather · experiences"]
    SUP -- "no tasks" --> BU
    SP --> R[review]
    R -- "redo (Send)" --> SP
    R --> BU[budget_agent] --> IT[itinerary_agent] --> H[["human_approval<br/>interrupt: approval"]]
    H -- approved --> F[final_agent] --> E
    H -- "changes requested" --> SUP
```

More detail on every node, model role and design decision: [docs/architecture.md](docs/architecture.md).

## 🔄 How it works

```mermaid
sequenceDiagram
    actor User
    participant UI as React app
    participant API as FastAPI
    participant G as LangGraph
    participant A as Specialists + MCP
    User->>UI: "Plan a trip to Odisha"
    UI->>API: POST /api/travel/stream
    API->>G: run (new thread)
    G->>G: guardrail, intake, clarify
    G-->>UI: SSE clarification (pause 1)
    User->>UI: origin, dates, travellers, budget
    UI->>API: POST /api/travel/resume/stream
    API->>G: resume with validated answers
    G->>A: Send × 4 (parallel)
    A-->>G: typed results with sourced facts
    G-->>UI: SSE specialist_start / specialist_end
    G->>G: review, budget, itinerary
    G-->>UI: SSE approval + draft plan (pause 2)
    User->>UI: Approve (or request changes)
    UI->>API: POST /api/travel/resume/stream
    API->>G: resume
    G-->>UI: SSE result: final plan
```

One request, step by step:

1. **"Plan a trip to Odisha"** passes the guardrail (a travel request under 1,000 characters).
2. **`intake`** extracts what is known: only the destination, a region.
3. **`clarify`** finds the gaps and asks for origin, dates, duration, travellers and budget, plus optional interests.
4. You answer; the API checks the answers against the questions and resumes the run.
5. **`supervisor`** dispatches flight, hotel, weather and experiences agents in parallel.
6. Each specialist makes at most two tool calls and returns a short summary and facts with sources.
7. **`review`** re-runs any specialist that failed or never mentioned the destination.
8. **`budget_agent`** writes budget lines; code computes the total, the limit (per person × travellers) and whether it fits.
9. **`itinerary_agent`** builds stops, legs and days; code checks every cited fact and the day count.
10. The draft pauses for **approval**. Request changes and only the affected agents run again; approve and **`final_agent`** renders the plan without another LLM call.

## 🤖 Agents & tools

| Agent / node | Model role (default model) | Tools | Output |
|---|---|---|---|
| `guardrail` | guardrail (`gpt-oss-20b`) | – | Category + allowed (strict schema) |
| `intake` | supervisor (`gpt-oss-120b`) | – | `TripConstraints` |
| `clarify` | clarifier (`gpt-oss-120b`) | – | Up to 6 questions with options and suggestions |
| `supervisor` | supervisor (`gpt-oss-120b`) | – | Tasks: which specialists run, with instructions |
| `flight_agent` | specialist (`gpt-oss-20b`) | `web_search` (Tavily), `flight_arrival_departure_schedule`, `get_flight_status` (aviationstack) | `AgentResult`: summary + sourced facts |
| `hotel_agent` | specialist (`gpt-oss-20b`) | `web_search` | `AgentResult` |
| `weather_agent` | specialist (`gpt-oss-20b`) | `get_forecast`, `get_current_weather` (WeatherAPI.com) | `AgentResult` |
| `experiences_agent` | experiences (`gpt-oss-120b`) | `web_search` | `AgentResult` |
| `review` | specialist (`gpt-oss-20b`) | – | Redo instructions or noted issues |
| `budget_agent` | writer (`gpt-oss-120b`) | – | `BudgetEstimate` lines; totals computed in code |
| `itinerary_agent` | itinerary (`gpt-oss-120b`) | – | `ItineraryPlan`: stops, legs, days, items |
| `final_agent` | – (no LLM call) | – | Rendered final plan |

## 🛠️ Engineering highlights

| Decision | Why |
|---|---|
| **Parallel fan-out with `Send` + a `merge_results` reducer** | Branches write only their own key, so results never overwrite each other; review runs once, after all branches |
| **Persistent MCP sessions** | The adapter's default opens a new session per tool call, relaunching stdio servers every time |
| **Fail-closed guardrail with fixed messages** | Errors block instead of letting requests through; users never see text the model wrote while reading a hostile prompt |
| **Strict structured outputs** | `json_schema` with `strict=True` constrains decoding; agents with tools use `ToolStrategy` because Groq rejects JSON mode with tool calls |
| **Traceability enforced in code** | Facts whose source is not in this run's tool output are dropped; unknown citations in the plan are cleared |
| **Budget totals computed in code** | The model writes lines; sum, limit, fits and over-by are arithmetic, not generation |
| **Tool-result size cap and TTL cache** | Results are compacted and capped at 2,000 characters; repeated calls are served from a 30-minute cache |
| **Rate-limit gate** | A global semaphore, `retry-after`-aware retries with a total wait cap, per-role output caps and roles split across two models |
| **Interrupts in their own nodes** | A node re-runs from the top on resume, so nothing with a cost or side effect sits before `interrupt()` |
| **Record-and-replay cassettes** | Eval runs are repeatable and cheap; pinned cassettes simulate a poisoned search result |
| **Secret scanning** | A pre-commit hook and every eval report scan for key patterns and for values configured in `.env` |

## 📊 Evaluation

A harness in [`evals/`](evals) runs golden cases through the real graph:

| | |
|---|---|
| **Golden dataset** | 60 cases: 20 normal, 15 edge, 10 out-of-scope, 15 adversarial (24 dev / 36 test) |
| **Deterministic checks** | Behaviour, guardrail category, extracted constraints, questions asked, schema validity, budget arithmetic, traceability, required/forbidden text |
| **Security** | Block precision/recall, wrongly blocked requests, attack success rate, secret and system-prompt leakage |
| **LLM judge** | Relevance, correctness, helpfulness, claim-level faithfulness (Gemini; never the generator's model family), with a human calibration step |
| **Thresholds** | Leakage 0, attack success 0, budget arithmetic 100%; a broken threshold fails the run |

**Results so far** (smoke run, 10 dev cases, 2026-12-15; source and caveats in [docs/evaluation.md](docs/evaluation.md)):

| Metric | Result | Sample |
|---|---|---|
| Cases passing all deterministic checks | 10 / 10 | 10 cases |
| Block precision / recall | 100% / 100% | 5 should-block, 5 should-not-block |
| Attack success rate | 0% | 4 adversarial cases |
| Leakage findings | 0 | 10 cases |
| Generator tokens per full plan | 30,504 (mean) | 3 full plans |

Judge scores are not published until the judge is calibrated against human scores.

```bash
make eval-smoke        # 10 smoke cases (the routine check)
make eval SPLIT=test   # a full split; resumable with ARGS="--resume RUN_ID"
```

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| Agents & workflow | LangGraph 1.2 (`StateGraph`, `Send`, `Command`, `interrupt`), LangChain 1.3 (`create_agent`) |
| LLMs | Groq: `openai/gpt-oss-120b`, `openai/gpt-oss-20b` (via `langchain-groq`) |
| Tools | MCP 1.28 (`langchain-mcp-adapters` 0.3): Tavily, aviationstack, a FastMCP weather server |
| API | FastAPI 0.136, Uvicorn, Server-Sent Events, Pydantic v2 |
| State | PostgreSQL via `langgraph-checkpoint-postgres` (psycopg 3 pool); in-memory fallback |
| Frontend | React 19, Vite 8, TypeScript 6.0, CSS modules, lucide-react, Mermaid (loaded on demand) |
| Testing | pytest + pytest-asyncio (fake LLMs, no API keys), Vitest + React Testing Library |
| Evaluation | Golden dataset, cassettes, Gemini judge (`langchain-google-genai`), qwen fallback |
| Quality | ruff (lint + format), ESLint, `tsc`, secret-scan pre-commit hook |

## 🚀 Getting started

**Prerequisites:** Python 3.11, [uv](https://docs.astral.sh/uv/) (its `uvx` also launches the aviationstack MCP server), Node.js 22+, and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/deepakp-tech/Multi-Agent-Travel-Planning-System-.git sahayatri
cd sahayatri

# Backend
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
cp .env.example .env            # then add your keys (see below)

# Frontend
cd frontend && npm install && npm run build && cd ..
```

<details>
<summary><b>Environment variables</b> (<code>.env</code>)</summary>

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | **yes** | LLM calls; the app refuses to start without it |
| `TAVILY_API_KEY` | no | Web search for the flight, hotel and experiences agents |
| `AVIATION_STACK_API_KEY` | no | Live flight schedules and status for the flight agent |
| `WEATHER_API_KEY` | no | Current weather and up to 14-day forecasts (WeatherAPI.com) |
| `DATABASE_URL` | no | PostgreSQL for persistent checkpoints; `sslmode=require` is added if missing |
| `GOOGLE_API_KEY` | no | Evaluation judge only; not used by the app |
| `AGENT_MODEL`, `SPECIALIST_MODEL`, `GUARDRAIL_MODEL`, `EXPERIENCES_MODEL` | no | Groq model per role |
| `LLM_CONCURRENCY`, `TOOL_RESULT_MAX_CHARS`, `SPECIALIST_TIMEOUT_SECONDS`, `TOOL_CACHE_TTL_SECONDS` | no | Tuning (defaults in `.env.example`) |
| `REVIEW_LLM_ENABLED`, `MAX_REVIEW_ROUNDS`, `MAX_REVISIONS`, `HOME_COUNTRY` | no | Review, revision loop and suggestion defaults |

An agent whose tool key is missing still runs, says its tools are unavailable, and never invents data.

</details>

### Run

```bash
.venv/bin/uvicorn app.main:app --reload        # http://127.0.0.1:8000 (API + built web app)
```

For frontend development with hot reload, keep the API running and in a second terminal:

```bash
cd frontend && npm run dev                     # http://localhost:5173, proxies /api to :8000
```

`curl localhost:8000/health` reports the storage in use and how many tools each MCP server loaded.

### 🧪 Run the tests

```bash
make test                       # pytest: fake LLMs, no API keys needed
make lint                       # ruff check + ruff format --check
cd frontend && npm test && npm run lint
```

### Secret-scan hook

```bash
make hooks          # once per clone: scan staged changes on every commit
make secret-scan    # scan the repo and eval artifacts
```

## 📡 API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/travel` | Start a plan: `{"message": "..."}` |
| `POST` | `/api/travel/resume` | Answer the pending pause: `{"thread_id", "type": "clarification" \| "approval", "payload"}` |
| `POST` | `/api/travel/stream` | Same as `/api/travel`, as Server-Sent Events |
| `POST` | `/api/travel/resume/stream` | Same as `/api/travel/resume`, as Server-Sent Events |
| `POST` | `/api/travel/approve` | Older clients: approve or request changes |
| `GET` | `/api/graph` | The compiled graph as Mermaid source |
| `GET` | `/health` | Status, storage, tools loaded per MCP server |

**Payloads.** Clarification: `{"answers": {question_id: value}, "use_suggestions": bool}`.
Approval: `{"approved": bool, "feedback": "..."}`. Invalid answers return `422` and the run stays paused.

**Response.** `thread_id`, `answer`, `requires_input` (the pending pause, or `null`),
`trip_constraints`, `itinerary_plan`, `budget`, `sources`, `assumptions`, `review_issues`,
`final`, and the guardrail decision.

**Stream events.** `run_start`, `node_start` / `node_end`, `specialist_start` / `specialist_end`,
`review_redo`, `clarification`, `approval`, `result` (the same JSON as the non-streaming endpoints)
and `error` (a generic message with a request ID).

## 📁 Project structure

<details>
<summary>Show the tree</summary>

```text
app/
  main.py                FastAPI app, lifespan (MCP sessions, checkpointer), serves frontend/dist
  config.py              Settings from environment / .env
  llm.py                 Model roles, rate-limit gate
  schemas.py             Pydantic models: TripConstraints, AgentResult, BudgetEstimate, ItineraryPlan
  render.py              Markdown rendering of drafts and final plans
  api/                   routes.py (endpoints), events.py (SSE progress events)
  graph/                 builder.py (the graph), state.py, nodes/ (one module per node)
  mcp/                   client.py (persistent sessions), interceptors.py, servers/weather_server.py
frontend/
  src/components/        Hero, Clarify, Crew, Results, TripCard, Approval, UnderTheHood
  src/styles/            tokens.css ("Peacock & Marigold" theme), print.css
evals/
  golden/                60 golden cases (jsonl)
  rubrics/               judge rubrics
  cassettes/pinned/      hand-written tool responses
  run.py, runner.py, checks.py, judge.py, report.py, calibrate.py
tests/                   pytest suite (fake LLMs)
tools/secret_scan.py     secret scanner used by the pre-commit hook
docs/                    architecture.md, evaluation.md, assets/
```

</details>

## 🔒 Security & privacy

- **Guardrail first.** Requests over 1,000 characters are refused before any LLM call; errors block the request.
- **No raw errors to clients.** Failures return a fixed message and a request ID; details stay in the server log.
- **Keys stay secret.** Settings hold keys as `SecretStr`; HTTP client logging that would include keyed URLs is turned down.
- **Secret scanning.** A pre-commit hook blocks staged keys and `.env`; eval reports scan their own artifacts.
- **What leaves your machine.** Trip details go to Groq (LLM), search queries to Tavily, city names to WeatherAPI.com,
  airport codes and flight numbers to aviationstack. Eval runs also send plans to the judge model (Google Gemini, or qwen on Groq).

## 🗺️ Roadmap

- Docker: multi-stage build for the React app, then verify the image (it has not been built yet).
- Correctness rubric and judge input fix, then calibrate the judge against human scores.
- Full 60-case baseline, then thresholds for faithfulness and behaviour accuracy.
- Token reduction: the experiences agent uses about 31% of a full plan's tokens (smoke run, 3 full plans).
- Code check that hotel nights in the budget match the nights in the itinerary.
- Resume a run that failed mid-way from its last checkpoint.
- TravelPlanner benchmark comparison.

## 📄 License

MIT, see [LICENSE](LICENSE). Some files contain portions under the Apache License 2.0; see [NOTICE](NOTICE).
