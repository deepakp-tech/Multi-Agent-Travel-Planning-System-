# Architecture

This page goes deeper than the [README](../README.md): every node of the graph, what each one
is allowed to decide, and the design choices behind it. Node and agent names match the code.

## Graph nodes

Built in [`app/graph/builder.py`](../app/graph/builder.py) and compiled once at startup.

| Node | Model role | What it does | Decides with code | Decides with the LLM |
|---|---|---|---|---|
| `guardrail` | guardrail | Classifies the request: `travel`, `off_topic`, `harmful`, `prompt_injection` | Empty input, length limit (1,000 chars) before any LLM call; fail closed on errors | The category (strict JSON schema) |
| `blocked` | none | Returns a fixed message for the category | Everything | – |
| `intake` | supervisor | Extracts `TripConstraints` (origin, destination, dates, travellers, budget and its scope, interests, …) | Place names title-cased; validators on every field | The extraction |
| `clarify` | clarifier | Finds missing or ambiguous details | Which fields are missing, question kinds, required flags, at most 6 questions, suggestion validation | Question wording, options and suggestions |
| `ask_user` | none | Pauses the run with `interrupt("clarification")` | Answers are validated by the API before resuming | – |
| `supervisor` | supervisor | Chooses which specialists to run, with an instruction each; in revision mode, only what the feedback changes | Writes `tasks`, the single list of "what runs next" | The task list |
| `specialist` | specialist / experiences | One generic node; each `Send` payload says which agent it is | Tool curation per agent, at most 2 tool calls, untraceable facts dropped | Tool calls and the `AgentResult` |
| `review` | specialist | Re-dispatches failed or off-target results | Missing/failed result, destination not mentioned, critical gaps (no price with a budget, no temperature) | Optional cheap check for wrong place/dates/travellers |
| `budget_agent` | writer | Budget lines with a category and basis (`from_tool` / `estimate`) | Totals, per-category sums, limit (per person × travellers), fits / over_by; cited fact IDs verified | The lines |
| `itinerary_agent` | itinerary | A strict `ItineraryPlan`: stops, legs, days, items | Unknown source IDs cleared, days renumbered, dates from the start date, night/day mismatches flagged, over-budget sentence added if missing | The plan |
| `human_approval` | none | Pauses the run with `interrupt("approval")` | Approve → `final_agent`; changes → `supervisor` (at most `MAX_REVISIONS`) | – |
| `final_agent` | none | Renders the approved plan as Markdown | Everything (no LLM call) | – |

## Models and rate limits

| Role | Default model | Max output tokens |
|---|---|---|
| guardrail | `openai/gpt-oss-20b` | 250 |
| specialist (flight, hotel, weather, review) | `openai/gpt-oss-20b` | 900 |
| supervisor (intake, supervisor) | `openai/gpt-oss-120b` | 1,000 |
| clarifier | `openai/gpt-oss-120b` | 1,600 |
| writer (budget) | `openai/gpt-oss-120b` | 1,200 |
| itinerary | `openai/gpt-oss-120b` | 3,000 |
| experiences agent | `openai/gpt-oss-120b` | 900 |

Source: [`app/llm.py`](../app/llm.py) (`ROLES`) and [`app/config.py`](../app/config.py).

- **Two models, two rate-limit buckets.** Groq's free tier limits tokens per minute per model,
  so roles are split across two models. The experiences agent runs on the larger model, which
  is otherwise idle during the specialist phase.
- **Output caps near measured peaks.** Groq reserves `prompt + max_tokens` against the
  per-minute budget when it admits a request, so oversized caps cause 429s under parallel calls.
- **One gate for every call.** `RateLimitGate` wraps every model call: a global semaphore
  (`LLM_CONCURRENCY`, default 2), retries that honour `retry-after` with a cap on total waiting,
  and bounded retries for malformed tool calls / schema output and connection errors.
  The Groq client's own retries are off so waits are not doubled.

## MCP tools

One persistent session per server, opened in the FastAPI lifespan
([`app/mcp/client.py`](../app/mcp/client.py)). A server that fails to start is logged and
skipped: its agent runs without tools and says so.

| Server | Transport | Tools used | Used by |
|---|---|---|---|
| Tavily | streamable HTTP | `tavily_search`, wrapped as a one-argument `web_search` | flight, hotel, experiences |
| aviationstack | stdio (`uvx aviationstack-mcp`) | `flight_arrival_departure_schedule`, `get_flight_status` | flight |
| weather (this repo) | stdio, FastMCP | `get_current_weather`, `get_forecast` (WeatherAPI.com) | weather |

Every tool result passes two interceptors: a TTL cache (successful results only, 30 min by
default) and a size cap (JSON compacted, text capped at 2,000 characters).

## Design decisions

| Decision | Why |
|---|---|
| Parallel specialists with `Send` and a `merge_results` reducer | Each branch writes only its own key, so parallel results never overwrite each other; review runs once after all branches finish |
| `tasks` in state is the only "what runs next" list | First pass, review redo and human revision all use the same `dispatch` function |
| Interrupts in their own nodes (`ask_user`, `human_approval`) | A node re-runs from the top on resume, so nothing with a cost or side effect sits before `interrupt()` |
| Guardrail fails closed; review fails open | The guardrail is a security control; review is a quality check |
| Fixed user-facing block messages | The model's own reason is written while reading a possibly hostile request |
| Strict structured output (`json_schema`, `strict=True`) | Decoding is constrained to the schema; every field is required and nullable instead of defaulted |
| `ToolStrategy` for agents with tools | Groq rejects JSON mode combined with tool calling |
| Facts must be traceable | A fact whose source is not in this run's tool output is dropped in code |
| Budget numbers computed in code | The LLM writes lines; totals, limit, fits and over-by come from code |
| Graph state holds JSON-compatible values only | Safe checkpoint serialization (Postgres or memory) |
| Postgres checkpointer with in-memory fallback | Paused runs survive restarts when a database is configured; the app still starts without one |
| Progress over SSE from LangGraph's `tasks` stream mode | Only node names, counts, statuses and timings are sent, never raw node output or errors |
