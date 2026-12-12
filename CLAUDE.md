# Project context for Claude Code

## What this is
**Sahayatri** ("Your multi-agent travel companion"): a multi-agent travel-planning system built with
LangGraph + MCP + FastAPI. Brand strings live in app/config.py (APP_NAME, APP_TAGLINE, SERVICE_ID) and in
templates/index.html.
It started from an open-source demo (entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL)
and is being redesigned ("Tier 1 rework") into a properly agentic, async, typed system.
Keep one honest credit line to the original in the README. Work happens on the `rework` branch.

Target graph: guardrail -> intake -> clarify -> ask_user (interrupt) -> supervisor --Send-->
specialist(flight|hotel|weather|experiences, parallel) -> review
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
- **aviationstack free plan** (probed Dec 2026, one call each): works: `get_flight_status`, `flights_with_airline`,
  `flight_arrival_departure_schedule`. Restricted (`function_access_restricted`): historical, list_airports/airlines/
  routes/taxes, all random_*. `future_flights_arrival_departure_schedule` errors inside the server. The plan has a tiny
  quota (hit `rate_limit_reached` after ~15 calls), so the flight agent relies on web_search; fares never come from it.
- **Key leaks via httpx**: httpx logs every request URL at INFO and puts the URL in exception text. Any API whose key
  goes in the query string (WeatherAPI.com) must set the `httpx`/`httpcore` loggers to WARNING and build error
  messages without the URL.
- **Groq 429 under concurrency**: concurrent runs share the per-model 8k TPM bucket. The groq client retries 429s
  itself (max_retries=2), which shows up as ~60 s stalls before the error.
- **Node wrappers**: LangGraph passes `config` only if the node's signature declares it; a wrapper that uses
  functools.wraps exposes the wrapped signature instead (see `logged_node`).
- **Groq strict structured output**: `with_structured_output(..., method="json_schema", strict=True)` constrains
  decoding to the schema, but only on `openai/gpt-oss-20b` / `-120b` (ignored elsewhere). Strict needs every property
  in `required` and `additionalProperties: false`, so schema fields have no defaults (nullable instead);
  tests/test_guardrail_supervisor.py checks this. Class docstrings and Field descriptions are sent to the model.
- **Guardrail model eval (Dec 2026, 12 labelled prompts, real prompt)**: gpt-oss-20b 12/12 correct, ~0.6 s, ~500
  tokens/call. gpt-oss-safeguard-20b: 413s and 20 s retry stalls on tiny prompts (lower free-tier limit).
  qwen/qwen3.8-27b: 5/12 unparseable (no strict mode). allam-2-7b: no structured output support.
- **Graph state holds JSON-compatible values only** (`model_dump(mode="json")`): the checkpoint serializer allows
  arbitrary classes only in permissive mode (with a warning); LANGGRAPH_STRICT_MSGPACK=true restricts to safe types.
- **Groq admits a request by reserving prompt + max_tokens** against TPM (measured: max_tokens 4000 reserved ~1,500
  extra; the unused part is refunded). Oversized max_tokens cause 429s under parallel calls: keep per-role caps
  (app/llm.py ROLES) near measured peak output.
- **create_agent strategy, verified live**: bare schema -> ProviderStrategy -> Groq 400 "json mode cannot be combined
  with tool/function calling"; `ToolStrategy(AgentResult)` works.
- **gpt-oss tool calls sometimes fail with 400 `tool_use_failed`** (malformed call; seen: broken JSON in a long
  AgentResult facts list, on both 20b and 120b, ~2 in 4 probes). RateLimitGate retries it up to 2 times
  (`TOOL_USE_FAILED_RETRIES`); one retry was not enough under load.
- **ChatGroq max_retries=0 also disables retries of connection errors and 5xx**: RateLimitGate retries
  `APIConnectionError` / `InternalServerError` with backoff (a live network drop caused a 500 before this).
- **A thread that fails mid-run is stuck**: the interrupt was consumed, so /resume returns 409. Resuming from the last
  checkpoint (`ainvoke(None, config)`) is not exposed yet (Step 8).
- **Rate-limit gate** (app/llm.py): ChatGroq max_retries=0; GatedChatGroq wraps `_agenerate` (the path ainvoke,
  with_structured_output and create_agent all use) with a global semaphore + retry-after retries bounded by waiting
  time. Error *codes* (`provider_error_code`) are safe to log; error *messages* can contain the org ID.
- **create_agent tags its LLM calls with `lc_agent_name`** metadata: the token log shows `specialist:hotel_agent`.
- **MCP tool interceptors** (`load_mcp_tools(tool_interceptors=[...])`) receive `MCPToolCallRequest` and return a
  `CallToolResult`; ResultSizeCap compacts JSON and caps text (logs `tool_result server.tool chars=a->b`).
- **MCP interceptor order**: `tool_interceptors=[a, b]` -> `a` is the outermost layer (onion). The cache comes first,
  so it stores already-capped results. aviationstack returns API errors as normal text `{"ok": false, "error": ...}`
  (not `isError`), so the cache checks for that before storing.
- **Command routing + interrupt**: a node returning `Command(goto=...)` needs `destinations=(...)` in add_node for
  the diagram; on resume the interrupted node re-runs from the top, so nothing with side effects goes before
  `interrupt()`. Conditional edges can return `list[Send]`; the same `dispatch` function serves supervisor and review.
- **Token estimates**: the JSON schema (`response_format`) and tool definitions are sent outside the messages and
  can be most of a small prompt; `_estimate_tokens` counts them (from `invocation_params`).

## TODO
- **TODO: verify Docker build before deploy.** The image has never been built: check that `docker build` succeeds and
  that the aviationstack MCP server (installed with `uv tool install --python 3.13`) starts inside the container.

### Step 7b (clarifying questions + experiences)
Gap detection, question rules (kinds, required flags, suggestion validation, never an origin suggestion, max 6) and the
answer merge are code; the LLM only drafts wording, options and suggestions. The question call and interrupt() are in
separate nodes (clarify / ask_user) because the interrupted node re-runs on resume. The API validates answers against
the pending questions before resuming (422 keeps the run paused). A failed redo never replaces a usable result
(merge_results). Destination-mention review check runs only for city destinations (regions name their cities).
Measured: Rajasthan run ~2k tokens before the pause, ~22k after (4 specialists + review), 20b still over 8k/min.

### Steps 6-7 (review + HITL loop)
`tasks` in state is the single source of "specialists to run next" (supervisor first pass, review redo, revision).
Review is deterministic first; the LLM check (specialist model, ~550-1,250 input tokens) runs only when nothing needs a
redo and a round is left. Revision keeps untouched results; `merge_results` deletes on `DROP_RESULT` (None).
Known: with no start date, the weather agent forecasts from today and the itinerary presents those as trip dates.

### Rate limits: status after Steps 4-5
Done: model split (specialists on gpt-oss-20b), per-role max_tokens, ChatGroq max_retries=0 + own retry-after retries,
global semaphore (LLM_CONCURRENCY=2), tool-result cap, curated tools, compact AgentResults only in prompts.
Measured: itinerary prompt 8,280 (Groq-counted, 413) -> ~1,200 tokens; full Goa run 11-16 s parallel (24 s sequential).
Known limit: one full run uses ~9-11k tokens on gpt-oss-20b, above its 8k/min, so back-to-back requests wait on
429 retry-afters (28-69 s) but complete. Further options: third model bucket for one specialist, caching search
results, or Groq Dev tier.
