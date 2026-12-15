import type {
  ClarificationRequest,
  Question,
  StreamEvent,
  TravelResult,
  UsageRow,
} from "../types";
import { crewLabel, rowFor, SPECIALIST_IDS, type CrewId } from "../utils/crew";

export type Phase = "idle" | "running" | "clarify" | "approval" | "final" | "blocked" | "error";
export type RowStatus = "waiting" | "running" | "done" | "partial" | "failed" | "paused" | "skipped";

export interface CrewRow {
  status: RowStatus;
  seconds?: number;
  facts?: number;
  redos: number;
}

export interface LogEntry {
  id: number;
  tone: "info" | "redo" | "pause" | "error";
  text: string;
}

export interface AppError {
  message: string;
  requestId?: string;
  fieldErrors?: Record<string, string>;
}

export interface AppState {
  phase: Phase;
  action: "plan" | "clarification" | "approval" | null; // the request in flight
  query: string;
  threadId: string | null;
  crew: Partial<Record<CrewId, CrewRow>>;
  log: LogEntry[];
  result: TravelResult | null;
  questions: Question[];
  error: AppError | null;
  usage: UsageRow[]; // summed over every request of this plan
}

export const initialState: AppState = {
  phase: "idle",
  action: null,
  query: "",
  threadId: null,
  crew: {},
  log: [],
  result: null,
  questions: [],
  error: null,
  usage: [],
};

export type Action =
  | { type: "start"; query: string }
  | { type: "resume"; kind: "clarification" | "approval" }
  | { type: "event"; event: StreamEvent }
  // `phase`: where to go back to (e.g. stay on the form after a 422); default "error".
  | { type: "failed"; error: AppError; phase?: Phase }
  | { type: "reset" };

let logId = 0;
function log(state: AppState, tone: LogEntry["tone"], text: string): LogEntry[] {
  return [...state.log, { id: ++logId, tone, text }].slice(-40);
}

function setRow(state: AppState, id: CrewId | null, patch: Partial<CrewRow>): AppState {
  if (!id) return state;
  const row = state.crew[id] ?? { status: "waiting", redos: 0 };
  return { ...state, crew: { ...state.crew, [id]: { ...row, ...patch } } };
}

function mergeUsage(previous: UsageRow[], next: UsageRow[]): UsageRow[] {
  const rows = new Map(previous.map((r) => [r.node, { ...r }]));
  for (const r of next) {
    const old = rows.get(r.node);
    rows.set(
      r.node,
      old
        ? {
            node: r.node,
            runs: old.runs + r.runs,
            seconds: Math.round((old.seconds + r.seconds) * 10) / 10,
            llm_calls: old.llm_calls + r.llm_calls,
            input_tokens: old.input_tokens + r.input_tokens,
            output_tokens: old.output_tokens + r.output_tokens,
          }
        : { ...r },
    );
  }
  return [...rows.values()];
}

function phaseFor(result: TravelResult): Phase {
  if (!result.guardrail.allowed) return "blocked";
  const kind = result.requires_input?.type;
  if (kind === "clarification") return "clarify";
  if (kind === "approval") return "approval";
  return "final";
}

function applyResult(state: AppState, result: TravelResult): AppState {
  const phase = phaseFor(result);
  let next: AppState = {
    ...state,
    phase,
    action: null,
    result,
    threadId: result.thread_id,
    usage: mergeUsage(state.usage, result.usage ?? []),
    questions:
      phase === "clarify" ? (result.requires_input as ClarificationRequest).questions : [],
    error: null,
  };
  // Specialists the supervisor did not pick are shown as skipped, not "waiting".
  if (result.selected_agents?.length || phase === "approval" || phase === "final") {
    for (const id of SPECIALIST_IDS) {
      if (!result.selected_agents.includes(id) && !next.crew[id]) {
        next = setRow(next, id, { status: "skipped" });
      }
    }
  }
  return next;
}

function applyEvent(state: AppState, event: StreamEvent): AppState {
  switch (event.event) {
    case "run_start":
      return { ...state, threadId: event.thread_id };
    case "node_start":
      return setRow(state, rowFor(event.node), { status: "running" });
    case "node_end": {
      const status: RowStatus = event.status === "paused" ? "paused" : event.status;
      return setRow(state, rowFor(event.node), { status, seconds: event.seconds });
    }
    case "specialist_start": {
      const id = rowFor(event.agent);
      const row = id ? state.crew[id] : undefined;
      return setRow(state, id, {
        status: "running",
        redos: (row?.redos ?? 0) + (event.redo ? 1 : 0),
      });
    }
    case "specialist_end": {
      const status: RowStatus = event.status === "ok" ? "done" : event.status;
      const next = setRow(state, rowFor(event.agent), {
        status,
        seconds: event.seconds,
        facts: event.facts,
      });
      if (event.status === "failed") {
        return { ...next, log: log(next, "error", `${crewLabel(event.agent)} found nothing usable.`) };
      }
      return next;
    }
    case "review_redo":
      return {
        ...state,
        log: log(
          state,
          "redo",
          `Review sent ${event.agents.map(crewLabel).join(", ")} back for another try (round ${event.round}).`,
        ),
      };
    case "clarification":
      return { ...state, log: log(state, "pause", `Paused: ${event.questions} quick questions for you.`) };
    case "approval":
      return {
        ...state,
        log: log(
          state,
          "pause",
          event.revision ? `Revision ${event.revision} ready for your review.` : "Paused: your draft is ready for review.",
        ),
      };
    case "result":
      return applyResult(state, event.result);
    case "error":
      return {
        ...state,
        phase: "error",
        action: null,
        error: { message: event.error, requestId: event.request_id },
        log: log(state, "error", event.error),
      };
  }
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "start":
      return { ...initialState, phase: "running", action: "plan", query: action.query };
    case "resume": {
      let crew = state.crew;
      if (action.kind === "approval") {
        // A revision re-runs some specialists: their rows restart; others keep results.
        crew = { ...crew, human_approval: { status: "running", redos: 0 } };
      }
      return { ...state, phase: "running", action: action.kind, crew, error: null };
    }
    case "event":
      return applyEvent(state, action.event);
    case "failed":
      return {
        ...state,
        phase: action.phase ?? "error",
        action: null,
        error: action.error,
      };
    case "reset":
      return initialState;
  }
}

