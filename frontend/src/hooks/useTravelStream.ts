import { useCallback, useEffect, useReducer, useRef } from "react";
import { initialState, reducer, type AppError, type Phase } from "../state/reducer";
import type { ApprovalPayload, ClarificationPayload, StreamEvent } from "../types";
import { readEventStream } from "../utils/sse";

type Outcome = { ok: true } | { ok: false; status: number; error: AppError };

/** POST to an SSE endpoint and feed its events to onEvent until the stream ends.
 *  Errors the server reports before streaming (400/409/422/5xx) come back as JSON. */
export async function postStream(
  url: string,
  body: unknown,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<Outcome> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch {
    if (signal?.aborted) return { ok: true };
    return { ok: false, status: 0, error: { message: "Can't reach Sahayatri. Check your connection." } };
  }
  const type = response.headers.get("content-type") ?? "";
  if (!response.ok || !type.includes("text/event-stream") || !response.body) {
    let data: { error?: string; request_id?: string; field_errors?: Record<string, string> } = {};
    try {
      data = await response.json();
    } catch {
      /* not JSON: keep the generic message */
    }
    return {
      ok: false,
      status: response.status,
      error: {
        message: data.error ?? `Something went wrong (HTTP ${response.status}).`,
        requestId: data.request_id,
        fieldErrors: data.field_errors,
      },
    };
  }
  let finished = false;
  try {
    await readEventStream(response.body, (event) => {
      if (event.event === "result" || event.event === "error") finished = true;
      onEvent(event);
    });
  } catch {
    if (signal?.aborted) return { ok: true };
  }
  if (!finished) {
    return { ok: false, status: 0, error: { message: "The connection was lost before the plan finished." } };
  }
  return { ok: true };
}

export function useTravelStream() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const controller = useRef<AbortController | null>(null);
  const threadId = useRef<string | null>(null);
  useEffect(() => {
    threadId.current = state.threadId;
  }, [state.threadId]);

  useEffect(() => () => controller.current?.abort(), []);

  const send = useCallback(async (url: string, body: unknown, phaseOnReject: Phase) => {
    controller.current?.abort();
    const ac = new AbortController();
    controller.current = ac;
    const outcome = await postStream(url, body, (event) => dispatch({ type: "event", event }), ac.signal);
    if (!outcome.ok) {
      // A rejected answer (4xx) leaves the run paused where it was: go back to that step.
      const rejected = outcome.status >= 400 && outcome.status < 500;
      dispatch({ type: "failed", error: outcome.error, phase: rejected ? phaseOnReject : "error" });
    }
  }, []);

  const start = useCallback(
    (message: string) => {
      dispatch({ type: "start", query: message });
      return send("/api/travel/stream", { message }, "idle");
    },
    [send],
  );

  const answerQuestions = useCallback(
    (payload: ClarificationPayload) => {
      dispatch({ type: "resume", kind: "clarification" });
      const body = { thread_id: threadId.current, type: "clarification", payload };
      return send("/api/travel/resume/stream", body, "clarify");
    },
    [send],
  );

  const review = useCallback(
    (payload: ApprovalPayload) => {
      dispatch({ type: "resume", kind: "approval" });
      const body = { thread_id: threadId.current, type: "approval", payload };
      return send("/api/travel/resume/stream", body, "approval");
    },
    [send],
  );

  const reset = useCallback(() => {
    controller.current?.abort();
    dispatch({ type: "reset" });
  }, []);

  return { state, start, answerQuestions, review, reset };
}
