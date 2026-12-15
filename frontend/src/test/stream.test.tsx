import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useTravelStream } from "../hooks/useTravelStream";
import type { StreamEvent } from "../types";
import { createSSEParser } from "../utils/sse";
import { result } from "./fixtures";

const frame = (e: StreamEvent) => `event: ${e.event}\ndata: ${JSON.stringify(e)}\n\n`;

/** A fetch Response whose body arrives in awkward pieces (split frames and a split ₹). */
function streamResponse(events: StreamEvent[]): Response {
  const bytes = new TextEncoder().encode(events.map(frame).join(""));
  const cuts = [7, 40, 41, 42, 120, bytes.indexOf(0xe2) + 1, bytes.length];
  return new Response(
    new ReadableStream({
      start(controller) {
        let from = 0;
        for (const to of cuts.filter((c, i, all) => c > 0 && all.indexOf(c) === i).sort((a, b) => a - b)) {
          controller.enqueue(bytes.slice(from, to));
          from = to;
        }
        if (from < bytes.length) controller.enqueue(bytes.slice(from));
        controller.close();
      },
    }),
    { status: 200, headers: { "Content-Type": "text/event-stream" } },
  );
}

const RUN: StreamEvent[] = [
  { event: "run_start", thread_id: "user_abc" },
  { event: "node_start", node: "guardrail" },
  { event: "node_end", node: "guardrail", seconds: 0.6, status: "done" },
  { event: "specialist_start", agent: "hotel_agent", redo: false },
  { event: "specialist_end", agent: "hotel_agent", seconds: 4.2, status: "failed", facts: 0 },
  { event: "review_redo", agents: ["hotel_agent"], round: 1 },
  { event: "specialist_start", agent: "hotel_agent", redo: true },
  { event: "specialist_end", agent: "hotel_agent", seconds: 3.1, status: "ok", facts: 4 },
  { event: "node_start", node: "human_approval" },
  { event: "node_end", node: "human_approval", seconds: 0, status: "paused" },
  { event: "approval", revision: 0 },
  { event: "result", result: result() },
];

afterEach(() => vi.unstubAllGlobals());

describe("SSE parser", () => {
  it("handles frames split across chunks", () => {
    const seen: StreamEvent[] = [];
    const parser = createSSEParser((e) => seen.push(e));
    const text = RUN.slice(0, 3).map(frame).join("");
    for (let i = 0; i < text.length; i += 5) parser.feed(text.slice(i, i + 5));
    expect(seen.map((e) => e.event)).toEqual(["run_start", "node_start", "node_end"]);
  });
});

describe("useTravelStream", () => {
  it("drives the crew panel and ends paused for approval", async () => {
    const fetchMock = vi.fn(async () => streamResponse(RUN));
    vi.stubGlobal("fetch", fetchMock);
    const { result: hook } = renderHook(() => useTravelStream());

    await act(() => hook.current.start("Odisha temples"));

    const state = hook.current.state;
    expect(fetchMock).toHaveBeenCalledWith("/api/travel/stream", expect.objectContaining({ method: "POST" }));
    expect(state.phase).toBe("approval");
    expect(state.threadId).toBe("user_abc");
    expect(state.crew.guardrail).toMatchObject({ status: "done", seconds: 0.6 });
    expect(state.crew.hotel_agent).toMatchObject({ status: "done", facts: 4, redos: 1 });
    expect(state.crew.human_approval?.status).toBe("paused");
    expect(state.crew.weather_agent?.status).toBe("skipped"); // not selected
    expect(state.log.map((l) => l.text)).toContain("Review sent Stays back for another try (round 1).");
    expect(state.usage[0]).toMatchObject({ node: "guardrail", input_tokens: 330 });
  });

  it("a rejected answer (422) returns to the form with field errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          streamResponse([
            { event: "run_start", thread_id: "user_abc" },
            { event: "clarification", questions: 2 },
            { event: "result", result: result({ requires_input: { type: "clarification", questions: [] } }) },
          ]),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ success: false, error: "Please check the highlighted answers.", field_errors: { budget: "Enter a budget above zero." } }), {
            status: 422,
            headers: { "Content-Type": "application/json" },
          }),
        ),
    );
    const { result: hook } = renderHook(() => useTravelStream());
    await act(() => hook.current.start("Odisha"));
    expect(hook.current.state.phase).toBe("clarify");

    await act(() => hook.current.answerQuestions({ answers: { budget: { amount: 0 } }, use_suggestions: false }));
    await waitFor(() => expect(hook.current.state.phase).toBe("clarify"));
    expect(hook.current.state.error?.fieldErrors).toEqual({ budget: "Enter a budget above zero." });
  });

  it("a server error event shows the generic message and request id", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        streamResponse([
          { event: "run_start", thread_id: "user_abc" },
          { event: "error", error: "The AI service is busy right now.", request_id: "abc123def456", status: 503 },
        ]),
      ),
    );
    const { result: hook } = renderHook(() => useTravelStream());
    await act(() => hook.current.start("Goa"));
    expect(hook.current.state.phase).toBe("error");
    expect(hook.current.state.error).toEqual({ message: "The AI service is busy right now.", requestId: "abc123def456" });
  });

  it("a stream that ends without a result is reported as lost", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => streamResponse([{ event: "run_start", thread_id: "t" }])));
    const { result: hook } = renderHook(() => useTravelStream());
    await act(() => hook.current.start("Goa"));
    expect(hook.current.state.error?.message).toMatch(/connection was lost/);
  });
});
