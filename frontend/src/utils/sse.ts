import type { StreamEvent } from "../types";

/**
 * Incremental parser for a text/event-stream body read with fetch().
 * Feed it decoded chunks in any split; it calls onEvent once per complete frame.
 * Only `data:` lines are used (the JSON carries its own "event" field).
 */
export function createSSEParser(onEvent: (event: StreamEvent) => void) {
  let buffer = "";
  return {
    feed(chunk: string) {
      buffer += chunk.replace(/\r\n/g, "\n");
      let end = buffer.indexOf("\n\n");
      while (end !== -1) {
        const frame = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const data = frame
          .split("\n")
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart())
          .join("\n");
        if (data) onEvent(JSON.parse(data) as StreamEvent);
        end = buffer.indexOf("\n\n");
      }
    },
  };
}

/** Read a streaming Response body to the end, calling onEvent for every event. */
export async function readEventStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (event: StreamEvent) => void,
): Promise<void> {
  const parser = createSSEParser(onEvent);
  const decoder = new TextDecoder();
  const reader = body.getReader();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    parser.feed(decoder.decode(value, { stream: true })); // keeps split UTF-8 (₹) intact
  }
  parser.feed(decoder.decode());
}
