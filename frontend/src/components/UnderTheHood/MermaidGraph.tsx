import { useEffect, useRef, useState } from "react";
import styles from "./UnderTheHood.module.css";

let renderCount = 0;

/** The LangGraph graph (GET /api/graph) drawn by mermaid, loaded on first use only. */
export function MermaidGraph() {
  const host = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [{ default: mermaid }, response] = await Promise.all([import("mermaid"), fetch("/api/graph")]);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const { mermaid: source } = (await response.json()) as { mermaid: string };
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          theme: "base",
          themeVariables: {
            fontFamily: "Inter, system-ui, sans-serif",
            primaryColor: "#E3EFEE",
            primaryTextColor: "#0B3C46",
            primaryBorderColor: "#0B5563",
            lineColor: "#4E6268",
          },
        });
        const { svg } = await mermaid.render(`sahayatri-graph-${++renderCount}`, source);
        if (!cancelled && host.current) {
          host.current.innerHTML = svg; // mermaid output in strict mode, from our own API
          setStatus("ready");
        }
      } catch {
        if (!cancelled) setStatus("error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <figure className={styles.graph}>
      {status === "loading" && <p className={styles.muted}>Drawing the graph…</p>}
      {status === "error" && <p className={styles.muted}>The graph could not be drawn.</p>}
      <div ref={host} className={styles.graphHost} role="img" aria-label="LangGraph state graph: guardrail, intake, clarify, supervisor, parallel specialists, review, budget, itinerary, approval, final." />
    </figure>
  );
}
