import { Cpu, X } from "lucide-react";
import { useEffect, useRef } from "react";
import type { AppState } from "../../state/reducer";
import type { UsageRow } from "../../types";
import { crewLabel } from "../../utils/crew";
import { MermaidGraph } from "./MermaidGraph";
import styles from "./UnderTheHood.module.css";

export const TECH = ["LangGraph", "MCP", "FastAPI", "Groq gpt-oss", "Pydantic", "React + Vite"];

function totals(rows: UsageRow[]) {
  return rows.reduce(
    (t, r) => ({
      calls: t.calls + r.llm_calls,
      input: t.input + r.input_tokens,
      output: t.output + r.output_tokens,
    }),
    { calls: 0, input: 0, output: 0 },
  );
}

function nodeLabel(node: string) {
  const [base, agent] = node.split(":");
  return agent ? crewLabel(agent) : crewLabel(base);
}

/** Dark summary card at the end of the page. */
export function HoodCard({ state, onOpen }: { state: AppState; onOpen: () => void }) {
  const t = totals(state.usage);
  return (
    <section className={styles.card} aria-labelledby="hood-card-title" data-print="hide">
      <div>
        <h2 id="hood-card-title" className={styles.cardTitle}>
          <Cpu size={20} aria-hidden="true" /> Under the hood
        </h2>
        <p className={styles.cardText}>
          {t.calls
            ? `${t.calls} LLM calls · ${t.input.toLocaleString("en-IN")} tokens in · ${t.output.toLocaleString("en-IN")} out`
            : "A LangGraph supervisor, four tool-using specialists running in parallel, a reviewer and you in the loop."}
        </p>
        <ul className={styles.tech} aria-label="Built with">
          {TECH.map((t) => (
            <li key={t}>{t}</li>
          ))}
        </ul>
      </div>
      <button type="button" className={styles.open} onClick={onOpen}>
        See the graph and numbers
      </button>
    </section>
  );
}

/** Drawer: the graph diagram, per-node tokens and timings, guardrail result, thread ID. */
export function HoodDrawer({ state, open, onClose }: { state: AppState; open: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const el = dialog.current;
    if (!el) return;
    if (open && !el.open) el.showModal?.();
    if (!open && el.open) el.close?.();
  }, [open]);

  const t = totals(state.usage);
  const guardrail = state.result?.guardrail;

  return (
    <dialog ref={dialog} className={styles.drawer} aria-labelledby="hood-title" onClose={onClose} onCancel={onClose}>
      <div className={styles.drawerHead}>
        <h2 id="hood-title">Under the hood</h2>
        <button type="button" className={styles.close} onClick={onClose} aria-label="Close">
          <X size={20} aria-hidden="true" />
        </button>
      </div>

      <section aria-labelledby="hood-graph">
        <h3 id="hood-graph">The graph</h3>
        {open && <MermaidGraph />}
      </section>

      <section aria-labelledby="hood-run">
        <h3 id="hood-run">This plan</h3>
        <dl className={styles.facts}>
          <div>
            <dt>Guardrail</dt>
            <dd>{guardrail ? `${guardrail.category || "n/a"} (${guardrail.allowed ? "allowed" : "blocked"})` : "not run yet"}</dd>
          </div>
          <div>
            <dt>Thread ID</dt>
            <dd className={styles.mono}>{state.threadId ?? "none yet"}</dd>
          </div>
          <div>
            <dt>LLM calls</dt>
            <dd>{t.calls}</dd>
          </div>
          <div>
            <dt>Tokens</dt>
            <dd>
              {t.input.toLocaleString("en-IN")} in · {t.output.toLocaleString("en-IN")} out
            </dd>
          </div>
        </dl>
      </section>

      <section aria-labelledby="hood-usage">
        <h3 id="hood-usage">Per agent</h3>
        {state.usage.length ? (
          <div className={styles.tableWrap}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">Node</th>
                  <th scope="col">Runs</th>
                  <th scope="col">Time</th>
                  <th scope="col">LLM calls</th>
                  <th scope="col">In</th>
                  <th scope="col">Out</th>
                </tr>
              </thead>
              <tbody>
                {state.usage.map((r) => (
                  <tr key={r.node}>
                    <th scope="row">
                      {nodeLabel(r.node)}
                      <span className={styles.node}>{r.node}</span>
                    </th>
                    <td>{r.runs}</td>
                    <td>{r.seconds.toFixed(1)} s</td>
                    <td>{r.llm_calls}</td>
                    <td>{r.input_tokens.toLocaleString("en-IN")}</td>
                    <td>{r.output_tokens.toLocaleString("en-IN")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className={styles.muted}>Plan a trip to see per-agent tokens and timings.</p>
        )}
      </section>

      <section aria-labelledby="hood-tech">
        <h3 id="hood-tech">Built with</h3>
        <ul className={styles.tech}>
          {TECH.map((x) => (
            <li key={x}>{x}</li>
          ))}
        </ul>
      </section>
    </dialog>
  );
}
