import { ExternalLink, Server } from "lucide-react";
import type { Source } from "../../types";
import { crewLabel } from "../../utils/crew";
import { domain } from "../../utils/format";
import styles from "./Results.module.css";

export function SourcesList({ sources }: { sources: Source[] }) {
  if (!sources.length) return <p className={styles.empty}>No sources: the specialists found nothing usable.</p>;
  return (
    <section className={styles.panel} aria-labelledby="sources-title" data-print="block">
      <h3 id="sources-title" className={styles.h3}>
        Sources
      </h3>
      <p className={styles.note}>
        Every figure marked “from tool” cites one of these facts. Numbers match the chips in the plan.
      </p>
      <ol className={styles.sources}>
        {sources.map((s) => (
          <li key={s.id} id={`src-${s.n}`} tabIndex={-1}>
            <span className={styles.sourceN}>{s.n}</span>
            <span className={styles.sourceBody}>
              <span>{s.text}</span>
              <span className={styles.sourceMeta}>
                {crewLabel(s.agent)} ·{" "}
                {s.url ? (
                  <a href={s.url} target="_blank" rel="noopener noreferrer">
                    {domain(s.url)}
                    <ExternalLink size={13} aria-hidden="true" />
                    <span className="visually-hidden"> (opens in a new tab)</span>
                  </a>
                ) : (
                  <span className={styles.api}>
                    <Server size={13} aria-hidden="true" /> API: {s.tool}
                  </span>
                )}
              </span>
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}
