import type { Budget, BudgetCategory, Source } from "../../types";
import { capitalise, money } from "../../utils/format";
import { BasisTag, BudgetBadge, SourceChip } from "../common/Badges";
import styles from "./Results.module.css";

export const CATEGORY_COLORS: Record<BudgetCategory, string> = {
  transport: "#0B5563",
  stay: "#1F8A5B",
  food: "#F2A23A",
  local: "#6A8F96",
  activities: "#7A4F00",
  other: "#B07A0E",
};

interface Props {
  budget: Budget;
  sources: Source[];
  onSource: (n: number) => void;
}

/** Stacked bar by category against the budget line. Solid = from tool, striped =
 *  estimate; the part beyond the budget is overlaid with red stripes. */
export function BudgetBar({ budget }: { budget: Budget }) {
  const total = budget.total ?? 0;
  const limit = budget.limit;
  const scale = Math.max(total, limit ?? 0) * 1.06 || 1;
  const pct = (v: number) => `${(v / scale) * 100}%`;
  const c = budget.currency;
  const label =
    `Estimated total ${money(total, c)}` +
    (limit !== null ? ` against a budget of ${money(limit, c)}` : "") +
    (budget.over_by ? `, over by ${money(budget.over_by, c)}` : "") +
    ". " +
    budget.by_category.map((r) => `${r.category} ${money(r.amount, c)}`).join(", ");

  return (
    <figure className={styles.budgetFigure}>
      <div className={styles.bar} role="img" aria-label={label}>
        <div className={styles.barTrack}>
          {budget.by_category.map((row) => (
            <div key={row.category} className={styles.barGroup} style={{ width: pct(row.amount) }}>
              {row.tool > 0 && (
                <span className={styles.seg} style={{ flexGrow: row.tool, background: CATEGORY_COLORS[row.category] }} />
              )}
              {row.estimate > 0 && (
                <span
                  className={`${styles.seg} ${styles.segEstimate}`}
                  style={{ flexGrow: row.estimate, backgroundColor: CATEGORY_COLORS[row.category] }}
                />
              )}
            </div>
          ))}
        </div>
        {limit !== null && budget.over_by ? (
          <span className={styles.overflow} style={{ left: pct(limit), width: pct(budget.over_by) }} />
        ) : null}
        {limit !== null && (
          <span className={styles.limit} style={{ left: pct(limit) }}>
            <span className={styles.limitLabel}>Budget {money(limit, c)}</span>
          </span>
        )}
      </div>
      <figcaption>
        <ul className={styles.legend}>
          {budget.by_category.map((row) => (
            <li key={row.category}>
              <span className={styles.swatch} style={{ background: CATEGORY_COLORS[row.category] }} aria-hidden="true" />
              {capitalise(row.category)} <strong>{money(row.amount, c)}</strong>
            </li>
          ))}
        </ul>
        <ul className={styles.legendKey}>
          <li>
            <span className={styles.keySolid} aria-hidden="true" /> from tool
          </li>
          <li>
            <span className={styles.keyStriped} aria-hidden="true" /> estimate
          </li>
          {limit !== null && (
            <li>
              <span className={styles.keyLine} aria-hidden="true" /> your budget
            </li>
          )}
          {budget.over_by ? (
            <li>
              <span className={styles.keyOver} aria-hidden="true" /> over budget
            </li>
          ) : null}
        </ul>
      </figcaption>
    </figure>
  );
}

export function BudgetView({ budget, sources, onSource }: Props) {
  const c = budget.currency;
  const factText = (id: string | null) => sources.find((s) => s.id === id)?.text;
  return (
    <div className={styles.stack}>
      <section className={styles.panel} aria-labelledby="budget-title" data-print="block">
        <h3 id="budget-title" className={styles.h3}>
          Budget
        </h3>
        <BudgetBadge budget={budget} />
        <BudgetBar budget={budget} />
      </section>
      <section className={styles.panel} aria-labelledby="lines-title" data-print="block">
        <h3 id="lines-title" className={styles.h3}>
          Cost lines
        </h3>
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">Item</th>
              <th scope="col">Category</th>
              <th scope="col" className={styles.num}>
                Amount
              </th>
              <th scope="col">Basis</th>
            </tr>
          </thead>
          <tbody>
            {budget.lines.map((line, i) => (
              <tr key={i}>
                <td>{line.item}</td>
                <td>{capitalise(line.category)}</td>
                <td className={styles.num}>{money(line.amount, c)}</td>
                <td>
                  <span className={styles.basisCell}>
                    <BasisTag basis={line.basis === "from_tool" ? "tool" : "estimate"} />
                    <SourceChip id={line.fact_id} onOpen={onSource} title={factText(line.fact_id)} />
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row" colSpan={2}>
                Total (computed from the lines)
              </th>
              <td className={styles.num}>
                <strong>{money(budget.total, c)}</strong>
              </td>
              <td />
            </tr>
          </tfoot>
        </table>
        {budget.notes && <p className={styles.note}>{budget.notes}</p>}
      </section>
    </div>
  );
}
