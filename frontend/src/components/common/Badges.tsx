import { CircleAlert, CircleCheck, Wallet } from "lucide-react";
import type { Budget, CostBasis } from "../../types";
import { money } from "../../utils/format";
import { budgetState } from "../../utils/planning";
import styles from "./Badges.module.css";

/** Cost with its basis: solid = figure from a tool, hatched = estimate. */
export function CostBadge({ amount, basis, currency }: { amount: number | null; basis: CostBasis; currency?: string | null }) {
  if (amount === null) return <span className={`${styles.cost} ${styles.unknown}`}>cost n/a</span>;
  const label = basis === "tool" ? "from tool" : "estimate";
  return (
    <span className={`${styles.cost} ${basis === "tool" ? styles.tool : styles.estimate}`} title={label}>
      {amount === 0 ? "Free" : money(amount, currency)}
      <span className="visually-hidden"> ({label})</span>
    </span>
  );
}

export function BasisTag({ basis }: { basis: CostBasis }) {
  return (
    <span className={`${styles.tag} ${basis === "tool" ? styles.tagTool : styles.tagEstimate}`}>
      {basis === "tool" ? "from tool" : "estimate"}
    </span>
  );
}

/** [n] chip pointing at source n in the Sources tab. */
export function SourceChip({ id, onOpen, title }: { id: string | null; onOpen: (n: number) => void; title?: string }) {
  if (!id) return null;
  const n = Number(id.slice(1));
  return (
    <button type="button" className={styles.source} onClick={() => onOpen(n)} title={title} aria-label={`Source ${n}${title ? `: ${title}` : ""}`}>
      {n}
    </button>
  );
}

/** Compact budget verdict for the overview. */
export function BudgetBadge({ budget }: { budget: Budget }) {
  const s = budgetState(budget);
  if (s.kind === "over") {
    return (
      <p className={`${styles.badge} ${styles.over}`} role="status">
        <CircleAlert size={18} aria-hidden="true" />
        <strong>Over budget by {s.overBy}</strong>
        <span>
          {s.total} estimated vs {s.limit} budget
        </span>
      </p>
    );
  }
  if (s.kind === "within") {
    return (
      <p className={`${styles.badge} ${styles.within}`} role="status">
        <CircleCheck size={18} aria-hidden="true" />
        <strong>Within budget</strong>
        <span>
          {s.total} of {s.limit}
        </span>
      </p>
    );
  }
  return (
    <p className={`${styles.badge} ${styles.neutral}`} role="status">
      <Wallet size={18} aria-hidden="true" />
      <strong>Estimated {s.total}</strong>
      <span>no budget given to check against</span>
    </p>
  );
}
