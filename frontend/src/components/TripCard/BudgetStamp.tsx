import type { Budget } from "../../types";
import { budgetState } from "../../utils/planning";
import styles from "./TripCard.module.css";

/** The budget verdict as a tilted passport stamp (code-computed figures). */
export function BudgetStamp({ budget }: { budget: Budget }) {
  const state = budgetState(budget);
  if (state.kind === "over") {
    return (
      <p className={`${styles.stamp} ${styles.stampOver}`} role="status">
        <span className={styles.stampTop}>Over budget</span>
        <span className={styles.stampBig}>by {state.overBy}</span>
        <span className={styles.stampSmall}>
          {state.total} vs {state.limit}
        </span>
      </p>
    );
  }
  if (state.kind === "within") {
    return (
      <p className={`${styles.stamp} ${styles.stampOk}`} role="status">
        <span className={styles.stampTop}>Within budget</span>
        <span className={styles.stampBig}>{state.total}</span>
        <span className={styles.stampSmall}>of {state.limit}</span>
      </p>
    );
  }
  return (
    <p className={`${styles.stamp} ${styles.stampNeutral}`} role="status">
      <span className={styles.stampTop}>Estimated</span>
      <span className={styles.stampBig}>{state.total}</span>
      <span className={styles.stampSmall}>no budget to check</span>
    </p>
  );
}
