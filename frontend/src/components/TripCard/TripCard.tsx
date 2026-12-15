import {
  BedDouble,
  CalendarDays,
  CalendarRange,
  Car,
  Gauge,
  MapPin,
  PlaneTakeoff,
  Sparkles,
  UsersRound,
  UtensilsCrossed,
  Wallet,
  type LucideIcon,
} from "lucide-react";
import type { Budget, TravelResult } from "../../types";
import { hasBudget } from "../../types";
import { planningChips, type ChipIcon } from "../../utils/planning";
import { BudgetStamp } from "./BudgetStamp";
import styles from "./TripCard.module.css";

const ICONS: Record<ChipIcon, LucideIcon> = {
  place: MapPin,
  people: UsersRound,
  days: CalendarRange,
  from: PlaneTakeoff,
  when: CalendarDays,
  budget: Wallet,
  interests: Sparkles,
  pace: Gauge,
  stay: BedDouble,
  food: UtensilsCrossed,
  transport: Car,
};

interface Props {
  result: TravelResult | null;
  query: string;
  /** Questions still open: "not planned" notes would be about fields being answered. */
  asking?: boolean;
}

export function TripCard({ result, query, asking = false }: Props) {
  const chips = result ? planningChips(result.trip_constraints, result.assumed_fields ?? []) : [];
  const budget: Budget | null = result && hasBudget(result.budget) ? result.budget : null;
  const anyAssumed = chips.some((c) => c.assumed);

  return (
    <section className={styles.card} aria-labelledby="planning-for" data-print="block">
      <div className={styles.head}>
        <div>
          <h2 id="planning-for" className={styles.heading}>
            Planning for
          </h2>
          {!chips.length && <p className={styles.query}>“{query}”</p>}
        </div>
        {budget && <BudgetStamp budget={budget} />}
      </div>

      {chips.length > 0 && (
        <ul className={styles.chips}>
          {chips.map((chip) => {
            const Icon = ICONS[chip.icon];
            return (
              <li
                key={chip.key}
                className={`${styles.chip} ${chip.assumed ? styles.assumed : ""}`}
                title={chip.assumed ? "Suggested, not confirmed" : undefined}
              >
                <Icon size={16} aria-hidden="true" />
                <span>{chip.label}</span>
                {chip.assumed && (
                  <>
                    <span className={styles.marker} aria-hidden="true">
                      ?
                    </span>
                    <span className="visually-hidden">(suggested, not confirmed)</span>
                  </>
                )}
              </li>
            );
          })}
        </ul>
      )}

      {anyAssumed && (
        <p className={styles.hint}>
          Items marked <span className={styles.hintMark} aria-hidden="true">?</span> were suggested,
          not confirmed. To change one, use <strong>Request changes</strong> when you review the draft.
        </p>
      )}

      {!asking && result?.not_planned?.length ? (
        <ul className={styles.notPlanned} aria-label="Not planned">
          {result.not_planned.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
