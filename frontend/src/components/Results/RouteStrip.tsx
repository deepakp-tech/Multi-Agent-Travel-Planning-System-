import { Bus, Car, MapPin, Plane, TrainFront, Navigation, type LucideIcon } from "lucide-react";
import type { ItineraryPlan, Leg, TravelMode } from "../../types";
import { BasisTag, CostBadge, SourceChip } from "../common/Badges";
import { plural } from "../../utils/format";
import styles from "./Results.module.css";

export const MODE_ICONS: Record<TravelMode, LucideIcon> = {
  flight: Plane,
  train: TrainFront,
  car: Car,
  bus: Bus,
  other: Navigation,
};

interface Props {
  plan: ItineraryPlan;
  onJump: (day: number) => void;
}

/** Stop pins on a dotted line (start city first, if the journey leaves from one). */
export function RouteStrip({ plan, onJump }: Props) {
  const start = plan.legs[0]?.from_city;
  const startIsStop = plan.stops.some((s) => s.city === start);
  return (
    <ol className={styles.route} aria-label="Route">
      {start && !startIsStop && (
        <li className={styles.pin}>
          <span className={styles.pinButton}>
            <span className={`${styles.pinDot} ${styles.pinStart}`} aria-hidden="true" />
            <span className={styles.pinCity}>{start}</span>
            <span className={styles.pinMeta}>Start</span>
          </span>
        </li>
      )}
      {plan.stops.map((stop) => (
        <li key={`${stop.city}-${stop.arrive_day}`} className={styles.pin}>
          <button type="button" className={styles.pinButton} onClick={() => onJump(stop.arrive_day)}>
            <span className={styles.pinDot} aria-hidden="true">
              <MapPin size={16} />
            </span>
            <span className={styles.pinCity}>{stop.city}</span>
            <span className={styles.pinMeta}>
              {plural(stop.nights, "night")} · day {stop.arrive_day}
            </span>
            <span className="visually-hidden">, go to day {stop.arrive_day}</span>
          </button>
        </li>
      ))}
    </ol>
  );
}

export function LegTicket({ leg, currency, onSource }: { leg: Leg; currency?: string | null; onSource: (n: number) => void }) {
  const Icon = MODE_ICONS[leg.mode] ?? Navigation;
  return (
    <li className={styles.ticket} data-print="block">
      <div className={styles.ticketMain}>
        <span className={styles.ticketMode}>
          <Icon size={20} aria-hidden="true" />
          <span>{leg.mode}</span>
        </span>
        <span className={styles.ticketRoute}>
          {leg.from_city} <span aria-hidden="true">→</span>
          <span className="visually-hidden"> to </span> {leg.to_city}
        </span>
      </div>
      <div className={styles.perforation} aria-hidden="true" />
      <div className={styles.ticketStub}>
        <span className={styles.ticketDuration}>{leg.duration ?? "duration n/a"}</span>
        <CostBadge amount={leg.cost} basis={leg.cost_basis} currency={currency} />
        <span className={styles.ticketTags}>
          {leg.cost !== null && <BasisTag basis={leg.cost_basis} />}
          <SourceChip id={leg.source_id} onOpen={onSource} />
        </span>
      </div>
    </li>
  );
}
