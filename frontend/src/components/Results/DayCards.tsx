import { BedDouble, Bus, Landmark, Sparkles, UtensilsCrossed, type LucideIcon } from "lucide-react";
import type { ItemKind, ItineraryPlan, Slot, Source } from "../../types";
import { dayArt } from "../../utils/dayArt";
import { capitalise, dayLabel } from "../../utils/format";
import { CostBadge, SourceChip } from "../common/Badges";
import { DayArt } from "./DayArt";
import styles from "./Results.module.css";

const KIND_ICONS: Record<ItemKind, LucideIcon> = {
  sight: Landmark,
  food: UtensilsCrossed,
  stay: BedDouble,
  transport: Bus,
  activity: Sparkles,
};
const SLOT_ORDER: Slot[] = ["morning", "afternoon", "evening", "night"];
// White text on each panel colour: 8.42, 12.01, 5.77, 7.13 (AA).
const PANELS = ["#0B5563", "#0B3C46", "#17744C", "#7A4F00"];

interface Props {
  plan: ItineraryPlan;
  sources: Source[];
  currency?: string | null;
  onSource: (n: number) => void;
}

export function DayCards({ plan, sources, currency, onSource }: Props) {
  const factText = (id: string | null) => sources.find((s) => s.id === id)?.text;
  if (!plan.days.length) {
    return <p className={styles.empty}>No day-by-day plan for this request.</p>;
  }
  return (
    <ol className={styles.days}>
      {plan.days.map((day, i) => (
        <li key={day.day} id={`day-${day.day}`} tabIndex={-1} className={styles.postcard} data-print="block">
          <div className={styles.postPanel} style={{ background: PANELS[i % PANELS.length] }}>
            <span className={styles.dayWord}>Day</span>
            <span className={styles.dayNumber}>{day.day}</span>
            <span className={styles.dayCity}>{day.city}</span>
            {day.date && <span className={styles.dayDate}>{dayLabel(day.date)}</span>}
            <span className={styles.dayArt}>
              <DayArt art={dayArt(day)} />
            </span>
          </div>
          <div className={styles.postBody}>
            <h3 className={styles.dayTitle}>{day.title}</h3>
            <ol className={styles.timeline}>
              {[...day.items]
                .sort((a, b) => SLOT_ORDER.indexOf(a.slot) - SLOT_ORDER.indexOf(b.slot))
                .map((item, j) => {
                  const Icon = KIND_ICONS[item.kind] ?? Sparkles;
                  return (
                    <li key={j} className={styles.item}>
                      <span className={styles.slot}>{capitalise(item.slot)}</span>
                      <span className={styles.kind} title={item.kind}>
                        <Icon size={17} aria-hidden="true" />
                        <span className="visually-hidden">{item.kind}: </span>
                      </span>
                      <span className={styles.itemTitle}>{item.title}</span>
                      <span className={styles.itemMeta}>
                        <CostBadge amount={item.cost} basis={item.cost_basis} currency={currency} />
                        <SourceChip id={item.source_id} onOpen={onSource} title={factText(item.source_id)} />
                      </span>
                    </li>
                  );
                })}
            </ol>
          </div>
        </li>
      ))}
    </ol>
  );
}
