import {
  BedDouble,
  CircleCheck,
  CircleDashed,
  CircleSlash,
  CircleX,
  ClipboardCheck,
  CloudSun,
  FileCheck2,
  Landmark,
  LoaderCircle,
  MessageCircleQuestion,
  Network,
  PauseCircle,
  Plane,
  RotateCcw,
  Route,
  ScanText,
  ShieldCheck,
  TriangleAlert,
  UserCheck,
  Wallet,
  type LucideIcon,
} from "lucide-react";
import type { AppState, RowStatus } from "../../state/reducer";
import { CREW, type CrewId } from "../../utils/crew";
import { seconds } from "../../utils/format";
import styles from "./CrewPanel.module.css";

const ICONS: Record<CrewId, LucideIcon> = {
  guardrail: ShieldCheck,
  intake: ScanText,
  clarify: MessageCircleQuestion,
  supervisor: Network,
  flight_agent: Plane,
  hotel_agent: BedDouble,
  weather_agent: CloudSun,
  experiences_agent: Landmark,
  review: ClipboardCheck,
  budget_agent: Wallet,
  itinerary_agent: Route,
  human_approval: UserCheck,
  final_agent: FileCheck2,
};

const STATUS: Record<RowStatus, { label: string; icon: LucideIcon }> = {
  waiting: { label: "Waiting", icon: CircleDashed },
  running: { label: "Working", icon: LoaderCircle },
  done: { label: "Done", icon: CircleCheck },
  partial: { label: "Partial", icon: TriangleAlert },
  failed: { label: "Failed", icon: CircleX },
  paused: { label: "Waiting for you", icon: PauseCircle },
  skipped: { label: "Not needed", icon: CircleSlash },
};

interface Props {
  state: AppState;
}

export function CrewPanel({ state }: Props) {
  const specialists = CREW.filter((c) => c.specialist);
  const steps = CREW.filter((c) => !c.specialist);
  const before = steps.slice(0, 4);
  const after = steps.slice(4);

  const row = (id: CrewId) => state.crew[id] ?? { status: "waiting" as RowStatus, redos: 0 };

  const step = (id: CrewId, label: string) => {
    const r = row(id);
    const Icon = ICONS[id];
    const S = STATUS[r.status];
    return (
      <li key={id} className={`${styles.step} ${styles[r.status]}`}>
        <Icon size={16} aria-hidden="true" />
        <span className={styles.stepLabel}>{label}</span>
        <span className="visually-hidden">: {S.label}</span>
        {r.seconds !== undefined && r.status !== "running" && (
          <span className={styles.time}>{seconds(r.seconds)}</span>
        )}
      </li>
    );
  };

  return (
    <section className={styles.panel} aria-labelledby="crew-title" data-print="hide">
      <div className={styles.titleRow}>
        <h2 id="crew-title">Your travel crew</h2>
        {state.phase === "running" && (
          <span className={styles.live}>
            <span className={styles.dot} aria-hidden="true" /> Live
          </span>
        )}
      </div>

      <ol className={styles.steps} aria-label="Before research">
        {before.map((c) => step(c.id, c.label))}
      </ol>

      <ul className={styles.crew} aria-label="Specialists">
        {specialists.map((c) => {
          const r = row(c.id);
          const Icon = ICONS[c.id];
          const S = STATUS[r.status];
          const StatusIcon = S.icon;
          return (
            <li key={c.id} className={`${styles.member} ${styles[r.status]}`}>
              <span className={styles.avatar} aria-hidden="true">
                <Icon size={22} />
              </span>
              <span className={styles.who}>
                <span className={styles.name}>{c.label}</span>
                <span className={styles.role}>{c.role}</span>
              </span>
              <span className={styles.status}>
                <StatusIcon size={16} aria-hidden="true" className={r.status === "running" ? styles.spin : undefined} />
                {S.label}
              </span>
              <span className={styles.meta}>
                {r.facts !== undefined && <span>{r.facts} facts</span>}
                {r.seconds !== undefined && r.status !== "running" && <span>{seconds(r.seconds)}</span>}
                {r.redos > 0 && (
                  <span className={styles.redo}>
                    <RotateCcw size={13} aria-hidden="true" /> redo ×{r.redos}
                  </span>
                )}
              </span>
            </li>
          );
        })}
      </ul>

      <ol className={styles.steps} aria-label="After research">
        {after.map((c) => step(c.id, c.label))}
      </ol>

      {state.log.length > 0 && (
        <ul className={styles.log} aria-live="polite" aria-label="Activity">
          {state.log.slice(-5).map((entry) => (
            <li key={entry.id} className={styles[`log_${entry.tone}`]}>
              {entry.text}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
