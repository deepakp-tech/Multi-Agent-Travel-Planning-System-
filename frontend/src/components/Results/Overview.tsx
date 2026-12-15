import { CloudSun, Lightbulb, TriangleAlert } from "lucide-react";
import type { Budget, ItineraryPlan, Source } from "../../types";
import { temperature } from "../../utils/dayArt";
import { BudgetBadge, SourceChip } from "../common/Badges";
import { LegTicket, RouteStrip } from "./RouteStrip";
import styles from "./Results.module.css";

interface Props {
  plan: ItineraryPlan;
  budget: Budget | null;
  sources: Source[];
  onJump: (day: number) => void;
  onSource: (n: number) => void;
}

export function Overview({ plan, budget, sources, onJump, onSource }: Props) {
  const weather = sources.filter((s) => s.agent === "weather_agent");
  return (
    <div className={styles.stack}>
      <section className={styles.panel} aria-labelledby="summary-title" data-print="block">
        <h3 id="summary-title" className={styles.h3}>
          Trip summary
        </h3>
        <p className={styles.summary}>{plan.summary}</p>
        {budget && <BudgetBadge budget={budget} />}
        {plan.warnings.length > 0 && (
          <ul className={styles.warnings} aria-label="Plan checks">
            {plan.warnings.map((w) => (
              <li key={w}>
                <TriangleAlert size={16} aria-hidden="true" /> {w}
              </li>
            ))}
          </ul>
        )}
      </section>

      {(plan.stops.length > 0 || plan.legs.length > 0) && (
        <section className={styles.panel} aria-labelledby="journey-title" data-print="block">
          <h3 id="journey-title" className={styles.h3}>
            Your journey
          </h3>
          {plan.stops.length > 0 && <RouteStrip plan={plan} onJump={onJump} />}
          {plan.legs.length > 0 && (
            <ul className={styles.tickets} aria-label="Journeys">
              {plan.legs.map((leg, i) => (
                <LegTicket key={i} leg={leg} currency={budget?.currency} onSource={onSource} />
              ))}
            </ul>
          )}
        </section>
      )}

      {weather.length > 0 && (
        <section className={styles.panel} aria-labelledby="weather-title" data-print="block">
          <h3 id="weather-title" className={styles.h3}>
            Weather
          </h3>
          <ul className={styles.weather}>
            {weather.map((w) => (
              <li key={w.id} className={styles.weatherTile}>
                <span className={styles.weatherTop}>
                  <CloudSun size={22} aria-hidden="true" />
                  {temperature(w.text) && <span className={styles.temp}>{temperature(w.text)}</span>}
                </span>
                <span className={styles.weatherText}>{w.text}</span>
                <SourceChip id={w.id} onOpen={onSource} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {plan.tips.length > 0 && (
        <section className={styles.panel} aria-labelledby="tips-title" data-print="block">
          <h3 id="tips-title" className={styles.h3}>
            Good to know
          </h3>
          <ul className={styles.tips}>
            {plan.tips.map((tip) => (
              <li key={tip}>
                <Lightbulb size={16} aria-hidden="true" /> {tip}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
