import { CalendarDays, Check, Copy, FileDown, LayoutDashboard, Link2, Wallet } from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { TravelResult } from "../../types";
import { hasBudget } from "../../types";
import { BudgetView } from "./BudgetView";
import { DayCards } from "./DayCards";
import { Overview } from "./Overview";
import styles from "./Results.module.css";
import { SourcesList } from "./SourcesList";

const TABS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "days", label: "Day by day", icon: CalendarDays },
  { id: "budget", label: "Budget", icon: Wallet },
  { id: "sources", label: "Sources", icon: Link2 },
] as const;
type TabId = (typeof TABS)[number]["id"];

interface Props {
  result: TravelResult;
}

export function Results({ result }: Props) {
  const plan = result.itinerary_plan;
  const budget = hasBudget(result.budget) ? result.budget : null;
  const [tab, setTab] = useState<TabId>("overview");
  // A jump (route pin -> day, chip -> source) switches tab, then focuses its target.
  const [jump, setJump] = useState<{ target: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  useEffect(() => {
    if (!jump) return;
    const el = document.getElementById(jump.target);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
    el?.focus({ preventScroll: true });
  }, [jump]);

  if (!plan) return null;

  const jumpToDay = (day: number) => {
    setTab("days");
    setJump({ target: `day-${day}` });
  };
  const openSource = (n: number) => {
    setTab("sources");
    setJump({ target: `src-${n}` });
  };

  const onTabKey = (event: KeyboardEvent, index: number) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    const target = event.key === "Home" ? 0 : event.key === "End" ? TABS.length - 1 : step !== undefined ? (index + step + TABS.length) % TABS.length : null;
    if (target === null) return;
    event.preventDefault();
    setTab(TABS[target].id);
    tabRefs.current[TABS[target].id]?.focus();
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(result.answer);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  const print = () => {
    const title = document.title;
    document.title = "sahayatri-plan"; // the browser suggests this as the PDF file name
    window.print();
    document.title = title;
  };

  return (
    <section className={styles.results} aria-labelledby="results-title">
      <div className={styles.resultsHead}>
        <div>
          <p className={styles.kicker}>{result.final ? "Final plan" : `Draft${result.revision ? ` · revision ${result.revision}` : ""}`}</p>
          <h2 id="results-title" className={styles.resultsTitle}>
            {result.trip_constraints.destination ? `Your ${result.trip_constraints.destination} plan` : "Your plan"}
          </h2>
        </div>
        <div className={styles.actions} data-print="hide">
          <button type="button" className={styles.action} onClick={copy}>
            {copied ? <Check size={16} aria-hidden="true" /> : <Copy size={16} aria-hidden="true" />}
            {copied ? "Copied" : "Copy"}
          </button>
          <button type="button" className={styles.action} onClick={print}>
            <FileDown size={16} aria-hidden="true" /> Download PDF
          </button>
          <span className="visually-hidden" aria-live="polite">
            {copied ? "Plan copied to the clipboard" : ""}
          </span>
        </div>
      </div>

      <div role="tablist" aria-label="Plan views" className={styles.tabs}>
        {TABS.map((t, i) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              ref={(el) => {
                tabRefs.current[t.id] = el;
              }}
              id={`tab-${t.id}`}
              role="tab"
              type="button"
              aria-selected={tab === t.id}
              aria-controls={`panel-${t.id}`}
              tabIndex={tab === t.id ? 0 : -1}
              className={styles.tab}
              onClick={() => setTab(t.id)}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              <Icon size={17} aria-hidden="true" /> {t.label}
            </button>
          );
        })}
      </div>

      <div role="tabpanel" id="panel-overview" aria-labelledby="tab-overview" hidden={tab !== "overview"} className={styles.tabpanel}>
        <Overview plan={plan} budget={budget} sources={result.sources} onJump={jumpToDay} onSource={openSource} />
      </div>
      <div role="tabpanel" id="panel-days" aria-labelledby="tab-days" hidden={tab !== "days"} className={styles.tabpanel} data-print="page">
        <DayCards plan={plan} sources={result.sources} currency={budget?.currency} onSource={openSource} />
      </div>
      <div role="tabpanel" id="panel-budget" aria-labelledby="tab-budget" hidden={tab !== "budget"} className={styles.tabpanel} data-print="page">
        {budget ? <BudgetView budget={budget} sources={result.sources} onSource={openSource} /> : <p className={styles.empty}>No budget estimate.</p>}
      </div>
      <div role="tabpanel" id="panel-sources" aria-labelledby="tab-sources" hidden={tab !== "sources"} className={styles.tabpanel}>
        <SourcesList sources={result.sources} />
      </div>
    </section>
  );
}
