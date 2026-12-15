import { CircleAlert, ClipboardCheck, MessageCircleQuestion, ShieldAlert, Sparkles } from "lucide-react";
import { useState } from "react";
import styles from "./App.module.css";
import { ApprovalBar } from "./components/Approval/ApprovalBar";
import { ClarifyForm } from "./components/Clarify/ClarifyForm";
import { CrewPanel } from "./components/Crew/CrewPanel";
import { Hero } from "./components/Hero/Hero";
import { Results } from "./components/Results/Results";
import { TripCard } from "./components/TripCard/TripCard";
import { HoodCard, HoodDrawer } from "./components/UnderTheHood/UnderTheHood";
import { useTravelStream } from "./hooks/useTravelStream";

export function App() {
  const { state, start, answerQuestions, review, reset } = useTravelStream();
  const [hoodOpen, setHoodOpen] = useState(false);
  const { phase, result, error } = state;

  const running = phase === "running";
  const approvalRequest = result?.requires_input?.type === "approval" ? result.requires_input : null;
  const showApproval = Boolean(approvalRequest) && (phase === "approval" || (running && state.action === "approval"));
  const showPlan = Boolean(result?.itinerary_plan) && phase !== "blocked" && phase !== "clarify";
  // Before there is a draft, the crew panel is the main thing to watch; afterwards it
  // moves below the plan.
  const crewFirst = !showPlan;

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <Hero busy={running} compact={phase !== "idle"} onSubmit={start} onOpenHood={() => setHoodOpen(true)} />

      <main id="main" className={styles.main}>
        {phase === "idle" && !error ? <HowItWorks /> : <TripCard result={result} query={state.query} asking={phase === "clarify" || state.action === "clarification"} />}

        {error && (
          <div className={styles.error} role="alert">
            <CircleAlert size={20} aria-hidden="true" />
            <div>
              <p>
                <strong>{error.message}</strong>
              </p>
              {error.requestId && <p className={styles.requestId}>Request ID: {error.requestId}</p>}
            </div>
            {phase === "error" && (
              <button type="button" onClick={reset}>
                Start over
              </button>
            )}
          </div>
        )}

        {phase === "blocked" && result && (
          <section className={styles.blocked} aria-labelledby="blocked-title">
            <ShieldAlert size={24} aria-hidden="true" />
            <div>
              <h2 id="blocked-title">I can only help with travel plans</h2>
              <p>{result.answer}</p>
            </div>
          </section>
        )}

        {crewFirst && phase !== "idle" && phase !== "blocked" && <CrewPanel state={state} />}

        {phase === "clarify" && (
          <ClarifyForm
            key={state.threadId ?? "form"}
            questions={state.questions}
            busy={running}
            fieldErrors={error?.fieldErrors}
            onSubmit={answerQuestions}
          />
        )}

        {showPlan && result && <Results result={result} />}
        {!crewFirst && <CrewPanel state={state} />}

        <HoodCard state={state} onOpen={() => setHoodOpen(true)} />
        <footer className={styles.footer} data-print="hide">
          Sahayatri plans with live tools and cites its sources; figures marked “estimate” are not
          from a tool. Check prices before you book.
        </footer>
      </main>

      {showApproval && approvalRequest && (
        <ApprovalBar
          busy={running}
          revision={approvalRequest.revision}
          maxRevisions={approvalRequest.max_revisions}
          onApprove={() => review({ approved: true, feedback: "" })}
          onRequestChanges={(feedback) => review({ approved: false, feedback })}
        />
      )}
      <HoodDrawer state={state} open={hoodOpen} onClose={() => setHoodOpen(false)} />
    </>
  );
}

function HowItWorks() {
  const steps = [
    { icon: Sparkles, title: "Tell me the trip", text: "A sentence is enough: where, roughly when, who." },
    { icon: MessageCircleQuestion, title: "Answer a few questions", text: "Suggestions are filled in; change what's wrong." },
    { icon: ClipboardCheck, title: "Review and approve", text: "Four specialists research in parallel; you approve the plan." },
  ];
  return (
    <section className={styles.how} aria-label="How it works">
      <ol>
        {steps.map(({ icon: Icon, title, text }, i) => (
          <li key={title}>
            <span className={styles.howIcon} aria-hidden="true">
              <Icon size={22} />
            </span>
            <span>
              <strong>
                {i + 1}. {title}
              </strong>
              <span>{text}</span>
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}
