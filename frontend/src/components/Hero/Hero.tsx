import { ArrowRight, Cpu } from "lucide-react";
import { useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import styles from "./Hero.module.css";
import { HeroScene } from "./HeroScene";
import { Logo } from "../common/Logo";

export const EXAMPLES = [
  {
    label: "Rajasthan forts in winter",
    prompt:
      "Plan a 6-day Rajasthan trip this winter to see the forts and palaces of Jaipur, Jodhpur and Udaipur, for 2 people from Delhi, budget ₹80,000.",
  },
  {
    label: "Kerala backwaters",
    prompt: "Plan a relaxed Kerala backwaters trip with a houseboat night in Alleppey, from Bengaluru.",
  },
  {
    label: "Goa weekend",
    prompt: "Plan a 3-day Goa weekend from Mumbai for 4 friends, beaches and seafood, under ₹40,000.",
  },
  {
    label: "Odisha temples & beaches",
    prompt: "Plan an Odisha trip for temples and beaches from Bengaluru.",
  },
];

interface Props {
  busy: boolean;
  compact: boolean;
  onSubmit: (message: string) => void;
  onOpenHood: () => void;
}

export function Hero({ busy, compact, onSubmit, onOpenHood }: Props) {
  const [text, setText] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

  // Auto-grow: the box fits its text (up to a limit set in CSS).
  useLayoutEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [text]);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    const message = text.trim();
    if (message && !busy) onSubmit(message);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <header className={`${styles.hero} ${compact ? styles.compact : ""}`} data-print="hide">
      <div className={styles.topbar}>
        <span className={styles.brand}>
          <Logo size={34} />
          <span className={styles.brandName}>Sahayatri</span>
        </span>
        <button type="button" className={styles.hoodButton} onClick={onOpenHood}>
          <Cpu size={16} aria-hidden="true" /> Under the hood
        </button>
      </div>

      <div className={styles.inner}>
        <h1 className={styles.title}>
          Sahayatri
          <span className={styles.deva} lang="hi">
            सहयात्री
          </span>
        </h1>
        <p className={styles.tagline}>Your multi-agent travel companion</p>

        <form className={styles.search} onSubmit={submit} role="search">
          <label htmlFor="trip-request" className="visually-hidden">
            Describe your trip
          </label>
          <textarea
            id="trip-request"
            ref={input}
            rows={1}
            maxLength={1000}
            value={text}
            placeholder="Where to? e.g. 5 days in Kerala from Chennai for 2, under ₹60,000"
            onChange={(e) => setText(e.target.value)}
            onKeyDown={onKeyDown}
          />
          <button type="submit" className={styles.go} disabled={busy || !text.trim()}>
            <span>{busy ? "Planning…" : "Plan my trip"}</span>
            <ArrowRight size={18} aria-hidden="true" />
          </button>
        </form>

        <ul className={styles.examples} aria-label="Example trips">
          {EXAMPLES.map((ex) => (
            <li key={ex.label}>
              <button
                type="button"
                onClick={() => {
                  setText(ex.prompt);
                  input.current?.focus();
                }}
              >
                {ex.label}
              </button>
            </li>
          ))}
        </ul>
      </div>
      <div className={styles.scene}>
        <HeroScene />
      </div>
    </header>
  );
}
