import { Plus } from "lucide-react";
import { useState } from "react";
import type { Question as Q } from "../../types";
import type { FieldValue, MoneyValue } from "../../utils/clarifyForm";
import { money } from "../../utils/format";
import { ChipGroup } from "./ChipGroup";
import styles from "./Clarify.module.css";

const RANGES: Record<string, [number, number]> = { duration_days: [1, 60], travelers: [1, 20] };
const CURRENCIES = ["INR", "USD", "EUR", "GBP"];

interface Props {
  q: Q;
  value: FieldValue;
  error?: string;
  onChange: (value: FieldValue) => void;
}

function suggestionText(q: Q): string | null {
  const s = q.suggested_answer;
  if (s === null || s === undefined) return null;
  if (Array.isArray(s)) return s.join(", ");
  if (typeof s === "object") return `${money(s.amount, s.currency)} ${s.scope === "per_person" ? "per person" : "total"}`;
  return String(s);
}

export function Question({ q, value, error, onChange }: Props) {
  const labelId = `q-${q.id}-label`;
  const hintId = `q-${q.id}-hint`;
  const errorId = `q-${q.id}-error`;
  const describedBy = [hintId, error ? errorId : null].filter(Boolean).join(" ");
  const suggestion = suggestionText(q);

  return (
    <fieldset className={`${styles.question} ${error ? styles.invalid : ""}`} aria-invalid={Boolean(error)}>
      <legend id={labelId} className={styles.legend}>
        {q.question}
        {q.required && (
          <>
            {" "}
            <span className={styles.req}>(required)</span>
          </>
        )}
      </legend>
      <Control q={q} value={value} onChange={onChange} labelId={labelId} describedBy={describedBy} />
      <p id={hintId} className={styles.hint}>
        {suggestion ? (
          <>
            Suggested: <strong>{suggestion}</strong>
            {q.reason_for_suggestion ? ` · ${q.reason_for_suggestion}` : ""}
          </>
        ) : q.field === "origin" ? (
          "No suggestion: without a starting city, flights are not planned."
        ) : (
          "No suggestion for this one."
        )}
      </p>
      {error && (
        <p id={errorId} className={styles.error} role="alert">
          {error}
        </p>
      )}
    </fieldset>
  );
}

interface ControlProps {
  q: Q;
  value: FieldValue;
  onChange: (value: FieldValue) => void;
  labelId: string;
  describedBy: string;
}

function Control({ q, value, onChange, labelId, describedBy }: ControlProps) {
  switch (q.kind) {
    case "number": {
      const [min, max] = RANGES[q.field] ?? [1, 1000];
      return (
        <input
          className={styles.input}
          type="number"
          inputMode="numeric"
          min={min}
          max={max}
          aria-labelledby={labelId}
          aria-describedby={describedBy}
          value={value as string}
          onChange={(e) => onChange(e.target.value)}
        />
      );
    }
    case "date":
      return <DateControl value={value as string} onChange={onChange} labelId={labelId} describedBy={describedBy} />;
    case "money":
      return <MoneyControl value={value as MoneyValue} onChange={onChange} labelId={labelId} describedBy={describedBy} />;
    case "choice":
    case "multi_choice":
      return <ChoiceControl q={q} value={value} onChange={onChange} labelId={labelId} describedBy={describedBy} />;
    default:
      return (
        <input
          className={styles.input}
          type="text"
          maxLength={200}
          aria-labelledby={labelId}
          aria-describedby={describedBy}
          value={value as string}
          placeholder={q.field === "origin" ? "e.g. Bengaluru" : ""}
          onChange={(e) => onChange(e.target.value)}
        />
      );
  }
}

function DateControl({ value, onChange, labelId, describedBy }: { value: string; onChange: (v: string) => void; labelId: string; describedBy: string }) {
  const today = new Date().toISOString().slice(0, 10);
  return (
    <div className={styles.row}>
      <label className={styles.sub}>
        <span>Month</span>
        <input
          className={styles.input}
          type="month"
          min={today.slice(0, 7)}
          aria-describedby={describedBy}
          value={value.slice(0, 7)}
          onChange={(e) => onChange(e.target.value)}
        />
      </label>
      <label className={styles.sub}>
        <span>Exact start date (optional)</span>
        <input
          className={styles.input}
          type="date"
          min={today}
          aria-describedby={`${labelId} ${describedBy}`}
          value={value.length === 10 ? value : ""}
          onChange={(e) => onChange(e.target.value || value.slice(0, 7))}
        />
      </label>
    </div>
  );
}

function MoneyControl({ value, onChange, labelId, describedBy }: { value: MoneyValue; onChange: (v: MoneyValue) => void; labelId: string; describedBy: string }) {
  const scopeLabel = `${labelId}-scope`;
  return (
    <div className={styles.money}>
      <div className={styles.row}>
        <label className={styles.sub}>
          <span>Amount</span>
          <input
            className={styles.input}
            inputMode="numeric"
            aria-describedby={describedBy}
            value={value.amount}
            placeholder="e.g. 25000"
            onChange={(e) => onChange({ ...value, amount: e.target.value })}
          />
        </label>
        <label className={styles.sub}>
          <span>Currency</span>
          <select
            className={styles.input}
            value={value.currency}
            onChange={(e) => onChange({ ...value, currency: e.target.value })}
          >
            {CURRENCIES.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
      </div>
      <span id={scopeLabel} className="visually-hidden">
        Budget covers
      </span>
      <ChipGroup
        labelId={scopeLabel}
        options={["Total", "Per person"]}
        multiple={false}
        selected={[value.scope === "per_person" ? "Per person" : "Total"]}
        onToggle={(o) => onChange({ ...value, scope: o === "Per person" ? "per_person" : "total" })}
      />
    </div>
  );
}

function ChoiceControl({ q, value, onChange, labelId, describedBy }: ControlProps) {
  const multiple = q.kind === "multi_choice";
  const selected = multiple ? (value as string[]) : value ? [value as string] : [];
  const [other, setOther] = useState("");
  // Options the user (or the suggestion) added that aren't in the list are shown too.
  const options = [...q.options, ...selected.filter((s) => !q.options.includes(s))];

  const toggle = (option: string) => {
    if (!multiple) return onChange(option);
    onChange(selected.includes(option) ? selected.filter((s) => s !== option) : [...selected, option]);
  };

  const addOther = () => {
    const text = other.trim();
    if (!text) return;
    if (multiple) {
      if (!selected.includes(text)) onChange([...selected, text]);
    } else {
      onChange(text);
    }
    setOther("");
  };

  return (
    <>
      <ChipGroup labelId={labelId} options={options} multiple={multiple} selected={selected} onToggle={toggle} describedBy={describedBy} />
      {q.allow_other && (
        <div className={styles.other}>
          <label className="visually-hidden" htmlFor={`q-${q.id}-other`}>
            {multiple ? "Add your own" : "Something else"} for: {q.question}
          </label>
          <input
            id={`q-${q.id}-other`}
            className={styles.input}
            maxLength={60}
            value={other}
            placeholder={multiple ? "Add your own…" : "Something else…"}
            onChange={(e) => setOther(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                addOther();
              }
            }}
          />
          <button type="button" className={styles.add} onClick={addOther} disabled={!other.trim()}>
            <Plus size={16} aria-hidden="true" /> Add
          </button>
        </div>
      )}
    </>
  );
}
