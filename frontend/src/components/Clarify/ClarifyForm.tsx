import { ChevronDown, MessageCircleQuestion } from "lucide-react";
import { useMemo, useState, type FormEvent } from "react";
import type { ClarificationPayload, Question as Q } from "../../types";
import {
  buildPayload,
  initialValues,
  splitQuestions,
  suggestionsLabel,
  type FieldValue,
  type FormValues,
  type SubmitMode,
} from "../../utils/clarifyForm";
import styles from "./Clarify.module.css";
import { Question } from "./Question";

interface Props {
  questions: Q[];
  busy: boolean;
  fieldErrors?: Record<string, string>;
  onSubmit: (payload: ClarificationPayload) => void;
}

export function ClarifyForm({ questions, busy, fieldErrors, onSubmit }: Props) {
  const [values, setValues] = useState<FormValues>(() => initialValues(questions));
  const [touched, setTouched] = useState<Set<string>>(() => new Set());
  const { required, optional } = useMemo(() => splitQuestions(questions), [questions]);

  const change = (id: string, value: FieldValue) => {
    setValues((v) => ({ ...v, [id]: value }));
    setTouched((t) => (t.has(id) ? t : new Set(t).add(id)));
  };

  const submit = (mode: SubmitMode) => (event?: FormEvent) => {
    event?.preventDefault();
    if (!busy) onSubmit(buildPayload(questions, values, touched, mode));
  };

  const render = (q: Q) => (
    <Question key={q.id} q={q} value={values[q.id]} error={fieldErrors?.[q.id]} onChange={(v) => change(q.id, v)} />
  );

  return (
    <section className={styles.card} aria-labelledby="clarify-title" data-print="hide">
      <div className={styles.head}>
        <MessageCircleQuestion size={26} aria-hidden="true" className={styles.headIcon} />
        <div>
          <h2 id="clarify-title">A few quick questions</h2>
          <p className={styles.lead}>
            The answers are filled in with suggestions. Change anything that's wrong, then
            continue: what you see is what gets planned.
          </p>
        </div>
      </div>
      <form onSubmit={submit("continue")} noValidate>
        {required.length > 0 && <div className={styles.grid}>{required.map(render)}</div>}
        {optional.length > 0 && (
          <details className={styles.optional} open={required.length === 0}>
            <summary>
              <span>Personalise (optional)</span>
              <ChevronDown size={18} aria-hidden="true" className={styles.chev} />
            </summary>
            <div className={styles.grid}>{optional.map(render)}</div>
          </details>
        )}
        <div className={styles.actions}>
          <button type="submit" className={styles.primary} disabled={busy}>
            {busy ? "Planning…" : "Continue"}
          </button>
          <button type="button" className={styles.secondary} disabled={busy} onClick={submit("suggestions")}>
            {suggestionsLabel(touched)}
          </button>
        </div>
      </form>
    </section>
  );
}
