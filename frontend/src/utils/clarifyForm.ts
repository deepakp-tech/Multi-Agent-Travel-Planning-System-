import type { ClarificationPayload, MoneyAnswer, Question } from "../types";

/** What a form control holds. Numbers and amounts stay strings while being edited. */
export interface MoneyValue {
  amount: string;
  currency: string;
  scope: MoneyAnswer["scope"];
}
export type FieldValue = string | string[] | MoneyValue;
export type FormValues = Record<string, FieldValue>;

export const DEFAULT_CURRENCY = "INR";

/** Each control starts with the question's suggestion (or empty). */
export function initialValue(q: Question): FieldValue {
  const s = q.suggested_answer;
  switch (q.kind) {
    case "money": {
      const m = s && typeof s === "object" && !Array.isArray(s) ? s : null;
      return {
        amount: m ? String(m.amount) : "",
        currency: m?.currency ?? DEFAULT_CURRENCY,
        scope: m?.scope ?? "total",
      };
    }
    case "multi_choice":
      return Array.isArray(s) ? [...s] : [];
    default:
      return s === null || s === undefined ? "" : String(s);
  }
}

export function initialValues(questions: Question[]): FormValues {
  return Object.fromEntries(questions.map((q) => [q.id, initialValue(q)]));
}

/** The answer to send for one control, or undefined when it is empty. */
export function toAnswer(q: Question, value: FieldValue | undefined): unknown {
  if (value === undefined) return undefined;
  if (q.kind === "money") {
    const m = value as MoneyValue;
    const amount = Number(m.amount.replace(/,/g, ""));
    if (!m.amount.trim() || Number.isNaN(amount)) return undefined;
    return { amount, currency: m.currency, scope: m.scope };
  }
  if (Array.isArray(value)) return value.length ? value : undefined;
  const text = String(value).trim();
  if (!text) return undefined;
  return q.kind === "number" && /^\d+$/.test(text) ? Number(text) : text;
}

export type SubmitMode = "continue" | "suggestions";

/**
 * The resume payload (bug fix, Step 10).
 * - "continue": every control's current value is an answer (shown values count as
 *   confirmed), so edits are never lost.
 * - "suggestions": the fields the user edited are answers; every untouched question
 *   falls back to its suggestion on the server (recorded as an assumption).
 */
export function buildPayload(
  questions: Question[],
  values: FormValues,
  touched: ReadonlySet<string>,
  mode: SubmitMode,
): ClarificationPayload {
  const answers: Record<string, unknown> = {};
  for (const q of questions) {
    if (mode === "suggestions" && !touched.has(q.id)) continue;
    const answer = toAnswer(q, values[q.id]);
    if (answer !== undefined) answers[q.id] = answer;
  }
  return { answers, use_suggestions: mode === "suggestions" };
}

export function suggestionsLabel(touched: ReadonlySet<string>): string {
  return touched.size ? "Use suggestions for unanswered questions" : "Use suggestions";
}

/** Required questions first (2-column grid), optional ones in "Personalise". */
export function splitQuestions(questions: Question[]) {
  return {
    required: questions.filter((q) => q.required),
    optional: questions.filter((q) => !q.required),
  };
}
