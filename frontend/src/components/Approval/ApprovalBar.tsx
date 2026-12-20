import { Check, MessageSquarePlus, Send, X } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import styles from "./ApprovalBar.module.css";

export const QUICK_CHANGES = ["Cheaper hotel", "Fewer places", "More beach time", "Skip flights"];

interface Props {
  busy: boolean;
  revision: number;
  maxRevisions: number;
  onApprove: () => void;
  onRequestChanges: (feedback: string) => void;
}

/** Sticky bar while a draft waits for approval: approve, or describe changes. */
export function ApprovalBar({ busy, revision, maxRevisions, onApprove, onRequestChanges }: Props) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [chips, setChips] = useState<string[]>([]);
  const id = useId();
  const left = Math.max(maxRevisions - revision, 0);

  const feedback = [...chips, text.trim()].filter(Boolean).join(". ");

  const toggle = (chip: string) =>
    setChips((c) => (c.includes(chip) ? c.filter((x) => x !== chip) : [...c, chip]));

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (feedback && !busy) onRequestChanges(feedback);
  };

  return (
    <aside className={styles.bar} aria-label="Review the draft" data-print="hide">
      <div className={styles.inner}>
        <div className={styles.row}>
          <p className={styles.question}>
            <strong>{busy ? "Updating your plan…" : "Happy with this draft?"}</strong>
            <span>
              {left > 0 ? `${left} revision${left === 1 ? "" : "s"} left` : "Last revision: changes now end the plan"}
            </span>
          </p>
          <div className={styles.buttons}>
            <button
              type="button"
              className={styles.secondary}
              aria-expanded={open}
              aria-controls={`${id}-changes`}
              disabled={busy}
              onClick={() => setOpen((o) => !o)}
            >
              {open ? <X size={17} aria-hidden="true" /> : <MessageSquarePlus size={17} aria-hidden="true" />}
              {open ? "Close" : "Request changes"}
            </button>
            <button type="button" className={styles.primary} disabled={busy} onClick={onApprove}>
              <Check size={18} aria-hidden="true" /> Approve plan
            </button>
          </div>
        </div>
        {open && (
          <form id={`${id}-changes`} className={styles.changes} onSubmit={submit}>
            <div className={styles.quick} role="group" aria-label="Quick changes">
              {QUICK_CHANGES.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  role="checkbox"
                  aria-checked={chips.includes(chip)}
                  className={`${styles.chip} ${chips.includes(chip) ? styles.chipOn : ""}`}
                  onClick={() => toggle(chip)}
                >
                  {chips.includes(chip) && <Check size={14} aria-hidden="true" />}
                  {chip}
                </button>
              ))}
            </div>
            <div className={styles.feedback}>
              <label htmlFor={`${id}-text`} className="visually-hidden">
                Describe the changes you want
              </label>
              <input
                id={`${id}-text`}
                maxLength={1000}
                value={text}
                placeholder="Anything else? e.g. add a day in Konark"
                onChange={(e) => setText(e.target.value)}
              />
              <button type="submit" className={styles.primary} disabled={busy || !feedback}>
                <Send size={16} aria-hidden="true" /> Send changes
              </button>
            </div>
          </form>
        )}
      </div>
    </aside>
  );
}
