import { Check } from "lucide-react";
import { useRef, type KeyboardEvent } from "react";
import styles from "./Clarify.module.css";

interface Props {
  labelId: string;
  options: string[];
  multiple: boolean;
  selected: string[];
  onToggle: (option: string) => void;
  describedBy?: string;
}

/**
 * Chips that behave as a radio group (single) or a set of checkboxes (multiple).
 * Radio groups use a roving tab stop: Tab enters the group, arrow keys move and select.
 * Checkboxes are each a tab stop; Space or Enter toggles (native <button> behaviour).
 */
export function ChipGroup({ labelId, options, multiple, selected, onToggle, describedBy }: Props) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const current = Math.max(
    0,
    options.findIndex((o) => selected.includes(o)),
  );

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (multiple) return;
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = (index + step + options.length) % options.length;
    refs.current[next]?.focus();
    onToggle(options[next]);
  };

  return (
    <div
      role={multiple ? "group" : "radiogroup"}
      aria-labelledby={labelId}
      aria-describedby={describedBy}
      className={styles.chips}
    >
      {options.map((option, i) => {
        const on = selected.includes(option);
        return (
          <button
            key={option}
            ref={(el) => {
              refs.current[i] = el;
            }}
            type="button"
            role={multiple ? "checkbox" : "radio"}
            aria-checked={on}
            tabIndex={multiple || i === current ? 0 : -1}
            className={`${styles.chip} ${on ? styles.chipOn : ""}`}
            onClick={() => onToggle(option)}
            onKeyDown={(e) => onKeyDown(e, i)}
          >
            {on && <Check size={15} aria-hidden="true" />}
            {option}
          </button>
        );
      })}
    </div>
  );
}
