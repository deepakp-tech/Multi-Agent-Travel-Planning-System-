import type { Budget, TripConstraints } from "../types";
import { money, monthLabel, plural } from "./format";

export type ChipIcon = "place" | "people" | "days" | "from" | "when" | "budget" | "interests" | "pace" | "stay" | "food" | "transport";

export interface PlanningChip {
  key: string;
  icon: ChipIcon;
  label: string;
  assumed: boolean; // value came from a suggestion the user didn't confirm
}

/** "Planning for" chips from the final constraints. `assumed` lists question fields
 *  (as the API names them) whose value is a suggestion, not a confirmed answer. */
export function planningChips(c: Partial<TripConstraints>, assumed: string[]): PlanningChip[] {
  const is = (field: string) => assumed.includes(field);
  const chips: PlanningChip[] = [];
  const add = (key: string, icon: ChipIcon, label: string | null | undefined, field = key) => {
    if (label) chips.push({ key, icon, label, assumed: is(field) });
  };
  add("destination", "place", c.destination);
  add("travelers", "people", c.travelers ? plural(c.travelers, "traveller") : null);
  add("duration_days", "days", c.duration_days ? plural(c.duration_days, "day") : null);
  add("origin", "from", c.origin ? `from ${c.origin}` : null);
  const when = c.start_date
    ? `from ${c.start_date}`
    : c.travel_month
      ? `in ${monthLabel(c.travel_month)}`
      : null;
  add("dates", "when", when);
  if (c.budget_amount) {
    const scope = c.budget_scope === "per_person" ? "per person" : "total";
    add("budget", "budget", `${money(c.budget_amount, c.budget_currency)} ${scope}`);
  }
  if (c.places?.length) add("places", "place", c.places.join(", "));
  if (c.interests?.length) add("interests", "interests", c.interests.join(", "));
  add("pace", "pace", c.pace ? `${c.pace} pace` : null);
  add("stay_type", "stay", c.stay_type);
  add("food_pref", "food", c.food_pref && c.food_pref !== "no preference" ? c.food_pref : null);
  add("transport_pref", "transport", c.transport_pref && c.transport_pref !== "any" ? `by ${c.transport_pref}` : null);
  return chips;
}

export type BudgetState =
  | { kind: "over"; overBy: string; total: string; limit: string }
  | { kind: "within"; total: string; limit: string }
  | { kind: "unchecked"; total: string };

export function budgetState(budget: Budget): BudgetState {
  const c = budget.currency;
  const total = money(budget.total, c);
  if (budget.over_by) {
    return { kind: "over", overBy: money(budget.over_by, c), total, limit: money(budget.limit, c) };
  }
  if (budget.fits && budget.limit !== null) return { kind: "within", total, limit: money(budget.limit, c) };
  return { kind: "unchecked", total };
}
