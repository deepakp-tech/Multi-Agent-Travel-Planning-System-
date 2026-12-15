// Types of the FastAPI responses (app/api/routes.py `_serialize_result`) and SSE events
// (app/api/events.py). Kept by hand: the backend is the source of truth.

export type QuestionKind = "number" | "date" | "choice" | "multi_choice" | "text" | "money";
export type BudgetScope = "total" | "per_person";

export interface MoneyAnswer {
  amount: number;
  currency: string;
  scope: BudgetScope;
}

export interface Question {
  id: string;
  field: string;
  question: string;
  required: boolean;
  kind: QuestionKind;
  options: string[];
  allow_other: boolean;
  suggested_answer: string | number | string[] | MoneyAnswer | null;
  reason_for_suggestion: string;
}

export interface Fact {
  text: string;
  source: string;
}

export type AgentStatus = "ok" | "partial" | "failed";

export interface AgentResult {
  agent: string;
  status: AgentStatus;
  summary: string;
  facts: Fact[];
  sources: string[];
  error: string | null;
}

export type BudgetCategory = "transport" | "stay" | "food" | "local" | "activities" | "other";

export interface BudgetLine {
  item: string;
  category: BudgetCategory;
  amount: number | null;
  basis: "from_tool" | "estimate";
  fact_id: string | null;
  source: string | null;
}

export interface CategoryTotal {
  category: BudgetCategory;
  amount: number;
  tool: number;
  estimate: number;
}

export interface Budget {
  currency: string;
  lines: BudgetLine[];
  notes: string;
  total: number | null;
  limit: number | null;
  fits: boolean | null;
  over_by: number | null;
  verdict: string;
  by_category: CategoryTotal[];
}

export type TravelMode = "flight" | "train" | "car" | "bus" | "other";
export type Slot = "morning" | "afternoon" | "evening" | "night";
export type ItemKind = "sight" | "food" | "stay" | "transport" | "activity";
export type CostBasis = "tool" | "estimate";

export interface Stop {
  city: string;
  nights: number;
  arrive_day: number;
}

export interface Leg {
  from_city: string;
  to_city: string;
  mode: TravelMode;
  duration: string | null;
  cost: number | null;
  source_id: string | null;
  cost_basis: CostBasis;
}

export interface DayItem {
  slot: Slot;
  kind: ItemKind;
  title: string;
  cost: number | null;
  cost_basis: CostBasis;
  source_id: string | null;
}

export interface DayPlan {
  day: number;
  date: string | null;
  city: string;
  title: string;
  items: DayItem[];
}

export interface ItineraryPlan {
  summary: string;
  stops: Stop[];
  legs: Leg[];
  days: DayPlan[];
  tips: string[];
  warnings: string[];
  /** Citations the model wrote, and how many named no real fact (cleared by code). */
  citation_stats?: { cited: number; cleared: number };
}

export interface Source {
  id: string; // "F3"
  n: number; // 3
  agent: string;
  text: string;
  url: string | null;
  tool: string | null;
}

export interface UsageRow {
  node: string;
  runs: number;
  seconds: number;
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
}

export interface TripConstraints {
  origin: string | null;
  destination: string | null;
  start_date: string | null;
  travel_month: string | null;
  duration_days: number | null;
  travelers: number | null;
  budget_amount: number | null;
  budget_currency: string | null;
  budget_scope: BudgetScope | null;
  places: string[];
  interests: string[];
  pace: string | null;
  stay_type: string | null;
  transport_pref: string | null;
  food_pref: string | null;
}

export interface ClarificationRequest {
  type: "clarification";
  questions: Question[];
}

export interface ApprovalRequest {
  type: "approval";
  draft_itinerary: string;
  revision: number;
  max_revisions: number;
}

export interface TravelResult {
  thread_id: string;
  answer: string;
  requires_input: ClarificationRequest | ApprovalRequest | null;
  requires_approval: boolean;
  final: boolean;
  results: Record<string, AgentResult>;
  budget: Budget | Record<string, never>;
  itinerary: string;
  itinerary_plan: ItineraryPlan | null;
  sources: Source[];
  selected_agents: string[];
  agents_run: string[];
  trip_constraints: Partial<TripConstraints>;
  assumptions: string[];
  assumed_fields: string[];
  not_planned: string[];
  review_issues: { agent: string; problem: string }[];
  revision: number;
  revision_limit_reached: boolean;
  guardrail: { category: string; allowed: boolean };
  usage: UsageRow[];
  elapsed_seconds: number;
}

export type StreamEvent =
  | { event: "run_start"; thread_id: string }
  | { event: "node_start"; node: string }
  | { event: "node_end"; node: string; seconds: number; status: "done" | "paused" | "failed" }
  | { event: "specialist_start"; agent: string; redo: boolean }
  | { event: "specialist_end"; agent: string; seconds: number; status: AgentStatus; facts: number }
  | { event: "review_redo"; agents: string[]; round: number }
  | { event: "clarification"; questions: number }
  | { event: "approval"; revision: number }
  | { event: "result"; result: TravelResult }
  | { event: "error"; error: string; request_id: string; status: number };

export interface ClarificationPayload {
  answers: Record<string, unknown>;
  use_suggestions: boolean;
}

export interface ApprovalPayload {
  approved: boolean;
  feedback: string;
}

export function hasBudget(budget: TravelResult["budget"] | undefined): budget is Budget {
  return Boolean(budget && "lines" in budget);
}
