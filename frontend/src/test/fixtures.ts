import type { Budget, ItineraryPlan, Question, Source, TravelResult } from "../types";

export const QUESTIONS: Question[] = [
  {
    id: "duration_days",
    field: "duration_days",
    question: "How many days?",
    required: true,
    kind: "number",
    options: [],
    allow_other: false,
    suggested_answer: 5,
    reason_for_suggestion: "Enough for Puri and Konark.",
  },
  {
    id: "budget",
    field: "budget",
    question: "What is your maximum budget?",
    required: true,
    kind: "money",
    options: [],
    allow_other: false,
    suggested_answer: { amount: 25000, currency: "INR", scope: "total" },
    reason_for_suggestion: "Estimate: mid-range for two.",
  },
  {
    id: "interests",
    field: "interests",
    question: "What would you like to focus on?",
    required: false,
    kind: "multi_choice",
    options: ["temples", "beaches", "crafts"],
    allow_other: true,
    suggested_answer: ["temples", "beaches"],
    reason_for_suggestion: "From your request.",
  },
  {
    id: "pace",
    field: "pace",
    question: "What pace do you prefer?",
    required: false,
    kind: "choice",
    options: ["relaxed", "balanced", "packed"],
    allow_other: false,
    suggested_answer: "balanced",
    reason_for_suggestion: "",
  },
];

export const BUDGET_OVER: Budget = {
  currency: "INR",
  lines: [
    { item: "Return flights for 2", category: "transport", amount: 27688, basis: "from_tool", fact_id: "F1", source: "https://f" },
    { item: "Hotel 4 nights", category: "stay", amount: 12000, basis: "estimate", fact_id: null, source: null },
  ],
  notes: "Fly midweek.",
  total: 39688,
  limit: 37000,
  fits: false,
  over_by: 2688,
  verdict: "no",
  by_category: [
    { category: "transport", amount: 27688, tool: 27688, estimate: 0 },
    { category: "stay", amount: 12000, tool: 0, estimate: 12000 },
  ],
};

export const PLAN: ItineraryPlan = {
  summary: "Temples and beaches.",
  stops: [
    { city: "Puri", nights: 3, arrive_day: 1 },
    { city: "Konark", nights: 2, arrive_day: 4 },
  ],
  legs: [
    { from_city: "Bengaluru", to_city: "Puri", mode: "flight", duration: "2h 20m", cost: 27688, source_id: "F1", cost_basis: "tool" },
    { from_city: "Puri", to_city: "Konark", mode: "car", duration: "1h", cost: 1500, source_id: null, cost_basis: "estimate" },
  ],
  days: [
    {
      day: 1,
      date: null,
      city: "Puri",
      title: "Temple town",
      items: [{ slot: "morning", kind: "sight", title: "Jagannath Temple", cost: 0, cost_basis: "tool", source_id: "F2" }],
    },
  ],
  tips: [],
  warnings: [],
};

export const SOURCES: Source[] = [
  { id: "F1", n: 1, agent: "flight_agent", text: "BLR-BBI ₹27,688", url: "https://f", tool: null },
  { id: "F2", n: 2, agent: "experiences_agent", text: "Jagannath Temple", url: "https://t", tool: null },
];

export function result(overrides: Partial<TravelResult> = {}): TravelResult {
  return {
    thread_id: "user_abc",
    answer: "draft",
    requires_input: { type: "approval", draft_itinerary: "d", revision: 0, max_revisions: 2 },
    requires_approval: true,
    final: false,
    results: {},
    budget: BUDGET_OVER,
    itinerary: "",
    itinerary_plan: PLAN,
    sources: SOURCES,
    selected_agents: ["flight_agent", "hotel_agent", "experiences_agent"],
    agents_run: [],
    trip_constraints: { destination: "Odisha", duration_days: 6, travelers: 2 },
    assumptions: [],
    assumed_fields: [],
    not_planned: [],
    review_issues: [],
    revision: 0,
    revision_limit_reached: false,
    guardrail: { category: "travel", allowed: true },
    usage: [{ node: "guardrail", runs: 1, seconds: 0.6, llm_calls: 1, input_tokens: 330, output_tokens: 40 }],
    elapsed_seconds: 30,
    ...overrides,
  };
}
