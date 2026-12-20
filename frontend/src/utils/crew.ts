/** Rows of the "Your travel crew" panel, in pipeline order. Graph node names map onto
 *  rows (ask_user shares the "Questions" row; human_approval is "Your approval"). */
export type CrewId =
  | "guardrail"
  | "intake"
  | "clarify"
  | "supervisor"
  | "flight_agent"
  | "hotel_agent"
  | "weather_agent"
  | "experiences_agent"
  | "review"
  | "budget_agent"
  | "itinerary_agent"
  | "human_approval"
  | "final_agent";

export interface CrewInfo {
  id: CrewId;
  label: string;
  role: string;
  specialist?: boolean;
}

export const CREW: CrewInfo[] = [
  { id: "guardrail", label: "Safety check", role: "Is this a travel request?" },
  { id: "intake", label: "Request reader", role: "What did you ask for?" },
  { id: "clarify", label: "Questions", role: "Fills the gaps with you" },
  { id: "supervisor", label: "Supervisor", role: "Picks the specialists" },
  { id: "flight_agent", label: "Flights", role: "Fares and routes", specialist: true },
  { id: "hotel_agent", label: "Stays", role: "Hotels and homestays", specialist: true },
  { id: "weather_agent", label: "Weather", role: "Forecast and climate", specialist: true },
  { id: "experiences_agent", label: "Experiences", role: "Sights and food", specialist: true },
  { id: "review", label: "Review", role: "Checks every result" },
  { id: "budget_agent", label: "Budget", role: "Adds up the costs" },
  { id: "itinerary_agent", label: "Itinerary", role: "Builds the day plan" },
  { id: "human_approval", label: "Your approval", role: "You decide" },
  { id: "final_agent", label: "Final plan", role: "Ready to go" },
];

const NODE_TO_ROW: Record<string, CrewId> = { ask_user: "clarify", blocked: "guardrail" };

export function rowFor(node: string): CrewId | null {
  const id = NODE_TO_ROW[node] ?? node;
  return CREW.some((c) => c.id === id) ? (id as CrewId) : null;
}

export function crewLabel(id: string): string {
  return CREW.find((c) => c.id === id)?.label ?? id;
}

export const SPECIALIST_IDS = CREW.filter((c) => c.specialist).map((c) => c.id);
