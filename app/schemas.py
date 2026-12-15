"""Typed contracts for everything the LLM returns and the graph passes between nodes.

Every field is required (nullable where "unknown" is a valid answer) because Groq's
strict structured-output mode, which constrains decoding to the schema, requires it.
Graph state stores these as plain JSON dicts (`model_dump(mode="json")`); nodes
validate them back into models where they need typed access.
"""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SpecialistName = Literal["flight_agent", "hotel_agent", "weather_agent", "experiences_agent"]
SPECIALISTS: tuple[SpecialistName, ...] = (
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "experiences_agent",
)

GuardrailCategory = Literal["travel", "off_topic", "harmful", "prompt_injection"]

# Symbols and words the model may echo back instead of an ISO 4217 code.
_CURRENCY_ALIASES = {
    "₹": "INR",
    "RS": "INR",
    "RS.": "INR",
    "RUPEE": "INR",
    "RUPEES": "INR",
    "$": "USD",
    "US$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "৳": "BDT",
}
_ISO_CURRENCY = re.compile(r"^[A-Z]{3}$")
_YEAR_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
Pace = Literal["relaxed", "balanced", "packed"]


# Words that stay lowercase inside a place name ("Statue of Unity", "Hawa Mahal ki Gali").
_SMALL_WORDS = {"of", "the", "and", "ki", "ka", "ke", "de", "la", "da", "du", "on", "in"}


def title_place(value: str | None) -> str | None:
    """Title-case a place name the user or the model wrote in lowercase ("odisha" -> "Odisha").

    Only all-lowercase words change, so "McLeod Ganj" or "NYC" are left as written.
    """
    if value is None:
        return None
    words = value.strip().split()
    out = []
    for i, word in enumerate(words):
        if word != word.lower() or (i > 0 and word in _SMALL_WORDS):
            out.append(word)
        else:
            out.append("-".join(part[:1].upper() + part[1:] for part in word.split("-")))
    return " ".join(out) or None


def normalise_currency(value: object) -> str | None:
    """ISO 4217 code for a code, symbol or word the model returned; None if unknown."""
    if value is None:
        return None
    code = str(value).strip().upper()
    code = _CURRENCY_ALIASES.get(code, code)
    return code if _ISO_CURRENCY.match(code) else None


class _Strict(BaseModel):
    # Class docstrings and Field descriptions are sent to the model inside the JSON
    # schema, so they are written for the model; implementation notes go in comments.
    model_config = ConfigDict(extra="forbid")


# Deliberately no separate `allowed` flag: two fields could disagree, and the node would
# have to guess which one to trust. Only category "travel" is allowed through.
class GuardrailDecision(_Strict):
    """Classification of the user's request."""

    category: GuardrailCategory
    reason: str = Field(description="One short sentence explaining the classification.")

    @property
    def allowed(self) -> bool:
        return self.category == "travel"


class TripConstraints(_Strict):
    """What the user actually asked for. null means "not stated", never a guess."""

    origin: str | None = Field(description="City the traveller starts from.")
    destination: str | None = Field(description="Main destination city or region.")
    start_date: str | None = Field(description="YYYY-MM-DD, only if a date is stated or implied.")
    travel_month: str | None = Field(
        description="YYYY-MM when only a month is given (e.g. 'in January' -> next January)."
    )
    duration_days: int | None = Field(description="Trip length in days.")
    travelers: int | None = Field(description="Number of people travelling.")
    budget_amount: float | None = Field(description="Budget as a plain number, e.g. 40000.")
    budget_currency: str | None = Field(description="ISO 4217 code, e.g. INR for ₹ or Rs.")
    budget_scope: Literal["total", "per_person"] | None = Field(
        description="Whether the budget covers the whole trip or each person."
    )
    travel_style: str | None = Field(description="e.g. budget, mid-range, luxury, backpacking.")
    preferences: list[str] = Field(description="Other explicit wishes, e.g. 'no early flights'.")
    places: list[str] = Field(
        description="Specific cities or towns to visit within the destination."
    )
    interests: list[str] = Field(
        description="What the user wants to do or see, e.g. forts, beaches."
    )
    pace: Pace | None = Field(description="Only if the user says how busy the days should be.")
    stay_type: str | None = Field(description="e.g. hotel, homestay, hostel, heritage hotel.")
    transport_pref: str | None = Field(description="How to get there: flight, train, road, any.")
    food_pref: str | None = Field(description="e.g. vegetarian, vegan, local cuisine.")

    @field_validator("budget_currency", mode="before")
    @classmethod
    def _normalise_currency(cls, value: object) -> str | None:
        return normalise_currency(value)

    @field_validator("start_date")
    @classmethod
    def _iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None  # an unparseable date is treated as "not stated"

    @field_validator("travel_month")
    @classmethod
    def _year_month(cls, value: str | None) -> str | None:
        return value if value is None or _YEAR_MONTH.match(value) else None

    @field_validator("places", "interests", "preferences")
    @classmethod
    def _clean_list(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(v.strip() for v in value if v and v.strip()))[:8]

    # Place names are title-cased here, the one place every source of constraints
    # (intake, clarification answers, revisions) passes through.
    @field_validator("origin", "destination")
    @classmethod
    def _title_place(cls, value: str | None) -> str | None:
        return title_place(value)

    @field_validator("places", mode="after")
    @classmethod
    def _title_places(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(title_place(v) for v in value if title_place(v)))

    @field_validator("duration_days", "travelers")
    @classmethod
    def _positive(cls, value: int | None) -> int | None:
        return value if value is None or value > 0 else None

    @field_validator("budget_amount")
    @classmethod
    def _positive_amount(cls, value: float | None) -> float | None:
        return value if value is None or value > 0 else None

    @model_validator(mode="after")
    def _budget_fields_need_an_amount(self) -> "TripConstraints":
        if self.budget_amount is None:
            self.budget_currency = None
            self.budget_scope = None
        return self

    @classmethod
    def empty(cls) -> "TripConstraints":
        return cls(
            origin=None,
            destination=None,
            start_date=None,
            duration_days=None,
            travelers=None,
            budget_amount=None,
            budget_currency=None,
            budget_scope=None,
            travel_style=None,
            preferences=[],
            travel_month=None,
            places=[],
            interests=[],
            pace=None,
            stay_type=None,
            transport_pref=None,
            food_pref=None,
        )


class IntakeResult(_Strict):
    """What the user's request says about the trip."""

    constraints: TripConstraints
    destination_kind: Literal["city", "region", "country", "unknown"] = Field(
        description="city: one town (Goa counts as a city-sized destination); region: a state "
        "or area with several cities (Rajasthan, Kerala); country; unknown: no destination."
    )
    request_scope: Literal["full_plan", "specific_question"] = Field(
        description="full_plan: plan a trip; specific_question: one narrow question "
        "(what to pack, best time to visit, visa rules)."
    )


class SupervisorPlan(_Strict):
    """The supervisor's choice of specialists for this request."""

    selected_agents: list[SpecialistName] = Field(
        description="Specialists to run. Budget and itinerary always run afterwards."
    )
    reasoning: str = Field(description="One short sentence explaining the choice of agents.")

    @field_validator("selected_agents")
    @classmethod
    def _dedupe_in_canonical_order(cls, value: list[str]) -> list[str]:
        return [name for name in SPECIALISTS if name in value]


# --- specialist agents -----------------------------------------------------------

MAX_SUMMARY_WORDS = 60
MAX_FACTS = 6


def _clip_words(text: str, limit: int) -> str:
    words = text.split()
    return text.strip() if len(words) <= limit else " ".join(words[:limit]) + " …"


class Fact(_Strict):
    """One fact taken from a tool result."""

    text: str = Field(description="The fact, at most 25 words, with any figure exactly as found.")
    source: str = Field(description="URL of the search result, or the tool name for API data.")


class AgentResult(_Strict):
    """Your final answer. Call this once, after using the tools."""

    agent: SpecialistName
    status: Literal["ok", "partial", "failed"] = Field(
        description="ok: found what was needed; partial: some missing; failed: nothing usable."
    )
    summary: str = Field(description=f"At most {MAX_SUMMARY_WORDS} words, from tool results only.")
    facts: list[Fact] = Field(description=f"At most {MAX_FACTS} facts, each with its source.")
    sources: list[str] = Field(description="Every URL or tool name the facts came from.")
    error: str | None = Field(description="What was not available from tools, or null.")

    # Size limits are enforced here rather than in the schema: trimming an over-long
    # answer is cheaper than sending it back to the model for another attempt.
    @field_validator("summary")
    @classmethod
    def _short_summary(cls, value: str) -> str:
        return _clip_words(value, MAX_SUMMARY_WORDS)

    @field_validator("facts")
    @classmethod
    def _few_facts(cls, value: list[Fact]) -> list[Fact]:
        return [fact for fact in value if fact.text.strip() and fact.source.strip()][:MAX_FACTS]

    @model_validator(mode="after")
    def _sources_cover_facts(self) -> "AgentResult":
        merged = [*self.sources, *(fact.source for fact in self.facts)]
        self.sources = list(dict.fromkeys(s.strip() for s in merged if s.strip()))
        return self

    @classmethod
    def failed(cls, agent: SpecialistName, error: str) -> "AgentResult":
        return cls(agent=agent, status="failed", summary="", facts=[], sources=[], error=error)


# --- budget ----------------------------------------------------------------------


BudgetCategory = Literal["transport", "stay", "food", "local", "activities", "other"]
BUDGET_CATEGORIES: tuple[BudgetCategory, ...] = (
    "transport",
    "stay",
    "food",
    "local",
    "activities",
    "other",
)


class BudgetLine(_Strict):
    """One cost item."""

    item: str = Field(description="e.g. Return flights for 2, Hotel 4 nights, Food.")
    category: BudgetCategory = Field(
        description="transport: getting there and between cities; stay; food; "
        "local: taxis and transfers in a city; activities: tickets, tours; other."
    )
    amount: float | None = Field(description="Total for the whole group, in `currency`.")
    basis: Literal["from_tool", "estimate"] = Field(
        description="from_tool only if a specialist fact states this figure; else estimate."
    )
    fact_id: str | None = Field(description="ID of that fact (e.g. F3) when from_tool.")

    # The model cites a fact by its short ID; the code resolves it to the fact's URL
    # (see verify_budget_sources). Copying "F3" is reliable; copying a URL was not.
    @model_validator(mode="after")
    def _from_tool_needs_a_fact(self) -> "BudgetLine":
        if self.basis == "from_tool" and not (self.fact_id or "").strip():
            self.basis = "estimate"
        if self.basis == "estimate":
            self.fact_id = None
        return self


class BudgetEstimate(_Strict):
    """Cost breakdown for the trip."""

    currency: str = Field(description="ISO 4217 code used for every amount.")
    lines: list[BudgetLine]
    notes: str = Field(description="At most 40 words: main risks and ways to save.")

    @field_validator("currency", mode="before")
    @classmethod
    def _iso(cls, value: object) -> str:
        return normalise_currency(value) or "UNKNOWN"


# --- review (Step 6) -------------------------------------------------------------


class RedoRequest(_Strict):
    """A specialist result that does not answer the trip and must be redone."""

    agent: SpecialistName
    problem: str = Field(description="One sentence: what is wrong, so the agent can fix it.")


class ReviewVerdict(_Strict):
    """Your review of the specialist results."""

    redo: list[RedoRequest] = Field(
        description="Only results about the wrong place, dates or travellers, or unrelated "
        "to the request. Empty if every result is usable, even if incomplete."
    )


# --- revision after human feedback (Step 7) ----------------------------------------


class RerunTask(_Strict):
    """A specialist to run again."""

    agent: SpecialistName
    instruction: str = Field(description="What to do differently, based on the feedback.")


class RevisionPlan(_Strict):
    """How to revise the trip plan after the user's feedback."""

    constraints: TripConstraints = Field(
        description="The previous constraints with the feedback applied; unchanged otherwise."
    )
    rerun: list[RerunTask] = Field(
        description="Specialists whose research the feedback changes. Others keep their results."
    )
    drop: list[SpecialistName] = Field(
        description="Specialists the user no longer wants (e.g. 'skip flights')."
    )
    reasoning: str = Field(description="One short sentence.")


# --- clarifying questions (Step 7b) ----------------------------------------------

QuestionField = Literal[
    "destination",
    "origin",
    "dates",
    "duration_days",
    "travelers",
    "budget",
    "places",
    "interests",
    "pace",
    "stay_type",
    "transport_pref",
    "food_pref",
]
QuestionKind = Literal["number", "date", "choice", "multi_choice", "text", "money"]


class DraftQuestion(_Strict):
    """One clarifying question, with a suggested answer the user can accept."""

    field: QuestionField
    question: str = Field(description="Short, friendly question, at most 15 words.")
    options: list[str] = Field(
        description="3-6 options for destination, places, interests or stay_type; else []."
    )
    suggested_answer: str | None = Field(
        description="A sensible default in the format of the field (see the instructions), "
        "or null if there is no reasonable suggestion."
    )
    reason_for_suggestion: str = Field(
        description="At most 12 words. Budgets: start with 'Estimate:'."
    )


class DraftQuestions(_Strict):
    """Clarifying questions for the fields you were asked about."""

    questions: list[DraftQuestion]


# --- structured itinerary (Step 10) ----------------------------------------------
# The draft, the final plan, the UI and the PDF are all rendered from this structure
# by code. Every source_id must name a real specialist fact (F1, F2, ...): the code
# checks it (see app/graph/nodes/itinerary.py), like the budget's fact IDs.

TravelMode = Literal["flight", "train", "car", "bus", "other"]
Slot = Literal["morning", "afternoon", "evening", "night"]
ItemKind = Literal["sight", "food", "stay", "transport", "activity"]

MAX_PLAN_DAYS = 14
MAX_DAY_ITEMS = 5
MAX_TIPS = 5


class Stop(_Strict):
    """A city where the traveller sleeps."""

    city: str
    nights: int = Field(description="Nights spent here.")
    arrive_day: int = Field(description="Trip day (1-based) of arrival.")

    @field_validator("city")
    @classmethod
    def _title(cls, value: str) -> str:
        return title_place(value) or value


class Leg(_Strict):
    """A journey between two places (including from the starting city)."""

    from_city: str
    to_city: str
    mode: TravelMode
    duration: str | None = Field(description="e.g. '2h 10m', from a fact if one says so.")
    cost: float | None = Field(description="Cost for the group, only if a fact gives it.")
    source_id: str | None = Field(description="Fact ID (e.g. F2) for the cost or duration.")

    @field_validator("from_city", "to_city")
    @classmethod
    def _title(cls, value: str) -> str:
        return title_place(value) or value


class DayItem(_Strict):
    """One thing to do in a day."""

    slot: Slot
    kind: ItemKind
    title: str = Field(description="At most 12 words; name the place from the facts.")
    cost: float | None = Field(description="Cost for the group, or null if unknown.")
    cost_basis: Literal["tool", "estimate"] = Field(
        description="tool only if a fact states this figure (give its source_id)."
    )
    source_id: str | None = Field(description="Fact ID (e.g. F4) this item comes from.")


class DayPlan(_Strict):
    """One day of the trip."""

    day: int
    date: str | None = Field(description="Always null: dates are filled in from the start date.")
    city: str
    title: str = Field(description="At most 8 words.")
    items: list[DayItem] = Field(description=f"2-{MAX_DAY_ITEMS} items in time order.")

    @field_validator("city")
    @classmethod
    def _title(cls, value: str) -> str:
        return title_place(value) or value

    @field_validator("items")
    @classmethod
    def _few_items(cls, value: list[DayItem]) -> list[DayItem]:
        return value[:MAX_DAY_ITEMS]


class ItineraryPlan(_Strict):
    """The day-by-day trip plan."""

    summary: str = Field(description="At most 60 words.")
    stops: list[Stop] = Field(description="Overnight stops in order.")
    legs: list[Leg] = Field(description="Journeys in order, from the starting city if known.")
    days: list[DayPlan] = Field(description="One entry per trip day.")
    tips: list[str] = Field(description=f"At most {MAX_TIPS} short practical tips.")

    @field_validator("summary")
    @classmethod
    def _short_summary(cls, value: str) -> str:
        return _clip_words(value, MAX_SUMMARY_WORDS)

    @field_validator("days")
    @classmethod
    def _cap_days(cls, value: list[DayPlan]) -> list[DayPlan]:
        return value[:MAX_PLAN_DAYS]

    @field_validator("tips")
    @classmethod
    def _few_tips(cls, value: list[str]) -> list[str]:
        return [tip.strip() for tip in value if tip.strip()][:MAX_TIPS]
