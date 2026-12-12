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

SpecialistName = Literal["flight_agent", "hotel_agent", "weather_agent"]
SPECIALISTS: tuple[SpecialistName, ...] = ("flight_agent", "hotel_agent", "weather_agent")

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
    duration_days: int | None = Field(description="Trip length in days.")
    travelers: int | None = Field(description="Number of people travelling.")
    budget_amount: float | None = Field(description="Budget as a plain number, e.g. 40000.")
    budget_currency: str | None = Field(description="ISO 4217 code, e.g. INR for ₹ or Rs.")
    budget_scope: Literal["total", "per_person"] | None = Field(
        description="Whether the budget covers the whole trip or each person."
    )
    travel_style: str | None = Field(description="e.g. budget, mid-range, luxury, backpacking.")
    preferences: list[str] = Field(description="Explicit wishes such as beaches or vegetarian.")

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
        )


class SupervisorPlan(_Strict):
    """The supervisor's routing decision plus the constraints every agent works from."""

    selected_agents: list[SpecialistName] = Field(
        description="Specialists to run. Budget and itinerary always run afterwards."
    )
    constraints: TripConstraints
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


class BudgetLine(_Strict):
    """One cost item."""

    item: str = Field(description="e.g. Return flights for 2, Hotel 4 nights, Food.")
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
