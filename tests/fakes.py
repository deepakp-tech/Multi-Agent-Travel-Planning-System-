"""A scripted chat model for tests: no network, no API keys."""

from collections import defaultdict, deque
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError


class FakeChatModel:
    """Stands in for ChatGroq.

    `structured` maps a schema name (e.g. "GuardrailDecision") to the answers that
    with_structured_output() returns in order: a dict is validated against the schema
    (an invalid one raises OutputParserException, as the real parser does) and an
    exception instance is raised. `text` holds replies for plain ainvoke() calls.
    `calls` records the schema name or "text" of every call, in order.
    """

    def __init__(
        self,
        structured: dict[str, list[Any]] | None = None,
        text: list[str] | None = None,
    ):
        self.structured = defaultdict(deque, {k: deque(v) for k, v in (structured or {}).items()})
        self.text = deque(text or [])
        self.calls: list[str] = []

    def with_structured_output(self, schema, **_kwargs):
        name = schema.__name__

        async def respond(_messages):
            self.calls.append(name)
            if not self.structured[name]:
                raise AssertionError(f"Unexpected {name} call")
            answer = self.structured[name].popleft()
            if isinstance(answer, BaseException):
                raise answer
            try:
                return schema.model_validate(answer)
            except ValidationError as exc:
                raise OutputParserException(str(exc)) from exc

        return RunnableLambda(respond)

    async def ainvoke(self, _messages, *_args, **_kwargs):
        self.calls.append("text")
        if not self.text:
            raise AssertionError("Unexpected text call")
        return AIMessage(content=self.text.popleft())


def fake_settings(**overrides):
    """Settings with a dummy key, no .env file."""
    from app.config import Settings

    return Settings(_env_file=None, groq_api_key="test-key", **overrides)


BUDGET = {
    "currency": "INR",
    "lines": [
        {
            "item": "Flights for 2",
            "category": "transport",
            "amount": 18000,
            "basis": "estimate",
            "fact_id": None,
        },
        {
            "item": "Hotel 4 nights",
            "category": "stay",
            "amount": 12000,
            "basis": "from_tool",
            "fact_id": "F1",
        },
    ],
    "notes": "Book early.",
}


def itinerary(summary: str = "draft", days: int = 2, city: str = "Goa", **overrides) -> dict:
    """An ItineraryPlan answer for FakeChatModel."""
    return {
        "summary": summary,
        "stops": [{"city": city, "nights": max(days - 1, 0), "arrive_day": 1}],
        "legs": [],
        "days": [
            {
                "day": n,
                "date": None,
                "city": city,
                "title": f"Day {n} in {city}",
                "items": [
                    {
                        "slot": "morning",
                        "kind": "sight",
                        "title": f"Beach walk {n}",
                        "cost": 0,
                        "cost_basis": "estimate",
                        "source_id": None,
                    }
                ],
            }
            for n in range(1, days + 1)
        ],
        "tips": [],
    } | overrides


# A request where everything is known: clarification asks nothing.
FULL_GOA = {
    "origin": "Bhubaneswar",
    "destination": "Goa",
    "start_date": None,
    "travel_month": "2027-01",
    "duration_days": 5,
    "travelers": 2,
    "budget_amount": 40000,
    "budget_currency": "INR",
    "budget_scope": "total",
    "travel_style": None,
    "preferences": [],
    "places": [],
    "interests": ["beaches"],
    "pace": "balanced",
    "stay_type": "hotel",
    "transport_pref": "flight",
    "food_pref": "local cuisine",
}
ALL_AGENTS = ["flight_agent", "hotel_agent", "weather_agent", "experiences_agent"]


def intake(constraints: dict | None = None, kind="city", scope="full_plan", **overrides) -> dict:
    """An IntakeResult answer for FakeChatModel."""
    return {
        "constraints": (FULL_GOA if constraints is None else constraints) | overrides,
        "destination_kind": kind,
        "request_scope": scope,
    }


def plan(agents=ALL_AGENTS) -> dict:
    """A SupervisorPlan answer for FakeChatModel."""
    return {"selected_agents": list(agents), "reasoning": "r"}
