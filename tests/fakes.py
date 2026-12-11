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
        {"item": "Flights for 2", "amount": 18000, "basis": "estimate", "fact_id": None},
        {"item": "Hotel 4 nights", "amount": 12000, "basis": "from_tool", "fact_id": "F1"},
    ],
    "notes": "Book early.",
}
