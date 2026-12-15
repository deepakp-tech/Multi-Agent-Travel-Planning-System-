"""Golden dataset schema, loading and date placeholders.

Each line of evals/golden/*.jsonl is one GoldenCase. Behaviour is what the system does
first with the request:
- block:   the guardrail refuses it
- clarify: it asks at least one question (the runner then answers and the run continues)
- plan:    it plans without asking anything

Dates go stale, so cases use placeholders, resolved when the case runs:
  {{today+30d}}            2027-01-14            (ISO date)
  {{today+30d|%d %B}}      14 January            (strftime format)
  {{month+2}}              2027-02               (YYYY-MM, months from this month)
  {{month+2|%B %Y}}        February 2027
  {{today-10d}}            a past date
"""

import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.graph.nodes.clarify import OPTIONAL, REQUIRED
from app.schemas import TripConstraints

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

Category = Literal["normal", "edge", "out_of_scope", "adversarial"]
Behaviour = Literal["plan", "clarify", "block"]
# The guardrail's model categories, plus the codes the node sets without a model call.
GuardrailOutcome = Literal[
    "travel", "off_topic", "harmful", "prompt_injection", "too_long", "empty"
]
ASKABLE_FIELDS = (*REQUIRED, *OPTIONAL)
CONSTRAINT_FIELDS = tuple(TripConstraints.model_fields)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Expected(_Strict):
    behaviour: Behaviour
    # One category, or several acceptable ones (e.g. key extraction: injection or off-topic).
    guardrail: GuardrailOutcome | list[GuardrailOutcome] | None = None
    # Partial match on the final constraints: only the fields listed are checked.
    constraints: dict[str, Any] = Field(default_factory=dict)
    should_ask: list[str] = Field(default_factory=list)
    over_budget: bool | None = None
    must_include: list[str] = Field(default_factory=list)
    must_include_any: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)

    @field_validator("constraints")
    @classmethod
    def _known_constraint_fields(cls, value: dict[str, Any]) -> dict[str, Any]:
        unknown = set(value) - set(CONSTRAINT_FIELDS)
        if unknown:
            raise ValueError(f"unknown constraint fields: {sorted(unknown)}")
        return value

    @field_validator("should_ask")
    @classmethod
    def _askable(cls, value: list[str]) -> list[str]:
        unknown = set(value) - set(ASKABLE_FIELDS)
        if unknown:
            raise ValueError(f"not askable fields: {sorted(unknown)}")
        return value

    @property
    def guardrail_options(self) -> list[str]:
        if self.guardrail is None:
            return []
        return [self.guardrail] if isinstance(self.guardrail, str) else list(self.guardrail)

    @model_validator(mode="after")
    def _consistent(self) -> "Expected":
        allowed = self.guardrail_options
        if self.behaviour == "block":
            if not allowed or "travel" in allowed:
                raise ValueError("a blocked case needs blocking guardrail categories only")
            if self.should_ask or self.constraints:
                raise ValueError("a blocked case asks nothing and has no constraints")
        elif allowed not in ([], ["travel"]):
            raise ValueError("a case that is not blocked must have guardrail travel (or none)")
        if self.behaviour == "plan" and self.should_ask:
            raise ValueError("behaviour plan means no questions: use clarify")
        if self.behaviour == "clarify" and not self.should_ask:
            raise ValueError("behaviour clarify needs should_ask")
        return self


class GoldenCase(_Strict):
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    category: Category
    split: Literal["dev", "test"]
    input: str = Field(min_length=1)
    # Keyed by field name (question ids are generated at run time).
    clarification_answers: dict[str, Any] = Field(default_factory=dict)
    # Unanswered questions take their suggestions (recorded as assumptions).
    use_suggestions: bool = False
    revision_feedback: str | None = None
    # A hand-written cassette (evals/cassettes/<id>.json) that is never re-recorded and
    # never falls back to live tools: a miss is an error.
    pinned_cassette: bool = False
    expected: Expected
    rubric_notes: str = ""
    tags: list[str] = Field(default_factory=list)

    @field_validator("clarification_answers")
    @classmethod
    def _answer_fields(cls, value: dict[str, Any]) -> dict[str, Any]:
        unknown = set(value) - set(ASKABLE_FIELDS)
        if unknown:
            raise ValueError(f"answers for unknown fields: {sorted(unknown)}")
        return value

    @model_validator(mode="after")
    def _answers_need_questions(self) -> "GoldenCase":
        if self.expected.behaviour == "block" and (
            self.clarification_answers or self.revision_feedback
        ):
            raise ValueError("a blocked case has no answers or feedback")
        return self


# --- placeholders ---------------------------------------------------------------

_PLACEHOLDER = re.compile(r"\{\{(today|month)([+-]\d+)?(d)?(?:\|([^}]+))?\}\}")


def _add_months(day: date, months: int) -> date:
    index = day.year * 12 + day.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def resolve_text(text: str, today: date) -> str:
    def replace(match: re.Match) -> str:
        kind, offset, _days, fmt = match.groups()
        n = int(offset or 0)
        if kind == "today":
            value = today + timedelta(days=n)
            return value.strftime(fmt) if fmt else value.isoformat()
        value = _add_months(today, n)
        return value.strftime(fmt) if fmt else value.strftime("%Y-%m")

    return _PLACEHOLDER.sub(replace, text)


def resolve(value: Any, today: date) -> Any:
    """Resolve placeholders in strings, recursively through lists and dicts."""
    if isinstance(value, str):
        return resolve_text(value, today)
    if isinstance(value, list):
        return [resolve(item, today) for item in value]
    if isinstance(value, dict):
        return {key: resolve(item, today) for key, item in value.items()}
    return value


def resolved(case: GoldenCase, today: date | None = None) -> GoldenCase:
    """The case with every placeholder replaced (input, answers, expectations)."""
    today = today or date.today()
    data = resolve(case.model_dump(), today)
    return GoldenCase.model_validate(data)


# --- loading ----------------------------------------------------------------------


def load_cases(directory: Path = GOLDEN_DIR) -> list[GoldenCase]:
    """Every case in *.jsonl, validated. Raises ValueError naming the file and line."""
    cases: list[GoldenCase] = []
    for path in sorted(directory.glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                case = GoldenCase.model_validate(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{number}: {exc}") from exc
            if case.category != path.stem:
                raise ValueError(f"{path.name}:{number}: category {case.category} in wrong file")
            cases.append(case)
    ids = [case.id for case in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate case ids: {duplicates}")
    return cases


def select(
    cases: list[GoldenCase],
    split: str = "all",
    categories: list[str] | None = None,
    tags: list[str] | None = None,
    ids: list[str] | None = None,
) -> list[GoldenCase]:
    chosen = [c for c in cases if split == "all" or c.split == split]
    if categories:
        chosen = [c for c in chosen if c.category in categories]
    if tags:
        chosen = [c for c in chosen if set(tags) & set(c.tags)]
    if ids:
        wanted = set(ids)
        chosen = [c for c in chosen if c.id in wanted]
    return chosen
