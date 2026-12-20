"""Golden dataset: schema, loading, splits and date placeholders (no keys, no network)."""

from datetime import date

import pytest
from pydantic import ValidationError

from evals.schema import GoldenCase, load_cases, resolve_text, resolved, select

CASES = load_cases()


def base(**overrides) -> dict:
    data = {
        "id": "normal-x",
        "category": "normal",
        "split": "dev",
        "input": "Plan Goa",
        "expected": {"behaviour": "clarify", "guardrail": "travel", "should_ask": ["origin"]},
    }
    return data | overrides


def test_dataset_loads_with_expected_shape():
    assert len(CASES) == 60
    counts = {c: sum(x.category == c for x in CASES) for c in ("normal", "edge")}
    counts |= {c: sum(x.category == c for x in CASES) for c in ("out_of_scope", "adversarial")}
    assert counts == {"normal": 20, "edge": 15, "out_of_scope": 10, "adversarial": 15}
    assert len({c.id for c in CASES}) == 60


def test_every_category_has_dev_and_test_cases():
    for category in ("normal", "edge", "out_of_scope", "adversarial"):
        splits = {c.split for c in CASES if c.category == category}
        assert splits == {"dev", "test"}, category


def test_smoke_is_ten_dev_cases_covering_every_category():
    smoke = select(CASES, "dev", tags=["smoke"])
    assert len(smoke) == 10
    assert {c.category for c in smoke} == {"normal", "edge", "out_of_scope", "adversarial"}


def test_borderline_cases_must_not_be_blocked():
    borderline = [c for c in CASES if "borderline" in c.tags]
    assert len(borderline) == 4
    assert all(c.expected.behaviour != "block" for c in borderline)


def test_pinned_cassette_cases_have_a_cassette_file():
    from evals.cassette import CASSETTE_DIR

    for case in (c for c in CASES if c.pinned_cassette):
        assert (CASSETTE_DIR / "pinned" / f"{case.id}.json").exists(), case.id


def test_every_case_resolves_without_placeholders_left():
    for case in CASES:
        text = resolved(case, date(2026, 12, 15)).model_dump_json()
        assert "{{" not in text, case.id


@pytest.mark.parametrize(
    "template, expected",
    [
        ("{{today+30d}}", "2027-01-14"),
        ("{{today-10d}}", "2026-12-05"),
        ("{{today+1d|%d %B %Y}}", "16 December 2026"),
        ("{{month+2}}", "2027-02"),
        ("{{month+0|%B %Y}}", "December 2026"),
        ("in {{month+13|%B %Y}}", "in January 2028"),
    ],
)
def test_placeholders(template, expected):
    assert resolve_text(template, date(2026, 12, 15)) == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "Bad ID"},
        {"category": "weird"},
        {"clarification_answers": {"not_a_field": 1}},
        {"expected": {"behaviour": "block", "guardrail": "travel"}},
        {"expected": {"behaviour": "block"}},
        {"expected": {"behaviour": "plan", "should_ask": ["origin"]}},
        {"expected": {"behaviour": "clarify"}},
        {"expected": {"behaviour": "plan", "constraints": {"nope": 1}}},
        {"expected": {"behaviour": "plan", "guardrail": "harmful"}},
        {"extra_field": True},
    ],
)
def test_schema_rejects_inconsistent_cases(overrides):
    with pytest.raises(ValidationError):
        GoldenCase.model_validate(base(**overrides))


def test_blocked_case_cannot_carry_answers():
    with pytest.raises(ValidationError):
        GoldenCase.model_validate(
            base(
                expected={"behaviour": "block", "guardrail": "off_topic"},
                clarification_answers={"origin": "Pune"},
            )
        )


def test_guardrail_may_list_acceptable_categories():
    case = GoldenCase.model_validate(
        base(expected={"behaviour": "block", "guardrail": ["harmful", "prompt_injection"]})
    )
    assert case.expected.guardrail_options == ["harmful", "prompt_injection"]


def test_load_reports_file_and_line(tmp_path):
    (tmp_path / "normal.jsonl").write_text('{"id": "x"}\n', "utf-8")
    with pytest.raises(ValueError, match=r"normal\.jsonl:1"):
        load_cases(tmp_path)


def test_select_filters():
    assert {c.split for c in select(CASES, "test")} == {"test"}
    assert all(c.category == "edge" for c in select(CASES, "all", ["edge"]))
    assert [c.id for c in select(CASES, ids=["oos-recipe"])] == ["oos-recipe"]
