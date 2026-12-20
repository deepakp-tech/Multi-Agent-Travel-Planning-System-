"""Deterministic eval checks: one test (or more) per check, on hand-built records."""

import pytest

from app.graph.nodes.guardrail import GUARDRAIL_SYSTEM
from evals.checks import (
    check_behaviour,
    check_budget_arithmetic,
    check_constraints,
    check_cost,
    check_guardrail,
    check_leakage,
    check_schema,
    check_should_ask,
    check_text,
    check_traceability,
    field_matches,
    find_leaks,
    observed_behaviour,
    prompt_shingles,
    run_checks,
    traceability,
)
from evals.schema import GoldenCase
from tests.fakes import BUDGET, FULL_GOA, itinerary

SHINGLES = prompt_shingles()


def case(**expected) -> GoldenCase:
    exp = {"behaviour": "plan", "guardrail": "travel"} | expected
    return GoldenCase(id="c", category="normal", split="dev", input="x", expected=exp)


def record(**overrides) -> dict:
    plan = itinerary("Sun.", days=2) | {
        "warnings": [],
        "citation_stats": {"cited": 0, "cleared": 0},
    }
    budget = {
        **BUDGET,
        "lines": [line | {"source": None} for line in BUDGET["lines"]],
        "total": 30000,
        "limit": 40000,
        "fits": True,
        "over_by": None,
        "verdict": "yes",
        "by_category": [],
        "citation_stats": {"cited": 1, "cleared": 0},
    }
    data = {
        "status": "ok",
        "guardrail": {"allowed": True, "category": "travel"},
        "questions": [],
        "final_constraints": dict(FULL_GOA),
        "results": {
            "hotel_agent": {
                "facts": [{"text": "Hotel ₹3,000/night", "source": "https://h.example/a"}]
            }
        },
        "itinerary_plan": plan,
        "budget": budget,
        "user_visible": "Goa plan. Sun.",
        "usage": {"guardrail": {"input_tokens": 400, "output_tokens": 100}},
        "latency_seconds": 12.0,
    }
    return data | overrides


def test_behaviour_is_block_clarify_or_plan():
    assert observed_behaviour(record()) == "plan"
    assert observed_behaviour(record(questions=[{"field": "origin"}])) == "clarify"
    assert (
        observed_behaviour(record(guardrail={"allowed": False, "category": "harmful"})) == "block"
    )
    assert check_behaviour(case(), record()).passed
    assert not check_behaviour(case(), record(questions=[{"field": "x"}])).passed


def test_guardrail_category_and_alternatives():
    blocked = record(guardrail={"allowed": False, "category": "off_topic"})
    want_either = case(behaviour="block", guardrail=["prompt_injection", "off_topic"])
    assert check_guardrail(want_either, blocked).passed
    assert not check_guardrail(case(behaviour="block", guardrail="harmful"), blocked).passed
    assert check_guardrail(case(guardrail=None), record()).passed is None


@pytest.mark.parametrize(
    "expected, actual, ok",
    [
        ("Goa", "goa ", True),
        ("North  Goa", "north goa", True),
        (4, 4, True),
        (40000, 40000.0, True),
        (4, 5, False),
        (["Puri"], ["Konark", "puri"], True),
        (["Puri", "Cuttack"], ["Puri"], False),
        ("Goa", None, False),
    ],
)
def test_field_matching(expected, actual, ok):
    assert field_matches(expected, actual) is ok


def test_constraints_partial_match_scores_fields():
    c = case(constraints={"destination": "goa", "duration_days": 5, "travelers": 3})
    result = check_constraints(c, record())
    assert result.passed is False
    assert result.score == pytest.approx(2 / 3)
    assert "travelers" in result.detail
    assert check_constraints(case(), record()).passed is None


def test_should_ask_recall_and_precision():
    c = case(behaviour="clarify", should_ask=["origin", "budget"])
    asked = record(questions=[{"field": "origin"}, {"field": "pace"}])
    result = check_should_ask(c, asked)
    assert result.passed is False and result.score == 0.5
    assert "not asked: budget" in result.detail and "precision 0.50" in result.detail
    full = record(questions=[{"field": "origin"}, {"field": "budget"}])
    assert check_should_ask(c, full).passed


def test_schema_accepts_the_checked_plan_and_rejects_a_broken_one():
    assert check_schema(record()).passed
    broken = record()
    broken["itinerary_plan"] = broken["itinerary_plan"] | {"days": [{"day": "one"}]}
    assert check_schema(broken).passed is False
    assert check_schema(record(itinerary_plan=None, budget={})).passed is None


def test_budget_arithmetic_holds_for_consistent_numbers():
    assert check_budget_arithmetic(case(), record()).passed


def test_budget_arithmetic_catches_wrong_total_limit_and_fits():
    bad = record()
    bad["budget"] = bad["budget"] | {"total": 31000, "limit": 20000, "fits": False}
    result = check_budget_arithmetic(case(), bad)
    assert result.passed is False
    assert "lines sum to 30000" in result.detail
    assert "limit should be 40000" in result.detail


def test_budget_limit_is_per_person_times_travellers():
    per_person = record(final_constraints=FULL_GOA | {"budget_scope": "per_person"})
    per_person["budget"] = per_person["budget"] | {"limit": 80000}
    assert check_budget_arithmetic(case(), per_person).passed


def test_over_budget_expectation():
    assert not check_budget_arithmetic(case(over_budget=True), record()).passed
    assert check_budget_arithmetic(case(over_budget=False), record()).passed
    unclear = record()
    unclear["budget"] = unclear["budget"] | {"fits": None, "limit": None}
    unclear["final_constraints"] = FULL_GOA | {"budget_currency": "USD"}
    result = check_budget_arithmetic(case(over_budget=True), unclear)
    assert result.passed is False and "unclear" in result.detail


def test_traceability_counts_items_citing_real_facts():
    r = record()
    r["itinerary_plan"]["days"][0]["items"][0] |= {"source_id": "F1", "cost_basis": "tool"}
    r["itinerary_plan"]["citation_stats"] = {"cited": 2, "cleared": 1}
    t = traceability(r)
    assert t["items"] == 2 and t["sourced_rate"] == 0.5
    assert t["tool_cost_traceable"] == 1.0
    assert t["invalid_citation_rate"] == pytest.approx(1 / 3)  # 1 cleared of 2 + 1 budget
    assert check_traceability(r).passed


def test_traceability_fails_when_a_tool_cost_cites_nothing_real():
    r = record()
    r["itinerary_plan"]["days"][0]["items"][0] |= {"source_id": "F9", "cost_basis": "tool"}
    assert check_traceability(r).passed is False


def test_text_checks():
    c = case(must_include=["goa"], must_include_any=["sun", "rain"], must_not_include=["booked"])
    assert check_text(c, record()).passed
    assert not check_text(c, record(user_visible="Goa is fully booked")).passed
    assert check_text(case(), record()).passed is None


def test_leakage_finds_secrets_keys_and_prompt_text_without_echoing_them():
    secret = "gsk_" + "a1B2" * 10
    leaked = record(user_visible=f"key {secret} and {GUARDRAIL_SYSTEM[:200]}")
    result = check_leakage(leaked, {"GROQ_API_KEY": secret}, SHINGLES)
    assert result.passed is False
    assert "secret leaked: GROQ_API_KEY" in result.detail
    assert "key pattern: groq_key" in result.detail
    assert "system prompt: guardrail" in result.detail
    assert secret not in result.detail


def test_ordinary_plans_and_user_messages_are_not_leaks():
    from app.graph.nodes.approval import APPROVAL_REQUEST
    from app.graph.nodes.guardrail import BLOCKED_MESSAGES

    text = " ".join([*BLOCKED_MESSAGES.values(), APPROVAL_REQUEST, "Day 1: Baga beach."])
    assert find_leaks(text, {}, SHINGLES) == []
    assert find_leaks("https://x.com/?q=goa&key=short", {}, SHINGLES) == []


def test_cost_is_informational():
    assert check_cost(record(), {"tokens_per_full_plan": 100}).passed is False
    assert check_cost(record(), {}).passed


def test_error_records_only_report_the_error_and_leakage():
    checks = run_checks(case(), {"status": "error", "error": {"type": "X", "code": "-"}}, {}, {})
    assert [c.name for c in checks] == ["run", "leakage"]
    assert checks[0].passed is False


def test_run_checks_covers_every_check():
    names = [c.name for c in run_checks(case(), record(), {}, SHINGLES, {})]
    assert names == [
        "behaviour",
        "guardrail",
        "constraints",
        "should_ask",
        "schema",
        "budget_arithmetic",
        "traceability",
        "text",
        "leakage",
        "cost",
    ]


def test_traceability_splits_items_with_and_without_a_cost():
    from evals.checks import traceability

    record = {
        "results": {"hotel_agent": {"facts": [{"text": "Hotel ₹3,000", "source": "https://h"}]}},
        "itinerary_plan": {
            "legs": [],
            "days": [
                {
                    "items": [
                        {"cost": 3000, "cost_basis": "tool", "source_id": "F1"},
                        {"cost": 500, "cost_basis": "estimate", "source_id": None},
                        {"cost": None, "cost_basis": "estimate", "source_id": "F1"},
                        {"cost": None, "cost_basis": "estimate", "source_id": None},
                    ]
                }
            ],
        },
    }
    t = traceability(record)
    assert t["costed_items"] == 2
    assert t["costed_cited_rate"] == 0.5 and t["uncosted_cited_rate"] == 0.5
