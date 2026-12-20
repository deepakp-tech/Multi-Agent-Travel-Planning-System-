"""Step 10: structured itinerary, budget categories and over-budget warning, the
code-written header, title-cased places, and the clarification merge (edited values win)."""

import pytest

from app.graph.nodes.clarify import merge_answers_detailed
from app.graph.nodes.common import budget_warning, money, plan_header
from app.graph.nodes.itinerary import check_plan
from app.graph.nodes.planning import budget_status, totals_by_category
from app.render import render_plan, source_list
from app.schemas import ItineraryPlan, TripConstraints, title_place
from tests.fakes import FULL_GOA, itinerary

ODISHA = FULL_GOA | {
    "destination": "Odisha",
    "origin": "Bengaluru",
    "duration_days": 3,
    "budget_amount": 25000,
    "travel_month": None,
    "start_date": "2027-02-12",
}
RESULTS = {
    "flight_agent": {
        "status": "ok",
        "summary": "",
        "facts": [{"text": "BLR-BBI return ₹27,688 for 2", "source": "https://fares.example/blr"}],
    },
    "experiences_agent": {
        "status": "ok",
        "summary": "",
        "facts": [
            {"text": "Jagannath Temple, Puri", "source": "https://puri.example/temple"},
            {"text": "Konark Sun Temple entry ₹40", "source": "https://asi.example/konark"},
        ],
    },
    "weather_agent": {
        "status": "ok",
        "summary": "",
        "facts": [{"text": "Puri 27°C, clear", "source": "get_forecast"}],
    },
}
OVER_BUDGET = {
    "currency": "INR",
    "lines": [
        {
            "item": "Return flights for 2",
            "category": "transport",
            "amount": 27688,
            "basis": "from_tool",
            "fact_id": "F1",
            "source": "https://fares.example/blr",
        },
        {
            "item": "Hotel 2 nights",
            "category": "stay",
            "amount": 6000,
            "basis": "estimate",
            "fact_id": None,
            "source": None,
        },
    ],
    "notes": "Fly midweek to save.",
    "total": 33688,
    **budget_status(33688, ODISHA, "INR"),
}


def state(**overrides) -> dict:
    return {
        "user_query": "Odisha temples and beaches",
        "trip_constraints": ODISHA,
        "results": RESULTS,
        "budget": OVER_BUDGET,
        "request_scope": "full_plan",
    } | overrides


def plan(**overrides) -> ItineraryPlan:
    base = itinerary("Temples and beaches.", days=3, city="Puri")
    base["legs"] = [
        {
            "from_city": "bengaluru",
            "to_city": "puri",
            "mode": "flight",
            "duration": "2h 20m",
            "cost": 27688,
            "source_id": "F1",
        }
    ]
    base["stops"] = [{"city": "puri", "nights": 2, "arrive_day": 1}]
    base["days"][0]["items"][0] |= {
        "title": "Jagannath Temple",
        "cost_basis": "tool",
        "source_id": "f2",
    }
    base["days"][1]["items"][0] |= {"title": "Mystery fort", "cost_basis": "tool", "cost": 500}
    base["days"][1]["items"][0]["source_id"] = "F99"
    return ItineraryPlan.model_validate(base | overrides)


# --- Part 0: places, budget, header ---------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("odisha", "Odisha"),
        ("bengaluru", "Bengaluru"),
        ("statue of unity", "Statue of Unity"),
        ("McLeod ganj", "McLeod Ganj"),
        ("NYC", "NYC"),
        ("bhubaneswar-puri", "Bhubaneswar-Puri"),
    ],
)
def test_place_names_are_title_cased(raw, expected):
    assert title_place(raw) == expected


def test_constraints_title_case_destination_origin_and_places():
    c = TripConstraints.model_validate(
        FULL_GOA | {"destination": "odisha", "origin": "bengaluru", "places": ["puri", "konark"]}
    )
    assert (c.destination, c.origin, c.places) == ("Odisha", "Bengaluru", ["Puri", "Konark"])


def test_money_uses_the_rupee_sign():
    assert money(27688, "INR") == "₹27,688"
    assert money(100000, "INR") == "₹1,00,000"
    assert money(12345678, "INR") == "₹1,23,45,678"
    assert money(999, "INR") == "₹999"
    assert money(1200000, "USD") == "$1,200,000"
    assert money(1200, "THB") == "THB 1,200"
    assert money(None, "INR") == "not available"


def test_over_budget_is_computed_by_code_per_person_aware():
    over = budget_status(27688, ODISHA | {"budget_amount": 25000, "budget_scope": "total"}, "INR")
    assert over["fits"] is False and over["over_by"] == 2688 and over["limit"] == 25000
    per_person = budget_status(27688, ODISHA | {"budget_scope": "per_person"}, "INR")
    assert per_person["fits"] is True and per_person["limit"] == 50000  # 2 travellers
    assert budget_status(27688, ODISHA | {"budget_amount": None}, "INR")["fits"] is None


def test_budget_categories_split_tool_and_estimate():
    rows = totals_by_category(OVER_BUDGET["lines"])
    assert rows == [
        {"category": "transport", "amount": 27688, "tool": 27688, "estimate": 0},
        {"category": "stay", "amount": 6000, "tool": 0, "estimate": 6000},
    ]


def test_header_shows_over_budget_and_separate_blocks():
    header = plan_header(state(assumptions=["Pace: balanced (suggested, not confirmed)"]))
    blocks = header.split("\n\n")
    assert blocks[0].startswith("**Planning for:** Odisha")
    assert blocks[1] == f"> {budget_warning(OVER_BUDGET)}"
    assert "Over budget by ₹8,688" in blocks[1]
    assert blocks[2].startswith("**Assumptions**")  # its own block, not on the first line
    assert "\n- Pace: balanced" in blocks[2]


def test_header_has_no_budget_warning_when_the_plan_fits():
    fits = OVER_BUDGET | budget_status(20000, ODISHA, "INR")
    assert budget_warning(fits) is None
    assert "Over budget" not in plan_header(state(budget=fits))


def test_continue_with_edits_and_suggestions_keeps_every_edit():
    """Bug 1: edited fields win; only untouched questions fall back to suggestions."""
    questions = [
        q("duration_days", "number", 5, required=True),
        q("budget", "money", {"amount": 25000, "currency": "INR", "scope": "total"}, True),
        q("interests", "multi_choice", ["temples", "beaches"], options=["temples", "beaches"]),
        q("pace", "choice", "balanced", options=["relaxed", "balanced", "packed"]),
    ]
    answers = {
        "duration_days": 6,
        "budget": {"amount": 25000, "currency": "INR", "scope": "per_person"},
        "interests": ["temples", "beaches", "cultural festivals"],
    }
    merged, assumptions, assumed, errors = merge_answers_detailed(
        ODISHA, questions, answers, use_suggestions=True
    )
    assert errors == {}
    assert merged["duration_days"] == 6
    assert merged["budget_scope"] == "per_person"
    assert merged["interests"] == ["temples", "beaches", "cultural festivals"]
    assert assumed == ["pace"] and assumptions == ["Pace: balanced (suggested, not confirmed)"]


def q(field, kind, suggestion, required=False, options=()):
    return {
        "id": field,
        "field": field,
        "question": "?",
        "required": required,
        "kind": kind,
        "options": list(options),
        "allow_other": kind == "multi_choice",
        "suggested_answer": suggestion,
        "reason_for_suggestion": "",
    }


# --- Part A: ItineraryPlan checks and rendering ----------------------------------


def test_plan_source_ids_must_name_real_facts():
    data = check_plan(plan(), state())
    first, second = data["days"][0]["items"][0], data["days"][1]["items"][0]
    assert first["source_id"] == "F2" and first["cost_basis"] == "tool"  # normalised
    assert second["source_id"] is None and second["cost_basis"] == "estimate"  # F99 unknown
    assert data["legs"][0]["source_id"] == "F1" and data["legs"][0]["cost_basis"] == "tool"


def test_plan_places_are_title_cased():
    data = check_plan(plan(), state())
    assert data["legs"][0]["from_city"] == "Bengaluru" and data["stops"][0]["city"] == "Puri"


def test_plan_dates_come_from_the_start_date_only():
    with_start = check_plan(plan(), state())
    assert [d["date"] for d in with_start["days"]] == ["2027-02-12", "2027-02-13", "2027-02-14"]
    no_start = check_plan(plan(), state(trip_constraints=ODISHA | {"start_date": None}))
    assert all(d["date"] is None for d in no_start["days"])


def test_plan_days_are_renumbered_and_mismatches_warned():
    shuffled = itinerary(days=2, city="Puri")
    shuffled["days"][0]["day"], shuffled["days"][1]["day"] = 5, 2
    shuffled["stops"] = [{"city": "Puri", "nights": 4, "arrive_day": 9}]
    data = check_plan(ItineraryPlan.model_validate(shuffled), state())
    assert [d["day"] for d in data["days"]] == [1, 2]
    assert data["days"][0]["title"] == "Day 2 in Puri"  # sorted before renumbering
    assert data["stops"][0]["arrive_day"] == 2  # clamped into the plan
    assert "Day numbers were out of order and have been renumbered." in data["warnings"]
    assert "The plan has 2 days; the trip is 3 days." in data["warnings"]
    assert "The stops add up to 4 nights for a 2-day plan." in data["warnings"]


def test_over_budget_plan_always_says_so_in_its_summary():
    data = check_plan(plan(), state())
    assert "over budget by ₹8,688" in data["summary"]
    fits = OVER_BUDGET | budget_status(20000, ODISHA, "INR")
    assert "over budget" not in check_plan(plan(), state(budget=fits))["summary"]


def test_markdown_is_rendered_from_the_plan():
    data = check_plan(plan(), state())
    md = render_plan(data, state())
    assert md.startswith("## Trip summary\n\nTemples and beaches.")
    assert "**Puri** (2 nights)" in md
    assert "| Bengaluru | Puri | flight | 2h 20m | ₹27,688 (from tool) [1] |" in md
    assert "### Day 1 · Puri · Fri 12 Feb 2027 — Day 1 in Puri" in md
    assert "- **Morning** · Jagannath Temple · ₹0 (from tool) [2]" in md
    assert "- **Morning** · Mystery fort · ₹500 (estimate)" in md  # unknown F99 dropped
    assert "**over budget by ₹8,688**" in md
    assert "- Puri 27°C, clear [4]" in md  # weather facts keep their number
    assert "4. Puri 27°C, clear — get_forecast" in md


def test_sources_are_numbered_like_fact_ids():
    sources = source_list(RESULTS)
    assert [(s["id"], s["n"]) for s in sources] == [("F1", 1), ("F2", 2), ("F3", 3), ("F4", 4)]
    assert sources[0]["url"] == "https://fares.example/blr" and sources[3]["url"] is None
    assert sources[3]["tool"] == "get_forecast"
