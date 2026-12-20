"""Review: check the specialist results of this pass and re-dispatch the bad ones.

Deterministic checks run first and cost no tokens:
- a specialist that was dispatched has no result, or failed      -> redo
- the result never mentions the destination                      -> redo
- status "partial"                                               -> accept, note it,
  unless the missing information is critical (no facts at all, no hotel price when
  the user gave a budget, no temperature in a forecast)          -> redo
Only if nothing needs a redo does an optional, cheap LLM check (ReviewVerdict) look for
results about the wrong place, dates or travellers.

A redo is a new Send to the same specialist with an instruction saying what was wrong.
After `max_review_rounds` rounds, remaining problems become `review_issues`, which the
budget, itinerary and final answer show, so missing data is stated, not hidden.

The review fails open: if the LLM check errors, results are accepted. It is a quality
check, not a security control (the guardrail is the one that fails closed).
"""

import logging
import re
from dataclasses import dataclass

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import Settings
from app.graph.nodes.common import constraints_text, results_text
from app.graph.nodes.specialists import PERMANENT_ERRORS
from app.graph.state import TravelState
from app.observability import provider_error_code
from app.schemas import SPECIALISTS, ReviewVerdict

logger = logging.getLogger("app.graph.review")

# Words that don't identify a place on their own ("North Goa" -> "goa").
_GENERIC_PLACE_WORDS = frozenset(
    {"north", "south", "east", "west", "new", "old", "city", "port", "san", "the", "and"}
)
_MONEY = re.compile(
    r"(₹|\brs\.?|\binr\b|\$|\busd\b|€|\beur\b|£)\s*\d"  # ₹2,500 / Rs. 2500 / $40
    r"|\d[\d,.]*\s*(₹|\binr\b|\brs\b)",  # 2500 INR
    re.I,
)
_TEMPERATURE = re.compile(r"-?\d+(\.\d+)?\s*°|\b-?\d+(\.\d+)?\s*(c|f)\b", re.I)

REVIEW_SYSTEM = """\
You check a travel team's research before it is used. For each result, decide whether
it is about this trip: the right destination (and origin, for flights), dates and
number of travellers. Ask for a redo only when a result is about the wrong place or
dates, or unrelated to the request. Incomplete but relevant results are acceptable:
never ask for a redo just because a price or detail is missing."""


@dataclass(frozen=True)
class Finding:
    agent: str
    problem: str  # shown to the user if it stays unresolved
    redo: bool
    instruction: str = ""  # sent to the specialist on a redo


def place_words(destination: str) -> list[str]:
    """Words that identify the destination: "North Goa, India" -> ["goa"]."""
    head = destination.split(",")[0].casefold()
    words = [w for w in re.findall(r"[^\W\d_]+", head) if len(w) >= 3]
    specific = [w for w in words if w not in _GENERIC_PLACE_WORDS]
    return specific or words or [head.strip()]


def mentions_destination(result: dict, destination: str, places: list[str] = ()) -> bool:
    """True if the result names the destination, or one of the places within it."""
    text = " ".join(
        [result.get("summary", "")]
        + [f"{f.get('text', '')} {f.get('source', '')}" for f in result.get("facts", [])]
        + list(result.get("sources", []))
    ).casefold()
    words = [w for place in [destination, *places] for w in place_words(place)]
    return any(re.search(rf"\b{re.escape(w)}", text) for w in words)


def _critical_gap(agent: str, result: dict, constraints: dict) -> str | None:
    """What critical information a partial result lacks, or None."""
    facts = " ".join(f.get("text", "") for f in result.get("facts", []))
    if not result.get("facts"):
        return "had no facts from tools"
    if agent == "hotel_agent" and constraints.get("budget_amount") and not _MONEY.search(facts):
        return "had no price per night, which the budget check needs"
    if agent == "weather_agent" and not _TEMPERATURE.search(facts):
        return "had no temperatures"
    return None


def check_results(
    targets: list[str], results: dict, constraints: dict, destination_kind: str = "city"
) -> list[Finding]:
    """Deterministic review of the specialists that ran in this round (no LLM).

    The "mentions the destination" check runs only for a city, or when specific places
    are known: results for a region (Rajasthan) name its cities (Jaipur), which code
    can't map back to the region, so that check is left to the LLM review.
    """
    destination = (constraints or {}).get("destination")
    places = (constraints or {}).get("places") or []
    check_place = destination_kind == "city" or bool(places)
    findings = []
    for agent in targets:
        result = results.get(agent)
        if result is None:
            findings.append(
                Finding(agent, "returned no result", True, "The previous attempt returned nothing.")
            )
            continue
        status, error = result.get("status"), result.get("error") or ""
        if status == "failed":
            if error in PERMANENT_ERRORS:
                findings.append(Finding(agent, f"failed: {error}", redo=False))
            else:
                findings.append(
                    Finding(
                        agent,
                        f"failed: {error or 'no usable result'}",
                        True,
                        f"The previous attempt failed ({error or 'no usable result'}). Try "
                        "again with fewer, more specific tool calls.",
                    )
                )
            continue
        if check_place and destination and not mentions_destination(result, destination, places):
            findings.append(
                Finding(
                    agent,
                    f"did not mention the destination ({destination})",
                    True,
                    f"The previous result was not about {destination}. Research "
                    f"{destination} specifically and name it in the summary.",
                )
            )
            continue
        if status == "partial":
            gap = _critical_gap(agent, result, constraints or {})
            if gap:
                findings.append(
                    Finding(
                        agent,
                        f"partial result {gap}",
                        True,
                        f"The previous result {gap}. Search specifically for that.",
                    )
                )
            else:
                missing = error or "some information was not available from tools"
                findings.append(Finding(agent, f"partial: {missing}", redo=False))
    return findings


def _llm_findings(verdict: ReviewVerdict, reviewable: list[str]) -> list[Finding]:
    findings, seen = [], set()
    for request in verdict.redo:
        if request.agent in reviewable and request.agent not in seen:
            seen.add(request.agent)
            problem = request.problem.strip() or "does not match the request"
            findings.append(
                Finding(
                    request.agent,
                    problem,
                    True,
                    f"A reviewer rejected the previous result: {problem} Fix this.",
                )
            )
    return findings


def make_review_node(llm: BaseChatModel, settings: Settings):
    checker = llm.with_structured_output(
        ReviewVerdict, method="json_schema", strict=True
    ).with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)
    max_rounds = settings.max_review_rounds

    async def llm_check(state: TravelState, reviewable: list[str]) -> list[Finding]:
        subset = {a: r for a, r in (state.get("results") or {}).items() if a in reviewable}
        try:
            verdict = await checker.ainvoke(
                [
                    SystemMessage(content=REVIEW_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Trip constraints: {constraints_text(state)}\n\n"
                            f"Results:\n{results_text({'results': subset})}"
                        )
                    ),
                ]
            )
        except Exception as exc:
            logger.warning(
                "review LLM check failed (%s code=%s): accepting results",
                type(exc).__name__,
                provider_error_code(exc),
            )
            return []
        return _llm_findings(verdict, reviewable)

    async def review(state: TravelState):
        results = state.get("results") or {}
        constraints = state.get("trip_constraints") or {}
        targets = [t["task"] for t in state.get("tasks") or []]
        round_ = state.get("review_round", 0)
        can_redo = round_ < max_rounds

        findings = check_results(
            targets, results, constraints, state.get("destination_kind") or "city"
        )
        if settings.review_llm_enabled and can_redo and not any(f.redo for f in findings):
            reviewable = [a for a in targets if results.get(a, {}).get("status") != "failed"]
            if reviewable:
                findings += await llm_check(state, reviewable)

        redo = [f for f in findings if f.redo] if can_redo else []
        unresolved = []
        for f in findings:
            if not f.redo:
                unresolved.append({"agent": f.agent, "problem": f.problem})
            elif not can_redo:
                note = f"{f.problem} (not fixed after {max_rounds} review round(s))"
                unresolved.append({"agent": f.agent, "problem": note})
        # Issues of agents not reviewed this round (kept from an earlier pass) stay.
        selected = state.get("selected_agents") or []
        kept = [
            issue
            for issue in state.get("review_issues") or []
            if issue["agent"] not in targets and issue["agent"] in selected
        ]

        if redo:
            logger.info(
                "review round %d/%d: re-dispatching %s",
                round_ + 1,
                max_rounds,
                "; ".join(f"{f.agent} ({f.problem})" for f in redo),
            )
        for issue in unresolved:
            logger.info("review accepted with issue: %s %s", issue["agent"], issue["problem"])
        if not findings:
            logger.info("review: all results accepted (%s)", ", ".join(targets) or "none")

        redo.sort(key=lambda f: SPECIALISTS.index(f.agent))
        agents_run = list(state.get("agents_run") or [])
        return {
            "tasks": [{"task": f.agent, "instruction": f.instruction} for f in redo],
            "review_round": round_ + 1 if redo else round_,
            "agents_run": agents_run + [f.agent for f in redo if f.agent not in agents_run],
            "review_issues": kept + unresolved,
        }

    return review
