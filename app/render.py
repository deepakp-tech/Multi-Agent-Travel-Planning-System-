"""Markdown rendering of a checked ItineraryPlan (code, not a model).

Used for the draft shown at approval, the final plan and the copied text. Figures keep
their labels ("from tool" with a numbered source, or "estimate"); [n] refers to fact Fn
in the Sources list, the same numbering the UI uses.
"""

from datetime import date

from app.graph.nodes.common import money, numbered_facts

SLOT_LABELS = {
    "morning": "Morning",
    "afternoon": "Afternoon",
    "evening": "Evening",
    "night": "Night",
}


def source_list(results: dict) -> list[dict]:
    """Every specialist fact as a numbered source: [{id, n, agent, text, url}]."""
    return [
        {
            "id": fact_id,
            "n": int(fact_id[1:]),
            "agent": agent,
            "text": fact["text"],
            "url": fact["source"] if str(fact["source"]).startswith("http") else None,
            "tool": None if str(fact["source"]).startswith("http") else fact["source"],
        }
        for fact_id, agent, fact in numbered_facts(results or {})
    ]


def _ref(source_id: str | None) -> str:
    return f" [{source_id[1:]}]" if source_id else ""


def _cost(amount: float | None, basis: str, currency: str, source_id: str | None) -> str:
    if amount is None:
        return "cost not available"
    label = "from tool" if basis == "tool" else "estimate"
    return f"{money(amount, currency)} ({label}){_ref(source_id)}"


def _day_heading(day: dict) -> str:
    parts = [f"Day {day['day']}", day["city"]]
    if day.get("date"):
        parts.append(date.fromisoformat(day["date"]).strftime("%a %d %b %Y"))
    return " · ".join(parts) + f" — {day['title']}"


def render_plan(plan: dict, state) -> str:
    """The plan body in Markdown (the code-written header is added by the caller)."""
    budget = state.get("budget") or {}
    currency = budget.get("currency") or (state.get("trip_constraints") or {}).get(
        "budget_currency"
    )
    results = state.get("results") or {}
    out = ["## Trip summary", plan["summary"]]

    if plan["stops"] or plan["legs"]:
        out.append("## Route")
        if plan["stops"]:
            out.append(
                " → ".join(
                    f"**{s['city']}** ({s['nights']} night{'s' if s['nights'] != 1 else ''})"
                    for s in plan["stops"]
                )
            )
        if plan["legs"]:
            rows = ["| From | To | Mode | Duration | Cost |", "|---|---|---|---|---|"]
            for leg in plan["legs"]:
                cost = _cost(
                    leg["cost"], leg.get("cost_basis", "estimate"), currency, leg["source_id"]
                )
                rows.append(
                    f"| {leg['from_city']} | {leg['to_city']} | {leg['mode']} | "
                    f"{leg['duration'] or 'not available'} | {cost} |"
                )
            out.append("\n".join(rows))

    if plan["days"]:
        out.append("## Day by day")
        for day in plan["days"]:
            items = [
                f"- **{SLOT_LABELS[i['slot']]}** · {i['title']} · "
                f"{_cost(i['cost'], i['cost_basis'], currency, i['source_id'])}"
                for i in day["items"]
            ]
            out.append(f"### {_day_heading(day)}\n" + "\n".join(items))

    if budget:
        out.append("## Budget")
        fact_n = {s["id"]: s["n"] for s in source_list(results)}
        lines = []
        for line in budget.get("lines", []):
            label = "from tool" if line["basis"] == "from_tool" else "estimate"
            ref = f" [{fact_n[line['fact_id']]}]" if line.get("fact_id") in fact_n else ""
            lines.append(f"- {line['item']}: {money(line['amount'], currency)} ({label}){ref}")
        total = f"**Total: {money(budget.get('total'), currency)}** (computed from the lines)"
        if budget.get("limit") is not None:
            total += f" · budget {money(budget['limit'], currency)}"
        if budget.get("over_by"):
            total += f" · **over budget by {money(budget['over_by'], currency)}**"
        elif budget.get("fits"):
            total += " · within budget"
        lines.append(total)
        if budget.get("notes"):
            lines.append(f"\n{budget['notes']}")
        out.append("\n".join(lines))

    weather = (results.get("weather_agent") or {}).get("facts") or []
    if weather:
        ids = {id(f): fid for fid, agent, f in numbered_facts(results) if agent == "weather_agent"}
        out.append("## Weather")
        out.append("\n".join(f"- {f['text']}{_ref(ids.get(id(f)))}" for f in weather))

    if plan["tips"]:
        out.append("## Tips")
        out.append("\n".join(f"- {tip}" for tip in plan["tips"]))

    if plan.get("warnings"):
        out.append("## Plan checks")
        out.append("\n".join(f"- {w}" for w in plan["warnings"]))

    sources = source_list(results)
    if sources:
        out.append("## Sources")
        out.append("\n".join(f"{s['n']}. {s['text']} — {s['url'] or s['tool']}" for s in sources))
    return "\n\n".join(out)
