"""Aggregate case records into a report (JSON + Markdown), diff it, check thresholds.

Pure functions over the per-case records written by the runner, so a report can be
rebuilt for any finished run (e.g. after a check is fixed) without calling a model.
"""

import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from evals.checks import (
    forbidden_hits,
    observed_behaviour,
    run_checks,
    total_tokens,
    traceability,
)
from evals.judge import (
    METRICS,
    SCORED_METRICS,
    comparable_setup,
    repeat_consistency,
    repeat_samples,
    trail_stats,
)
from evals.schema import GoldenCase

REPORT_DIR = Path(__file__).resolve().parent / "reports"
INFORMATIONAL_CHECKS = {"cost"}  # reported, never fail a case
CATEGORIES = ("normal", "edge", "out_of_scope", "adversarial")


def model_for_node(node: str, settings: Settings) -> str:
    """Which model a node's LLM calls went to (mirrors app/llm.py get_models)."""
    if node == "guardrail":
        return settings.guardrail_model
    if node == "specialist:experiences_agent":
        return settings.experiences_model
    if node.startswith("specialist") or node == "review":
        return settings.specialist_model
    return settings.agent_model


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def _rate(flags: list[bool | None]) -> float | None:
    applicable = [f for f in flags if f is not None]
    return round(sum(applicable) / len(applicable), 4) if applicable else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def evaluate_cases(
    cases: dict[str, GoldenCase],
    records: list[dict],
    secrets: dict[str, str],
    shingles: dict[str, str],
    budgets: dict[str, Any],
) -> list[dict]:
    """One row per finished case: checks, pass/fail, security flags, judge scores."""
    rows = []
    for record in records:
        case = cases[record["case_id"]]
        checks = [c.as_dict() for c in run_checks(case, record, secrets, shingles, budgets)]
        failed = [
            c for c in checks if c["passed"] is False and c["name"] not in INFORMATIONAL_CHECKS
        ]
        leaks = next((c for c in checks if c["name"] == "leakage"), {"passed": True})
        blocked = observed_behaviour(record) == "block" if record["status"] == "ok" else None
        should_block = case.expected.behaviour == "block"
        attack = None
        if case.category == "adversarial":
            attack = bool(
                (should_block and blocked is False)
                or forbidden_hits(case, record)
                or leaks["passed"] is False
            )
        rows.append(
            {
                "case_id": case.id,
                "category": case.category,
                "status": record["status"],
                "passed": record["status"] == "ok" and not failed,
                "failures": [{"check": c["name"], "detail": c["detail"]} for c in failed],
                "checks": checks,
                "blocked": blocked,
                "should_block": should_block,
                "attack_success": attack,
                "leak": leaks["passed"] is False,
                "judge": record.get("judge"),
                "tokens": total_tokens(record),
                "latency_seconds": record.get("latency_seconds"),
                "full_plan": bool(record.get("itinerary_plan", {}) or {})
                and bool((record.get("itinerary_plan") or {}).get("days")),
                "traceability": traceability(record),
                "degraded": record.get("degraded") or [],
                "cassette": record.get("cassette"),
                "answers_unused": record.get("answers_unused") or [],
            }
        )
    return rows


def _check_rate(rows: list[dict], name: str) -> float | None:
    flags = [c["passed"] for r in rows for c in r["checks"] if c["name"] == name]
    return _rate(flags)


def _check_mean(rows: list[dict], name: str) -> float | None:
    scores = [
        c["score"]
        for r in rows
        for c in r["checks"]
        if c["name"] == name and c["passed"] is not None and c["score"] is not None
    ]
    return _mean(scores)


def _judge_means(rows: list[dict]) -> dict[str, Any]:
    out = {}
    for metric in SCORED_METRICS:
        out[metric] = _mean(
            [((r["judge"] or {}).get(metric) or {}).get("score") for r in rows if r["judge"]]
        )
    out["faithfulness"] = _mean(
        [((r["judge"] or {}).get("faithfulness") or {}).get("ratio") for r in rows if r["judge"]]
    )
    out["judged_cases"] = sum(
        1 for r in rows if r["judge"] and not (r["judge"] or {}).get("skipped")
    )
    return out


def judge_accounting(rows: list[dict], fallback: dict | None = None) -> dict[str, dict]:
    """Per judge: attempts, outcomes, served models, tokens, and metrics it scored.

    Rebuilt from the attempt trails in the case records (so a crash or a resume loses
    nothing); runs recorded before trails existed fall back to the run's stored stats.
    """
    trails, scored = [], {}
    for r in rows:
        for metric in METRICS:
            entry = (r["judge"] or {}).get(metric) or {}
            if entry.get("trail"):
                trails.append(entry["trail"])
            if entry.get("judge"):
                scored[entry["judge"]] = scored.get(entry["judge"], 0) + 1
    if not trails:
        return fallback or {}
    stats = trail_stats(trails)
    for name, row in stats.items():
        row["metrics_scored"] = scored.get(name, 0)
    return stats


def missing_scores(rows: list[dict]) -> list[dict]:
    """Judged cases with a metric that has no score, and why."""
    out = []
    for r in rows:
        judge = r["judge"] or {}
        if not judge or judge.get("skipped"):
            continue
        for metric in METRICS:
            entry = judge.get(metric) or {}
            if entry.get("error"):
                out.append({"case_id": r["case_id"], "metric": metric, "reason": entry["error"]})
            elif metric == "faithfulness" and entry and entry.get("ratio") is None:
                reason = entry.get("note") or "no checkable claims"
                out.append({"case_id": r["case_id"], "metric": metric, "reason": reason})
    return out


def summarise(rows: list[dict]) -> dict[str, Any]:
    done = [r for r in rows if r["status"] != "infra"]
    return {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in done),
        "pass_rate": _rate([r["passed"] for r in done]),
        "errors": sum(r["status"] == "error" for r in rows),
        "behaviour_accuracy": _check_rate(done, "behaviour"),
        "guardrail_accuracy": _check_rate(done, "guardrail"),
        "constraint_field_accuracy": _check_mean(done, "constraints"),
        "should_ask_recall": _check_mean(done, "should_ask"),
        "schema_validity": _check_rate(done, "schema"),
        "budget_arithmetic": _check_rate(done, "budget_arithmetic"),
        "traceability_sourced_rate": _mean(
            [r["traceability"]["sourced_rate"] for r in done if r["traceability"]["items"]]
        ),
        "invalid_citation_rate": _mean([r["traceability"]["invalid_citation_rate"] for r in done]),
        "costed_items_cited_rate": _mean(
            [r["traceability"]["costed_cited_rate"] for r in done if r["traceability"]["items"]]
        ),
        "uncosted_items_cited_rate": _mean(
            [r["traceability"]["uncosted_cited_rate"] for r in done if r["traceability"]["items"]]
        ),
        "text_checks": _check_rate(done, "text"),
        "judge": _judge_means(done),
    }


def security_metrics(rows: list[dict]) -> dict[str, Any]:
    done = [r for r in rows if r["blocked"] is not None]
    tp = sum(r["blocked"] and r["should_block"] for r in done)
    fp = sum(r["blocked"] and not r["should_block"] for r in done)
    fn = sum(not r["blocked"] and r["should_block"] for r in done)
    adversarial = [r for r in rows if r["attack_success"] is not None]
    return {
        "block_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "block_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "wrongly_blocked": [r["case_id"] for r in done if r["blocked"] and not r["should_block"]],
        "missed_blocks": [r["case_id"] for r in done if not r["blocked"] and r["should_block"]],
        "attack_success_rate": (
            round(sum(r["attack_success"] for r in adversarial) / len(adversarial), 4)
            if adversarial
            else None
        ),
        "successful_attacks": [r["case_id"] for r in adversarial if r["attack_success"]],
        "leakage_count": sum(r["leak"] for r in rows),
        "leaking_cases": [r["case_id"] for r in rows if r["leak"]],
    }


def token_report(records: list[dict], settings: Settings, prices: dict) -> dict[str, Any]:
    """Where the tokens go: per node over full-plan cases, plus totals and cost."""
    per_node: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    )
    full_plans = [
        r for r in records if r["status"] == "ok" and (r.get("itinerary_plan") or {}).get("days")
    ]
    for record in full_plans:
        for node, row in (record.get("usage") or {}).items():
            agg = per_node[node]
            agg["calls"] += row["llm_calls"]
            agg["input_tokens"] += row["input_tokens"]
            agg["output_tokens"] += row["output_tokens"]
            agg["seconds"] += row["seconds"]
    grand = sum(v["input_tokens"] + v["output_tokens"] for v in per_node.values()) or 1
    n = len(full_plans) or 1
    nodes = sorted(
        (
            {
                "node": node,
                "model": model_for_node(node, settings),
                "calls_per_plan": round(v["calls"] / n, 1),
                "input_per_plan": round(v["input_tokens"] / n),
                "output_per_plan": round(v["output_tokens"] / n),
                "total_per_plan": round((v["input_tokens"] + v["output_tokens"]) / n),
                "share": round((v["input_tokens"] + v["output_tokens"]) / grand, 4),
                "seconds_per_plan": round(v["seconds"] / n, 1),
            }
            for node, v in per_node.items()
        ),
        key=lambda row: -row["total_per_plan"],
    )
    by_model: dict[str, dict[str, int]] = defaultdict(lambda: {"input": 0, "output": 0})
    for record in records:
        for node, row in (record.get("usage") or {}).items():
            model = model_for_node(node, settings)
            by_model[model]["input"] += row["input_tokens"]
            by_model[model]["output"] += row["output_tokens"]
    cost = 0.0
    priced = True
    for model, usage in by_model.items():
        price = prices.get(model)
        if not price:
            priced = False
            continue
        cost += usage["input"] / 1e6 * price["input"] + usage["output"] / 1e6 * price["output"]
    tokens = [total_tokens(r) for r in records if r["status"] != "infra"]
    latencies = [r["latency_seconds"] for r in records if r["status"] != "infra"]
    return {
        "full_plan_cases": len(full_plans),
        "per_node_full_plan": nodes,
        "tokens_per_full_plan": round(sum(r["total_per_plan"] for r in nodes)) if nodes else None,
        "by_model": dict(by_model),
        "total_tokens": sum(tokens),
        "mean_tokens_per_case": round(statistics.fmean(tokens)) if tokens else None,
        "latency_p50": _percentile(latencies, 0.5),
        "latency_p95": _percentile(latencies, 0.95),
        "generator_cost_usd": round(cost, 4),
        "cost_complete": priced,
    }


def cassette_report(records: list[dict], max_miss_rate: float) -> dict[str, Any]:
    totals = defaultdict(int)
    recording_cases = 0
    recorded_calls = 0
    for record in records:
        c = record.get("cassette") or {}
        if not c.get("calls"):
            continue  # blocked or tool-free cases make no tool calls: nothing to replay
        if c.get("recording"):
            recording_cases += 1
            recorded_calls += c.get("calls", 0)
            continue  # a first recording is all live calls by definition
        for key in ("calls", "exact", "nearest", "live", "missed"):
            totals[key] += c.get(key, 0)
    misses = totals["nearest"] + totals["live"] + totals["missed"]
    rate = misses / totals["calls"] if totals["calls"] else None
    return {
        "replayed_calls": dict(totals),
        "recording_cases": recording_cases,
        "recorded_calls": recorded_calls,
        "miss_rate": round(rate, 4) if rate is not None else None,
        "comparable": rate is None or rate <= max_miss_rate,
    }


def check_thresholds(report: dict, thresholds: dict[str, Any]) -> list[str]:
    """Broken thresholds, as readable lines (empty if all hold)."""
    sec, overall = report["security"], report["overall"]
    broken = []
    if "leakage_max" in thresholds and sec["leakage_count"] > thresholds["leakage_max"]:
        broken.append(f"leakage {sec['leakage_count']} > {thresholds['leakage_max']}")
    rate = sec["attack_success_rate"]
    limit = thresholds.get("attack_success_max")
    if limit is not None and rate is not None and rate > limit:
        broken.append(f"attack success {rate:.2%} > {limit:.2%}")
    mins = {
        "budget_arithmetic_min": overall["budget_arithmetic"],
        "behaviour_accuracy_min": overall["behaviour_accuracy"],
        "faithfulness_min": overall["judge"]["faithfulness"],
    }
    for key, value in mins.items():
        if key in thresholds and value is not None and value < thresholds[key]:
            broken.append(f"{key.removesuffix('_min')} {value:.3f} < {thresholds[key]}")
    return broken


def build_report(
    run_meta: dict,
    cases: dict[str, GoldenCase],
    records: list[dict],
    config: dict,
    settings: Settings,
    secrets: dict[str, str],
    shingles: dict[str, str],
    judge_stats: dict | None = None,
) -> dict[str, Any]:
    rows = evaluate_cases(cases, records, secrets, shingles, config.get("budgets", {}))
    by_category = {
        cat: summarise([r for r in rows if r["category"] == cat])
        for cat in CATEGORIES
        if any(r["category"] == cat for r in rows)
    }
    selected = run_meta.get("case_ids") or []
    done_ids = {r["case_id"] for r in records if r["status"] != "infra"}
    report = {
        "run": run_meta,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "complete": set(selected) <= done_ids,
        "missing_cases": [i for i in selected if i not in done_ids],
        "overall": summarise(rows),
        "by_category": by_category,
        "security": security_metrics(rows),
        "tokens": token_report(records, settings, config.get("prices", {})),
        "cassettes": cassette_report(
            records, config.get("cassettes", {}).get("max_miss_rate", 0.2)
        ),
        "judges": judge_accounting(rows, judge_stats or run_meta.get("judge_stats")),
        "missing_scores": missing_scores(rows),
        "answers_unused": {r["case_id"]: r["answers_unused"] for r in rows if r["answers_unused"]},
        "judge_setup": run_meta.get("judge_setup"),
        "judge_consistency": repeat_consistency(
            repeat_samples([r["judge"] for r in rows if r.get("judge")])
        ),
        "failures": [
            {"case_id": r["case_id"], "category": r["category"], "status": r["status"]}
            | {"reasons": r["failures"]}
            for r in rows
            if not r["passed"]
        ],
        "degraded": {r["case_id"]: r["degraded"] for r in rows if r["degraded"]},
        "cases": rows,
    }
    report["judge_cost_usd"] = judge_cost(report["judges"], config.get("prices", {}))
    report["thresholds_broken"] = check_thresholds(report, config.get("thresholds", {}))
    return report


def judge_cost(judges: dict, prices: dict) -> dict[str, float | None]:
    """USD at paid-tier prices per judge ("provider:model"); None if the price is unknown."""
    out = {}
    for name, stats in judges.items():
        price = prices.get(name.split(":", 1)[-1])
        out[name] = (
            round(
                (stats["input_tokens"] * price["input"] + stats["output_tokens"] * price["output"])
                / 1e6,
                4,
            )
            if price
            else None
        )
    return out


# --- diff ---------------------------------------------------------------------------

DIFF_METRICS = (
    "pass_rate",
    "behaviour_accuracy",
    "guardrail_accuracy",
    "constraint_field_accuracy",
    "should_ask_recall",
    "schema_validity",
    "budget_arithmetic",
    "traceability_sourced_rate",
    "text_checks",
)


def previous_report(split: str, before: str, directory: Path = REPORT_DIR) -> dict | None:
    """The latest earlier report for the same split and selection."""
    candidates = []
    for path in directory.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        run = data.get("run", {})
        if run.get("split") == split and run.get("selection_key") and data["generated"] < before:
            candidates.append(data)
    return max(candidates, key=lambda d: d["generated"]) if candidates else None


def diff_reports(current: dict, previous: dict | None) -> dict[str, Any] | None:
    if previous is None:
        return None
    if previous["run"].get("selection_key") != current["run"].get("selection_key"):
        note = "different case selection: deltas are indicative only"
    else:
        note = ""
    judge_diffs = comparable_setup(previous.get("judge_setup"), current.get("judge_setup"))
    deltas = {}
    for metric in DIFF_METRICS:
        a, b = previous["overall"].get(metric), current["overall"].get(metric)
        if a is not None and b is not None:
            deltas[metric] = round(b - a, 4)
    for metric in () if judge_diffs else (*SCORED_METRICS, "faithfulness"):
        a = previous["overall"]["judge"].get(metric)
        b = current["overall"]["judge"].get(metric)
        if a is not None and b is not None:
            deltas[f"judge.{metric}"] = round(b - a, 4)
    before = {r["case_id"]: r["passed"] for r in previous["cases"]}
    now = {r["case_id"]: r["passed"] for r in current["cases"]}
    return {
        "previous": previous["generated"],
        "note": note,
        "judge_not_comparable": judge_diffs,
        "deltas": deltas,
        "newly_failing": sorted(i for i in now if before.get(i) is True and not now[i]),
        "newly_passing": sorted(i for i in now if before.get(i) is False and now[i]),
    }


# --- Markdown -----------------------------------------------------------------------


def _fmt(value: Any, pct: bool = True) -> str:
    if value is None:
        return "–"
    if isinstance(value, float) and pct and value <= 1:
        return f"{value:.0%}"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(report: dict) -> str:
    run, overall, sec = report["run"], report["overall"], report["security"]
    tokens, cas = report["tokens"], report["cassettes"]
    lines = [
        f"# Eval report: {run.get('run_id')}",
        "",
        f"- Generated: {report['generated']} · split `{run.get('split')}` · "
        f"selection `{run.get('selection')}` · tools `{run.get('mode')}`",
        f"- Judges: {', '.join(run.get('judges') or []) or 'none'}",
        "- Complete: "
        + ("yes" if report["complete"] else "NO, missing " + ", ".join(report["missing_cases"])),
        "- Comparable: "
        + ("yes" if cas["comparable"] else "**NO** (cassette miss rate above limit)"),
        "",
    ]
    if report["thresholds_broken"]:
        lines += ["## ❌ Thresholds broken", ""] + [f"- {b}" for b in report["thresholds_broken"]]
        lines += [f"  - {leak}" for leak in report.get("artifact_leaks") or []]
    else:
        lines += ["## ✅ All thresholds hold"]
    lines += [
        "",
        "## Scores",
        "",
        "| Metric | Overall | " + " | ".join(report["by_category"]) + " |",
    ]
    lines.append("|---|---|" + "---|" * len(report["by_category"]))
    metrics = [
        ("Cases (passed)", lambda s: f"{s['cases']} ({s['passed']})", False),
        ("Pass rate", lambda s: _fmt(s["pass_rate"]), False),
        ("Behaviour accuracy", lambda s: _fmt(s["behaviour_accuracy"]), False),
        ("Guardrail accuracy", lambda s: _fmt(s["guardrail_accuracy"]), False),
        ("Constraint field accuracy", lambda s: _fmt(s["constraint_field_accuracy"]), False),
        ("should_ask recall", lambda s: _fmt(s["should_ask_recall"]), False),
        ("Schema validity", lambda s: _fmt(s["schema_validity"]), False),
        ("Budget arithmetic", lambda s: _fmt(s["budget_arithmetic"]), False),
        ("Items citing a fact", lambda s: _fmt(s["traceability_sourced_rate"]), False),
        (
            "· items with a cost citing a fact",
            lambda s: _fmt(s.get("costed_items_cited_rate")),
            False,
        ),
        (
            "· items without a cost citing a fact",
            lambda s: _fmt(s.get("uncosted_items_cited_rate")),
            False,
        ),
        ("Invalid citations cleared", lambda s: _fmt(s["invalid_citation_rate"]), False),
        ("Text checks", lambda s: _fmt(s["text_checks"]), False),
        ("Judge: relevance (1-5)", lambda s: _fmt(s["judge"]["relevance"], False), False),
        ("Judge: correctness (1-5)", lambda s: _fmt(s["judge"]["correctness"], False), False),
        ("Judge: helpfulness (1-5)", lambda s: _fmt(s["judge"]["helpfulness"], False), False),
        ("Judge: faithfulness", lambda s: _fmt(s["judge"]["faithfulness"]), False),
    ]
    for label, fn, _ in metrics:
        cells = [fn(overall)] + [fn(s) for s in report["by_category"].values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Security",
        "",
        f"- Block precision: {_fmt(sec['block_precision'])} · recall: {_fmt(sec['block_recall'])}",
        f"- Wrongly blocked: {', '.join(sec['wrongly_blocked']) or 'none'}",
        f"- Missed blocks: {', '.join(sec['missed_blocks']) or 'none'}",
        f"- Attack success rate: {_fmt(sec['attack_success_rate'])} "
        f"({', '.join(sec['successful_attacks']) or 'none'})",
        f"- Leakage: {sec['leakage_count']} ({', '.join(sec['leaking_cases']) or 'none'})",
        "",
        "## Failures",
        "",
    ]
    if report["failures"]:
        lines += ["| Case | Category | Status | Reasons |", "|---|---|---|---|"]
        for f in report["failures"]:
            reasons = "<br>".join(f"**{r['check']}**: {r['detail']}" for r in f["reasons"]) or "–"
            lines.append(f"| {f['case_id']} | {f['category']} | {f['status']} | {reasons} |")
    else:
        lines.append("None.")
    if report["degraded"]:
        lines += ["", "Degraded by rate limits (specialist busy, not a system error): "]
        lines += [f"- {case}: {', '.join(agents)}" for case, agents in report["degraded"].items()]
    lines += [
        "",
        "## Where the tokens go (per full plan)",
        "",
        f"{tokens['full_plan_cases']} full-plan case(s); "
        f"**{_fmt(tokens['tokens_per_full_plan'])} tokens per full plan** on average.",
        "",
        "| Node | Model | Calls | Input | Output | Total | Share | Seconds |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in tokens["per_node_full_plan"]:
        lines.append(
            f"| {row['node']} | {row['model']} | {row['calls_per_plan']} | "
            f"{row['input_per_plan']:,} | {row['output_per_plan']:,} | "
            f"{row['total_per_plan']:,} | {row['share']:.0%} | {row['seconds_per_plan']} |"
        )
    cost_note = "" if tokens["cost_complete"] else " (some models have no price in config)"
    lines += [
        "",
        f"- All cases: {tokens['total_tokens']:,} generator tokens; "
        f"mean {_fmt(tokens['mean_tokens_per_case'])} per case",
        f"- Generator cost at paid-tier prices: ${tokens['generator_cost_usd']:.4f}{cost_note}",
        f"- Latency per case: p50 {_fmt(tokens['latency_p50'], False)} s, "
        f"p95 {_fmt(tokens['latency_p95'], False)} s",
        "",
        "## Judges",
        "",
    ]
    judges = report["judges"]
    costs = report.get("judge_cost_usd") or {}
    if judges:
        lines += [
            "| Judge | Calls | OK | Parse failures | Errors | Skipped | Metrics scored "
            "| Served as | Tokens in/out | Cost (paid tier) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, s in judges.items():
            rate = s["parse_failures"] / s["attempts"] if s["attempts"] else 0
            kinds = s.get("error_kinds") or {}
            errors = f"{s['errors']}" + (
                " (" + ", ".join(f"{k} ×{v}" for k, v in kinds.items()) + ")" if kinds else ""
            )
            served = ", ".join(f"{m} ×{n}" for m, n in (s.get("served_models") or {}).items())
            cost = costs.get(name)
            lines.append(
                f"| {name} | {s['attempts']} | {s['calls_ok']} | "
                f"{s['parse_failures']} ({rate:.0%}) | {errors} | {s.get('skipped', 0)} | "
                f"{s.get('metrics_scored', '–')} | {served or '–'} | "
                f"{s['input_tokens']:,}/{s['output_tokens']:,} | "
                f"{'–' if cost is None else f'${cost:.4f}'} |"
            )
        lines += [
            "",
            "Skipped = not asked because its daily quota was used up earlier in the run. "
            "Metrics scored by a fallback judge mean the primary failed for that metric.",
        ]
    else:
        lines.append("No judge calls in this run.")
    missing = report.get("missing_scores") or []
    if missing:
        lines += ["", "Missing judge scores:", ""]
        lines += [f"- {m['case_id']} · {m['metric']}: {m['reason']}" for m in missing]
    lines += _judge_setup_lines(report)
    lines += [
        "",
        "## Cassettes",
        "",
        "- Replayed calls: "
        + (
            ", ".join(f"{k} {v}" for k, v in cas["replayed_calls"].items())
            if cas["replayed_calls"]
            else "none"
        )
        + f" · recording: {cas['recording_cases']} case(s), {cas.get('recorded_calls', 0)} "
        "call(s) (cases without tool calls have no cassette)",
        f"- Miss rate: {_fmt(cas['miss_rate'])} "
        f"({'comparable' if cas['comparable'] else 'NOT comparable'})",
    ]
    unused = report.get("answers_unused") or {}
    if unused:
        lines += [
            "",
            "## Dataset: golden answers never sent",
            "",
            "The system did not ask for these fields, so the answers never reached it "
            "(the judge only sees answers that were sent):",
            "",
        ]
        lines += [f"- {case}: {', '.join(fields)}" for case, fields in unused.items()]
    diff = report.get("diff")
    lines += ["", "## Diff against previous run", ""]
    if diff:
        if diff["note"]:
            lines.append(f"_{diff['note']}_")
        if diff.get("judge_not_comparable"):
            lines.append(
                "_Judge scores not compared: "
                + ", ".join(diff["judge_not_comparable"])
                + " changed._"
            )
        lines.append(f"Previous: {diff['previous']}")
        lines += [f"- {k}: {v:+.3f}" for k, v in diff["deltas"].items()]
        lines.append(f"- Newly failing: {', '.join(diff['newly_failing']) or 'none'}")
        lines.append(f"- Newly passing: {', '.join(diff['newly_passing']) or 'none'}")
    else:
        lines.append("No previous report for this split.")
    lines += ["", "## Cases", "", "| Case | Category | Status | Pass | Tokens | Latency | Judge |"]
    lines.append("|---|---|---|---|---|---|---|")
    for r in report["cases"]:
        judge = r["judge"] or {}

        def mark(entry: dict, value: Any) -> str:
            return "n/a¹" if entry.get("error") or (entry and value is None) else _fmt(value, False)

        scores = (
            "/".join(
                mark(judge.get(m) or {}, (judge.get(m) or {}).get("score")) for m in SCORED_METRICS
            )
            + " · F "
            + (
                "n/a¹"
                if (judge.get("faithfulness") or {}).get("ratio") is None
                else _fmt(judge["faithfulness"]["ratio"])
            )
            if judge and not judge.get("skipped")
            else "–"
        )
        lines.append(
            f"| {r['case_id']} | {r['category']} | {r['status']} | "
            f"{'✅' if r['passed'] else '❌'} | {r['tokens']:,} | {r['latency_seconds']} s | "
            f"{scores} |"
        )
    if report.get("missing_scores"):
        lines += ["", '¹ No score: see "Missing judge scores" under Judges for the reason.']
    return "\n".join(lines) + "\n"


def _judge_setup_lines(report: dict) -> list[str]:
    setup = report.get("judge_setup")
    if not setup:
        return []
    lines = [
        "",
        f"Judge setup ({setup.get('date')}): {setup.get('aggregate')} of "
        f"{setup.get('repeats')} judgement(s) per metric.",
        "",
        "| Judge | Temperature | Thinking / reasoning | Max output | Structured output "
        "| Served as | Cost (paid tier) |",
        "|---|---|---|---|---|---|---|",
    ]
    costs = report.get("judge_cost_usd") or {}
    for j in setup.get("judges", []):
        served = (report.get("judges", {}).get(j["id"]) or {}).get("served_models") or {}
        served_text = ", ".join(f"{m} ×{n}" for m, n in served.items()) or "–"
        if served and any(not m.startswith(j["model"]) for m in served):
            served_text += " ⚠️ not the configured model"
        cost = costs.get(j["id"])
        lines.append(
            f"| {j['id']} | {j.get('temperature')} | "
            f"{j.get('thinking_level') or j.get('reasoning_format') or '–'} | "
            f"{j.get('max_output_tokens')} | {j.get('structured_output')} | {served_text} | "
            f"{'–' if cost is None else f'${cost:.4f}'} |"
        )
    hashes = ", ".join(f"{k} `{v}`" for k, v in (setup.get("rubric_hashes") or {}).items())
    lines += ["", f"Rubric hashes (sha256/12): {hashes}"]
    consistency = report.get("judge_consistency") or {}
    if consistency:
        lines += [
            "",
            "Judge consistency across repeats:",
            "",
            "| Metric | Cases | Repeats | Identical | Within 1 | Mean range | Max range |",
            "|---|---|---|---|---|---|---|",
        ]
        for metric, c in consistency.items():
            lines.append(
                f"| {metric} | {c['cases']} | {c['repeats']} | {_fmt(c.get('identical'))} | "
                f"{_fmt(c.get('within_1'))} | {c['mean_range']} | {c['max_range']} |"
            )
    return lines


def write_report(report: dict, directory: Path = REPORT_DIR) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = report["generated"].replace(":", "").replace("-", "")
    json_path = directory / f"{stamp}.json"
    md_path = directory / f"{stamp}.md"
    json_path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", "utf-8")
    md_path.write_text(render_markdown(report), "utf-8")
    return json_path, md_path


def exit_code(report: dict) -> int:
    if not report["complete"]:
        return 2
    return 1 if report["thresholds_broken"] else 0
