"""Judge calibration: sample judged outputs for human scoring, then measure agreement.

  python -m evals.calibrate sample RUN_ID [--n 20]   -> evals/calibration/<RUN_ID>/
      human_scores.csv  (one row per case, blank columns to fill with 1-5)
      sheets/<case>.md  (request, answers, plan and facts; judge scores are hidden)
  python -m evals.calibrate report RUN_ID           -> agreement per metric
  python -m evals.calibrate consistency RUN_ID [--n 5] [--repeats 3]
      re-judges n judged cases of the run `repeats` times each (calls the judge API) and
      writes consistency.json: how often repeated judgements agree. Gemini 3.6+ ignores
      temperature, so judge determinism is measured here instead of assumed.

Faithfulness is scored 1-5 by humans with the rubric's bands; the judge's ratio is mapped
to the same bands. Statistics: exact agreement, within-1 agreement, Spearman correlation
and quadratic-weighted kappa (all hand-written: no numpy in this project).
"""

import argparse
import asyncio
import csv
import json
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

from evals.judge import (
    METRICS,
    comparable_setup,
    facts_text,
    faithfulness_band,
    judge_case,
    judge_setup,
    load_rubrics,
    repeat_consistency,
    repeat_samples,
)
from evals.schema import load_cases, resolved

EVALS_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVALS_DIR / "runs"
CALIBRATION_DIR = EVALS_DIR / "calibration"
SCALE = (1, 2, 3, 4, 5)


# --- statistics ----------------------------------------------------------------------


def _ranks(values: list[float]) -> list[float]:
    """Average ranks (ties share the mean of their positions), 1-based."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _pearson(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / (sxx * syy) ** 0.5


def spearman(x: list[float], y: list[float]) -> float | None:
    return _pearson(_ranks(x), _ranks(y))


def quadratic_weighted_kappa(a: list[int], b: list[int], scale=SCALE) -> float | None:
    """Cohen's kappa with quadratic weights for ordinal 1-5 ratings."""
    n, k = len(a), len(scale)
    if n == 0:
        return None
    index = {v: i for i, v in enumerate(scale)}
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        observed[index[x]][index[y]] += 1
    hist_a = [sum(row) for row in observed]
    hist_b = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            weight = (i - j) ** 2 / (k - 1) ** 2
            expected = hist_a[i] * hist_b[j] / n
            num += weight * observed[i][j]
            den += weight * expected
    return None if den == 0 else 1 - num / den


def agreement(judge: list[int], human: list[int]) -> dict[str, Any]:
    n = len(judge)
    if n == 0:
        return {"n": 0}
    exact = sum(a == b for a, b in zip(judge, human, strict=True)) / n
    within_one = sum(abs(a - b) <= 1 for a, b in zip(judge, human, strict=True)) / n
    rho, kappa = spearman(judge, human), quadratic_weighted_kappa(judge, human)
    return {
        "n": n,
        "exact": round(exact, 3),
        "within_1": round(within_one, 3),
        "spearman": None if rho is None else round(rho, 3),
        "qwk": None if kappa is None else round(kappa, 3),
        "judge_mean": round(sum(judge) / n, 2),
        "human_mean": round(sum(human) / n, 2),
    }


# --- sampling ------------------------------------------------------------------------


def judge_scores(record: dict) -> dict[str, int | None]:
    judge = record.get("judge") or {}
    scores = {m: (judge.get(m) or {}).get("score") for m in METRICS if m != "faithfulness"}
    scores["faithfulness"] = faithfulness_band((judge.get("faithfulness") or {}).get("ratio"))
    return scores


def load_records(run_id: str) -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((RUNS_DIR / run_id / "cases").glob("*.json"))
    ]


def sample_records(records: list[dict], n: int = 20, seed: int = 7) -> list[dict]:
    """Stratified by category and by mean judge score (low / mid / high), deterministic."""
    judged = [r for r in records if r.get("judge") and not r["judge"].get("skipped")]
    strata: dict[tuple, list[dict]] = {}
    for record in judged:
        scores = [s for s in judge_scores(record).values() if s is not None]
        mean = sum(scores) / len(scores) if scores else 3
        level = "low" if mean < 2.5 else "mid" if mean < 4 else "high"
        strata.setdefault((record["category"], level), []).append(record)
    rng = random.Random(seed)
    for group in strata.values():
        rng.shuffle(group)
    picked: list[dict] = []
    while len(picked) < min(n, len(judged)):  # round-robin over strata
        for key in sorted(strata):
            if strata[key] and len(picked) < n:
                picked.append(strata[key].pop())
    return picked


def _sheet(record: dict, case) -> str:
    return "\n\n".join(
        [
            f"# {record['case_id']} ({record['category']})",
            f"## Request\n\n{record['input']}",
            "## Clarification answers\n\n```json\n"
            + json.dumps(case.clarification_answers if case else {}, indent=1, ensure_ascii=False)
            + "\n```",
            f"## Revision feedback\n\n{case.revision_feedback}"
            if case and case.revision_feedback
            else "",
            f"## Notes for the evaluator\n\n{case.rubric_notes}"
            if case and case.rubric_notes
            else "",
            "## Plan shown to the user\n\n"
            + (record.get("final_response") or record.get("itinerary") or ""),
            f"## Facts found by the tools\n\n{facts_text(record.get('results') or {})}",
            "Score with the rubrics in evals/rubrics/ (1-5 each).",
        ]
    )


def write_sample(run_id: str, n: int = 20) -> Path:
    records = sample_records(load_records(run_id), n)
    cases = {c.id: c for c in load_cases()}
    out = CALIBRATION_DIR / run_id
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    with (out / "human_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case_id", "category", *METRICS, "notes"])
        for record in records:
            writer.writerow([record["case_id"], record["category"], *[""] * len(METRICS), ""])
            sheet = _sheet(record, cases.get(record["case_id"]))
            (out / "sheets" / f"{record['case_id']}.md").write_text(sheet, "utf-8")
    return out


def calibration_report(run_id: str) -> dict[str, Any]:
    out = CALIBRATION_DIR / run_id
    records = {r["case_id"]: r for r in load_records(run_id)}
    rows = list(csv.DictReader((out / "human_scores.csv").open(encoding="utf-8")))
    result: dict[str, Any] = {}
    for metric in METRICS:
        pairs = []
        for row in rows:
            human = (row.get(metric) or "").strip()
            judged = judge_scores(records.get(row["case_id"], {})).get(metric)
            if human and judged is not None:
                pairs.append((row["case_id"], judged, int(human)))
        stats = agreement([p[1] for p in pairs], [p[2] for p in pairs])
        worst = sorted(pairs, key=lambda p: -abs(p[1] - p[2]))[:5]
        stats["biggest_disagreements"] = [
            {"case_id": c, "judge": j, "human": h} for c, j, h in worst if j != h
        ]
        result[metric] = stats
    (out / "agreement.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return result


async def measure_consistency(
    run_id: str, panel, config: dict, n: int = 5, repeats: int = 3
) -> dict[str, Any]:
    """Re-judge n sampled cases `repeats` times; agreement between the repeats per metric."""
    run_dir = RUNS_DIR / run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    started = date.fromisoformat(meta["started"][:10])
    setup = judge_setup(panel, repeats, date.today().isoformat())
    changed = comparable_setup(
        (meta.get("judge_setup") or {}) | {"repeats": repeats}, setup | {"repeats": repeats}
    )
    cases = {c.id: c for c in load_cases()}
    rubrics = load_rubrics()
    max_chars = config.get("judge", {}).get("max_plan_chars", 12000)
    judgements = []
    for record in sample_records(load_records(run_id), n):
        case = cases.get(record["case_id"])
        if case is None:
            continue
        judgement = await judge_case(
            panel, resolved(case, started), record, rubrics, max_chars, repeats=repeats
        )
        judgements.append(judgement)
    result = {
        "run_id": run_id,
        "judge_setup": setup,
        "differs_from_run": changed,
        "cases": len(judgements),
        "metrics": repeat_consistency(repeat_samples(judgements)),
        "judge_stats": {name: s.as_dict() for name, s in panel.stats.items()},
    }
    out = CALIBRATION_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "consistency.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.calibrate")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("run_id")
    s.add_argument("--n", type=int, default=20)
    r = sub.add_parser("report")
    r.add_argument("run_id")
    c = sub.add_parser("consistency")
    c.add_argument("run_id")
    c.add_argument("--n", type=int, default=5)
    c.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.command == "sample":
        print(f"Wrote {write_sample(args.run_id, args.n)}")
        return 0
    if args.command == "consistency":
        from app.config import configure_ssl, get_settings
        from app.observability import configure_logging
        from evals.run import load_config, make_panel

        configure_ssl()
        configure_logging()
        config, settings = load_config(), get_settings()
        panel = make_panel(config, settings)
        if panel is None:
            print("No judge available (set a judge model and its API key).")
            return 2
        result = asyncio.run(
            measure_consistency(args.run_id, panel, config, args.n, max(2, args.repeats))
        )
        if result["differs_from_run"]:
            changed = ", ".join(result["differs_from_run"])
            print(f"Note: judge setup differs from the run's: {changed}")
        for metric, stats in result["metrics"].items():
            print(metric, json.dumps(stats))
        return 0
    for metric, stats in calibration_report(args.run_id).items():
        print(metric, json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
