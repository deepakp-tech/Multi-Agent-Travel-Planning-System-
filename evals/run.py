"""Eval CLI.

  python -m evals.run --split dev --tags smoke          # the smoke run (make eval-smoke)
  python -m evals.run --split all                       # full run (make eval)
  python -m evals.run --resume RUN_ID                   # continue a stopped run
  python -m evals.run --ids normal-goa-weekend --live   # re-record one case's tools
  python -m evals.run --split test --judge-repeats 3    # median of 3 judgements per metric
  python -m evals.run report RUN_ID                     # rebuild a run's report
  python -m evals.run rejudge RUN_ID                    # re-score a run (no generator calls)
  python -m evals.run judge-models                      # Gemini models GOOGLE_API_KEY can use

Exit codes: 0 all thresholds hold, 1 a threshold is broken, 2 the run is incomplete
(stopped by rate limits / daily caps: resume it later).
"""

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import time
import tomllib
from contextlib import AsyncExitStack
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app.config import Settings, configure_ssl, get_settings
from app.observability import configure_logging
from evals.cassette import CassetteInterceptor
from evals.checks import prompt_shingles
from evals.judge import (
    JudgePanel,
    JudgeUnavailable,
    comparable_setup,
    judge_case,
    judge_setup,
    list_gemini_models,
    load_rubrics,
    make_judge,
)
from evals.report import build_report, diff_reports, exit_code, previous_report, write_report
from evals.runner import build_eval_graph, run_case
from evals.schema import GoldenCase, load_cases, resolved, select
from tools.secret_scan import scan_paths
from tools.secret_scan import secret_values as env_secret_values

EVALS_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVALS_DIR / "runs"
CONFIG_PATH = EVALS_DIR / "config.toml"
SECRET_FIELDS = (
    "groq_api_key",
    "tavily_api_key",
    "aviation_stack_api_key",
    "weather_api_key",
    "google_api_key",
    "database_url",
)

logger = logging.getLogger("evals")


class JudgeSetupChanged(Exception):
    pass


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def secret_values(settings: Settings) -> dict[str, str]:
    """Configured secrets, for leak checks. Held in memory only; never printed."""
    values = {}
    for name in SECRET_FIELDS:
        secret = getattr(settings, name, None)
        value = secret.get_secret_value().strip() if secret is not None else ""
        if len(value) >= 8:
            values[name.upper()] = value
    return values


def selection_key(case_ids: list[str]) -> str:
    return hashlib.sha1(",".join(sorted(case_ids)).encode()).hexdigest()[:10]


def make_panel(config: dict, settings: Settings) -> JudgePanel | None:
    judge_cfg = config.get("judge", {})
    temperature = judge_cfg.get("temperature", 0.0)
    judges = []
    for role in ("primary", "fallback"):
        judge = make_judge(judge_cfg.get(role, {}), settings, temperature)
        if judge is None:
            logger.warning("judge %s unavailable (no model or no API key)", role)
        else:
            judges.append(judge)
    return JudgePanel(judges) if judges else None


def _merge_stats(old: dict, new: dict) -> dict:
    merged = {name: dict(stats) for name, stats in old.items()}
    for name, stats in new.items():
        row = merged.setdefault(name, dict.fromkeys(stats, 0))
        for key, value in stats.items():
            row[key] = row.get(key, 0) + value
    return merged


async def run_cases(
    cases: list[GoldenCase],
    run_dir: Path,
    meta: dict,
    config: dict,
    settings: Settings,
    judge: bool,
) -> bool:
    """Run the cases not yet recorded in run_dir. Returns False if stopped early."""
    run_cfg, cas_cfg = config.get("run", {}), config.get("cassettes", {})
    judge_cfg = config.get("judge", {})
    panel = make_panel(config, settings) if judge else None
    repeats = int(meta.get("judge_repeats", 1))
    setup = judge_setup(panel, repeats, meta["started"][:10]) if panel else None
    if setup and meta.get("judge_setup"):
        diffs = comparable_setup(meta["judge_setup"], setup)
        if diffs:
            raise JudgeSetupChanged(
                f"judge setup changed since this run started ({', '.join(diffs)}): "
                "start a new run instead of resuming"
            )
    elif setup:
        meta["judge_setup"] = setup
    meta["judges"] = panel.names if panel else []
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", "utf-8")
    rubrics = load_rubrics() if panel else {}
    cases_dir = run_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (cases_dir / f"{c.id}.json").exists()]
    logger.info(
        "run %s: %d case(s) to run, %d done", meta["run_id"], len(todo), len(cases) - len(todo)
    )
    completed = True
    async with AsyncExitStack() as stack:
        interceptor = CassetteInterceptor(meta["mode"], cas_cfg.get("nearest_min_similarity", 0.5))
        graph = await build_eval_graph(stack, settings, interceptor)
        for index, case in enumerate(todo, start=1):
            live_case = resolved(case)
            record = await run_case(
                graph, live_case, interceptor, max_phases=run_cfg.get("max_phases", 6)
            )
            if record["status"] == "infra":
                wait = run_cfg.get("infra_retry_wait_seconds", 90)
                logger.warning("case %s hit rate limits; retrying once in %ss", case.id, wait)
                await asyncio.sleep(wait)
                record = await run_case(
                    graph, live_case, interceptor, max_phases=run_cfg.get("max_phases", 6)
                )
                if record["status"] == "infra":
                    logger.warning(
                        "rate limits again: stopping. Resume with --resume %s", meta["run_id"]
                    )
                    completed = False
                    break
            if panel and case.category in judge_cfg.get("categories", ["normal", "edge"]):
                record["judge"] = await judge_case(
                    panel,
                    live_case,
                    record,
                    rubrics,
                    judge_cfg.get("max_plan_chars", 12000),
                    repeats=repeats,
                )
            (cases_dir / f"{case.id}.json").write_text(
                json.dumps(record, indent=1, ensure_ascii=False) + "\n", "utf-8"
            )
            logger.info(
                "[%d/%d] %s: %s, %ss",
                index,
                len(todo),
                case.id,
                record["status"],
                record["latency_seconds"],
            )
            if index < len(todo):
                await asyncio.sleep(run_cfg.get("pause_seconds", 20))
    if panel:
        new_stats = {name: s.as_dict() for name, s in panel.stats.items()}
        meta["judge_stats"] = _merge_stats(meta.get("judge_stats") or {}, new_stats)
    return completed


def load_records(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text("utf-8")) for p in sorted((run_dir / "cases").glob("*.json"))]


async def rejudge_run(run_dir: Path, config: dict, settings: Settings, repeats: int | None) -> int:
    """Judge a finished run's records again with the current judge setup and rubrics.

    No generator calls: the recorded plans, facts and questions are re-used. The previous
    judge setup is kept in meta["judge_setup_history"] (scores are only comparable within
    one setup). Records written before answers were tracked get answers_sent/unused filled
    in from their recorded questions. Returns the number of cases judged.
    """
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    judge_cfg = config.get("judge", {})
    panel = make_panel(config, settings)
    if panel is None:
        raise JudgeUnavailable("no judge available (set a judge model and its API key)")
    repeats = max(1, repeats or meta.get("judge_repeats", 1))
    started = date.fromisoformat(meta["started"][:10])
    cases = {c.id: c for c in load_cases()}
    setup = judge_setup(panel, repeats, date.today().isoformat())
    if meta.get("judge_setup"):
        history = meta.setdefault("judge_setup_history", [])
        history.append(
            meta["judge_setup"] | {"replaced": datetime.now().isoformat(timespec="seconds")}
        )
    meta.update(judge_setup=setup, judges=panel.names, judge_repeats=repeats, judge_stats=None)
    rubrics = load_rubrics()
    judged = 0
    for path in sorted((run_dir / "cases").glob("*.json")):
        record = json.loads(path.read_text("utf-8"))
        case = cases.get(record["case_id"])
        if case is None:
            continue
        live_case = resolved(case, started)
        if "answers_sent" not in record and record.get("questions"):
            asked = {q.get("field") for q in record["questions"]}
            answers = live_case.clarification_answers
            record["answers_sent"] = {f: v for f, v in answers.items() if f in asked}
            record["answers_unused"] = sorted(set(answers) - asked)
        if case.category in judge_cfg.get("categories", ["normal", "edge"]):
            record["judge"] = await judge_case(
                panel,
                live_case,
                record,
                rubrics,
                judge_cfg.get("max_plan_chars", 12000),
                repeats=repeats,
            )
            judged += 1
            logger.info("rejudged %s", case.id)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", "utf-8")
    meta["rejudged"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", "utf-8")
    return judged


def make_report(run_dir: Path, config: dict, settings: Settings) -> tuple[dict, Path]:
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    cases = {c.id: c for c in load_cases()}
    records = [r for r in load_records(run_dir) if r["case_id"] in cases]
    resolved_cases = {r["case_id"]: resolved(cases[r["case_id"]]) for r in records}
    report = build_report(
        meta,
        resolved_cases,
        records,
        config,
        settings,
        secret_values(settings),
        prompt_shingles(),
    )
    report["diff"] = diff_reports(report, previous_report(meta["split"], report["generated"]))
    # The secret scanner over everything this run wrote (records, meta) and the cassettes:
    # catches a key in tool output or logs that the user-visible leakage check can't see.
    leaks = scan_paths(
        [run_dir, EVALS_DIR / "cassettes"],
        env_secret_values() | secret_values(settings),
    )
    report["artifact_leaks"] = [f"{path}:{line}: {kind}" for path, line, kind in leaks]
    if leaks:
        report["thresholds_broken"].append(
            f"secrets in run artifacts or cassettes: {len(leaks)} finding(s)"
        )
    _, md_path = write_report(report)
    return report, md_path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument(
        "command", nargs="?", default="run", choices=["run", "report", "rejudge", "judge-models"]
    )
    parser.add_argument("run_id", nargs="?", help="for `report`")
    parser.add_argument("--split", default="all", choices=["dev", "test", "all"])
    parser.add_argument("--category", action="append", help="repeatable")
    parser.add_argument("--tags", action="append", help="repeatable (any of)")
    parser.add_argument("--ids", action="append", help="repeatable")
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--live", action="store_true", help="re-record tool calls (not pinned)")
    tools.add_argument("--offline", action="store_true", help="replay only; no MCP servers")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--pause", type=float, help="seconds between cases (overrides config)")
    parser.add_argument(
        "--judge-repeats",
        type=int,
        metavar="N",
        help="judge each metric N times and keep the median (default: [judge].repeats or 1)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    configure_ssl()
    configure_logging()
    config = load_config()
    settings = get_settings()

    if args.command == "judge-models":
        try:
            models = list_gemini_models(settings)
        except JudgeUnavailable as exc:
            print(f"{exc}: add GOOGLE_API_KEY to .env (see .env.example).")
            return 2
        flash = [m for m in models if "flash" in m["name"]]
        for model in flash:
            print(f"{model['name']}\t{model['display_name']}\tinput {model['input_token_limit']}")
        return 0
    if args.command == "rejudge":
        if not args.run_id:
            print("usage: python -m evals.run rejudge RUN_ID")
            return 2
        run_dir = RUNS_DIR / args.run_id
        try:
            judged = asyncio.run(rejudge_run(run_dir, config, settings, args.judge_repeats))
        except JudgeUnavailable as exc:
            print(exc)
            return 2
        report, md = make_report(run_dir, config, settings)
        print(f"Re-judged {judged} case(s). Report: {md}")
        return exit_code(report)
    if args.command == "report":
        if not args.run_id:
            print("usage: python -m evals.run report RUN_ID")
            return 2
        report, md = make_report(RUNS_DIR / args.run_id, config, settings)
        print(f"Report: {md}")
        return exit_code(report)

    if args.pause is not None:
        config.setdefault("run", {})["pause_seconds"] = args.pause
    all_cases = load_cases()
    if args.resume:
        run_dir = RUNS_DIR / args.resume
        meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
        wanted = set(meta["case_ids"])
        cases = [c for c in all_cases if c.id in wanted]
    else:
        cases = select(all_cases, args.split, args.category, args.tags, args.ids)
        if not cases:
            print("No cases match the selection.")
            return 2
        label = "-".join(args.tags or []) or args.split
        run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{label}"
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True)
        meta = {
            "run_id": run_id,
            "started": datetime.now().isoformat(timespec="seconds"),
            "split": args.split,
            "selection": " ".join(
                f"{k}={','.join(v)}"
                for k, v in (("category", args.category), ("tags", args.tags), ("ids", args.ids))
                if v
            )
            or "all",
            "case_ids": [c.id for c in cases],
            "selection_key": selection_key([c.id for c in cases]),
            "mode": "live" if args.live else "offline" if args.offline else "replay",
            "judge": not args.no_judge,
            "judge_repeats": max(
                1, args.judge_repeats or config.get("judge", {}).get("repeats", 1)
            ),
            "models": {
                "agent": settings.agent_model,
                "specialist": settings.specialist_model,
                "guardrail": settings.guardrail_model,
                "experiences": settings.experiences_model,
            },
        }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", "utf-8")
    started = time.perf_counter()
    if args.resume and args.judge_repeats and args.judge_repeats != meta.get("judge_repeats", 1):
        print("--judge-repeats cannot change when resuming a run.")
        return 2
    completed = False
    try:
        completed = asyncio.run(
            run_cases(cases, run_dir, meta, config, settings, meta.get("judge", True))
        )
    except JudgeSetupChanged as exc:
        print(exc)
        return 2
    finally:
        # Always written, even if the run dies (e.g. during MCP shutdown after the last case):
        # the 2026-12-15 smoke run lost its end-of-run meta this way.
        meta["wall_seconds"] = round(meta.get("wall_seconds", 0) + time.perf_counter() - started, 1)
        meta["stopped_early"] = not completed
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", "utf-8")
    report, md = make_report(run_dir, config, settings)
    print(f"\nReport: {md}")
    print(f"Run dir: {run_dir}")
    if report["thresholds_broken"]:
        print("Thresholds broken:\n- " + "\n- ".join(report["thresholds_broken"]))
    return exit_code(report)


if __name__ == "__main__":
    sys.exit(main())
