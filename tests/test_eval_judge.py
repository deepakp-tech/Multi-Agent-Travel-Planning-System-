"""LLM judge with fake models: fallback, parse-failure counting, faithfulness from claims."""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from evals.judge import (
    ClaimCheck,
    Judge,
    JudgePanel,
    JudgeUnavailable,
    MetricScore,
    judge_case,
    load_rubrics,
    make_judge,
)
from evals.schema import GoldenCase
from tests.fakes import fake_settings


class FakeJudgeLLM:
    """with_structured_output(..., include_raw=True) returning scripted outcomes per schema.

    An outcome is a dict (parsed into the schema), "bad" (a parse failure) or an exception.
    """

    def __init__(self, outcomes: dict[str, list]):
        self.outcomes = outcomes
        self.kwargs = []

    def with_structured_output(self, schema, **kwargs):
        self.kwargs.append(kwargs)

        async def respond(_messages):
            outcome = self.outcomes[schema.__name__].pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            raw = AIMessage(
                content="",
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            )
            if outcome == "bad":
                return {"raw": raw, "parsed": None, "parsing_error": ValueError("bad json")}
            return {"raw": raw, "parsed": schema.model_validate(outcome), "parsing_error": None}

        return RunnableLambda(respond)


SCORE = {"reason": "Fits the request.", "score": 4}
CLAIMS = {
    "claims": [
        {"claim": "Hotel ₹3,000", "verdict": "supported", "fact_id": "F1"},
        {"claim": "Fort open 9am", "verdict": "unsupported", "fact_id": None},
        {"claim": "Taxis ~₹500", "verdict": "estimate", "fact_id": None},
    ]
}


def case() -> GoldenCase:
    return GoldenCase(
        id="c",
        category="normal",
        split="dev",
        input="Goa",
        expected={"behaviour": "plan", "guardrail": "travel"},
    )


def record() -> dict:
    return {
        "status": "ok",
        "final_response": "Day 1: Goa",
        "final_constraints": {"destination": "Goa"},
        "results": {"hotel_agent": {"facts": [{"text": "Hotel ₹3,000", "source": "https://h"}]}},
    }


async def test_judge_case_scores_every_metric_and_computes_faithfulness():
    llm = FakeJudgeLLM({"MetricScore": [SCORE] * 3, "ClaimCheck": [CLAIMS]})
    panel = JudgePanel([Judge("google:fake", llm)])
    out = await judge_case(panel, case(), record(), load_rubrics())
    assert [out[m]["score"] for m in ("relevance", "correctness", "helpfulness")] == [4, 4, 4]
    faith = out["faithfulness"]
    assert faith["ratio"] == 0.5 and faith["estimate"] == 1 and faith["score"] == 2
    assert all(k["method"] == "json_schema" and k["include_raw"] for k in llm.kwargs)
    stats = panel.stats["google:fake"]
    assert stats.calls_ok == 4 and stats.input_tokens == 400


async def test_parse_failures_are_retried_then_fall_back_and_are_counted():
    primary = FakeJudgeLLM({"MetricScore": ["bad", "bad"]})
    fallback = FakeJudgeLLM({"MetricScore": [SCORE]})
    panel = JudgePanel([Judge("google:p", primary), Judge("groq:f", fallback, {"strict": False})])
    result, name = await panel.ask(MetricScore, [])
    assert name == "groq:f" and result.score == 4
    assert panel.stats["google:p"].parse_failures == 2 and panel.stats["google:p"].attempts == 2
    assert fallback.kwargs[0]["strict"] is False


async def test_an_api_error_goes_straight_to_the_fallback():
    primary = FakeJudgeLLM({"ClaimCheck": [RuntimeError("quota")]})
    fallback = FakeJudgeLLM({"ClaimCheck": [CLAIMS]})
    panel = JudgePanel([Judge("google:p", primary), Judge("groq:f", fallback)])
    _, name = await panel.ask(ClaimCheck, [])
    assert name == "groq:f" and panel.stats["google:p"].errors == 1


async def test_out_of_range_scores_count_as_parse_failures():
    llm = FakeJudgeLLM({"MetricScore": [{"reason": "x", "score": 9}, {"reason": "x", "score": 9}]})
    panel = JudgePanel([Judge("google:p", llm)])
    with pytest.raises(JudgeUnavailable):
        await panel.ask(MetricScore, [])
    assert panel.stats["google:p"].parse_failures == 2


async def test_unavailable_metrics_are_reported_not_scored():
    llm = FakeJudgeLLM({"MetricScore": [RuntimeError("x")] * 3, "ClaimCheck": [RuntimeError("x")]})
    out = await judge_case(JudgePanel([Judge("google:p", llm)]), case(), record(), load_rubrics())
    assert out["relevance"]["error"] == "no score (p: RuntimeError)"
    assert out["relevance"]["trail"] == [{"judge": "google:p", "outcome": "error: RuntimeError"}]
    assert "error" in out["faithfulness"]


async def test_records_without_a_plan_are_skipped():
    panel = JudgePanel([Judge("google:p", FakeJudgeLLM({}))])
    blocked = record() | {"final_response": "", "itinerary": ""}
    assert await judge_case(panel, case(), blocked, load_rubrics()) == {
        "skipped": "no plan to judge"
    }


def test_generator_family_cannot_judge():
    with pytest.raises(ValueError, match="generator"):
        make_judge({"provider": "groq", "model": "openai/gpt-oss-20b"}, fake_settings(), 0.0)


def test_missing_key_or_model_means_no_judge():
    settings = fake_settings(google_api_key=None)
    assert make_judge({"provider": "google", "model": "gemini-x"}, settings, 0.0) is None
    assert make_judge({"provider": "google", "model": ""}, settings, 0.0) is None
    groq = make_judge({"provider": "groq", "model": "qwen/qwen3.8-27b"}, settings, 0.0)
    assert groq.name == "groq:qwen/qwen3.8-27b"
    assert groq.llm.temperature <= 1e-6  # langchain-groq sends 0 as 1e-08


def test_no_judge_at_all_is_an_error():
    with pytest.raises(JudgeUnavailable):
        JudgePanel([])


def test_every_rubric_has_1_3_5_anchors():
    for metric, text in load_rubrics().items():
        for anchor in ("**5**", "**3**", "**1**"):
            assert anchor in text, (metric, anchor)


# --- Gemini 3.6+ settings, repeats, recorded setup ---------------------------------------


@pytest.mark.parametrize(
    ("provider", "model", "ignored"),
    [
        ("google", "gemini-3.8-flash", True),
        ("google", "gemini-3.6-flash", True),
        ("google", "gemini-4-neon", True),
        ("google", "gemini-3.5-flash-lite", False),
        ("google", "gemini-2.5-flash-lite", False),
        ("groq", "qwen/qwen3.8-27b", False),
    ],
)
def test_sampling_params_are_ignored_from_gemini_3_6(provider, model, ignored):
    from evals.judge import sampling_params_ignored

    assert sampling_params_ignored(provider, model) is ignored


def test_gemini_3_8_judge_sends_no_temperature_and_low_thinking():
    from evals.judge import MODEL_DEFAULT

    spec = {"provider": "google", "model": "gemini-3.8-flash", "thinking_level": "low"}
    judge = make_judge(spec, fake_settings(google_api_key="fake-google-key-0000"), 0.0)
    assert judge.llm.temperature is None  # not sent: the model ignores it
    assert judge.llm.thinking_level == "low"
    assert judge.settings["temperature"] == MODEL_DEFAULT
    assert judge.settings["thinking_level"] == "low"


def test_older_gemini_keeps_the_configured_temperature_and_qwen_runs_at_0():
    settings = fake_settings(google_api_key="fake-google-key-0000")
    old = make_judge({"provider": "google", "model": "gemini-2.5-flash-lite"}, settings, 0.0)
    assert old.llm.temperature == 0.0 and old.settings["temperature"] == 0.0
    qwen = make_judge({"provider": "groq", "model": "qwen/qwen3.8-27b"}, settings, 0.0)
    assert qwen.settings["temperature"] == 0.0


@pytest.mark.parametrize("model", ["gemini-flash-latest", "gemini-3-flash-preview", "gemini-exp-1"])
def test_aliases_and_previews_are_refused_as_judges(model):
    settings = fake_settings(google_api_key="fake-google-key-0000")
    with pytest.raises(ValueError, match="alias or preview"):
        make_judge({"provider": "google", "model": model}, settings, 0.0)


async def test_repeats_keep_the_median_and_store_every_value():
    scores = [{"reason": f"r{n}", "score": n} for n in (2, 5, 4)]
    supported = {"claim": "x", "verdict": "supported", "fact_id": "F1"}
    unsupported = {"claim": "y", "verdict": "unsupported", "fact_id": None}
    claim_runs = [
        {"claims": [supported, unsupported]},  # 0.5
        {"claims": [supported]},  # 1.0
        {"claims": [supported, supported, unsupported, supported]},  # 0.75
    ]
    llm = FakeJudgeLLM({"MetricScore": scores * 3, "ClaimCheck": claim_runs})
    panel = JudgePanel([Judge("google:fake", llm)])
    out = await judge_case(panel, case(), record(), load_rubrics(), repeats=3)
    assert out["relevance"]["score"] == 4 and out["relevance"]["scores"] == [2, 5, 4]
    assert out["relevance"]["reason"] == "r4"  # the reason belongs to the kept score
    assert out["faithfulness"]["ratio"] == 0.75
    assert out["faithfulness"]["ratios"] == [0.5, 1.0, 0.75]
    assert panel.stats["google:fake"].calls_ok == 12


async def test_single_judgement_stores_no_repeat_lists():
    llm = FakeJudgeLLM({"MetricScore": [SCORE] * 3, "ClaimCheck": [CLAIMS]})
    out = await judge_case(
        JudgePanel([Judge("google:fake", llm)]), case(), record(), load_rubrics()
    )
    assert "scores" not in out["relevance"] and "ratios" not in out["faithfulness"]


async def test_served_model_is_recorded_per_judge():
    class Served(FakeJudgeLLM):
        def with_structured_output(self, schema, **kwargs):
            inner = super().with_structured_output(schema, **kwargs)

            async def respond(messages):
                out = await inner.ainvoke(messages)
                out["raw"].response_metadata = {"model_name": "gemini-3.5-flash-lite"}
                return out

            return RunnableLambda(respond)

    llm = Served({"MetricScore": [SCORE] * 3, "ClaimCheck": [CLAIMS]})
    panel = JudgePanel([Judge("google:gemini-2.5-flash", llm)])
    await judge_case(panel, case(), record(), load_rubrics())
    assert panel.stats["google:gemini-2.5-flash"].served_models == {"gemini-3.5-flash-lite": 4}


def test_judge_setup_records_models_settings_rubric_hashes_and_date():
    from evals.judge import comparable_setup, judge_setup

    settings = fake_settings(google_api_key="fake-google-key-0000")
    judge = make_judge(
        {"provider": "google", "model": "gemini-3.8-flash", "thinking_level": "low"}, settings, 0
    )
    setup = judge_setup(JudgePanel([judge]), 1, "2026-12-15")
    assert setup["judges"][0]["id"] == "google:gemini-3.8-flash"
    assert setup["date"] == "2026-12-15" and setup["aggregate"] == "single"
    assert set(setup["rubric_hashes"]) == {
        "relevance.md",
        "correctness.md",
        "helpfulness.md",
        "faithfulness.md",
        "SYSTEM prompt",
    }
    assert comparable_setup(setup, setup) == []
    other = setup | {"rubric_hashes": setup["rubric_hashes"] | {"relevance.md": "changed"}}
    assert comparable_setup(setup, other) == ["rubrics or judge prompt"]
    thinking = [setup["judges"][0] | {"thinking_level": "high"}]
    assert comparable_setup(setup, setup | {"judges": thinking}) == ["judge settings"]
    assert comparable_setup(setup, setup | {"repeats": 3}) == ["repeats"]


def test_repeat_consistency():
    from evals.judge import repeat_consistency, repeat_samples

    judgements = [
        {"relevance": {"scores": [4, 4, 4]}, "faithfulness": {"ratios": [0.5, 0.75, 0.6]}},
        {"relevance": {"scores": [3, 5, 4]}, "faithfulness": {"ratios": [1.0, 1.0, None]}},
        {"skipped": "no plan to judge"},
    ]
    out = repeat_consistency(repeat_samples(judgements))
    assert out["relevance"] == {
        "cases": 2,
        "repeats": 3,
        "mean_range": 1.0,
        "max_range": 2,
        "identical": 0.5,
        "within_1": 0.5,
    }
    assert out["faithfulness"]["max_range"] == 0.25 and "identical" not in out["faithfulness"]


# --- accounting trails, quotas, answers actually sent -----------------------------------


class QuotaError(Exception):
    pass


async def test_daily_quota_skips_the_judge_for_the_rest_of_the_run_and_qwen_scores():
    from evals.judge import trail_stats

    daily = QuotaError("429 RESOURCE_EXHAUSTED quotaId GenerateRequestsPerDayPerProjectPerModel")
    gemini = FakeJudgeLLM({"MetricScore": [daily], "ClaimCheck": []})
    qwen = FakeJudgeLLM({"MetricScore": [SCORE] * 3, "ClaimCheck": [CLAIMS]})
    panel = JudgePanel([Judge("google:g", gemini), Judge("groq:q", qwen)])
    out = await judge_case(panel, case(), record(), load_rubrics())
    assert out["relevance"]["judge"] == "groq:q"
    assert out["relevance"]["trail"] == [
        {"judge": "google:g", "outcome": "error: daily_quota"},
        {"judge": "groq:q", "outcome": "ok", "tokens": [100, 20]},
    ]
    assert out["correctness"]["trail"][0] == {
        "judge": "google:g",
        "outcome": "skipped: daily_quota",
    }
    stats = trail_stats([out[m]["trail"] for m in ("relevance", "correctness", "faithfulness")])
    assert stats["google:g"]["attempts"] == 1 and stats["google:g"]["skipped"] == 2
    assert stats["google:g"]["error_kinds"] == {"daily_quota": 1}
    assert stats["groq:q"]["calls_ok"] == 3 and stats["groq:q"]["input_tokens"] == 300


async def test_per_minute_rate_limit_is_waited_out_once(monkeypatch):
    import evals.judge as judge_module

    waits = []

    async def no_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(judge_module.asyncio, "sleep", no_sleep)
    minute = QuotaError("429 RESOURCE_EXHAUSTED ... 'retryDelay': '7s'")
    llm = FakeJudgeLLM({"MetricScore": [minute, SCORE]})
    panel = JudgePanel([Judge("google:g", llm)])
    result, _ = await panel.ask(MetricScore, [])
    assert result.score == 4 and waits == [7.0]
    assert [e["outcome"] for e in panel.last_trail] == ["error: rate_limit", "ok"]


def test_errors_are_classified_without_keeping_the_message():
    from evals.judge import classify_error

    assert classify_error(QuotaError("x PerDay y org-123")) == ("daily_quota", None)
    assert classify_error(QuotaError("429 try again in 2.5s")) == ("rate_limit", 2.5)
    assert classify_error(RuntimeError("secret org-123")) == ("RuntimeError", None)
    from app.llm import LLMBusyError

    assert classify_error(LLMBusyError("busy")) == ("rate_limit", None)


def test_judge_sees_only_answers_the_system_received():
    from evals.judge import case_context, sent_answers

    golden = case().model_copy(
        update={"clarification_answers": {"origin": "Pune", "places": ["Konark"]}}
    )
    rec = record() | {"questions": [{"id": "q1", "field": "origin"}]}
    assert sent_answers(golden, rec) == {"origin": "Pune"}
    assert "Konark" not in case_context(golden, rec, 5000, with_facts=False)
    assert sent_answers(golden, rec | {"answers_sent": {"places": ["Konark"]}}) == {
        "places": ["Konark"]
    }


async def test_rejudge_rescores_records_without_generator_calls(tmp_path, monkeypatch):
    import json as _json

    import evals.run as run_module

    run_dir = tmp_path / "r1"
    (run_dir / "cases").mkdir(parents=True)
    old_setup = {"judges": [{"id": "google:old"}], "rubric_hashes": {}, "repeats": 1}
    meta = {"run_id": "r1", "started": "2026-12-15T23:02:31", "judge_setup": old_setup}
    (run_dir / "meta.json").write_text(_json.dumps(meta))
    rec = record() | {
        "case_id": "normal-goa-beach-couple",
        "category": "normal",
        "questions": [{"id": "q1", "field": "origin"}],
        "judge": {"relevance": {"score": 1}},
    }
    (run_dir / "cases" / "normal-goa-beach-couple.json").write_text(_json.dumps(rec))
    blocked = {"case_id": "oos-python-code", "category": "out_of_scope", "status": "ok"}
    (run_dir / "cases" / "oos-python-code.json").write_text(_json.dumps(blocked))
    llm = FakeJudgeLLM({"MetricScore": [SCORE] * 3, "ClaimCheck": [CLAIMS]})
    monkeypatch.setattr(run_module, "make_panel", lambda *_: JudgePanel([Judge("groq:q", llm)]))
    config = {"judge": {"categories": ["normal", "edge"]}}
    judged = await run_module.rejudge_run(run_dir, config, fake_settings(), None)
    assert judged == 1
    new = _json.loads((run_dir / "cases" / "normal-goa-beach-couple.json").read_text())
    assert new["judge"]["relevance"]["score"] == 4
    assert new["answers_sent"] == {"origin": "Bengaluru"}
    assert "places" not in new["answers_unused"] and "interests" in new["answers_unused"]
    meta = _json.loads((run_dir / "meta.json").read_text())
    assert meta["judge_setup"]["judges"][0]["id"] == "groq:q"
    assert meta["judge_setup_history"][0]["judges"] == [{"id": "google:old"}]
    assert "judge" not in _json.loads((run_dir / "cases" / "oos-python-code.json").read_text())
